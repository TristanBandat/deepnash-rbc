#!/usr/bin/env python
"""When will the queued training runs finish?

Lists the run training now on a clearml-agent queue, the runs waiting behind
it and, with --sweep, the runs of a manifest not queued yet, each with when it
starts and ends, and when the whole pipeline is done (the last run plus its
gauntlet). How each rate was found is in the "rate from" column; see
src/deepnash_rbc/eta.py.

    uv run --extra clearml python tools/clearml_eta.py
    uv run --extra clearml python tools/clearml_eta.py --sweep sweeps/sweep_fow_bigger_mixer.json
"""

from __future__ import annotations

import argparse
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import train_campaign as C  # noqa: E402

from deepnash_rbc import tracking  # noqa: E402
from deepnash_rbc.eta import Job, fill_rates, speed_key, timeline  # noqa: E402

VARIANTS = ("rbc", "fow")
DEFAULT_TOTAL = 120000


def _utc(t):
    if t is None:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def _overrides(task) -> dict[str, str]:
    p = task.get_parameters() or {}
    return {k.split("/", 1)[1]: v for k, v in p.items() if k.startswith("overrides/")}


def _props(task) -> dict[str, str]:
    return {k: v.get("value") if isinstance(v, dict) else v
            for k, v in (task.get_user_properties() or {}).items()}


def _rate_from_props(props: dict) -> float | None:
    try:
        return float(str(props.get("rate", "")).split()[0])
    except (ValueError, IndexError):
        return None


def known_rates(clearml, base: str) -> dict[tuple, float]:
    """Steps/s of earlier runs by speed key, newest run first wins. Measured when
    the run reported its rate, else its steps over its last start to its end,
    which is off for a run that was resumed."""
    rates: dict[tuple, float] = {}
    for variant in VARIANTS:
        tasks = clearml.Task.get_tasks(
            project_name=f"{base}/{variant}",
            task_filter={"status": ["completed", "in_progress"],
                         "order_by": ["-last_update"], "type": ["training"]})
        for task in tasks:
            over = _overrides(task)
            if not over:
                continue  # not a queued run: no settings to match on
            key = speed_key(over, C.fmt_set_value)
            if key in rates:
                continue
            rate = _rate_from_props(_props(task))
            d = task.data
            if rate is None and d.started and d.completed and d.last_iteration:
                secs = (_utc(d.completed) - _utc(d.started)).total_seconds()
                rate = d.last_iteration / secs if secs > 0 else None
            if rate:
                rates[key] = rate
    return rates


def gauntlet_seconds(clearml, base: str) -> float:
    """Median length of the last few finished gauntlets."""
    secs = []
    for variant in VARIANTS:
        for task in clearml.Task.get_tasks(
                project_name=f"{base}/{variant}/ladder",
                task_filter={"status": ["completed"], "order_by": ["-last_update"]})[:5]:
            d = task.data
            if d.started and d.completed:
                secs.append((_utc(d.completed) - _utc(d.started)).total_seconds())
    return statistics.median(secs) if secs else 0.0


def job_from_task(task, queue: str, state: str, now: datetime) -> Job:
    over = _overrides(task)
    props = _props(task)
    d = task.data
    total = int(float(over.get("train.total_iters", DEFAULT_TOTAL)))
    job = Job(name=task.name.removeprefix("queued "), queue=queue, state=state,
              total=total, key=speed_key(over, C.fmt_set_value) if over else ())
    if state == "running":
        job.done = int(d.last_iteration or 0)
        job.rate = _rate_from_props(props)
        if job.rate:
            job.source = "measured"
            if props.get("eta_s", "").isdigit():
                job.eta_s = float(props["eta_s"])
        elif d.started and job.done:
            secs = (now - _utc(d.started)).total_seconds()
            if secs > 0:
                job.rate, job.source = job.done / secs, "running"
    return job


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queue", default="gpu", help="training queue (default gpu)")
    ap.add_argument("--sweep", type=Path, help="also the fresh runs of this manifest, "
                    "as if queued after the others")
    args = ap.parse_args()

    clearml = tracking._clearml()
    from clearml.backend_api.session.client import APIClient

    base = tracking.base_project()
    now = datetime.now(timezone.utc)
    client = APIClient()
    queues = client.queues.get_all(name=args.queue)
    if not queues:
        sys.exit(f"no queue named {args.queue!r}")
    qid = queues[0].id

    jobs: list[Job] = []
    for t in client.tasks.get_all(status=["in_progress"], only_fields=["id", "execution"]):
        if getattr(t.execution, "queue", None) == qid:
            jobs.append(job_from_task(clearml.Task.get_task(task_id=t.id), args.queue,
                                      "running", now))
    for entry in queues[0].entries:
        jobs.append(job_from_task(clearml.Task.get_task(task_id=entry.task),
                                  args.queue, "queued", now))
    if args.sweep:
        runs, _ = C.load_sweep(args.sweep)
        for run in runs:
            if run.resume or run.fork_from:
                continue  # their source decides the model; not estimated
            over = {k: C.fmt_set_value(v) for k, v in (run.overrides or {}).items()}
            jobs.append(Job(name=run.name, queue=args.queue, state="planned",
                            total=int(float(over.get("train.total_iters", DEFAULT_TOTAL))),
                            key=speed_key(over, C.fmt_set_value)))
    if not jobs:
        print(f"nothing running or queued on {args.queue}")
        return

    fill_rates(jobs, known_rates(clearml, base))
    gauntlet = gauntlet_seconds(clearml, base)
    done_at = timeline(jobs, now, gauntlet)

    def at(t):
        return t.astimezone().strftime("%a %d.%m %H:%M") if t else "?"

    print(f"{'run':40} {'state':8} {'steps':>15} {'steps/s':>8} {'rate from':9} "
          f"{'start':>12} {'end':>12}")
    for j in jobs:
        steps = f"{j.done}/{j.total}" if j.state == "running" else f"{j.total}"
        rate = f"{j.rate:.2f}" if j.rate else "?"
        print(f"{j.name[:40]:40} {j.state:8} {steps:>15} {rate:>8} {j.source:9} "
              f"{at(j.start) if j.start else 'now':>12} {at(j.end):>12}")
    if done_at:
        print(f"\nall done, with the last gauntlet ({tracking.format_duration(gauntlet)}): "
              f"{at(done_at)}, in {tracking.format_duration((done_at - now).total_seconds())}")
    if any(j.source == "guess" for j in jobs):
        print("'guess' is the median of the known rates: a model unlike those can be "
              "several times slower (sLSTM blocks are).")


if __name__ == "__main__":
    main()
