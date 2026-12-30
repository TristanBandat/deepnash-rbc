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
import re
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


class Run:
    """What this tool needs of a task, from one request for all of them."""

    FIELDS = ["id", "name", "status", "tags", "started", "completed", "last_iteration",
              "hyperparams", "execution.queue"]

    def __init__(self, row):
        def section(name):
            params = (getattr(row, "hyperparams", None) or {}).get(name) or {}
            return {k: v.value if hasattr(v, "value") else v["value"]
                    for k, v in params.items()}

        self.name = row.name.removeprefix("queued ")
        self.status = str(getattr(row.status, "value", row.status))
        self.queue = getattr(getattr(row, "execution", None), "queue", None)
        self.version = next((t[len(tracking.VERSION_TAG):] for t in row.tags or ()
                             if t.startswith(tracking.VERSION_TAG)), None)
        self.id, self.steps = row.id, int(getattr(row, "last_iteration", None) or 0)
        self.started = _utc(getattr(row, "started", None))
        self.completed = _utc(getattr(row, "completed", None))
        self.changes, self.props = section("overrides"), section("properties")
        run = section("run")
        self.source = run.get("resume") or run.get("from") or ""  # v<version>[@<step>]

    @property
    def seconds(self) -> float:
        return (self.completed - self.started).total_seconds()

    @property
    def rate(self) -> float | None:
        """Steps per second as the run itself reported them."""
        try:
            return float(str(self.props.get("rate", "")).split()[0])
        except (ValueError, IndexError):
            return None


def _utc(t):
    if t is None:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def fetch(client, project: str, **query) -> list[Run]:
    """The tasks of a project, those last updated first."""
    ids = [p.id for p in client.projects.get_all(name=f"^{re.escape(project)}$",
                                                 only_fields=["id", "name"])]
    if not ids:
        return []
    rows, page = [], 0
    while True:
        new = client.tasks.get_all(project=ids, order_by=["-last_update"], page=page,
                                   page_size=200, only_fields=Run.FIELDS, **query)
        rows += [Run(r) for r in new]
        if len(new) < 200:
            return rows
        page += 1


def settings(run: Run, runs: list[Run], seen: tuple = ()) -> dict[str, str]:
    """All settings of a run. One that continues another version names only its changes."""
    out: dict[str, str] = {}
    version = run.source[1:].split("@")[0] if run.source.startswith("v") else None
    if version and version not in seen:
        for r in reversed([r for r in runs if r.version == version]):
            out |= settings(r, runs, (*seen, version))
    return out | run.changes


def known_rates(runs: list[Run]) -> dict[tuple, float]:
    """Steps/s of earlier runs by speed key, newest run first wins. Measured when
    the run reported its rate, else its steps over its last start to its end."""
    rates: dict[tuple, float] = {}
    for run in runs:
        if run.status not in ("completed", "in_progress") or not run.changes:
            continue  # without settings it was not a queued run
        key, rate = speed_key(settings(run, runs), C.fmt_set_value), run.rate
        if rate is None and run.started and run.completed and not run.source:
            rate = run.steps / run.seconds if run.seconds > 0 else None
        if rate and key not in rates:
            rates[key] = rate
    return rates


def job_of(run: Run, runs: list[Run], queue: str, state: str, now: datetime) -> Job:
    over = settings(run, runs)
    job = Job(name=run.name, queue=queue, state=state,
              total=int(float(over.get("train.total_iters", DEFAULT_TOTAL))),
              key=speed_key(over, C.fmt_set_value) if over else ())
    if state == "running":
        job.done, job.rate = run.steps, run.rate
        if job.rate:
            job.source = "measured"
            if run.props.get("eta_s", "").isdigit():
                job.eta_s = float(run.props["eta_s"])
        elif run.started and job.done and not run.source:
            secs = (now - run.started).total_seconds()
            if secs > 0:
                job.rate, job.source = job.done / secs, "running"
    elif run.source.startswith("v"):  # it starts where that version, or its step, ends
        version, _, step = run.source[1:].partition("@")
        job.done = int(step) if step else max(
            (r.steps for r in runs if r.version == version), default=0)
    return job


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queue", default="gpu", help="training queue (default gpu)")
    ap.add_argument("--sweep", type=Path, help="also the fresh runs of this manifest, "
                    "as if queued after the others")
    args = ap.parse_args()

    tracking._clearml()  # says how to install it if it is missing
    from clearml.backend_api.session.client import APIClient

    base = tracking.base_project()
    now = datetime.now(timezone.utc)
    client = APIClient()
    queues = client.queues.get_all(name=args.queue)
    if not queues:
        sys.exit(f"no queue named {args.queue!r}")
    qid = queues[0].id

    runs = [r for v in VARIANTS
            for r in fetch(client, f"{base}/{v}", type=["training"])]
    by_id = {r.id: r for r in runs}
    jobs = [job_of(r, runs, args.queue, "running", now) for r in runs
            if r.status == "in_progress" and r.queue == qid]
    jobs += [job_of(by_id[e.task], runs, args.queue, "queued", now)
             for e in queues[0].entries if e.task in by_id]
    if args.sweep:
        planned, _ = C.load_sweep(args.sweep)
        for run in planned:
            if run.resume or run.fork_from:
                continue  # their source decides the model; not estimated
            over = {k: C.fmt_set_value(v) for k, v in (run.overrides or {}).items()}
            jobs.append(Job(name=run.name, queue=args.queue, state="planned",
                            total=int(float(over.get("train.total_iters", DEFAULT_TOTAL))),
                            key=speed_key(over, C.fmt_set_value)))
    if not jobs:
        print(f"nothing running or queued on {args.queue}")
        return

    fill_rates(jobs, known_rates(runs))
    ladders = [r.seconds for v in VARIANTS
               for r in fetch(client, f"{base}/{v}/ladder", status=["completed"])[:5]
               if r.started and r.completed]
    gauntlet = statistics.median(ladders) if ladders else 0.0
    done_at = timeline(jobs, now, gauntlet)

    def at(t):
        return t.astimezone().strftime("%a %d.%m %H:%M") if t else "?"

    print(f"{'run':40} {'state':8} {'steps':>15} {'steps/s':>8} {'rate from':9} "
          f"{'start':>12} {'end':>12}")
    for j in jobs:
        steps = f"{j.done}/{j.total}" if j.done else f"{j.total}"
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
