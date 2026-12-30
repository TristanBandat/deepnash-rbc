#!/usr/bin/env python
"""Training runs on a clearml-agent queue.

Enqueue every run of a sweep manifest (the same JSON train_campaign.py reads),
from any machine with ~/clearml.conf and this branch pushed:

    uv run --extra clearml python scripts/clearml_run.py --sweep sweeps/x.json --queue gpu
    uv run --extra clearml python scripts/clearml_run.py --sweep sweeps/x.json --dry-run
    uv run --extra clearml python scripts/clearml_run.py --sweep sweeps/x.json --run NAME --queue gpu

A run may have ``"resume": "after:NAME"`` to extend an earlier run of the same
manifest. Its version is only known once that run starts, so the task stores
``run/resume = task:<id>@<step>`` and looks the version up when it begins.

Each run becomes one task. Its parameters are the editable inputs:

    run/name, run/resume (v<version> or task:<id>@<step>), run/from (v<version>[@<step>]),
    run/bump (fresh/fork version bump), run/tournament (JSON, see below),
    run/version (use this free version instead of the next one, e.g. to redo a lost run),
    run/ladder_queue (queue for the gauntlet; empty = no gauntlet),
    run/honour_idle (false: train around the clock, like train_campaign.py)
    overrides/<section.field>   --set values, e.g. overrides/rnad.lr = 5e-5

so a task can also be cloned in the web UI, edited and enqueued again.

The agent runs this script with no arguments; it then reads those parameters
and trains in-process. Versions come from the ClearML server (the largest
``version:`` tag bumped), a resume or fork downloads its source checkpoint and
pinned config from the server, and every checkpoint is uploaded to the file
server. With a ``tournament`` section in the manifest, a finished run queues a
gauntlet (scripts/clearml_ladder.py) on ``--ladder-queue``, which also prunes
the run to its ``keep_top`` best checkpoints.

Work files go to $DEEPNASH_RUN_DIR (default ~/.cache/deepnash-rbc) on the agent.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import train_campaign as C  # noqa: E402

from deepnash_rbc import clearml_queue as Q  # noqa: E402
from deepnash_rbc import clearml_store as store  # noqa: E402
from deepnash_rbc import tracking  # noqa: E402
from deepnash_rbc.checkpoints import existing_versions  # noqa: E402

SCRIPT = "scripts/clearml_run.py"
AFTER = "after:"  # manifest: extend an earlier run of the same sweep
TASK = "task:"    # run/resume: the version that this task trained


# ------------------------------------------------------------------ enqueue
def run_params(run: "C.Run", tcfg: dict | None, ladder_queue: str,
               version: str = "") -> dict:
    return {
        "run": Q.str_params({
            "name": run.name,
            "resume": f"v{run.resume}" if run.resume else "",
            "from": run.fork_from or "",
            "bump": run.bump,
            "version": version,
            "tournament": json.dumps(tcfg) if tcfg else "",
            "ladder_queue": ladder_queue if tcfg else "",
            "honour_idle": False,
        }),
        "overrides": {k: C.fmt_set_value(v) for k, v in (run.overrides or {}).items()},
    }


def fresh_config(run: "C.Run") -> str | None:
    """The full config of a fresh run as JSON, defaults included. The queue status
    page forecasts a waiting run from it; the run itself replaces it with its
    pinned config. A resume or fork inherits its source's config instead."""
    if run.resume or run.fork_from:
        return None
    from deepnash_rbc.cli import config_from_args

    cfg = config_from_args(C.set_args(run.overrides or {}), prog="clearml_run")
    return json.dumps(asdict(cfg), indent=2)


def run_variant(run: "C.Run") -> str:
    v = (run.overrides or {}).get("encoding.variant")
    if v:
        return str(v)
    src = run.resume or run.fork_from
    if src:
        tasks = store.version_tasks(src.lstrip("v").split("@", 1)[0])
        if tasks:
            return tasks[0]["variant"]
    return "rbc"


def after(run: "C.Run", runs: list["C.Run"]) -> "C.Run | None":
    """The earlier run that ``run`` extends with ``"resume": "after:NAME"``."""
    if not (run.resume or "").startswith(AFTER):
        return None
    name = run.resume[len(AFTER):]
    for r in runs[:runs.index(run)]:
        if r.name == name and not r.resume:
            return r
    sys.exit(f"{run.name}: {name!r} is not an earlier new run of this sweep")


def resolve_task(spec: str) -> str:
    """``task:<id>@<step>`` -> ``v<version>@<step>``; other specs are unchanged."""
    if not spec.startswith(TASK):
        return spec
    tid, _, step = spec[len(TASK):].partition("@")
    for t in store.training_tasks():
        if t["id"] == tid:
            return f"v{t['version']}@{step}"
    raise SystemExit(f"task {tid} has no version, so there is nothing to extend")


def fixed_version(version: str, task_id: str) -> str:
    """``run/version`` without its ``v``, unless another task already has it."""
    version = version.lstrip("v")
    other = [t["id"] for t in store.version_tasks(version) if t["id"] != task_id]
    if other:
        raise SystemExit(f"version {version} is taken by task {other[0]}")
    return version


def checked(runs: list["C.Run"], sources: dict) -> bool:
    """Try every run on this computer (scripts/preflight.py). False if one fails."""
    import preflight

    good = True
    for run in runs:
        src, base = run.resume or run.fork_from, {}
        if sources[run.name]:
            base = sources[run.name].overrides
        elif src:
            try:  # a copy on this computer does not help the server
                store.resolve_source(src)
            except RuntimeError as e:
                print(f"{run.name}: {e}")
                good = False
                continue
            version = src.lstrip("v").split("@", 1)[0]
            root = Path(__file__).resolve().parents[1] / "checkpoints"
            base = {k: C.fmt_set_value(v) for k, v in C.pinned_flat(version, root).items()}
        good &= preflight.check_before_queueing(
            run.name, C.set_args({**base, **(run.overrides or {})}))
    return good


def enqueue(args) -> None:
    runs, tcfg = C.load_sweep(args.sweep)
    sources = {r.name: after(r, runs) for r in runs}
    if args.run:
        runs = [r for r in runs if r.name == args.run]
        if not runs:
            sys.exit(f"no run named {args.run!r} in {args.sweep}")
        if sources[args.run]:
            sys.exit(f"{args.run} extends {sources[args.run].name}, so queue both together")
    if args.version and (not args.run or runs[0].resume):
        sys.exit("--version needs --run with a run that is not a resume")
    if not args.dry_run and not args.no_check and not checked(runs, sources):
        sys.exit("nothing queued: a check failed")
    source = None if args.dry_run else Q.git_source(args.allow_dirty)
    tags = [f"sweep:{args.sweep.stem}", "queued", *tracking.env_tags()]
    ids: dict[str, str] = {}
    for run in runs:
        params = run_params(run, tcfg, args.ladder_queue, args.version)
        first = sources[run.name]
        if first:
            params["run"]["resume"] = (f"{TASK}{ids.get(first.name, '?')}"
                                       f"@{first.overrides['train.total_iters']}")
        project = f"{tracking.base_project()}/{run_variant(first or run)}"
        kind = "resume" if run.resume else "fork" if run.fork_from else "fresh"
        if args.dry_run:
            print(f"{run.name}: {kind} -> {project} ({len(params['overrides'])} overrides)"
                  + (f", after {first.name}" if first else ""))
            continue
        tid = Q.create_and_enqueue(project, f"queued {run.name}", SCRIPT, params,
                                   args.queue, source, "training", tags + [kind],
                                   config=fresh_config(run))
        ids[run.name] = tid
        print(f"{run.name}: task {tid} -> queue {args.queue}")


# ------------------------------------------------------------------ execute
def execute(task) -> None:
    from deepnash_rbc.async_train import run_async
    from deepnash_rbc.cli import config_from_args

    params = task.get_parameters_as_dict()
    run = params.get("run", {}) or {}
    overrides = params.get("overrides", {}) or {}
    name = run.get("name") or "run"
    tracking.set_enabled(True)
    os.environ[tracking.ENV_UPLOAD] = "1"
    if not Q.truthy(run.get("honour_idle")):
        os.environ["DEEPNASH_IGNORE_IDLE"] = "1"
    root = store.run_dir() / "checkpoints"
    root.mkdir(parents=True, exist_ok=True)

    resume, fork = resolve_task(run.get("resume", "")), run.get("from", "")
    base: dict = {}
    ckpt = None
    parent = None
    if resume and fork:
        raise SystemExit("run/resume and run/from are both set")
    if resume or fork:
        src, step = store.resolve_source(resume or fork)
        vdir = store.fetch_version(src, root, [step])
        ckpt = vdir / f"deepnash_async_v{src}_{step}.pt"
        base = {k: C.fmt_set_value(v) for k, v in C.pinned_flat(src, root).items()}
        parent = store.version_tasks(src)[0]["id"]
        arch = [k for k in overrides if k.startswith(C.ARCH_PREFIXES)]
        if arch:
            raise SystemExit(f"can't change architecture {arch} when continuing "
                             f"a checkpoint")
    if resume:
        version, kind = src, "resume"
    else:
        version = (fixed_version(run["version"], task.id) if run.get("version") else
                   store.next_free_version(run.get("bump") or "minor",
                                           existing_versions(str(root))))
        kind = "fork" if fork else "fresh"
        if fork:
            base["train.fork_source"] = f"v{src}@{step}"
    merged = {**base, **overrides}
    if ckpt is not None and step >= int(merged.get("train.total_iters", 0) or 0):
        print(f"[queue] {name}: source at step {step} >= horizon; nothing to train")
        return

    os.environ["DEEPNASH_VERSION"] = version
    task.set_name(f"v{version} {name}")
    if parent:
        task.set_parent(parent)
    argv = ["--checkpoint-dir", str(root), "--no-progress"]
    if ckpt is not None:
        argv += ["--resume", str(ckpt)]
    for key, value in merged.items():
        argv += ["--set", f"{key}={value}"]
    cfg = config_from_args(argv, prog="clearml_run")
    source = Q.current_source()  # read now: run_async closes the task
    print(f"[queue] {name}: {kind} v{version}"
          + (f" from {ckpt.name}" if ckpt else ""))
    run_async(cfg)

    tcfg = json.loads(run["tournament"]) if run.get("tournament") else None
    if tcfg and run.get("ladder_queue"):
        import clearml_ladder as L

        tid = L.enqueue_gauntlet(version, cfg.encoding.variant, tcfg,
                                 run["ladder_queue"], source,
                                 parent=task.id)
        print(f"[queue] gauntlet task {tid} -> queue {run['ladder_queue']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", type=Path, help="sweep manifest to enqueue")
    ap.add_argument("--run", default=None, help="only this run of the manifest")
    ap.add_argument("--version", default="",
                    help="with --run: train as this free version, not the next one")
    ap.add_argument("--queue", default="gpu", help="training queue (default gpu)")
    ap.add_argument("--ladder-queue", default="cpu",
                    help="queue for the gauntlets after each run (default cpu)")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="ship uncommitted code changes as a diff")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-check", action="store_true",
                    help="queue without trying every run here first (1-2 minutes each)")
    args = ap.parse_args()

    clearml = tracking._clearml()
    if not clearml.Task.running_locally():
        # under the agent: the task already exists, its parameters are the input
        task = clearml.Task.init(auto_connect_arg_parser=False,
                                 auto_connect_frameworks=False)
        exc = None
        try:
            execute(task)
        except BaseException as e:
            exc = e
            raise
        finally:
            if exc is not None:  # run_async already closed it on success
                tracking.finish(task, None if isinstance(exc, SystemExit)
                                and not exc.code else exc)
        return
    if not args.sweep:
        ap.error("--sweep is required to enqueue")
    enqueue(args)


if __name__ == "__main__":
    main()
