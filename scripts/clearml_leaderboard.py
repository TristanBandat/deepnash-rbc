#!/usr/bin/env python
"""The second Fog of War leaderboard as a ClearML task (see tools/leaderboard.py).

    uv run --extra clearml python scripts/clearml_leaderboard.py --queue cpu

Every gauntlet (scripts/clearml_ladder.py) queues one of these when it is done, so
the leaderboard follows the ladder. The task

1. downloads the ladder's games and its own files from the newest task that has
   them (none yet = an empty leaderboard),
2. picks three checkpoints of every run on the ladder and plays only the games
   that are missing, so a new run costs only its own pairings,
3. uploads both files as artifacts, the games also every ten minutes: a task that
   was stopped is continued by the next one,
4. queues the games against misty (scripts/clearml_misty.py) for what is new.

Its ``leaderboard/*`` parameters are the options below. Like ladder tasks, these
must run one at a time (one CPU agent), or games would be lost.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import leaderboard as B  # noqa: E402
import tournament as T  # noqa: E402

from deepnash_rbc import clearml_queue as Q  # noqa: E402
from deepnash_rbc import clearml_store as store  # noqa: E402
from deepnash_rbc import tracking  # noqa: E402
from deepnash_rbc.analysis import leaderboard as L  # noqa: E402

SCRIPT = "scripts/clearml_leaderboard.py"
VARIANT = "fow"
UPLOAD_EVERY = 600  # seconds
DEFAULTS = {**B.DEFAULTS, "workers": 12}


def enqueue(queue: str, source: dict, parent: Optional[str] = None, **params) -> Optional[str]:
    """Queue the task, unless one is waiting already: it will see the new run too."""
    clearml = tracking._clearml()
    waiting = clearml.Task.query_tasks(project_name=store.leaderboard_project(VARIANT),
                                       task_filter={"status": ["queued"]})
    if waiting:
        print(f"[leaderboard] task {waiting[0]} is waiting already")
        return None
    return Q.create_and_enqueue(
        store.leaderboard_project(VARIANT), "leaderboard fow", SCRIPT,
        {"leaderboard": Q.str_params({**DEFAULTS, **params, "queue": queue})}, queue, source,
        "testing", [f"variant:{VARIANT}", "queued"], parent=parent)


def _shared(find, name: str, work: Path) -> list[dict]:
    """The rows of a file on the server, copied into ``work``."""
    out = work / name
    out.unlink(missing_ok=True)  # the server is the source of truth
    found = find(VARIANT, name)
    if found is None:
        return []
    shutil.copyfile(found, out)
    return T.read_rows(out)


def download(tasks: list[tuple], selection: dict, field: dict, ck: Path) -> dict[str, str]:
    """Fetch the checkpoints that have games to play. Returns player -> path."""
    players = {}
    needed = {n for a, b, _ in tasks for n in (a, b)}
    training = store.training_tasks(VARIANT)
    for run, d in selection.items():
        version = run[1:]
        steps = [s for s in d["steps"] if f"{run}_{s}" in needed]
        if steps:
            store.fetch_version(version, ck, steps, tasks=training,
                                models={s: field[f"{run}_{s}"][2] for s in steps})
        for s in d["steps"]:
            players[f"{run}_{s}"] = str(ck / run / f"deepnash_async_v{version}_{s}.pt")
    return players


def uploader(task, total: int, name: str, out: Path):
    """Reports the progress, and uploads the games every ten minutes."""
    progress = tracking.ProgressReporter(task, total, unit="games") if total else None
    uploaded = time.time()

    def on_progress(done: int) -> None:
        nonlocal uploaded
        progress.update(done)
        if time.time() - uploaded > UPLOAD_EVERY:
            task.upload_artifact(name, artifact_object=str(out), wait_on_upload=True)
            uploaded = time.time()

    return on_progress


def execute(task) -> None:
    p = {**DEFAULTS, **(task.get_parameters_as_dict().get("leaderboard") or {})}
    settings = {"start_games": int(p["start_games"]), "threshold": float(p["threshold"]),
                "openings_per_pair": int(p["openings_per_pair"])}
    tracking.set_enabled(True)
    work = store.run_dir() / "leaderboard" / VARIANT
    work.mkdir(parents=True, exist_ok=True)
    ladder = _shared(store.latest_ladder_results, B.LADDER, work)
    if not ladder:
        raise SystemExit("no ladder results on the server: nothing to choose from")
    rows = _shared(store.latest_leaderboard_file, B.GAMES, work)
    out = work / B.GAMES

    field = store.field(VARIANT)
    entered = {r[s] for r in rows for s in ("white", "black")}
    selection = L.select(ladder, field, entered)
    names = L.players_of(selection, B.BOTS)
    tasks = L.missing_games(names, rows, settings["start_games"],
                            settings["openings_per_pair"], B.n_openings())
    total = sum(len(g) for *_, g in tasks)
    print(f"[leaderboard] {len(selection)} runs, {len(names)} players, {total} games "
          f"to play, {len(rows)} played")

    players = {b: b for b in B.BOTS}
    players |= download(tasks, selection, field, work / "checkpoints")
    on_progress = uploader(task, total, B.GAMES, out)
    B.play(tasks, players, rows, out, int(p["workers"]), settings["threshold"], on_progress)
    if rows:
        task.upload_artifact(B.GAMES, artifact_object=str(out), wait_on_upload=True)
    summary = B.write_summary(rows, selection, settings, work / B.SUMMARY)
    task.upload_artifact(B.SUMMARY, artifact_object=str(work / B.SUMMARY),
                         wait_on_upload=True)
    B.print_summary(summary)
    logger = task.get_logger()
    for board, d in summary["boards"].items():
        table = [["rank", "player", "elo", "low", "high", "games", "score"]]
        table += [[i, *(r[c] for c in table[0][1:])] for i, r in enumerate(d["players"], 1)]
        logger.report_table("leaderboard", board, iteration=0, table_plot=table)
    logger.report_single_value("games_in_file", len(rows))
    logger.report_single_value("errors", summary["errors"])
    source, queue = Q.current_source(), p.get("queue")  # read now: finish closes the task
    tracking.finish(task, None)
    if queue:
        # after finish: it reads which checkpoints entered from this task's games
        import clearml_misty

        try:
            tid = clearml_misty.enqueue(queue, source, parent=task.id)
        except Exception as e:  # the next leaderboard task queues it again
            print(f"[leaderboard] could not queue misty: {type(e).__name__}: {e}")
        else:
            print(f"[leaderboard] misty task {tid} -> queue {queue}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start-games", type=int, default=DEFAULTS["start_games"])
    ap.add_argument("--openings-per-pair", type=int, default=DEFAULTS["openings_per_pair"])
    ap.add_argument("--workers", type=int, default=DEFAULTS["workers"])
    ap.add_argument("--threshold", type=float, default=DEFAULTS["threshold"])
    ap.add_argument("--queue", default="cpu")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    clearml = tracking._clearml()
    if not clearml.Task.running_locally():
        task = clearml.Task.init(auto_connect_arg_parser=False,
                                 auto_connect_frameworks=False)
        try:
            execute(task)
        except BaseException as e:
            tracking.finish(task, None if isinstance(e, SystemExit) and not e.code
                            else e)
            raise
        return
    tid = enqueue(args.queue, Q.git_source(args.allow_dirty),
                  start_games=args.start_games, openings_per_pair=args.openings_per_pair,
                  workers=args.workers, threshold=args.threshold)
    if tid:
        print(f"task {tid} -> queue {args.queue}")


if __name__ == "__main__":
    main()
