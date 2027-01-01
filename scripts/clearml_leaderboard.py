#!/usr/bin/env python
"""The second leaderboard of a game as a ClearML task (see tools/leaderboard.py).

    uv run --extra clearml python scripts/clearml_leaderboard.py --queue cpu
    uv run --extra clearml python scripts/clearml_leaderboard.py --variant rbc --queue cpu

Every gauntlet (scripts/clearml_ladder.py) queues one of these when it is done, so
the leaderboard follows the ladder. The task

1. downloads the ladder's games and its own files from the newest task that has
   them (none yet = an empty leaderboard),
2. picks three checkpoints of every run on the ladder and plays only the games
   that are missing, so a new run costs only its own pairings,
3. uploads both files as artifacts, the games compressed and also every ten minutes: a task that
   was stopped is continued by the next one,
4. in Fog of War, queues the games against misty (scripts/clearml_misty.py) for what is
   new. RBC needs no such step: its strongest bot, mht, plays in the leaderboard itself.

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
VARIANT = "fow"  # unless a task says otherwise
UPLOAD_EVERY = 600  # seconds
DEFAULTS = {**B.DEFAULTS, "workers": 12}


def defaults(variant: str) -> dict:
    return {**DEFAULTS, **B.GAMES_OF[variant].defaults, "workers": DEFAULTS["workers"]}


def enqueue(queue: str, source: dict, parent: Optional[str] = None, variant: str = VARIANT,
            **params) -> Optional[str]:
    """Queue the task, unless one is waiting already: it will see the new run too."""
    clearml = tracking._clearml()
    project = store.leaderboard_project(variant)
    waiting = clearml.Task.query_tasks(project_name=project,
                                       task_filter={"status": ["queued"]})
    if waiting:
        print(f"[leaderboard] task {waiting[0]} is waiting already")
        return None
    return Q.create_and_enqueue(
        project, f"leaderboard {variant}", SCRIPT,
        {"leaderboard": Q.str_params({**defaults(variant), **params, "variant": variant,
                                      "queue": queue})},
        queue, source, "testing", [f"variant:{variant}", "queued"], parent=parent)


def _shared(find, name: str, work: Path, variant: str = VARIANT) -> list[dict]:
    """The rows of a file on the server, copied into ``work``."""
    out = work / name
    out.unlink(missing_ok=True)  # the server is the source of truth
    found = find(variant, name)
    if found is None:
        return []
    shutil.copyfile(found, out)
    return T.read_rows(out)


def download(tasks: list[tuple], selection: dict, field: dict, ck: Path,
             variant: str = VARIANT) -> dict[str, str]:
    """Fetch the checkpoints that have games to play. Returns player -> path."""
    players = {}
    needed = {n for a, b, _ in tasks for n in (a, b)}
    training = store.training_tasks(variant)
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
            store.upload_games(task, name, out)
            uploaded = time.time()

    return on_progress


def execute(task) -> None:
    p = task.get_parameters_as_dict().get("leaderboard") or {}
    variant = p.get("variant") or VARIANT
    p, game = {**defaults(variant), **p}, B.GAMES_OF[variant]
    settings = {"start_games": int(p["start_games"]), "threshold": float(p["threshold"]),
                "openings_per_pair": int(p["openings_per_pair"])}
    tracking.set_enabled(True)
    if variant == "rbc":
        B.check_engine("mht")
    work = store.run_dir() / "leaderboard" / variant
    work.mkdir(parents=True, exist_ok=True)
    ladder = _shared(store.latest_ladder_results, game.ladder, work, variant)
    if not ladder:
        raise SystemExit("no ladder results on the server: nothing to choose from")
    rows = _shared(store.latest_leaderboard_file, game.games, work, variant)
    out = work / game.games

    field = store.field(variant)
    may_play = L.entrants(variant, field, ladder)
    field = {n: f for n, f in field.items() if n in may_play}
    entered = {r[s] for r in rows for s in ("white", "black")}
    selection = L.select(ladder, field, entered)
    names = L.players_of(selection, game.bots)
    tasks = L.missing_games(names, rows, settings["start_games"],
                            settings["openings_per_pair"], B.n_openings(),
                            within_runs=game.within_runs)
    total = sum(len(g) for *_, g in tasks)
    print(f"[leaderboard] {len(selection)} runs, {len(names)} players, {total} games "
          f"to play, {len(rows)} played")

    players = {b: b for b in game.bots}
    players |= download(tasks, selection, field, work / "checkpoints", variant)
    on_progress = uploader(task, total, game.games, out)
    B.play(tasks, players, rows, out, int(p["workers"]), settings["threshold"], on_progress,
           variant)
    if rows:
        store.upload_games(task, game.games, out)
    summary = B.write_summary(rows, selection, settings, work / game.summary, variant)
    task.upload_artifact(game.summary, artifact_object=str(work / game.summary),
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
    if queue and variant == "fow":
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
    ap.add_argument("--variant", choices=tuple(B.GAMES_OF), default=VARIANT)
    ap.add_argument("--start-games", type=int, default=None,
                    help="default 8, RBC 4")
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
    start_games = args.start_games
    if start_games is None:
        start_games = defaults(args.variant)["start_games"]
    tid = enqueue(args.queue, Q.git_source(args.allow_dirty), variant=args.variant,
                  start_games=start_games, openings_per_pair=args.openings_per_pair,
                  workers=args.workers, threshold=args.threshold)
    if tid:
        print(f"task {tid} -> queue {args.queue}")


if __name__ == "__main__":
    main()
