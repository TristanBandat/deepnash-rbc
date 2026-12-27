#!/usr/bin/env python
"""The checkpoints of the second leaderboard against misty, as a ClearML task.

    uv run --extra clearml python scripts/clearml_misty.py --queue cpu

Every leaderboard task (scripts/clearml_leaderboard.py) queues one of these when it is
done. It takes the same checkpoints and the same number of games per checkpoint, and
plays only what is missing, so a new run costs only its own games. They are uploaded
as ``leaderboard_fow_misty.jsonl``, also every ten minutes, and are not in the ratings.

misty (docs/fog-of-war.md) is in the dependency group ``fow-bench``, which only these
tasks install. Its Rust part is compiled on the agent the first time and cached; the
build downloads a Rust compiler if there is none. misty thinks for one second per move,
so do not start more workers than there are free cores: it would search less.

Like the leaderboard, these must run one at a time (one CPU agent).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "scripts"))

import clearml_leaderboard as C  # noqa: E402
import leaderboard as B  # noqa: E402

from deepnash_rbc import clearml_queue as Q  # noqa: E402
from deepnash_rbc import clearml_store as store  # noqa: E402
from deepnash_rbc import tracking  # noqa: E402
from deepnash_rbc.analysis import leaderboard as L  # noqa: E402

SCRIPT = "scripts/clearml_misty.py"
GROUP = "fow-bench"


def enqueue(queue: str, source: dict, parent: Optional[str] = None, **params) -> Optional[str]:
    """Queue the task, unless one is waiting already: it will see the new run too."""
    clearml = tracking._clearml()
    project = store.misty_project(C.VARIANT)
    waiting = clearml.Task.query_tasks(project_name=project,
                                       task_filter={"status": ["queued"]})
    if waiting:
        print(f"[misty] task {waiting[0]} is waiting already")
        return None
    return Q.create_and_enqueue(
        project, "misty fow", SCRIPT, {"misty": Q.str_params({**C.DEFAULTS, **params})},
        queue, source, "testing", [f"variant:{C.VARIANT}", "queued"], parent=parent,
        groups=[GROUP])


def execute(task) -> None:
    p = {**C.DEFAULTS, **(task.get_parameters_as_dict().get("misty") or {})}
    tracking.set_enabled(True)
    B.check_misty()
    work = store.run_dir() / "misty" / C.VARIANT
    work.mkdir(parents=True, exist_ok=True)
    ladder = C._shared(store.latest_ladder_results, B.LADDER, work)
    if not ladder:
        raise SystemExit("no ladder results on the server: nothing to choose from")
    entered = {r[s] for r in C._shared(store.latest_leaderboard_file, B.GAMES, work)
               for s in ("white", "black")}
    rows = C._shared(store.latest_misty_games, B.MISTY_GAMES, work)
    out = work / B.MISTY_GAMES

    field = store.field(C.VARIANT)
    selection = L.select(ladder, field, entered)
    names = L.players_of(selection, [])
    tasks = L.missing_games(names, rows, int(p["start_games"]), int(p["openings_per_pair"]),
                            B.n_openings(), B.MISTY)
    total = sum(len(g) for *_, g in tasks)
    print(f"[misty] {len(selection)} runs, {len(names)} checkpoints, {total} games to "
          f"play, {len(rows)} played")
    players = {B.MISTY: B.MISTY, **C.download(tasks, selection, field, work / "checkpoints")}
    B.play(tasks, players, rows, out, int(p["workers"]), float(p["threshold"]),
           C.uploader(task, total, B.MISTY_GAMES, out))
    if rows:
        task.upload_artifact(B.MISTY_GAMES, artifact_object=str(out), wait_on_upload=True)
    B.print_misty(rows)
    logger = task.get_logger()
    for board, runs in B.misty_scores(rows).items():
        table = [["run", "score", "games"]]
        table += [[run, round(score, 1), n]
                  for run, (score, n) in sorted(runs.items(), key=lambda x: -x[1][0])]
        logger.report_table("misty", board, iteration=0, table_plot=table)
    logger.report_single_value("games_in_file", len(rows))
    logger.report_single_value("errors", sum(r["winner"] == "error" for r in rows))
    tracking.finish(task, None)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start-games", type=int, default=C.DEFAULTS["start_games"])
    ap.add_argument("--openings-per-pair", type=int,
                    default=C.DEFAULTS["openings_per_pair"])
    ap.add_argument("--workers", type=int, default=C.DEFAULTS["workers"])
    ap.add_argument("--threshold", type=float, default=C.DEFAULTS["threshold"])
    ap.add_argument("--queue", default="cpu")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="ship what is not on the remote yet as a diff")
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
