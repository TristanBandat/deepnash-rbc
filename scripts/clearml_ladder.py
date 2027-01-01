#!/usr/bin/env python
"""Ladder runs on a clearml-agent queue.

    uv run --extra clearml python scripts/clearml_ladder.py --variant fow --model v0.77.0 --queue cpu
    uv run --extra clearml python scripts/clearml_ladder.py --variant fow --model v0.77.0 --vs-top 20 --queue cpu
    uv run --extra clearml python scripts/clearml_ladder.py --variant fow --model v0.77.0 --per-run 2 --queue cpu

The task's ``ladder/*`` parameters mirror tools/tournament.py (variant, model,
vs_top, per_run, baselines, pair_games, openings, workers, threshold, greedy, seconds) plus
``keep_top``: after the games, all but the best ``keep_top`` checkpoints of the
``model`` runs are deleted from the server (gauntlets queued by
scripts/clearml_run.py set it from the manifest's tournament section).

Under the agent the script reads those parameters, then:

1. downloads the results JSONL of the newest completed ladder task of the
   variant (the ladder's shared state; none yet = an empty ladder),
2. enters every checkpoint of the variant on the server (RBC: only a fixed panel of old
   runs, what is on the ladder already and the new run), and downloads only those that
   have games scheduled,
3. plays (with per_run in two rounds: 2 games per pairing for every new checkpoint, the rest
   only for those worth keeping, see analysis/checkpoint_bands.py), reports the leaderboard, uploads the updated JSONL as its own
   artifact (the next ladder task starts from it), sends each checkpoint's Elo
   to its training run, and prunes,
4. queues the second leaderboard of the game (scripts/clearml_leaderboard.py)
   on its own queue (``queue``), which adds the new run to it.

RBC gauntlets start from held-out openings: from the normal start the models repeat
nearly the same game, so more games would say nothing new.

To seed the shared state from an existing local file, run once:

    uv run --extra clearml python tools/tournament.py --variant fow --leaderboard-only --clearml

Ladder tasks must run one at a time per variant (one CPU agent), or two of them
would start from the same JSONL and one's games would be lost.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import tournament as T  # noqa: E402

from deepnash_rbc import clearml_queue as Q  # noqa: E402
from deepnash_rbc import clearml_store as store  # noqa: E402
from deepnash_rbc import tracking  # noqa: E402
from deepnash_rbc.analysis import leaderboard as L  # noqa: E402
from deepnash_rbc.analysis.checkpoint_bands import judge_runs  # noqa: E402

SCRIPT = "scripts/clearml_ladder.py"


FIRST_ROUND = 2  # games per pairing with --per-run, before the weak checkpoints drop out


def ladder_params(variant: str, models: list[str], vs_top, baselines, pair_games: int,
                  workers: int, threshold: float, greedy: bool, seconds: float,
                  keep_top: int, queue: str, per_run=None, openings: bool = False) -> dict:
    return {"ladder": Q.str_params({
        "variant": variant,
        "model": ",".join(m if m.startswith("v") else f"v{m}" for m in models),
        "vs_top": "" if vs_top is None else vs_top,
        "per_run": "" if per_run is None else per_run,
        "baselines": ",".join(baselines or T.DEFAULT_BASELINES[variant]),
        "pair_games": pair_games, "openings": openings, "workers": workers,
        "threshold": threshold, "greedy": greedy, "seconds": seconds, "keep_top": keep_top,
        "queue": queue,
    })}


def enqueue_gauntlet(version: str, variant: str, tcfg: dict, queue: str,
                     source: dict, parent: str | None = None) -> str:
    """The gauntlet train_campaign.py plays after a run, as a queued task: the
    run's checkpoints vs the baselines and the top ``incumbents`` (default 5),
    then pruned to ``keep_top``. Unless ``per_run`` is null, they play the best two
    checkpoints of every other run instead, so that all runs meet."""
    per_run = tcfg.get("per_run", 2)
    params = ladder_params(
        variant, [version], int(tcfg.get("incumbents", 5)),
        tcfg.get("baselines"), int(tcfg.get("pair_games", 8)),
        int(tcfg.get("workers", 8)), float(tcfg.get("threshold", 0.05)),
        False, 900.0, int(tcfg.get("keep_top") or 0), queue, per_run,
        bool(tcfg.get("openings", variant == "rbc")))
    return Q.create_and_enqueue(
        store.ladder_project(variant), f"gauntlet v{version}", SCRIPT, params,
        queue, source, "testing", ["gauntlet", f"model:v{version}", "queued"],
        parent=parent)


# ------------------------------------------------------------------ execute
def worth_playing(rows: list[dict], available: set[str], focus: set[str]) -> set[str]:
    """The checkpoints of ``focus`` that the ratings so far would keep. One without a rating,
    such as a broken one whose games all fail, does not play on."""
    return {f"{run}_{c.step}" for run, cs in judge_runs(rows, available=available).items()
            for c in cs if c.keep} & focus


def execute(task) -> None:
    p = (task.get_parameters_as_dict().get("ladder") or {})
    variant = p.get("variant") or "rbc"
    models = [m.strip() for m in (p.get("model") or "").split(",") if m.strip()]
    vs_top = int(p["vs_top"]) if str(p.get("vs_top", "")).strip() else None
    per_run = int(p["per_run"]) if str(p.get("per_run", "")).strip() else None
    keep_top = int(p.get("keep_top") or 0)
    args = argparse.Namespace(
        variant=variant, model=models or None, vs_top=vs_top, per_run=per_run,
        pair_games=int(p.get("pair_games") or 8), workers=int(p.get("workers") or 8),
        threshold=float(p.get("threshold") or 0.05), greedy=Q.truthy(p.get("greedy")),
        seconds=float(p.get("seconds") or 900), openings=Q.truthy(p.get("openings")), device=None, net_cache=8,
        players=[], clearml_name=None, leaderboard_only=False)
    tracking.set_enabled(True)

    work = store.run_dir() / "ladder" / variant
    ck = work / "checkpoints"
    out = work / store.LADDER_FILES[variant]
    out.parent.mkdir(parents=True, exist_ok=True)
    shared = store.latest_ladder_results(variant, out.name)
    if shared is not None:
        shutil.copyfile(shared, out)
    elif out.exists():
        out.unlink()  # the server is the source of truth, never a stale local copy
        print("[ladder] no ladder results on the server yet: starting empty")
    rows = T.read_rows(out) if out.exists() else []

    field = store.field(variant)
    may_play = L.entrants(variant, field, rows, models)
    field = {n: f for n, f in field.items() if n in may_play}
    players = {n: n for n in (p.get("baselines") or "").split(",") if n}
    for name, (version, step, _) in field.items():
        players[name] = str(ck / f"v{version}" / f"deepnash_async_v{version}_{step}.pt")
    focus = {n for n, (version, _, _) in field.items() if f"v{version}" in models}
    if models and not focus:
        raise SystemExit(f"no checkpoints of {models} on the server")
    # every version's task id, so the Elo can go back to its training run
    for t in reversed(store.training_tasks(variant)):  # newest written last
        tracking.write_task_id(ck / f"v{t['version']}", t["id"],
                               f"{tracking.base_project()}/{variant}")

    def play(names: set[str], pair_games: int) -> list[dict]:
        args.pair_games = pair_games
        tasks = T.schedule(args, players, rows, names, out)
        need = defaultdict(dict)
        for white, black, *_ in tasks:
            for name in (white, black):
                if name in field:
                    version, step, model = field[name]
                    need[version][step] = model
        for version, models_ in need.items():
            store.fetch_version(version, ck, sorted(models_), models=models_)
        print(f"[ladder] {sum(map(len, need.values()))} checkpoint(s) needed")
        return T._play(args, tasks, players, rows, out, task)

    pair_games = args.pair_games
    if per_run is not None and pair_games > FIRST_ROUND:
        # A few games of every checkpoint show which ones are worth the rest
        play(focus, FIRST_ROUND)
        focus = worth_playing(rows, set(field), focus) or focus
        print(f"[ladder] second round: {', '.join(sorted(focus))}")
    board = play(focus, pair_games)
    T.report_ladder(task, board, players, out, variant, len(rows))

    if keep_top > 0 and models:
        elo = {r["player"]: r["elo"] for r in board}
        for m in models:
            version = m.lstrip("v")
            steps = sorted((s for n, (v, s, _) in field.items() if v == version),
                           key=lambda s: -elo.get(f"v{version}_{s}", float("-inf")))
            keep = set(steps[:keep_top])
            n = store.remove_models(version, keep)
            for s in steps[keep_top:]:
                (ck / f"v{version}" / f"deepnash_async_v{version}_{s}.pt").unlink(
                    missing_ok=True)
            print(f"[ladder] v{version}: kept steps {sorted(keep)}, "
                  f"removed {n} checkpoint model(s)")

    source, queue = Q.current_source(), p.get("queue")  # read now: finish closes the task
    tracking.finish(task, None)
    if models and queue:
        # after finish: the leaderboard reads this task's games once it is completed
        import clearml_leaderboard

        try:
            tid = clearml_leaderboard.enqueue(queue, source, parent=task.id, variant=variant)
        except Exception as e:  # the games are safe; the next gauntlet queues it again
            print(f"[ladder] could not queue the leaderboard: {type(e).__name__}: {e}")
        else:
            print(f"[ladder] leaderboard task {tid} -> queue {queue}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=tuple(T.VARIANT_BASELINES), default="rbc")
    ap.add_argument("--model", action="append", default=[], metavar="VERSION")
    ap.add_argument("--vs-top", type=int, default=None)
    ap.add_argument("--per-run", type=int, default=None,
                    help="with --model: play the N best checkpoints of every other run")
    ap.add_argument("--baselines", nargs="*", default=None)
    ap.add_argument("--pair-games", type=int, default=8)
    ap.add_argument("--openings", action=argparse.BooleanOptionalAction, default=None,
                    help="start from held-out openings (default: RBC yes, Fog of War no)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--seconds", type=float, default=900)
    ap.add_argument("--keep-top", type=int, default=0,
                    help="delete all but the best N checkpoints of each --model run")
    ap.add_argument("--queue", default="cpu", help="ladder queue (default cpu)")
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
    params = ladder_params(args.variant, args.model, args.vs_top, args.baselines,
                           args.pair_games, args.workers, args.threshold,
                           args.greedy, args.seconds, args.keep_top, args.queue, args.per_run,
                           args.variant == "rbc" if args.openings is None else args.openings)
    tags = [f"variant:{args.variant}", "queued", *tracking.env_tags()]
    tags += [f"model:{m}" for m in params["ladder"]["model"].split(",") if m]
    name = "ladder " + args.variant + (" " + " ".join(args.model) if args.model else "")
    tid = Q.create_and_enqueue(store.ladder_project(args.variant), name, SCRIPT,
                               params, args.queue, Q.git_source(args.allow_dirty),
                               "testing", tags)
    print(f"task {tid} -> queue {args.queue}")


if __name__ == "__main__":
    main()
