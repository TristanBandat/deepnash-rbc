"""The second Fog of War leaderboard: three checkpoints per run, all pairings.

    uv run python tools/leaderboard.py --dry-run          # who enters, how many games
    uv run python tools/leaderboard.py --workers 16       # play what is missing
    uv run python tools/leaderboard.py --summary-only     # rate again, play nothing

Each run enters with its last checkpoint and its two best others by Elo on the
gauntlet ladder (results/tournament_fow.jsonl), plus the bots. Every pairing plays
from the normal start (--start-games) and from held-out openings with both
colours (--openings-per-pair, up to 100), the latter without pairings inside a
run. What is measured is described in src/deepnash_rbc/analysis/leaderboard.py.

Two files: every game in results/leaderboard_fow.jsonl, which is only appended
to, so an interrupted run continues and a new run plays only its own pairings;
and the ratings and habits made from it, results/leaderboard_fow_summary.json,
which notebooks/fow/fow_leaderboard.py shows. scripts/clearml_leaderboard.py does the
same as a ClearML task after each gauntlet.

    uv run --group fow-bench python tools/leaderboard.py --misty

plays the same checkpoints and bots against misty instead, with the same number of games per
checkpoint. misty needs a second per move, so these games have their own file,
results/leaderboard_fow_misty.jsonl, and are not in the ratings. On ClearML,
scripts/clearml_misty.py plays them after each leaderboard task.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import shutil
import sys
import time
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import tournament as T  # noqa: E402

from deepnash_rbc.analysis import leaderboard as L  # noqa: E402

LADDER = "tournament_fow.jsonl"
GAMES = "leaderboard_fow.jsonl"
SUMMARY = "leaderboard_fow_summary.json"
MISTY, MISTY_GAMES = "misty", "leaderboard_fow_misty.jsonl"
OPENINGS = ROOT / "openings" / "fow_balanced_test.txt"
BOTS = ("random", "attacker", "stockfish")
DEFAULTS = {"start_games": 8, "openings_per_pair": 10, "workers": 8, "threshold": 0.05}


def n_openings() -> int:
    from deepnash_rbc.fow.play import load_openings

    return len(load_openings(str(OPENINGS)))


def play_pair(task) -> list[dict]:
    """All missing games of one pairing, so a worker loads its nets only once."""
    a, b, games = task
    return [_play(b if white == a else a, white, board, k) for board, k, white in games]


def _play(black: str, white: str, board: str, k: Optional[int]) -> dict:
    from deepnash_rbc.config import TrainConfig
    from deepnash_rbc.fow.play import load_openings, play_fow_game

    row = {"board": board, "opening": k, "white": white, "black": black,
           "ts": round(time.time(), 1)}
    try:
        opening = () if k is None else load_openings(str(OPENINGS))[k]
        game = play_fow_game(T._make_player(white), T._make_player(black),
                             max_turns=TrainConfig().fow_max_turns, opening=opening)
        moves = game.board.move_stack
        counts = L.behaviour(moves, len(opening))
    except Exception as e:
        return {**row, "winner": "error", "reason": f"{type(e).__name__}: {e}"}
    return {**row, "winner": {True: "white", False: "black", None: "draw"}[game.winner],
            "reason": game.reason, "plies": len(moves) - len(opening),
            "moves": " ".join(m.uci() for m in moves[len(opening):]),
            "white_counts": counts["white"], "black_counts": counts["black"]}


def play(tasks: list[tuple], players: dict[str, str], rows: list[dict], out: Path,
         workers: int, threshold: float,
         on_progress: Optional[Callable[[int], None]] = None) -> None:
    """Play ``tasks`` (from L.missing_games) and append the games to ``out``."""
    if not tasks:
        return
    total, done, errors, t0 = sum(len(g) for *_, g in tasks), 0, 0, time.time()
    shown = 0.0
    with mp.get_context("spawn").Pool(
            workers, initializer=T._worker_init,
            initargs=(players, "cpu", threshold, False, 16, "fow")) as pool, \
            out.open("a") as fh:
        for games in pool.imap_unordered(play_pair, tasks):
            fh.write("".join(json.dumps(g) + "\n" for g in games))
            fh.flush()
            rows += games
            done += len(games)
            errors += sum(g["winner"] == "error" for g in games)
            if time.time() - shown > 15 or done == total:
                shown = time.time()
                rate = done / (shown - t0)
                print(f"[{done}/{total}] {rate:.1f} games/s, {errors} errors, "
                      f"ETA {(total - done) / rate / 60:.0f} min", flush=True)
            if on_progress is not None:
                on_progress(done)


def write_summary(rows: list[dict], selection: dict, settings: dict, out: Path) -> dict:
    summary = L.summarize(rows, selection, BOTS, settings)
    summary["generated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out.write_text(json.dumps(summary, indent=1) + "\n")
    return summary


def print_summary(summary: dict) -> None:
    for board, d in summary["boards"].items():
        print(f"\n=== {board}: {d['games']} games, misfit {d['misfit']} (1 = fits) ===")
        for i, r in enumerate(d["players"], 1):
            print(f"{i:>3} {r['player']:<18} {r['elo']:>7.0f} "
                  f"[{r['low']:.0f}, {r['high']:.0f}]  {r['score']:.2f} of {r['games']}")


def check_misty() -> None:
    """Fail now rather than in every game if misty or its engine is missing."""
    from deepnash_rbc.eval import _ensure_stockfish
    from deepnash_rbc.fow.opponents import make_fow_opponent

    engine = _ensure_stockfish()
    if not engine or not shutil.which(engine):
        raise SystemExit(f"misty needs Stockfish, and there is none at {engine}")
    make_fow_opponent(MISTY)


def misty_scores(rows: list[dict]) -> dict[str, dict[str, tuple[float, int]]]:
    """Per board and run: points out of 100 against misty, and the games."""
    points: dict = {}
    for r in rows:
        if r["winner"] == "error":
            continue
        color = "black" if r["white"] == MISTY else "white"
        got = 0.5 if r["winner"] == "draw" else float(r["winner"] == color)
        points.setdefault(r["board"], {}).setdefault(L.run_of(r[color]), []).append(got)
    return {b: {run: (100 * sum(g) / len(g), len(g)) for run, g in runs.items()}
            for b, runs in points.items()}


def print_misty(rows: list[dict]) -> None:
    for board, runs in misty_scores(rows).items():
        print(f"\n=== {board}: points out of 100 against misty ===")
        for run, (score, n) in sorted(runs.items(), key=lambda x: -x[1][0]):
            print(f"{run:<12} {score:>5.1f} of {n} games")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", default=[], metavar="VERSION",
                    help="only these runs (default: every run on the ladder)")
    ap.add_argument("--start-games", type=int, default=DEFAULTS["start_games"],
                    help="games per pairing from the normal start")
    ap.add_argument("--openings-per-pair", type=int, default=DEFAULTS["openings_per_pair"],
                    help="openings per pairing, two games each")
    ap.add_argument("--workers", type=int, default=DEFAULTS["workers"])
    ap.add_argument("--threshold", type=float, default=DEFAULTS["threshold"])
    ap.add_argument("--results", type=Path, default=ROOT / "results",
                    help="folder of the games and the summary")
    ap.add_argument("--misty", action="store_true",
                    help="play these checkpoints against misty (see above)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    ladder = T.read_rows(ROOT / "results" / LADDER)
    files = {f"{p.parent.name}_{p.stem.rsplit('_', 1)[1]}": str(p)
             for p in (ROOT / "checkpoints").glob("v*/*.pt")}
    models = {m if m.startswith("v") else f"v{m}" for m in args.model}
    if models:
        files = {n: p for n, p in files.items() if L.run_of(n) in models}
    out = args.results / GAMES
    rows = T.read_rows(out) if out.exists() else []
    entered = {r[s] for r in rows for s in ("white", "black")}
    selection = L.select(ladder, files, entered)
    names = L.players_of(selection, BOTS)
    if args.misty:
        out = args.results / MISTY_GAMES
        rows = T.read_rows(out) if out.exists() else []
    settings = {"start_games": args.start_games, "threshold": args.threshold,
                "openings_per_pair": args.openings_per_pair}
    if not args.summary_only:
        tasks = L.missing_games(names, rows, args.start_games, args.openings_per_pair,
                                n_openings(), MISTY if args.misty else None)
        print(f"{len(selection)} runs, {len(names)} players, "
              f"{sum(len(g) for *_, g in tasks)} games to play in {len(tasks)} pairings "
              f"({len(rows)} played)")
        if args.dry_run:
            for run, d in selection.items():
                print(f"  {run}: {d['steps']} (last {d['last']})")
            return
        args.results.mkdir(parents=True, exist_ok=True)
        if args.misty:
            check_misty()
        play(tasks, {n: files.get(n, n) for n in [*names, *([MISTY] if args.misty else [])]},
             rows, out, args.workers, args.threshold)
    if args.misty:
        print_misty(rows)
        return
    print_summary(write_summary(rows, selection, settings, args.results / SUMMARY))


if __name__ == "__main__":
    main()
