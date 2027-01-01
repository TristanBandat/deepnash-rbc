"""Round-robin tournament between checkpoints and baseline bots, with a
Bradley-Terry/Elo leaderboard.

With no player arguments, every checkpoint under checkpoints/v*/ plus the
random, trout and mht baselines is entered automatically. Players can also be
given explicitly as checkpoint paths/globs and/or baseline names (random,
attacker, trout, mht). Every unordered pair plays --pair-games games with
alternating colors, from the normal start or, with --openings, from held-out
openings; results are appended to a JSONL file, and re-running the
same command resumes (only the games still missing for each pair are
scheduled). New checkpoints are picked up on the next run and only their
missing pairings are played -- finished pairs are never repeated.

Checkpoint agents play in deployment mode by default: sampled with
--threshold truncation (see RNaDPlayer.sample_threshold); use --greedy to
evaluate argmax play instead.

To enter (or finish entering) one training run on the ladder, use
--model VERSION: every checkpoint of that version plays every other player --
the whole existing field plus the baselines -- and its own checkpoints play each
other, while pairs that touch neither are skipped. The version's checkpoints are
added to the field automatically, so no globs are needed and the flag can be
repeated to do several runs at once.

To add a few fresh checkpoints to a big existing ladder without replaying the
whole O(N^2) field, use --vs-top N: players that have no games yet in --out
play against the current top-N established players (ranked by Elo from --out),
every baseline, and each other; established-vs-established pairs are skipped
entirely. Combining it with --model swaps that "no games yet" guess for the
named run, which is what you want when the run already has some games on the
ladder (e.g. it was extended with new checkpoints, or a previous --model pass
was interrupted).

Examples:

    uv run python tools/tournament.py               # everything, auto
    uv run python tools/tournament.py \
        'checkpoints/v0.12.0/*.pt' random trout mht \
        --pair-games 8 --out results/tournament_v12.jsonl
    uv run python tools/tournament.py --dry-run     # show the schedule size
    uv run python tools/tournament.py \
        'checkpoints/v0.13.0/*.pt' --vs-top 20      # new nets vs current top 20
    uv run python tools/tournament.py --model v0.58.0 --dry-run
    uv run python tools/tournament.py --model v0.58.0            # vs whole field
    uv run python tools/tournament.py --model v0.58.0 --vs-top 20  # cheap version
    uv run python tools/tournament.py --variant fow              # Fog of War ladder
    uv run python tools/tournament.py --variant fow --model v0.77.0 --clearml

With --clearml (or DEEPNASH_CLEARML=1) the invocation becomes a ClearML task:
progress while games are played, the leaderboard as a table, the results JSONL
as an artifact, and each checkpoint's Elo reported back to its training run's
task as ``ladder/elo``. The JSONL on disk stays the source of truth.

The leaderboard is printed at the end (and can be recomputed any time with
--leaderboard-only). Elo is anchored so random = 0 when present.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import multiprocessing as mp
import os
import random as pyrandom
import sys
import time
from collections import OrderedDict, defaultdict
from collections.abc import Collection
from itertools import combinations
from pathlib import Path

from deepnash_rbc import tracking
from deepnash_rbc.analysis.leaderboard import pair_openings
from deepnash_rbc.checkpoints import checkpoint_variant
from deepnash_rbc.fow.opponents import FOW_BASELINES

VARIANT_BASELINES = {"rbc": ("random", "attacker", "trout", "mht"), "fow": FOW_BASELINES}
BASELINES = tuple(dict.fromkeys(b for bs in VARIANT_BASELINES.values() for b in bs))
ENGINE_BASELINES = ("trout", "mht", "stockfish", "misty")
ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BASELINES = {"rbc": ["random", "trout", "mht"],
                     "fow": ["random", "attacker", "stockfish"]}
# one ladder per game: ratings of different variants are not comparable
DEFAULT_OUT = {"rbc": "results/tournament.jsonl", "fow": "results/tournament_fow.jsonl"}

# balanced positions after 8 moves each that no model was trained on
OPENINGS = ROOT / "openings" / "fow_balanced_test.txt"

_WORKER: dict = {}


def openings() -> tuple:
    from deepnash_rbc.fow.play import load_openings

    return load_openings(str(OPENINGS))


# ------------------------------------------------------------------ players
def resolve_model(spec: str) -> dict[str, str]:
    """Map display name -> path for every checkpoint of one training run.

    `spec` is a version as it appears under checkpoints/ ("v0.58.0"), or a path
    to such a directory ("checkpoints/v0.58.0"); both forms are accepted so the
    flag works with shell completion.
    """
    d = Path(spec)
    if not d.is_dir():
        d = ROOT / "checkpoints" / Path(spec.rstrip("/")).name
    if not d.is_dir():
        sys.exit(f"--model {spec}: no such checkpoint directory ({d})")
    paths = sorted(d.glob("*.pt"))
    if not paths:
        sys.exit(f"--model {spec}: no .pt checkpoints in {d}")
    return {p.stem.replace("deepnash_async_", ""): str(p.resolve()) for p in paths}


def resolve_players(specs: list[str]) -> dict[str, str]:
    """Map display name -> spec (baseline name or checkpoint path)."""
    players: dict[str, str] = {}
    for spec in specs:
        if spec in BASELINES:
            players[spec] = spec
            continue
        paths = sorted(glob.glob(spec)) or [spec]
        for p in paths:
            path = Path(p)
            if not path.exists():
                sys.exit(f"player spec matched nothing: {spec}")
            name = path.stem.replace("deepnash_async_", "")
            players[name] = str(path.resolve())
    return players


# ------------------------------------------------------------------ workers
def _worker_init(players: dict, device: str, threshold: float, greedy: bool,
                 cache_size: int, variant: str = "rbc"):
    import torch
    from deepnash_rbc.eval import _ensure_stockfish

    # one thread per worker, as for the training actors: torch would otherwise
    # start a thread per core in every worker and oversubscribe the machine
    torch.set_num_threads(1)
    if any(spec in ENGINE_BASELINES for spec in players.values()):
        _ensure_stockfish()
    _WORKER.update(
        players=players,
        device=torch.device(device) if device else
               torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        threshold=threshold,
        greedy=greedy,
        variant=variant,
        nets=OrderedDict(),  # LRU: path -> (net, enc)
        cache_size=cache_size,
    )


def _get_net(path: str):
    from deepnash_rbc.play_session import load_net

    nets: OrderedDict = _WORKER["nets"]
    if path in nets:
        nets.move_to_end(path)
        return nets[path]
    if len(nets) >= _WORKER["cache_size"]:
        nets.popitem(last=False)
    nets[path] = load_net(path, _WORKER["device"])
    return nets[path]


def _make_player(name: str):
    from deepnash_rbc.agent import RNaDPlayer
    from deepnash_rbc.eval import _make_opponent
    from deepnash_rbc.fow.opponents import make_fow_opponent
    from deepnash_rbc.fow.player import FowPlayer

    fow = _WORKER["variant"] == "fow"
    spec = _WORKER["players"][name]
    if spec in BASELINES:
        return make_fow_opponent(spec) if fow else _make_opponent(spec)
    net, enc = _get_net(spec)
    return (FowPlayer if fow else RNaDPlayer)(
        net, _WORKER["device"], history=enc.history,
        sample=not _WORKER["greedy"],
        sample_threshold=_WORKER["threshold"])


def _play_game(task):
    """(white_name, black_name, seconds[, opening]) -> result row dict."""
    import chess
    from deepnash_rbc.config import TrainConfig
    from deepnash_rbc.fow.play import play_fow_game
    from deepnash_rbc.rbc_play import play_rbc_game

    white_name, black_name, seconds, *rest = task
    row = {"white": white_name, "black": black_name, "ts": round(time.time(), 1)}
    if rest:
        row["opening"] = rest[0]
    try:
        opening = openings()[rest[0]] if rest else ()
        white = _make_player(white_name)
        black = _make_player(black_name)
        if _WORKER["variant"] == "fow":  # untimed
            hist = play_fow_game(white, black, max_turns=TrainConfig().fow_max_turns,
                                 opening=opening)
            winner, reason = hist.winner, hist.reason
        else:
            winner, reason, hist = play_rbc_game(white, black, seconds, opening)
    except Exception as e:
        row.update(winner="error", reason=f"{type(e).__name__}: {e}")
        return row
    if winner is None:
        row["winner"] = "draw"
    else:
        row["winner"] = "white" if winner == chess.WHITE else "black"
    row["reason"] = str(reason)
    row["turns"] = hist.num_turns()
    return row


# -------------------------------------------------------------- leaderboard
# The BT fit lives in the package (deepnash_rbc.analysis.elo) so the policy-mode
# arena, which places new agents on *this* ladder's scale, fits with exactly the
# same estimator instead of a drifting copy.
from deepnash_rbc.analysis.elo import bradley_terry  # noqa: E402


def print_leaderboard(rows: list[dict], players: dict[str, str]) -> list[dict]:
    """Print the leaderboard and return its rows (rank, player, elo, games,
    score, se), best first."""
    played = defaultdict(float)
    score = defaultdict(float)
    errors = 0
    for r in rows:
        if r["winner"] == "error":
            errors += 1
            continue
        for side in ("white", "black"):
            played[r[side]] += 1
        if r["winner"] == "draw":
            score[r["white"]] += 0.5
            score[r["black"]] += 0.5
        else:
            score[r[r["winner"]]] += 1.0

    names = [n for n in players if played[n]]
    if not names:
        print("no completed games yet")
        return []
    elo = bradley_terry(rows, names)
    print(f"\n=== Leaderboard ({int(sum(played.values()) / 2)} games"
          + (f", {errors} errored" if errors else "") + ") ===")
    print(f"{'player':<24} {'elo':>7} {'games':>6} {'score':>7} {'+/-':>5}")
    board = []
    for rank, name in enumerate(sorted(names, key=lambda x: -elo[x]), 1):
        n = played[name]
        # 1-sigma Elo uncertainty from a balanced binomial approximation
        se = 347.0 / math.sqrt(n) if n else float("inf")
        print(f"{name:<24} {elo[name]:>7.0f} {int(n):>6} "
              f"{score[name] / n:>7.2f} {se:>5.0f}")
        board.append({"rank": rank, "player": name, "elo": round(elo[name], 1),
                      "games": int(n), "score": round(score[name] / n, 3),
                      "se": round(se, 1)})
    return board


# ------------------------------------------------------------------ ClearML
def start_ladder_task(args, players: dict[str, str], n_games: int):
    """One ClearML task per invocation (only the parent process; the spawn
    workers never import tracking)."""
    name = f"ladder {args.variant} {time.strftime('%Y-%m-%d %H:%M')}"
    if args.clearml_name:
        name += f" {args.clearml_name}"
    tags = [f"variant:{args.variant}", *tracking.env_tags()]
    tags += [f"model:{m.rstrip('/').rsplit('/', 1)[-1]}" for m in args.model or []]
    if args.vs_top is not None:
        tags.append(f"vs-top:{args.vs_top}")
    if args.per_run is not None:
        tags.append(f"per-run:{args.per_run}")
    if args.leaderboard_only:
        tags.append("leaderboard-only")
    task = tracking.init_task(f"{tracking.base_project()}/{args.variant}/ladder",
                              name, "testing", tags,
                              parent=os.environ.get(tracking.ENV_PARENT))
    task.connect({k: v for k, v in vars(args).items() if k != "players"}, name="args")
    task.connect({"specs": " ".join(args.players) or "(auto)",
                  "players": len(players), "games_scheduled": n_games}, name="field")
    print(f"[clearml] ladder task {task.id} ({name})")
    return task


def report_ladder(task, board: list[dict], players: dict[str, str], out: Path,
                  variant: str, n_rows: int) -> None:
    logger = task.get_logger()
    if board:
        table = [["rank", "player", "elo", "games", "score", "+/-"]]
        table += [[r["rank"], r["player"], r["elo"], r["games"], r["score"], r["se"]]
                  for r in board]
        logger.report_table("leaderboard", variant, iteration=0, table_plot=table)
    logger.report_single_value("games_in_file", n_rows)
    logger.report_single_value("players_rated", len(board))
    task.upload_artifact(out.name, artifact_object=str(out), wait_on_upload=True)
    ckpts = {n: s for n, s in players.items() if s not in BASELINES}
    n = tracking.report_elo_to_runs(board, ckpts, variant)
    print(f"[clearml] leaderboard reported; ladder Elo sent to {n} training run(s)")


# ----------------------------------------------------------------- schedule
def read_rows(out: Path) -> list[dict]:
    try:
        return [json.loads(line) for line in out.read_text().splitlines() if line]
    except json.JSONDecodeError:
        sys.exit(f"{out} is not a JSONL results file -- --out expects the "
                 f"per-game results (e.g. results/tournament.jsonl), not a "
                 f"rendered leaderboard")


def pairs_per_run(players: Collection[str], rows: list[dict], focus: set[str],
                  k: int) -> list[tuple[str, str]]:
    """The ``focus`` checkpoints against the bots and the ``k`` best checkpoints of
    every other run, so that all runs meet. The top N of the whole field (--vs-top)
    often come from one or two runs. A run does not play itself."""
    elo = bradley_terry(rows, sorted(players))
    runs = defaultdict(list)
    for n in sorted(players, key=lambda n: (-elo[n], n)):
        if n not in BASELINES:
            runs[n.rsplit("_", 1)[0]].append(n)
    bots = [n for n in players if n in BASELINES]
    pairs = {tuple(sorted((a, b))) for a in focus
             for b in [*bots, *(n for run, best in runs.items()
                                if run != a.rsplit("_", 1)[0] for n in best[:k])]}
    return sorted(pairs)


def schedule(args, players: dict[str, str], rows: list[dict],
             focus: set[str], out: Path) -> list[tuple]:
    """The games still to play: (white, black, seconds), shuffled. With
    ``args.openings``, a fourth entry says which opening. Each pairing has openings of
    its own and plays them with both colours."""
    # resume: schedule only what is missing per pair
    done = defaultdict(int)
    from_opening = set()
    opponents = defaultdict(set)
    for r in rows:
        if r["winner"] != "error":
            done[frozenset((r["white"], r["black"]))] += 1
            from_opening.add((r["white"], r["black"], r.get("opening")))
            opponents[r["white"]].add(r["black"])
            opponents[r["black"]].add(r["white"])

    # which unordered pairs are eligible for scheduling
    per_run = getattr(args, "per_run", None)
    if per_run is not None:
        if not focus:
            sys.exit("--per-run needs --model")
        pairs = pairs_per_run(players, rows, focus, per_run)
        print(f"--per-run {per_run}: {len(focus)} --model player(s) vs the best "
              f"{per_run} of every other run and the baselines, {len(pairs)} pairings")
    elif args.vs_top is not None:
        baselines = {n for n in players if n in BASELINES}
        # Classify "new" players so a stopped run resumes to the same schedule.
        # A new checkpoint only ever plays anchors (top-N + baselines) or other
        # new checkpoints, so "every opponent seen so far is an anchor or new"
        # stays true no matter how many of its games are already recorded --
        # unlike "has zero games", which flips after the first game. Solve for
        # it as a fixpoint; the top-N is fit from established-vs-established
        # games only (bradley_terry ignores games touching a player outside its
        # name list), so the anchor set does not drift as new games land.
        #
        # --model states the focus set outright, so no inference is needed (and
        # a run that already has games -- extended, or a resumed --model pass --
        # is still scheduled in full).
        top: list[str] = []
        if focus:
            new = set(focus)
            established = [n for n in players if n not in new]
            if not established:
                sys.exit("--vs-top needs existing results in --out to rank opponents")
            elo = bradley_terry(rows, established)
            top = sorted(established, key=lambda n: -elo[n])[:args.vs_top]
            anchors = (set(top) | baselines) - new
        else:
            new = {n for n in players if not opponents[n]}
            while True:
                established = [n for n in players if n not in new]
                if not established:
                    sys.exit("--vs-top needs existing results in --out to rank "
                             "opponents")
                elo = bradley_terry(rows, established)
                top = sorted(established, key=lambda n: -elo[n])[:args.vs_top]
                anchors = (set(top) | baselines) - new
                grown = {n for n in players
                         if opponents[n] and opponents[n] <= (anchors | new)}
                if grown <= new:
                    break
                new |= grown
            # new checkpoints play the top-N, every baseline, and each other
            if not new:
                print("--vs-top: no new players (all already have games in --out)")
        print(f"--vs-top {args.vs_top}: {len(new)} "
              f"{'--model' if focus else 'new'} player(s) vs "
              f"{len(anchors)} anchors (top-{len(top)} + baselines) "
              f"and each other")
        pairs = [(a, b) for a in new for b in anchors]
        pairs += list(combinations(new, 2))
    elif focus:
        # Every pair that touches the focus set: its checkpoints vs the whole
        # field, plus the focus set's own internal ladder.
        _focus = sorted(focus)  # stable schedule across invocations
        rest = [n for n in players if n not in focus]
        print(f"--model {' '.join(args.model)}: {len(_focus)} checkpoint(s) vs "
              f"{len(rest)} other player(s) and each other")
        pairs = [(a, b) for a in _focus for b in rest]
        pairs += list(combinations(_focus, 2))
    else:
        pairs = list(combinations(players, 2))

    tasks = []
    for a, b in pairs:
        if getattr(args, "openings", False):
            a, b = sorted((a, b))
            games = [(white, black, args.seconds, k)
                     for k in pair_openings(a, b, len(openings()), (args.pair_games + 1) // 2)
                     for white, black in ((a, b), (b, a))][:args.pair_games]
            tasks += [g for g in games if (*g[:2], g[3]) not in from_opening]
            continue
        have = done[frozenset((a, b))]
        for g in range(have, args.pair_games):
            white, black = (a, b) if g % 2 == 0 else (b, a)
            tasks.append((white, black, args.seconds))
    pyrandom.Random(0).shuffle(tasks)  # spread engine games across the run
    engine = sum(1 for t in tasks
                 if players[t[0]] in ENGINE_BASELINES
                 or players[t[1]] in ENGINE_BASELINES)
    print(f"{len(players)} players, {len(tasks)} games to play "
          f"({engine} vs engine bots, ~30-60s each; rest are fast) "
          f"({len(rows)} already in {out})")
    return tasks


# --------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("players", nargs="*",
                    help="checkpoint paths/globs and/or baseline names "
                         f"{BASELINES}; default: all checkpoints/v*/*.pt "
                         f"+ {DEFAULT_BASELINES}")
    ap.add_argument("--variant", choices=tuple(VARIANT_BASELINES), default="rbc",
                    help="game to play; only checkpoints trained on it may enter")
    ap.add_argument("--pair-games", type=int, default=8,
                    help="games per unordered pair (colors alternate)")
    ap.add_argument("--openings", action="store_true",
                    help="start from held-out openings, each with both colours, instead of "
                         "the normal start, where RBC models repeat nearly the same game")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=900,
                    help="clock per player per game (server default 900)")
    ap.add_argument("--device", default=None, help="cuda / cpu (default: auto)")
    ap.add_argument("--threshold", type=float, default=0.05,
                    help="sample_threshold for checkpoint agents")
    ap.add_argument("--greedy", action="store_true",
                    help="checkpoint agents play argmax instead of sampling")
    ap.add_argument("--net-cache", type=int, default=8,
                    help="nets kept in memory per worker (LRU)")
    ap.add_argument("--out", default=None, help=f"per-game results; default {DEFAULT_OUT}")
    ap.add_argument("--model", action="append", default=None, metavar="VERSION",
                    help="play every checkpoint of this run (e.g. v0.58.0) "
                         "against the whole field and against each other; "
                         "pairs touching no --model checkpoint are skipped. "
                         "Repeatable")
    ap.add_argument("--vs-top", type=int, default=None, metavar="N",
                    help="only schedule players with no games yet in --out "
                         "against the top-N established players (by Elo from "
                         "--out); skip established-vs-established pairs")
    ap.add_argument("--per-run", type=int, default=None, metavar="N",
                    help="with --model: play the bots and the N best checkpoints of "
                         "every other run, instead of the whole field")
    ap.add_argument("--dry-run", action="store_true",
                    help="print how many games would be played, then exit")
    ap.add_argument("--leaderboard-only", action="store_true",
                    help="recompute the leaderboard from --out and exit")
    ap.add_argument("--clearml", action=argparse.BooleanOptionalAction,
                    default=tracking.enabled(),
                    help="track this ladder run as a ClearML task (default: on "
                         "when DEEPNASH_CLEARML=1); with --leaderboard-only it "
                         "refreshes the leaderboard and Elo on the training runs")
    ap.add_argument("--clearml-name", default=None,
                    help="text appended to the ClearML task name")
    args = ap.parse_args()

    specs = args.players or (
        sorted(str(p) for p in (ROOT / "checkpoints").glob("v*/*.pt")
               if checkpoint_variant(p) == args.variant)
        + DEFAULT_BASELINES[args.variant]
    )
    players = resolve_players(specs)

    # --model: the focus set. Its checkpoints join the field even if the
    # positional specs (or the auto default, on a run whose files landed after
    # the glob) would not have picked them up.
    focus: set[str] = set()
    for spec in args.model or []:
        ckpts = resolve_model(spec)
        players.update(ckpts)
        focus |= set(ckpts)

    allowed = VARIANT_BASELINES[args.variant]
    wrong = [n for n, spec in players.items()
             if (spec not in allowed if spec in BASELINES
                 else checkpoint_variant(spec) != args.variant)]
    if wrong:
        sys.exit(f"not {args.variant} players: {', '.join(sorted(wrong))} (see --variant)")

    out = Path(args.out or DEFAULT_OUT[args.variant])
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = read_rows(out) if out.exists() else []

    if args.leaderboard_only:
        board = print_leaderboard(rows, players)
        if args.clearml:
            task = start_ladder_task(args, players, 0)
            report_ladder(task, board, players, out, args.variant, len(rows))
            tracking.finish(task, None)
        return

    tasks = schedule(args, players, rows, focus, out)

    if args.dry_run:
        return

    task = start_ladder_task(args, players, len(tasks)) if args.clearml else None
    try:
        board = _play(args, tasks, players, rows, out, task)
        if task is not None:
            report_ladder(task, board, players, out, args.variant, len(rows))
    except BaseException as e:
        if task is not None:
            tracking.finish(task, None if isinstance(e, SystemExit) and not e.code
                            else e)
        raise
    if task is not None:
        tracking.finish(task, None)


def _play(args, tasks, players, rows, out, task) -> list[dict]:
    logger = task.get_logger() if task is not None else None
    progress = (tracking.ProgressReporter(task, len(tasks), unit="games")
                if task is not None and tasks else None)
    errors = 0
    if tasks:
        ctx = mp.get_context("spawn")
        t0 = time.time()
        with ctx.Pool(args.workers, initializer=_worker_init,
                      initargs=(players, args.device, args.threshold,
                                args.greedy, args.net_cache, args.variant)) as pool, \
                out.open("a") as fh:
            for i, row in enumerate(pool.imap_unordered(_play_game, tasks), 1):
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                rows.append(row)
                errors += row["winner"] == "error"
                if progress is not None:
                    progress.update(i)
                if logger is not None and (i % 10 == 0 or i == len(tasks)):
                    logger.report_scalar("progress", "games", i, iteration=i)
                    logger.report_scalar("progress", "errors", errors, iteration=i)
                    logger.report_scalar("progress", "s_per_game",
                                         (time.time() - t0) / i, iteration=i)
                if row["winner"] == "error":
                    print(f"[{i}/{len(tasks)}] ERROR {row['white']} vs "
                          f"{row['black']}: {row['reason']}", flush=True)
                elif i % 10 == 0 or i == len(tasks):
                    rate = (time.time() - t0) / i
                    eta = rate * (len(tasks) - i) / 60
                    print(f"[{i}/{len(tasks)}] {rate:.1f}s/game, "
                          f"ETA {eta:.0f} min", flush=True)

    return print_leaderboard(rows, players)


if __name__ == "__main__":
    main()
