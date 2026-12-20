"""Write balanced openings for Fog of War self-play, one per line as UCI moves.

Each move is drawn at random from Stockfish's near-best ones. An opening is kept if
material is level, nobody is in check and Stockfish rates the position as close to
equal. See train.fow_opening_file.

    uv run python tools/make_fow_openings.py --out openings/fow_balanced.txt \\
        --exclude openings/fow_balanced_test.txt
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import random

import chess
import chess.engine

from deepnash_rbc.analysis.engine import resolve_engine_path

VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5,
         chess.QUEEN: 9, chess.KING: 0}
MATE = 10_000


def position(board: chess.Board) -> str:
    return " ".join(board.fen().split()[:2])  # pieces and side to move


def positions(line: str) -> list[str]:
    """Every position an opening passes through, the last one at the end."""
    board, out = chess.Board(), []
    for uci in line.split():
        board.push_uci(uci)
        out.append(position(board))
    return out


def level(board: chess.Board) -> bool:
    return sum(VALUE[p.piece_type] * (1 if p.color else -1)
               for p in board.piece_map().values()) == 0


def make_opening(job) -> str:
    seed, args = job
    rng = random.Random(seed)
    with chess.engine.SimpleEngine.popen_uci(resolve_engine_path()) as engine:
        while True:
            board, game = chess.Board(), object()
            for _ in range(2 * rng.randint(args.min_moves, args.max_moves)):
                lines = engine.analyse(board, chess.engine.Limit(depth=10), multipv=5, game=game)
                scores = [x["score"].relative.score(mate_score=MATE) for x in lines]
                board.push(rng.choice([x["pv"][0] for x, s in zip(lines, scores)
                                       if s >= scores[0] - args.move_margin]))
                if board.is_game_over():
                    break
            if board.is_game_over() or board.is_check() or not level(board):
                continue
            score = engine.analyse(board, chess.engine.Limit(depth=16), game=game)["score"]
            if abs(score.white().score(mate_score=MATE)) <= args.max_eval:
                return " ".join(m.uci() for m in board.move_stack)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--count", type=int, default=5000)
    ap.add_argument("--min-moves", type=int, default=4, help="per side")
    ap.add_argument("--max-moves", type=int, default=12, help="per side")
    ap.add_argument("--move-margin", type=int, default=35,
                    help="centipawns a move may be worse than the best one")
    ap.add_argument("--max-eval", type=int, default=50,
                    help="centipawns the final position may favor one side")
    ap.add_argument("--exclude", help="openings whose positions must not be used")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()

    seen = set()
    if args.exclude:
        with open(args.exclude) as f:
            seen = {p for line in f for p in positions(line)}
    kept: list[str] = []
    first = args.seed * 1_000_000
    with mp.Pool(args.workers) as pool:
        for n, line in enumerate(pool.imap(
                make_opening, ((first + i, args) for i in range(2 * args.count))), 1):
            last = positions(line)[-1]
            if last not in seen:
                seen.add(last)
                kept.append(line)
                if len(kept) % 500 == 0:
                    print(f"{len(kept)} openings", flush=True)
            if len(kept) == args.count:
                break
    if os.path.dirname(args.out):
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        f.write("\n".join(kept) + "\n")
    print(f"wrote {len(kept)} openings to {args.out} ({n - len(kept)} duplicates skipped)")


if __name__ == "__main__":
    main()
