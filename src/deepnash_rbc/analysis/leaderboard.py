"""The second Fog of War leaderboard: a few checkpoints per run, all pairings.

The gauntlet ladder (tools/tournament.py) plays a new run against a handful of
opponents, always from the normal start. This one takes three checkpoints of
every run and plays all of them against each other, on two boards:

  start     the normal start, every pairing
  openings  the held-out openings (openings/fow_balanced_test.txt), each played
            with both colours, never two checkpoints of the same run

Everything here is pure: which checkpoints enter, which games are missing, what
one game says about a player, and the summary of all games. tools/leaderboard.py
plays the games and scripts/clearml_leaderboard.py runs it as a ClearML task.
"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from itertools import combinations
from typing import Iterable, Mapping, Optional

import chess
import numpy as np

from ..checkpoints import _version_key
from ..fow.rules import legal_moves
from .elo import bradley_terry

BOARDS = ("start", "openings")
CHECKPOINTS = 3  # per run, the last one included
_PLAYER = re.compile(r"(v\d+\.\d+\.\d+)_(\d+)")
# the king is worth more than anything it could be traded for
_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5,
          chess.QUEEN: 9, chess.KING: 100}
PIECE = 3  # a "piece" below is anything worth this much or more, but not the king


def run_of(player: str) -> str:
    """``v0.97.0_10000`` -> ``v0.97.0``; a bot is its own run."""
    m = _PLAYER.fullmatch(player)
    return m[1] if m else player


def step_of(player: str) -> Optional[int]:
    m = _PLAYER.fullmatch(player)
    return int(m[2]) if m else None


# ---------------------------------------------------------------- selection
def select(ladder: list[dict], available: Iterable[str],
           entered: Iterable[str] = (), k: int = CHECKPOINTS) -> dict[str, dict]:
    """Per run: its last checkpoint and its ``k - 1`` best others by ladder Elo.

    ``available`` are the checkpoints that exist; only runs with ladder games
    enter. A run keeps the checkpoints it already ``entered`` with, because its
    ladder Elo still moves when later runs play it, and swapping a checkpoint
    would throw its games away. Returns ``{run: {"steps", "last", "ladder_elo"}}``.
    """
    rated = sorted({r[side] for r in ladder if r["winner"] != "error"
                    for side in ("white", "black")})
    elo = bradley_terry(ladder, rated) if rated else {}
    by_run = defaultdict(list)
    for p in available:
        if p in elo and step_of(p) is not None:
            by_run[run_of(p)].append(p)
    entered = set(entered)
    out = {}
    for run in sorted(by_run, key=lambda r: _version_key(r[1:])):
        ckpts = by_run[run]
        last = max(ckpts, key=step_of)
        chosen = [p for p in ckpts if p in entered]
        if last not in chosen:  # new run, or a run trained further since
            chosen = [last]
        rest = sorted((p for p in ckpts if p not in chosen), key=lambda p: -elo[p])
        chosen += rest[:max(0, k - len(chosen))]
        out[run] = {"steps": sorted(map(step_of, chosen)), "last": step_of(last),
                    "ladder_elo": {str(step_of(p)): round(elo[p], 1) for p in chosen}}
    return out


def players_of(selection: Mapping[str, dict], bots: Iterable[str]) -> list[str]:
    return [f"{run}_{s}" for run, d in selection.items() for s in d["steps"]] + list(bots)


# ----------------------------------------------------------------- schedule
def pair_openings(a: str, b: str, n_openings: int, count: int) -> list[int]:
    """The openings this pairing plays. Fixed per pairing, and a larger ``count``
    only adds to them, so games already played stay useful."""
    order = list(range(n_openings))
    random.Random("|".join(sorted((a, b)))).shuffle(order)
    return order[:count]


def missing_games(players: list[str], rows: list[dict], start_games: int,
                  openings_per_pair: int, n_openings: int,
                  versus: Optional[str] = None) -> list[tuple]:
    """``(a, b, [(board, opening, white), ...])`` for each pairing that has games
    left, in a random order that is the same every time. With ``versus``, only the
    pairings of ``players`` with that one opponent."""
    done = Counter((r["board"], r["opening"], r["white"], r["black"])
                   for r in rows if r["winner"] != "error")
    out = []
    pairs = (combinations(sorted(players), 2) if versus is None else
             [tuple(sorted((p, versus))) for p in sorted(players)])
    for a, b in pairs:
        games = []
        for i, (white, black) in enumerate(((a, b), (b, a))):
            want = start_games // 2 + (i < start_games % 2)
            left = want - done["start", None, white, black]
            games += [("start", None, white)] * max(0, left)
        if run_of(a) != run_of(b):
            for k in pair_openings(a, b, n_openings, openings_per_pair):
                games += [("openings", k, white) for white, black in ((a, b), (b, a))
                          if not done["openings", k, white, black]]
        if games:
            out.append((a, b, games))
    random.Random(0).shuffle(out)
    return out


# ---------------------------------------------------------------- behaviour
def _loose_piece(board: chess.Board, color: chess.Color) -> bool:
    """Can the opponent win a piece of ``color`` with one capture? It can if
    nothing protects the piece or the capturing one is worth less."""
    for sq in chess.scan_forward(board.occupied_co[color] & ~board.kings & ~board.pawns):
        attackers = board.attackers(not color, sq)
        if attackers and (not board.attackers(color, sq) or
                          min(_VALUE[board.piece_type_at(a)] for a in attackers)
                          < _VALUE[board.piece_type_at(sq)]):
            return True
    return False


def _wins_piece(board: chess.Board, move: chess.Move) -> bool:
    """Does ``move`` take a piece for free: it cannot be taken back, or the
    capturing piece is worth less?"""
    taken = board.piece_type_at(move.to_square)
    if (taken in (None, chess.PAWN, chess.KING)
            or board.color_at(move.to_square) == board.turn):
        return False
    if _VALUE[taken] > _VALUE[board.piece_type_at(move.from_square)]:
        return True
    after = board.copy(stack=False)
    after.push(move)
    return not after.attackers(after.turn, move.to_square)


def _king_en_prise(board: chess.Board, color: chess.Color) -> bool:
    """There is no check in Fog of War: an attacked king can simply be taken."""
    return bool(board.attackers(not color, board.king(color)))


COUNTS = ("moves", "piece_free", "piece_taken", "piece_left", "king_free",
          "king_taken", "king_left", "king_left_avoidable")


def behaviour(moves: Iterable[chess.Move], opening: int = 0) -> dict[str, list[int]]:
    """What each side did with free pieces and kings, on the true board.

    Counts per colour, in the order of :data:`COUNTS`; the first ``opening``
    moves were not the players' own and are skipped.

    piece_free / piece_taken        a piece could be won for free / it was
    piece_left                      after the move, the opponent can win a piece
    king_free / king_taken          the enemy king could be taken / it was
    king_left                       after the move, the own king can be taken
    king_left_avoidable             ... although another move would have saved it

    What a player can take it always sees. Threats against itself it may not.
    """
    count = {chess.WHITE: Counter(), chess.BLACK: Counter()}
    board = chess.Board()
    for i, move in enumerate(moves):
        if i < opening:
            board.push(move)
            continue
        me, c = board.turn, count[board.turn]
        c["moves"] += 1
        targets = board.occupied_co[not me] & ~board.pawns & ~board.kings
        free = [m for m in board.generate_pseudo_legal_moves(to_mask=targets)
                if _wins_piece(board, m)]
        c["piece_free"] += bool(free)
        c["piece_taken"] += move in free
        king = board.king(not me)
        c["king_free"] += bool(board.attackers(me, king))
        if move.to_square == king:
            c["king_taken"] += 1
            break
        before = board.copy(stack=False)
        board.push(move)
        c["piece_left"] += _loose_piece(board, me)
        if _king_en_prise(board, me):
            c["king_left"] += 1
            for other in legal_moves(before):
                b = before.copy(stack=False)
                b.push(other)
                if b.king(not me) is None or not _king_en_prise(b, me):
                    c["king_left_avoidable"] += 1
                    break
    return {name: [count[color][k] for k in COUNTS]
            for name, color in (("white", chess.WHITE), ("black", chess.BLACK))}


# ------------------------------------------------------------------- rating
def _points(row: dict) -> float:
    """White's score."""
    return {"white": 1.0, "draw": 0.5, "black": 0.0}[row["winner"]]


def fit(wins: np.ndarray, start: Optional[np.ndarray] = None,
        max_iter: int = 5000, tol: float = 1e-6) -> np.ndarray:
    """Bradley-Terry log-strengths from ``wins[i, j]``, the points of i against
    j. The same fit as elo.bradley_terry, on arrays and run until it settles."""
    games = wins + wins.T
    total = games.sum(1)
    score = np.where(total > 0, np.clip(wins.sum(1), 0.5, np.maximum(total - 0.5, 0.5)), 0.5)
    x = np.zeros(len(wins)) if start is None else start.copy()
    for _ in range(max_iter):
        p = np.exp(x)
        denom = (games / (p[:, None] + p[None, :])).sum(1)
        new = np.where(denom > 0, np.log(score / np.where(denom > 0, denom, 1)), x)
        new -= new.mean()
        if np.abs(new - x).max() < tol:
            return new
        x = new
    return x


def rate(rows: list[dict], players: list[str], anchor: str = "attacker",
         resamples: int = 200, seed: int = 0) -> dict:
    """Elo of ``players`` with ``anchor`` at 0.

    The error bars come from drawing the pairings of runs again, with
    replacement: games of one pairing repeat each other and the checkpoints of a
    run are alike, so counting games would make them too small. ``se`` is
    measured against the average checkpoint, not the anchor, whose own error
    would otherwise be in every bar. ``misfit`` is chi2 per degree of freedom: 1
    if one number per player explains the results, larger if it does not.
    """
    idx = {p: i for i, p in enumerate(players)}
    n = len(players)
    wins: dict[frozenset, np.ndarray] = defaultdict(lambda: np.zeros((n, n)))
    n_games = 0
    for r in rows:
        if r["winner"] == "error" or r["white"] not in idx or r["black"] not in idx:
            continue
        w, b = idx[r["white"]], idx[r["black"]]
        m = wins[frozenset((run_of(r["white"]), run_of(r["black"])))]
        m[w, b] += _points(r)
        m[b, w] += 1 - _points(r)
        n_games += 1
    if not n_games:
        return {"games": 0, "misfit": None, "players": []}
    blocks = np.stack(list(wins.values()))
    total = blocks.sum(0)
    games = total + total.T
    x = fit(total)
    elo = 400 / np.log(10) * x

    ckpts = [i for i, p in enumerate(players) if step_of(p) is not None] or list(range(n))
    rng = np.random.default_rng(seed)
    flat = blocks.reshape(len(blocks), -1)
    boot = []
    for _ in range(resamples):
        weight = rng.multinomial(len(blocks), np.full(len(blocks), 1 / len(blocks)))
        b = fit((weight @ flat).reshape(n, n), x, max_iter=300, tol=1e-4)
        boot.append(b - b[ckpts].mean())
    boot = 400 / np.log(10) * np.array(boot) if boot else np.zeros((1, n))

    i, j = np.triu_indices(n, 1)
    played = games[i, j] > 0
    i, j = i[played], j[played]
    p = 1 / (1 + np.exp(x[j] - x[i]))
    chi2 = ((total[i, j] - games[i, j] * p) ** 2 / (games[i, j] * p * (1 - p))).sum()
    zero = elo[idx[anchor]] if anchor in idx else elo.mean()
    centre = elo[ckpts].mean()
    low, high = np.percentile(boot, [2.5, 97.5], axis=0) + centre - zero
    table = [{"player": q, "run": run_of(q), "step": step_of(q),
              "elo": round(float(elo[k] - zero), 1),
              "se": round(float(boot[:, k].std()), 1),
              "low": round(float(low[k]), 1), "high": round(float(high[k]), 1),
              "games": int(games[k].sum()),
              "score": round(float(total[k].sum() / games[k].sum()), 4)}
             for q, k in idx.items() if games[k].sum()]
    table.sort(key=lambda r: -r["elo"])
    return {"games": n_games, "misfit": round(float(chi2 / max(1, len(i) - n + 1)), 2),
            "players": table}


# ------------------------------------------------------------------ summary
def _sides(rows):
    for r in rows:
        if r["winner"] != "error":
            yield r["white"], r["black"], "white", _points(r), r
            yield r["black"], r["white"], "black", 1 - _points(r), r


def habits(rows: list[dict], players: list[str]) -> list[dict]:
    """Per player: the :data:`COUNTS`, repeated games, and its worst opponent.

    ``repeated`` counts games in which this player, with this colour, had already
    seen the very same moves from start to end. ``worst`` is the lowest score
    against any run (all of its checkpoints together) or bot.
    """
    entered = set(players)
    counts = defaultdict(lambda: np.zeros(len(COUNTS), int))
    seen = defaultdict(set)
    n, plies = Counter(), Counter()
    versus = defaultdict(lambda: [0.0, 0])
    for me, you, color, score, r in _sides(rows):
        if me not in entered or you not in entered:
            continue
        n[me] += 1
        plies[me] += r["plies"]
        counts[me] += r[f"{color}_counts"]
        seen[me].add((color, r["opening"], r["moves"]))
        if run_of(me) != run_of(you):
            v = versus[me, run_of(you)]
            v[0] += score
            v[1] += 1
    worst = {}
    for (me, rival), (score, games) in sorted(versus.items()):
        if me not in worst or score / games < worst[me]["score"]:
            worst[me] = {"opponent": rival, "score": round(score / games, 4),
                         "games": games}
    return [{"player": p, "run": run_of(p), "step": step_of(p), "games": n[p],
             "plies": round(plies[p] / n[p], 1), "repeated": n[p] - len(seen[p]),
             **dict(zip(COUNTS, map(int, counts[p]))), "worst": worst.get(p)}
            for p in players if n[p]]


def summarize(rows: list[dict], selection: dict[str, dict], bots: Iterable[str],
              settings: Mapping, resamples: int = 200) -> dict:
    players = players_of(selection, bots)
    out = {"settings": dict(settings), "selection": selection,
           "errors": sum(r["winner"] == "error" for r in rows), "boards": {}}
    for board in BOARDS:
        mine = [r for r in rows if r["board"] == board]
        out["boards"][board] = {**rate(mine, players, resamples=resamples),
                                "habits": habits(mine, players)}
    return out
