"""Adapter for misty-chess (https://github.com/brianhliou/misty, GPL-3.0).

Optional benchmark opponent, imported only when asked for. Needs the packages
``misty-chess`` and ``fow_rust``; without the Rust extension misty's belief
tracking is ~500x slower, so this refuses to run rather than measure a crippled
engine.
"""

from __future__ import annotations

import os
from typing import Dict, Optional

import chess

from ..analysis.engine import resolve_engine_path
from .rules import Observation, View


def _board_of(pieces: Dict[int, int], color: chess.Color) -> chess.Board:
    b = chess.Board(None)
    for sq, ptype in pieces.items():
        b.set_piece_at(sq, chess.Piece(ptype, color))
    return b


def landing_square(obs: Observation) -> Optional[chess.Square]:
    """Where the capturing piece stands, if the player can be sure of it.

    En passant captures land elsewhere. That is possible only right after our own
    double pawn push, so nothing is claimed then unless the square is visible.
    """
    sq, last = obs.lost_square, obs.last_move
    if sq is None or sq in obs.now.enemy:
        return sq
    pushed_two = (last is not None and last.to_square == sq
                  and obs.last_piece == chess.PAWN
                  and abs(last.to_square - last.from_square) == 16)
    return None if pushed_two else sq


class MistyPlayer:
    def __init__(self, seconds_per_move: float = 1.0, seed: int = 0):
        path = resolve_engine_path()
        if path is None:
            raise FileNotFoundError("no Stockfish binary found")
        os.environ.setdefault("FOW_STOCKFISH", path)
        os.environ.setdefault("FOW_REQUIRE_RUST", "1")
        try:
            from fow_chess import STRONGEST, rust_health
        except ImportError as e:
            raise ImportError("misty-chess is not installed (see README)") from e
        if not rust_health.available():
            raise RuntimeError("misty's Rust extension (fow_rust) is not built")
        self._strategy = STRONGEST.build_strategy(
            seed=seed, time_budget_seconds=seconds_per_move, p_max_size=1_000_000)

    def start(self, color: chess.Color) -> None:
        self.color = color
        self._own: Optional[Dict[int, int]] = None  # our pieces at our last decision
        self._strategy.reset(color)

    def _observation(self, view: View, own: Dict[int, int], lost=None, landing=None):
        from fow_chess import Observation as MistyObservation

        pieces = {sq: chess.Piece(t, self.color) for sq, t in own.items()}
        pieces.update({sq: chess.Piece(t, not self.color) for sq, t in view.enemy.items()})
        return MistyObservation(
            visibility_mask=chess.SquareSet(view.mask), visible_pieces=pieces,
            own_capture_square=lost, opp_capture_landing_square=landing)

    def watch(self, obs: Observation) -> None:
        """What changed since our last turn, for misty's set of possible positions."""
        if obs.last_move is not None:
            after = _board_of(self._own, self.color)
            after.turn = self.color
            after.castling_rights = self._rights
            after.push(obs.last_move)
            own_after = {sq: p.piece_type for sq, p in after.piece_map().items()}
            self._strategy.observe_own_move(
                obs.last_move, self._observation(obs.after_move, own_after))
        if obs.last_move is not None or self.color == chess.BLACK:
            self._strategy.observe_opp_move(
                self._observation(obs.now, obs.own, obs.lost_square, landing_square(obs)))
        self._own = dict(obs.own)
        rank = 0 if self.color == chess.WHITE else 7
        self._rights = sum(chess.BB_SQUARES[chess.square(f, rank)]
                           for f, right in zip((7, 0), obs.castling) if right)

    def choose_move(self, obs: Observation) -> chess.Move:
        from fow_chess.selfplay import PerspectiveView

        self.watch(obs)
        now = self._observation(obs.now, obs.own)
        return self._strategy.pick_move(PerspectiveView(
            perspective=self.color, own_legal_moves=list(obs.moves),
            visible_squares=now.visibility_mask, visible_piece_map=now.visible_pieces))

    def finish(self, winner: Optional[chess.Color]) -> None:
        engine = getattr(self._strategy, "_engine", None)
        if engine is not None:
            engine.close()  # releases its Stockfish process
