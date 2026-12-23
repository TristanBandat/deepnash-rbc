"""Fixed Fog of War opponents for evaluation.

  random    -- uniform random move.
  attacker  -- takes a visible king, else the most valuable visible piece, else
               plays at random.
  stockfish -- full-strength Stockfish on a guessed board: visible pieces plus
               where the others were last seen. The counterpart of RBC's trout.
  misty     -- misty-chess, an Obscuro-style search engine over the exact set of
               consistent positions. Optional dependency (GPL-3.0).
"""

from __future__ import annotations

import random
from typing import Dict, Optional

import chess
import chess.engine

from ..analysis.engine import resolve_engine_path
from .rules import Observation, View

FOW_BASELINES = ("random", "attacker", "stockfish", "misty")

_VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5,
          chess.QUEEN: 9, chess.KING: 100}


class RandomPlayer:
    def start(self, color: chess.Color) -> None:
        self.color = color

    def watch(self, obs: Observation) -> None:
        """A turn whose move is already decided (see fow/play.py)."""

    def choose_move(self, obs: Observation) -> chess.Move:
        return random.choice(obs.moves)

    def finish(self, winner: Optional[chess.Color]) -> None:
        pass


def best_capture(obs: Observation) -> Optional[chess.Move]:
    """A move taking the most valuable visible enemy piece, or None."""
    captures = [m for m in obs.moves if m.to_square in obs.now.enemy]
    if not captures:
        return None
    return max(captures, key=lambda m: (_VALUE[obs.now.enemy[m.to_square]],
                                        m.promotion or 0, random.random()))


class AttackerPlayer(RandomPlayer):
    def choose_move(self, obs: Observation) -> chess.Move:
        return best_capture(obs) or super().choose_move(obs)


class BeliefBoard:
    """One guessed position: enemy pieces stay where they were last seen."""

    def __init__(self, color: chess.Color):
        self.color = color
        self._start = {sq: p.piece_type for sq, p in chess.Board().piece_map().items()
                       if p.color != color}
        self.enemy: Dict[int, int] = dict(self._start)
        self._seen_at: Dict[int, int] = {sq: 0 for sq in self.enemy}
        self._clock = 0

    def update(self, obs: Observation) -> None:
        for v in (obs.after_move, obs.now):
            if v is not None:
                self._see(v)
        for sq in obs.own:
            self._drop(sq)

    def _drop(self, sq: int) -> None:
        self.enemy.pop(sq, None)
        self._seen_at.pop(sq, None)

    def _see(self, v: View) -> None:
        self._clock += 1
        king = next((s for s, t in self.enemy.items() if t == chess.KING), None)
        for sq in chess.scan_forward(v.mask):
            self._drop(sq)
        for sq, ptype in v.enemy.items():
            self.enemy[sq] = ptype
            self._seen_at[sq] = self._clock
        # a piece seen on a new square must have left an old one: forget the
        # stalest extra piece of its type
        for ptype in set(v.enemy.values()):
            squares = [s for s, t in self.enemy.items() if t == ptype]
            limit = sum(t == ptype for t in self._start.values())
            for sq in sorted(squares, key=self._seen_at.get)[:max(0, len(squares) - limit)]:
                if sq not in v.enemy:
                    self._drop(sq)
        if chess.KING not in self.enemy.values() and king is not None:
            # it left a square we can see: guess the nearest one we cannot
            hidden = [s for s in chess.SQUARES
                      if not v.mask & chess.BB_SQUARES[s] and s not in self.enemy]
            if hidden:
                sq = min(hidden, key=lambda s: chess.square_distance(s, king))
                self.enemy[sq], self._seen_at[sq] = chess.KING, self._clock

    def board(self, obs: Observation) -> chess.Board:
        b = chess.Board(None)
        for sq, ptype in self.enemy.items():
            b.set_piece_at(sq, chess.Piece(ptype, not self.color))
        for sq, ptype in obs.own.items():
            b.set_piece_at(sq, chess.Piece(ptype, self.color))
        b.turn = self.color
        b.ep_square = obs.ep_square
        rank = chess.BB_RANK_1 if self.color == chess.WHITE else chess.BB_RANK_8
        for right, file in zip(obs.castling, (chess.BB_FILE_H, chess.BB_FILE_A)):
            if right:
                b.castling_rights |= rank & file
        return b


class StockfishPlayer(RandomPlayer):
    def __init__(self, skill_level: int = 20, movetime: float = 0.1):
        self._path = resolve_engine_path()
        if self._path is None:
            raise FileNotFoundError("no Stockfish binary found")
        self.skill_level = skill_level
        self.movetime = movetime
        self._engine: Optional[chess.engine.SimpleEngine] = None
        self.random_moves = 0  # decisions the engine could not make

    def start(self, color: chess.Color) -> None:
        super().start(color)
        self.belief = BeliefBoard(color)

    def finish(self, winner: Optional[chess.Color]) -> None:
        if self._engine is not None:
            try:
                self._engine.quit()
            except chess.engine.EngineError:
                pass
            self._engine = None

    def _play(self, board: chess.Board, moves) -> chess.Move:
        if self._engine is None:
            self._engine = chess.engine.SimpleEngine.popen_uci(self._path)
            self._engine.configure({"Skill Level": self.skill_level})
        return self._engine.play(board, chess.engine.Limit(time=self.movetime),
                                 root_moves=moves).move

    def watch(self, obs: Observation) -> None:
        self.belief.update(obs)

    def choose_move(self, obs: Observation) -> chess.Move:
        self.belief.update(obs)
        capture = best_capture(obs)
        if capture is not None and obs.now.enemy[capture.to_square] == chess.KING:
            return capture
        board = self.belief.board(obs)
        if board.is_valid():  # Stockfish crashes on many impossible positions
            moves = [m for m in board.legal_moves if m in obs.moves]
            if moves:
                try:
                    move = self._play(board, moves)
                    if move in obs.moves:
                        return move
                except chess.engine.EngineError:
                    self.finish(None)  # reopened on the next move
        self.random_moves += 1
        return super().choose_move(obs)


def make_fow_opponent(name: str):
    if name == "random":
        return RandomPlayer()
    if name == "attacker":
        return AttackerPlayer()
    if name == "stockfish":
        return StockfishPlayer()
    if name == "misty":
        from .misty import MistyPlayer
        return MistyPlayer()
    raise ValueError(f"unknown Fog of War opponent: {name} "
                     f"(expected one of: {', '.join(FOW_BASELINES)})")
