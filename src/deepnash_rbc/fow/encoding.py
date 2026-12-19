"""Observation encoding for Fog of War chess: one binary frame per decision.

Per-frame channel layout (FOW_FRAME_CHANNELS planes, each 8x8):
  0-5    our pieces by type (P,N,B,R,Q,K)
  6-11   enemy pieces visible now, by type
  12     squares visible now
  13-18  enemy pieces visible right after our own last move, by type
  19     squares visible at that moment
  20     square where our piece was just captured
  21     square where our last move captured
  22     our last move: from-square
  23     our last move: to-square
  24     en passant target, if we can capture there
  25-26  our castling rights (kingside, queenside), broadcast over the board
  27     color plane (all 1 if we are White, else all 0)

Both views are needed: a piece seen right after our move may be hidden again by
the time it is our turn. Our last move belongs to the *next* decision's frame,
because the temporal nets only ever see decision frames.
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict

import chess
import numpy as np

from .rules import Observation, View

FOW_FRAME_CHANNELS = 28

C_OWN = 0
C_ENEMY_NOW = 6
C_MASK_NOW = 12
C_ENEMY_AFTER = 13
C_MASK_AFTER = 19
C_LOST = 20
C_CAPTURED = 21
C_LAST_FROM = 22
C_LAST_TO = 23
C_EN_PASSANT = 24
C_CASTLE = 25
C_COLOR = 27


def _mask_plane(mask: int) -> np.ndarray:
    bits = np.frombuffer(mask.to_bytes(8, "little"), dtype=np.uint8)
    return np.unpackbits(bits, bitorder="little").reshape(8, 8)


def _set(frame: np.ndarray, channel: int, sq) -> None:
    if sq is not None:
        frame[channel, sq // 8, sq % 8] = 1.0


def _write_pieces(frame: np.ndarray, base: int, pieces: Dict[int, int]) -> None:
    for sq, ptype in pieces.items():
        frame[base + ptype - 1, sq // 8, sq % 8] = 1.0  # chess.PAWN == 1


def _write_view(frame: np.ndarray, pieces: int, mask: int, view: View) -> None:
    _write_pieces(frame, pieces, view.enemy)
    frame[mask] = _mask_plane(view.mask)


def encode(obs: Observation) -> np.ndarray:
    f = np.zeros((FOW_FRAME_CHANNELS, 8, 8), dtype=np.float32)
    _write_pieces(f, C_OWN, obs.own)
    _write_view(f, C_ENEMY_NOW, C_MASK_NOW, obs.now)
    if obs.after_move is not None:
        _write_view(f, C_ENEMY_AFTER, C_MASK_AFTER, obs.after_move)
    _set(f, C_LOST, obs.lost_square)
    _set(f, C_CAPTURED, obs.last_capture)
    if obs.last_move is not None:
        _set(f, C_LAST_FROM, obs.last_move.from_square)
        _set(f, C_LAST_TO, obs.last_move.to_square)
    _set(f, C_EN_PASSANT, obs.ep_square)
    for i, right in enumerate(obs.castling):
        f[C_CASTLE + i] = float(right)
    f[C_COLOR] = 1.0 if obs.color == chess.WHITE else 0.0
    return f


class FowObservationEncoder:
    """Stacks frames like ``encoding.observation.ObservationEncoder``."""

    def __init__(self, history: int = 8):
        self.history = history
        self._frames: Deque[np.ndarray] = deque(maxlen=history)
        self.reset()

    def reset(self) -> None:
        blank = np.zeros((FOW_FRAME_CHANNELS, 8, 8), dtype=np.float32)
        self._frames.extend(blank for _ in range(self.history))
        self._cur = blank

    def observe(self, obs: Observation) -> None:
        self._cur = encode(obs)

    def commit_turn(self) -> np.ndarray:
        self._frames.append(self._cur)
        return self._cur

    def frame(self) -> np.ndarray:
        return self._cur

    def tensor(self) -> np.ndarray:
        return np.concatenate(list(self._frames)[1:] + [self._cur], axis=0)
