"""The network-driven Fog of War player: one MOVE step per turn, no sensing."""

from __future__ import annotations

from typing import Optional

import chess
import numpy as np
import torch

from ..agent import PolicyMixin
from ..encoding.moves import build_move_index
from ..replay import MOVE
from .encoding import FowObservationEncoder
from .rules import Observation


class FowPlayer(PolicyMixin):
    def __init__(self, net, device: torch.device, history: int = 8, sample: bool = True,
                 sample_threshold: float = 0.0):
        self._init_policy(net, device, FowObservationEncoder(history=history), sample,
                          sample_threshold)
        self.color = chess.WHITE

    def start(self, color: chess.Color) -> None:
        self.color = color
        self.encoder.reset()
        self._reset_policy()

    def watch(self, obs: Observation) -> None:
        """A turn whose move is already decided: history for later, not a Step."""
        self.encoder.observe(obs)
        if self._is_temporal:
            self._forward()  # only to advance the state
        self._commit()

    def choose_move(self, obs: Observation) -> chess.Move:
        self.encoder.observe(obs)
        _, _, logits = self._forward()
        index_to_move = build_move_index(list(obs.moves))
        legal = np.asarray(sorted(index_to_move), dtype=np.int64)
        action, logp = self._sample_from(logits, legal)
        self._record(MOVE, legal, action, logp)
        self._commit()
        return index_to_move[action]

    def _commit(self) -> None:
        self.trajectory.frames.append(self.encoder.commit_turn().astype(np.uint8))

    def finish(self, winner: Optional[chess.Color]) -> None:
        self.trajectory.z = 0.0 if winner is None else (
            1.0 if winner == self.color else -1.0)
