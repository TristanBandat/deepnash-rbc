"""Plays one RBC game, also from a given opening.

The Fog of War counterpart is fow/play.py. In the opening both players sense as they
like and are told every result, but the moves are already decided.
"""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import chess
from reconchess import GameHistory, LocalGame, Player, WinReason, play_local_game


class _Opening:
    """``player``, whose first moves are given. Everything else it does itself."""

    def __init__(self, player: Player, moves: Sequence[chess.Move]):
        self.player, self.moves = player, list(moves)

    def __getattr__(self, name):
        return getattr(self.player, name)

    def choose_move(self, move_actions, seconds_left):
        if not self.moves:
            return self.player.choose_move(move_actions, seconds_left)
        # not its own choose_move: the attacker would use up the moves of its attack
        watch = getattr(self.player, "watch_move", None)
        if watch is not None:
            watch()
        return self.moves.pop(0)


def play_rbc_game(white: Player, black: Player, seconds: float = 900,
                  opening: Sequence[chess.Move] = (),
                  ) -> Tuple[Optional[chess.Color], Optional[WinReason], GameHistory]:
    """Play to the end: the winner, the reason and the history."""
    if opening:
        white, black = _Opening(white, opening[::2]), _Opening(black, opening[1::2])
    return play_local_game(white, black, game=LocalGame(seconds_per_player=seconds))


def played_moves(history: GameHistory) -> List[chess.Move]:
    """The moves of both sides in order as they happened on the board. A turn without
    one, passed or blocked, is the null move (``0000``)."""
    return [(history.taken_move(t) if history.has_move(t) else None) or chess.Move.null()
            for t in history.turns()]
