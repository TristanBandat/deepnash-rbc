"""Plays one Fog of War game between two players.

A player implements ``start(color)``, ``choose_move(observation)`` and
``finish(winner)``. It is handed observations only, never the game or its board.
"""

from __future__ import annotations

from typing import Optional

import chess

from .rules import FowGame


def play_fow_game(white, black, max_turns: Optional[int] = None) -> FowGame:
    """Play to the end and return the finished game (``winner``, ``reason``)."""
    game = FowGame(max_turns=max_turns)
    players = {chess.WHITE: white, chess.BLACK: black}
    try:
        for color, player in players.items():
            player.start(color)
        while not game.is_over():
            game.push(players[game.turn].choose_move(game.observation()))
    finally:  # also after an error: engine players release their process here
        for player in players.values():
            player.finish(game.winner)
    return game
