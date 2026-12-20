"""Plays one Fog of War game between two players.

A player implements ``start(color)``, ``choose_move(observation)`` and
``finish(winner)``. It is handed observations only, never the game or its board.
In a game with an ``opening``, ``watch(observation)`` replaces ``choose_move`` for
the moves that are already decided.
"""

from __future__ import annotations

import random
from functools import lru_cache
from typing import List, Optional, Sequence, Tuple

import chess

from .rules import FowGame


def random_opening(moves_per_player: int) -> List[chess.Move]:
    """Uniformly random moves for both sides that do not end the game."""
    while True:
        game = FowGame()
        for _ in range(2 * moves_per_player):
            game.push(random.choice(game.legal_moves()))
            if game.is_over():
                break
        else:
            return list(game.board.move_stack)


@lru_cache(maxsize=1)
def load_openings(path: str) -> Tuple[Tuple[chess.Move, ...], ...]:
    """The openings in ``path``: one per line, UCI moves separated by spaces."""
    with open(path) as f:
        openings = tuple(tuple(map(chess.Move.from_uci, line.split()))
                         for line in f if line.strip())
    if not openings:
        raise ValueError(f"no openings in {path}")
    return openings


def play_fow_game(white, black, max_turns: Optional[int] = None,
                  opening: Sequence[chess.Move] = ()) -> FowGame:
    """Play to the end and return the finished game (``winner``, ``reason``)."""
    game = FowGame(max_turns=max_turns)
    players = {chess.WHITE: white, chess.BLACK: black}
    try:
        for color, player in players.items():
            player.start(color)
        for move in opening:
            players[game.turn].watch(game.observation())
            game.push(move)
        while not game.is_over():
            game.push(players[game.turn].choose_move(game.observation()))
    finally:  # also after an error: engine players release their process here
        for player in players.values():
            player.finish(game.winner)
    return game
