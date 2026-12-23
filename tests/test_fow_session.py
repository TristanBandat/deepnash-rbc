"""Human against a player in Fog of War: turn order, no leaks, and the review."""

from __future__ import annotations

import json
import random

import chess
import pytest

from deepnash_rbc.fow.opponents import RandomPlayer
from deepnash_rbc.fow.session import FowSession


class Scripted(RandomPlayer):
    def __init__(self, *ucis):
        self.ucis, self.finished = list(ucis), []

    def choose_move(self, obs):
        return chess.Move.from_uci(self.ucis.pop(0))

    def finish(self, winner):
        self.finished.append(winner)


def test_the_opponent_opens_when_the_human_is_black():
    s = FowSession(Scripted("e2e4"), chess.BLACK)
    assert s.game.turn == chess.BLACK
    assert s.state()["turns"] == 1
    assert s.state()["last"] is None  # the opponent's move is not told


@pytest.mark.parametrize("human", chess.COLORS)
def test_a_running_game_never_shows_hidden_pieces(human):
    random.seed(0)
    for _ in range(5):
        s = FowSession(RandomPlayer(), human, max_turns=40)
        while not s.is_over():
            state = s.state()
            json.dumps(state)
            board, visible = s.game.board, set(state["visible"])
            assert "frames" not in state
            assert set(state["pieces"]) <= visible
            for name, symbol in state["pieces"].items():
                assert board.piece_at(chess.parse_square(name)).symbol() == symbol
            own = {chess.square_name(q) for q in chess.scan_forward(board.occupied_co[human])}
            assert own <= set(state["pieces"])
            s.move(random.choice(state["moves"]))


def test_king_capture_ends_and_reveals_the_game():
    bot = Scripted("f7f6", "a7a6")
    s = FowSession(bot)
    for uci in ("e2e4", "d1h5", "h5e8"):
        s.move(uci)
    state = s.state()
    assert (state["winner"], state["reason"]) == ("white", "king_capture")
    assert bot.finished == [chess.WHITE]
    assert len(state["frames"]) == 6
    assert state["frames"][0]["last"] is None and state["frames"][-1]["last"] == "h5e8"
    json.dumps(state)
    with pytest.raises(ValueError):
        s.move("a2a3")


def test_resigning_loses_and_illegal_moves_change_nothing():
    bot = Scripted()
    s = FowSession(bot)
    with pytest.raises(ValueError):
        s.move("e2e5")
    assert s.state()["turns"] == 0
    s.resign()
    s.resign()
    assert s.state()["winner"] == "black" and bot.finished == [chess.BLACK]
