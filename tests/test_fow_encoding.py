"""Fog of War observations: complete for the player, silent about the rest."""

from __future__ import annotations

import random

import chess
import numpy as np

from deepnash_rbc.fow import encoding as enc
from deepnash_rbc.fow.encoding import FowObservationEncoder, encode
from deepnash_rbc.fow.rules import FowGame, view


def play(*ucis):
    game = FowGame()
    for u in ucis:
        game.push(chess.Move.from_uci(u))
    return game


def squares(plane):
    return {int(r) * 8 + int(c) for r, c in zip(*np.nonzero(plane))}


def test_hidden_pieces_do_not_reach_the_frame():
    """Removing an unseen enemy piece must not change anything we encode."""
    rng = random.Random(0)
    checked = 0
    for _ in range(15):
        game = FowGame(max_turns=40)
        while not game.is_over():
            board = game.board
            me = board.turn
            seen = view(board, me)
            frame = encode(FowGame(board=board.copy(stack=False)).observation())
            hidden = board.occupied_co[not me] & ~seen.mask & ~board.kings
            for sq in chess.scan_forward(hidden):
                other = board.copy(stack=False)
                other.remove_piece_at(sq)
                if view(other, me) != seen:
                    continue  # it was blocking a pawn, which the player may notice
                fresh = FowGame(board=other)
                assert np.array_equal(encode(fresh.observation()), frame)
                checked += 1
            game.push(rng.choice(game.legal_moves()))
    assert checked > 1000


def test_frame_contents_after_an_exchange():
    game = play("e2e4", "d7d5", "e4d5", "d8d5", "b1c3", "d5e5")
    f = encode(game.observation())
    assert f.shape == (enc.FOW_FRAME_CHANNELS, 8, 8) and set(np.unique(f)) <= {0.0, 1.0}
    assert squares(f[enc.C_LAST_FROM]) == {chess.B1}
    assert squares(f[enc.C_LAST_TO]) == {chess.C3}
    assert squares(f[enc.C_LOST]) == set()
    # the queen on d5 was visible right after Nc3 and has left since
    assert squares(f[enc.C_ENEMY_AFTER + 4]) == {chess.D5}
    assert chess.D5 not in squares(f[enc.C_ENEMY_NOW + 4])
    assert f[enc.C_COLOR].all() and f[enc.C_CASTLE:enc.C_CASTLE + 2].all()

    f = encode(play("e2e4", "d7d5", "e4d5", "d8d5").observation())
    assert squares(f[enc.C_LOST]) == {chess.D5}
    assert squares(f[enc.C_CAPTURED]) == {chess.D5}


def test_first_frame_has_no_past():
    f = encode(FowGame().observation())
    past = [*range(enc.C_ENEMY_AFTER, enc.C_LAST_TO + 1), enc.C_EN_PASSANT]
    assert not f[past].any()


def test_stack_is_padded_then_ordered():
    e = FowObservationEncoder(history=3)
    game = FowGame()
    first = game.observation()
    e.observe(first)
    assert not e.tensor()[:2 * enc.FOW_FRAME_CHANNELS].any()
    e.commit_turn()
    for u in ("e2e4", "e7e5"):
        game.push(chess.Move.from_uci(u))
    e.observe(game.observation())
    n = enc.FOW_FRAME_CHANNELS
    assert np.array_equal(e.tensor()[n:2 * n], encode(first))
    assert np.array_equal(e.tensor()[2 * n:], encode(game.observation()))
    e.reset()
    assert not e.tensor().any()
