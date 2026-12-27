"""Baselines must play legally, and only from what they are shown."""

from __future__ import annotations

import random

import chess
import pytest

from deepnash_rbc.analysis.engine import resolve_engine_path
from deepnash_rbc.fow.opponents import (
    AttackerPlayer, BeliefBoard, RandomPlayer, StockfishPlayer, best_capture,
    make_fow_opponent,
)
from deepnash_rbc.fow.play import play_fow_game
from deepnash_rbc.fow.rules import FowGame

needs_engine = pytest.mark.skipif(resolve_engine_path() is None, reason="no Stockfish")


def test_attacker_takes_the_king_first():
    game = FowGame(board=chess.Board("4k3/8/8/8/q7/8/8/R3R2K w - - 0 1"))
    assert best_capture(game.observation()) == chess.Move.from_uci("e1e8")


def test_attacker_beats_random():
    random.seed(0)
    wins = sum(play_fow_game(AttackerPlayer(), RandomPlayer(), max_turns=200).winner
               == chess.WHITE for _ in range(20))
    assert wins >= 15


def test_belief_board_tracks_what_was_seen():
    random.seed(0)
    for _ in range(10):
        game = FowGame(max_turns=60)
        belief = BeliefBoard(chess.WHITE)
        while not game.is_over():
            if game.turn == chess.WHITE:
                obs = game.observation()
                belief.update(obs)
                board = belief.board(obs)
                assert board.king(chess.BLACK) is not None
                for sq in chess.scan_forward(obs.now.mask):
                    # exact wherever the player can see
                    assert board.piece_at(sq) == game.board.piece_at(sq)
            game.push(random.choice(game.legal_moves()))


@needs_engine
def test_stockfish_plays_whole_games():
    random.seed(0)
    player = StockfishPlayer(movetime=0.005)
    decisions = 0
    results = []
    for _ in range(4):
        game = play_fow_game(player, RandomPlayer(), max_turns=100)
        decisions += len(game.turns(chess.WHITE))
        results.append(game.winner)
    assert player._engine is None  # released after each game
    assert results.count(chess.WHITE) >= 3
    assert player.random_moves < decisions / 2


def test_unknown_opponent_is_rejected():
    with pytest.raises(ValueError):
        make_fow_opponent("trout")


def test_misty_agrees_on_visibility():
    fow_chess = pytest.importorskip("fow_chess")
    rng = random.Random(0)
    game = FowGame(max_turns=100)
    while not game.is_over():
        obs = game.observation()
        theirs = fow_chess.visible_squares(game.board, game.turn)
        assert int(theirs) == obs.now.mask
        game.push(rng.choice(game.legal_moves()))


@needs_engine
@pytest.mark.parametrize("misty_white", [True, False])
def test_misty_plays_a_whole_game(misty_white):
    pytest.importorskip("fow_chess")
    pytest.importorskip("fow_rust")
    from deepnash_rbc.fow.misty import MistyPlayer

    random.seed(0)
    misty, other = MistyPlayer(seconds_per_move=0.1), RandomPlayer()
    game = play_fow_game(*((misty, other) if misty_white else (other, misty)),
                         max_turns=100)
    assert game.winner == misty_white


@needs_engine
def test_misty_follows_an_opening():
    pytest.importorskip("fow_chess")
    pytest.importorskip("fow_rust")
    from deepnash_rbc.fow.misty import MistyPlayer
    from deepnash_rbc.fow.play import random_opening

    random.seed(1)
    game = play_fow_game(MistyPlayer(seconds_per_move=0.1), RandomPlayer(), max_turns=100,
                         opening=random_opening(2))
    assert game.winner is chess.WHITE
