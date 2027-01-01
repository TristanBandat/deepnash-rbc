"""RBC games from a given opening: the moves are fixed, the sensing is not."""

from __future__ import annotations

from pathlib import Path

import chess
import pytest
import torch
from reconchess.bots import attacker_bot
from reconchess.bots.attacker_bot import AttackerBot
from reconchess.bots.random_bot import RandomBot

from deepnash_rbc.agent import RNaDPlayer
from deepnash_rbc.analysis.ladder import TunableTroutBot
from deepnash_rbc.eval import _ensure_stockfish, _make_opponent
from deepnash_rbc.fow.play import load_openings
from deepnash_rbc.rbc_play import play_rbc_game, played_moves

OPENINGS = load_openings(str(Path(__file__).parents[1] / "openings" / "fow_balanced_test.txt"))


class Passes(RandomBot):
    """Counts its senses and results, and passes when it may choose."""

    senses = results = 0

    def choose_sense(self, *args):
        self.senses += 1
        return super().choose_sense(*args)

    def handle_move_result(self, requested, taken, *args):
        self.results += 1

    def choose_move(self, *args):
        return None


def test_every_opening_is_played_as_written():
    for opening in OPENINGS:
        white, black = Passes(), Passes()
        winner, _, history = play_rbc_game(white, black, opening=opening)
        moves = played_moves(history)
        assert tuple(moves[:len(opening)]) == opening
        assert set(moves[len(opening):]) == {chess.Move.null()}
        assert winner is None
        assert white.senses + black.senses == white.results + black.results == len(moves)
        board = chess.Board()
        for move in moves[:len(opening)]:
            board.push(move)
        assert history.truth_board_after_move(history.last_turn()).board_fen() == board.board_fen()


def test_attacker_keeps_its_attack_for_after_the_opening():
    bot = AttackerBot()
    attack = [chess.Move.from_uci(m) for m in ("b1c3", "c3b5", "b5d6", "d6e8")]
    bot.move_sequence = list(attack)
    moves = [chess.Move.from_uci(m) for m in ("a2a3", "a7a6", "h2h3", "h7h6")]
    winner, _, history = play_rbc_game(bot, Passes(), opening=moves)
    assert played_moves(history)[4::2] == attack and winner == chess.WHITE


def test_attacker_does_not_run_out_of_moves_over_many_games():
    for _ in range(30):
        bot = _make_opponent("attacker")
        assert bot.move_sequence in attacker_bot.QUICK_ATTACKS and bot.move_sequence
        winner, _, _ = play_rbc_game(bot, Passes())
        assert winner == chess.WHITE


class CountingNet:
    """Uniform play. The state counts the frames the network has seen."""

    def __init__(self, temporal):
        self.is_temporal = temporal

    def __call__(self, x):
        return torch.zeros(1), torch.zeros(1, 64), torch.zeros(1, 4673)

    def step(self, x, state):
        return (*self(x), (state or 0) + 1)


@pytest.mark.parametrize("temporal", [True, False])
def test_the_network_sees_the_opening(temporal):
    player = RNaDPlayer(CountingNet(temporal), torch.device("cpu"), history=1)
    _, _, history = play_rbc_game(player, Passes(), opening=OPENINGS[0])
    turns = len(list(history.turns(chess.WHITE)))
    assert len(player.trajectory.frames) == turns
    if temporal:  # one frame before sensing and one before moving, every turn
        assert player._state == 2 * turns


def test_trout_knows_its_own_pieces_after_the_opening():
    bot = TunableTroutBot.__new__(TunableTroutBot)  # no engine
    bot.color = bot.board = None
    bot.choose_move = lambda *_: None  # passes
    bot.handle_game_end = lambda *_: None
    # white takes back on c3: trout only senses there and plans no move that turn
    moves = [chess.Move.from_uci(m) for m in
             ("d2d4", "g8f6", "b1c3", "e7e6", "a2a3", "f8b4", "h2h3", "b4c3", "b2c3", "e8g8")]
    boards = []  # after each own move: sensing repairs a wrong one later

    def handle_move_result(*args):
        TunableTroutBot.handle_move_result(bot, *args)
        boards.append(bot.board.copy())

    bot.handle_move_result = handle_move_result
    play_rbc_game(bot, Passes(), opening=moves)
    for i, move in enumerate(moves[::2]):
        assert boards[i].color_at(move.to_square) == chess.WHITE, move


@pytest.mark.skipif(not _ensure_stockfish(), reason="needs Stockfish")
def test_mht_moves_although_it_may_be_mated():
    bot = _make_opponent("mht")
    try:
        mated = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
        fine = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
        bot.mht.boards = [mated, fine]
        moves = list(fine.legal_moves)
        assert bot.choose_move(moves, 900) in moves
        assert mated in bot.mht.boards and len(bot.mht.boards) == 2
    finally:
        bot.engine.quit()
