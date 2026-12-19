"""Fog of War rules: what may be played, what is seen, and how games end."""

from __future__ import annotations

import random

import chess
import pytest

from deepnash_rbc.fow import rules
from deepnash_rbc.fow.rules import FowGame, legal_moves, visible_mask


def mv(*ucis):
    return [chess.Move.from_uci(u) for u in ucis]


def play(*ucis, **kw):
    game = FowGame(**kw)
    for m in mv(*ucis):
        game.push(m)
    return game


def sees(board, color, square):
    return bool(visible_mask(board, color) & chess.BB_SQUARES[chess.parse_square(square)])


@pytest.mark.parametrize("fen", [
    "4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1",        # free
    "4k3/4r3/8/8/8/8/8/R3K2R w KQ - 0 1",      # out of check
    "3rkr2/8/8/8/8/8/8/R3K2R w KQ - 0 1",      # through check
    "2r1k1r1/8/8/8/8/8/8/R3K2R w KQ - 0 1",    # into check
])
def test_castling_ignores_attacks(fen):
    game = FowGame(board=chess.Board(fen))
    assert set(mv("e1g1", "e1c1")) <= set(game.legal_moves())
    game.push(chess.Move.from_uci("e1g1"))
    assert game.board.piece_at(chess.F1) == chess.Piece.from_symbol("R")
    assert game.board.piece_at(chess.G1) == chess.Piece.from_symbol("K")


@pytest.mark.parametrize("fen", [
    "4k3/8/8/8/8/8/8/R3K2R w - - 0 1",         # no rights
    "4k3/8/8/8/8/8/8/RN2KB1R w KQ - 0 1",      # blocked
])
def test_castling_still_needs_rights_and_an_empty_path(fen):
    assert not set(mv("e1g1", "e1c1")) & set(legal_moves(chess.Board(fen)))


def test_no_duplicate_moves_and_no_pass():
    moves = legal_moves(chess.Board("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1"))
    assert len(moves) == len(set(moves)) and chess.Move.null() not in moves


def test_king_may_be_left_in_check_and_capturing_it_wins():
    game = play("e2e4", "f7f6", "d1h5", "a7a6", "h5e8")
    assert (game.winner, game.reason) == (chess.WHITE, rules.KING_CAPTURE)
    with pytest.raises(ValueError):
        game.push(chess.Move.from_uci("a6a5"))


def test_piece_blocking_a_pawn_is_hidden():
    board = chess.Board("4k3/8/8/8/4n3/4P3/8/4K3 w - - 0 1")
    assert not sees(board, chess.WHITE, "e4")
    assert not sees(board, chess.WHITE, "d4")  # empty pawn diagonal
    board.set_piece_at(chess.D4, chess.Piece.from_symbol("p"))
    assert sees(board, chess.WHITE, "d4")


def test_en_passant_shows_pawn_and_square_for_one_turn():
    game = play("e2e4", "a7a6", "e4e5", "d7d5")
    obs = game.observation()
    assert obs.ep_square == chess.D6
    assert obs.now.enemy[chess.D5] == chess.PAWN
    assert sees(game.board, chess.WHITE, "d6")
    game.push(chess.Move.from_uci("a2a3"))
    game.push(chess.Move.from_uci("a6a5"))
    later = game.observation()
    assert later.ep_square is None and chess.D5 not in later.now.enemy


def test_en_passant_capture_is_reported_on_the_pawns_square():
    game = play("e2e4", "a7a6", "e4e5", "d7d5", "e5d6")
    assert game.observation().lost_square == chess.D5
    game.push(chess.Move.from_uci("a6a5"))
    obs = game.observation()
    assert obs.last_capture == chess.D5 and obs.last_move == chess.Move.from_uci("e5d6")


def test_useless_en_passant_square_is_not_revealed():
    assert play("e2e4").observation().ep_square is None


def test_threefold_repetition_is_an_automatic_draw():
    cycle = ("g1f3", "g8f6", "f3g1", "f6g8")
    assert not play(*cycle, *cycle[:3]).is_over()
    game = play(*cycle, *cycle)
    assert (game.winner, game.reason) == (None, rules.REPETITION)


def test_fifty_moves_is_an_automatic_draw():
    game = FowGame(board=chess.Board("4k3/8/8/8/8/8/8/R3K3 w - - 99 80"))
    game.push(chess.Move.from_uci("a1a2"))
    assert (game.winner, game.reason) == (None, rules.MOVE_LIMIT)


def test_bare_kings_play_on():
    assert not FowGame(board=chess.Board("4k3/8/8/8/8/8/8/4K3 w - - 0 1")).is_over()


def test_side_without_a_move_loses():
    locked = "nn1nk2n/ppppp1pp/pp1p1p1p/p1p1p1p1/p1P1p2p/P1Pp1p1P/PBpPpPpP/KNB2n1n w - - 0 1"
    game = FowGame(board=chess.Board(locked))
    assert game.legal_moves() == []
    assert (game.winner, game.reason) == (chess.BLACK, rules.NO_MOVES)


def test_turn_limit_is_a_draw():
    game = play("a2a3", "a7a6", max_turns=1)
    assert (game.winner, game.reason) == (None, rules.TURN_LIMIT)


def slow_visible(board, color):
    """Straight from the rule text, by walking rays instead of generating moves."""
    out = {s for s, p in board.piece_map().items() if p.color == color}
    straight = [(0, 1), (0, -1), (1, 0), (-1, 0)]
    diagonal = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
    jumps = [(1, 2), (2, 1), (-1, 2), (-2, 1), (1, -2), (2, -1), (-1, -2), (-2, -1)]
    walk = {chess.ROOK: (straight, 8), chess.BISHOP: (diagonal, 8),
            chess.QUEEN: (straight + diagonal, 8), chess.KING: (straight + diagonal, 1),
            chess.KNIGHT: (jumps, 1)}

    def at(f, r):
        return chess.square(f, r) if 0 <= f < 8 and 0 <= r < 8 else None

    for s, p in board.piece_map().items():
        if p.color != color:
            continue
        f, r = chess.square_file(s), chess.square_rank(s)
        if p.piece_type == chess.PAWN:
            up = 1 if color else -1
            if at(f, r + up) is not None and not board.piece_at(at(f, r + up)):
                out.add(at(f, r + up))
                if r == (1 if color else 6) and not board.piece_at(at(f, r + 2 * up)):
                    out.add(at(f, r + 2 * up))
            for df in (-1, 1):
                t = at(f + df, r + up)
                if t is None:
                    continue
                q = board.piece_at(t)
                if q and q.color != color:
                    out.add(t)
                elif t == board.ep_square and r == (4 if color else 3):
                    out |= {t, at(f + df, r)}
            continue
        steps, reach = walk[p.piece_type]
        for df, dr in steps:
            for n in range(1, reach + 1):
                t = at(f + n * df, r + n * dr)
                if t is None:
                    break
                q = board.piece_at(t)
                if not q or q.color != color:
                    out.add(t)
                if q:
                    break
    return out


def test_visibility_matches_an_independent_implementation():
    rng = random.Random(0)
    positions = 0
    for _ in range(25):
        game = FowGame(max_turns=100)
        while not game.is_over():
            fen = game.board.fen()
            for color in chess.COLORS:
                assert set(chess.scan_forward(visible_mask(game.board, color))) \
                    == slow_visible(game.board, color), fen
            assert game.board.fen() == fen  # looking changes nothing
            game.push(rng.choice(game.legal_moves()))
            positions += 1
    assert positions > 1000


def test_history_replays_the_game():
    game = play("e2e4", "e7e5", "g1f3")
    assert game.num_turns() == 3
    assert game.turns(chess.WHITE) == [0, 2] and game.turns(chess.BLACK) == [1]
    assert game.truth_board_before_move(2).fen() == play("e2e4", "e7e5").board.fen()
    assert game.taken_move(2) == game.requested_move(2) == chess.Move.from_uci("g1f3")
