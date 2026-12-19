"""Arbiter for Fog of War chess, following Chess.com's rules.

Differences from standard chess: a player sees only their own squares and the
squares their pieces can move to, there is no check, and capturing the king wins.
Castling out of, through and into check is therefore allowed, which python-chess's
pseudo-legal generator does not offer, so castles are generated here.

Two rules are not spelled out on Chess.com's own pages and follow the appendix of
the Obscuro paper (arXiv 2506.01242) instead: the automatic draws and the loss for
a side without a move. They are the constants below.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import chess

REPETITION_DRAW = 3             # occurrences of a position; automatic
HALFMOVE_DRAW = 100             # plies without capture or pawn move; automatic
NO_MOVE_LOSES = True            # side to move without a move loses (else: draw)

KING_CAPTURE = "king_capture"
NO_MOVES = "no_moves"
REPETITION = "repetition"
MOVE_LIMIT = "move_limit"
TURN_LIMIT = "turn_limit"

# (king from, king to, rook square, squares that must be empty)
_CASTLES = {
    chess.WHITE: (
        (chess.E1, chess.G1, chess.H1, chess.BB_F1 | chess.BB_G1),
        (chess.E1, chess.C1, chess.A1, chess.BB_B1 | chess.BB_C1 | chess.BB_D1),
    ),
    chess.BLACK: (
        (chess.E8, chess.G8, chess.H8, chess.BB_F8 | chess.BB_G8),
        (chess.E8, chess.C8, chess.A8, chess.BB_B8 | chess.BB_C8 | chess.BB_D8),
    ),
}


def castling_moves(board: chess.Board) -> List[chess.Move]:
    """Castles for the side to move, ignoring attacked squares."""
    out = []
    for king, to, rook, path in _CASTLES[board.turn]:
        if (board.castling_rights & chess.BB_SQUARES[rook]
                and board.king(board.turn) == king
                and not board.occupied & path):
            out.append(chess.Move(king, to))
    return out


def legal_moves(board: chess.Board) -> List[chess.Move]:
    """Every move the side to move may play. The player always knows this set."""
    moves = [m for m in board.generate_pseudo_legal_moves() if not board.is_castling(m)]
    return moves + castling_moves(board)


def visible_mask(board: chess.Board, color: chess.Color) -> int:
    """Bitboard of the squares ``color`` sees, whoever is to move.

    Castles add nothing: the rook already reaches every square they cross.
    """
    mask = board.occupied_co[color]
    turn = board.turn
    board.turn = color
    try:
        for m in board.generate_pseudo_legal_moves():
            mask |= chess.BB_SQUARES[m.to_square]
            if m.to_square == board.ep_square and board.is_en_passant(m):
                mask |= chess.BB_SQUARES[_ep_pawn(m)]
    finally:
        board.turn = turn
    return mask


def _ep_pawn(move: chess.Move) -> chess.Square:
    return chess.square(chess.square_file(move.to_square),
                        chess.square_rank(move.from_square))


def capture_square(board: chess.Board, move: chess.Move) -> Optional[chess.Square]:
    """Square of the piece ``move`` captures, or None."""
    if board.is_en_passant(move):
        return _ep_pawn(move)
    if board.occupied_co[not board.turn] & chess.BB_SQUARES[move.to_square]:
        return move.to_square
    return None


@dataclass(frozen=True)
class View:
    """What one player sees of the board at one moment."""

    mask: int                                  # visible squares, own ones included
    enemy: Dict[chess.Square, chess.PieceType]  # visible enemy pieces


@dataclass(frozen=True)
class Observation:
    """Everything a player is told when it is their turn. Never the true board."""

    color: chess.Color
    own: Dict[chess.Square, chess.PieceType]
    now: View
    after_move: Optional[View]                 # right after our own last move
    moves: Tuple[chess.Move, ...]
    castling: Tuple[bool, bool]                # own (kingside, queenside) rights
    ep_square: Optional[chess.Square]          # set only if we can capture there
    lost_square: Optional[chess.Square]        # our piece the opponent just took
    last_move: Optional[chess.Move]            # our own last move
    last_piece: Optional[chess.PieceType]      # the piece that made it
    last_capture: Optional[chess.Square]       # enemy piece that move captured


def view(board: chess.Board, color: chess.Color) -> View:
    mask = visible_mask(board, color)
    enemy = {sq: board.piece_type_at(sq)
             for sq in chess.scan_forward(mask & board.occupied_co[not color])}
    return View(mask, enemy)


@dataclass
class _Memory:
    """Per-player facts carried from their last move to their next decision."""

    after_move: Optional[View] = None
    last_move: Optional[chess.Move] = None
    last_piece: Optional[chess.PieceType] = None
    last_capture: Optional[chess.Square] = None
    lost_square: Optional[chess.Square] = None


@dataclass
class FowGame:
    """One game. ``max_turns`` (moves per player) ends overlong games as draws."""

    max_turns: Optional[int] = None
    board: chess.Board = field(default_factory=chess.Board)

    def __post_init__(self):
        self._start = self.board.copy()
        self._plies = 0
        self._memory = {chess.WHITE: _Memory(), chess.BLACK: _Memory()}
        self._seen: Counter = Counter()
        self._truth: Optional[List[chess.Board]] = None
        self.winner: Optional[chess.Color] = None
        self.reason: Optional[str] = None
        self._moves = legal_moves(self.board)
        self._seen[self._position_key()] += 1
        self._check_end()

    # -- play ----------------------------------------------------------------
    @property
    def turn(self) -> chess.Color:
        return self.board.turn

    def is_over(self) -> bool:
        return self.reason is not None

    def legal_moves(self) -> List[chess.Move]:
        return list(self._moves)

    def observation(self) -> Observation:
        """The observation of the side to move."""
        b, c = self.board, self.board.turn
        mem = self._memory[c]
        own = {sq: b.piece_type_at(sq) for sq in chess.scan_forward(b.occupied_co[c])}
        rooks = [rook for _, _, rook, _ in _CASTLES[c]]
        ep = b.ep_square
        if ep is not None and not any(
                m.to_square == ep and b.is_en_passant(m) for m in self._moves):
            ep = None  # python-chess also sets it when nobody can capture
        return Observation(
            color=c, own=own, now=view(b, c), after_move=mem.after_move,
            moves=tuple(self._moves),
            castling=tuple(bool(b.castling_rights & chess.BB_SQUARES[r]) for r in rooks),
            ep_square=ep, lost_square=mem.lost_square,
            last_move=mem.last_move, last_piece=mem.last_piece,
            last_capture=mem.last_capture,
        )

    def push(self, move: chess.Move) -> None:
        if self.is_over():
            raise ValueError("game is over")
        if move not in self._moves:
            raise ValueError(f"illegal move {move} in {self.board.fen()}")
        mover = self.board.turn
        captured = capture_square(self.board, move)
        piece = self.board.piece_type_at(move.from_square)
        self.board.push(move)
        self._plies += 1
        self._truth = None

        self._memory[mover] = _Memory(view(self.board, mover), move, piece, captured)
        self._memory[not mover].lost_square = captured

        if self.board.halfmove_clock == 0:
            self._seen.clear()  # earlier positions can no longer recur
        self._seen[self._position_key()] += 1
        self._moves = legal_moves(self.board)
        self._check_end()

    def _position_key(self):
        b = self.board
        ep = b.ep_square if b.ep_square is not None and b.has_pseudo_legal_en_passant() else None
        return (b.pawns, b.knights, b.bishops, b.rooks, b.queens, b.kings,
                b.occupied_co[chess.WHITE], b.turn, b.castling_rights, ep)

    def _check_end(self) -> None:
        b = self.board
        for color in chess.COLORS:
            if b.king(color) is None:
                self.winner, self.reason = not color, KING_CAPTURE
                return
        if not self._moves:
            self.winner = (not b.turn) if NO_MOVE_LOSES else None
            self.reason = NO_MOVES
        elif self._seen[self._position_key()] >= REPETITION_DRAW:
            self.reason = REPETITION
        elif b.halfmove_clock >= HALFMOVE_DRAW:
            self.reason = MOVE_LIMIT
        elif self.max_turns is not None and self._plies >= 2 * self.max_turns:
            self.reason = TURN_LIMIT

    # -- history, as read by analysis.move_quality.analyze_game ---------------
    def num_turns(self) -> int:
        """Plies played, matching reconchess's GameHistory.num_turns."""
        return self._plies

    def turns(self, color: chess.Color) -> List[int]:
        first = 0 if self._start.turn == color else 1
        return list(range(first, self._plies, 2))

    def has_move(self, turn: int) -> bool:
        return 0 <= turn < self._plies

    def truth_board_before_move(self, turn: int) -> chess.Board:
        if self._truth is None:
            b, self._truth = self._start.copy(), []
            for m in self.board.move_stack[-self._plies:] if self._plies else []:
                self._truth.append(b.copy(stack=False))
                b.push(m)
        return self._truth[turn].copy()

    def taken_move(self, turn: int) -> chess.Move:
        return self.board.move_stack[len(self.board.move_stack) - self._plies + turn]

    requested_move = taken_move  # every move in this game is played as requested
