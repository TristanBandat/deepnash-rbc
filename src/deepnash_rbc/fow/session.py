"""A Fog of War game between a human and a player, one human move at a time.

``state()`` is what a board UI draws, as plain JSON types. While the game runs it is
made from the human's observations only, never from the true board; the whole game is
revealed when it is over.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import chess

from .rules import FowGame, View, visible_mask


def _pieces(board: chess.Board) -> Dict[str, str]:
    return {chess.square_name(sq): p.symbol() for sq, p in board.piece_map().items()}


def _squares(mask: int) -> List[str]:
    return [chess.square_name(sq) for sq in chess.scan_forward(mask)]


class FowSession:
    """``opponent`` implements the player interface of :mod:`deepnash_rbc.fow.play`."""

    def __init__(self, opponent, human_color: chess.Color = chess.WHITE,
                 max_turns: Optional[int] = None):
        self.game = FowGame(max_turns=max_turns)
        self.opponent = opponent
        self.human = human_color
        self.resigned = False
        opponent.start(not human_color)
        self._opponent_moves()

    # -- play ----------------------------------------------------------------
    def is_over(self) -> bool:
        return self.resigned or self.game.is_over()

    @property
    def winner(self) -> Optional[chess.Color]:
        return (not self.human) if self.resigned else self.game.winner

    def move(self, uci: str) -> None:
        """Play the human's move and the opponent's reply."""
        if self.is_over():
            raise ValueError("game is over")
        self.game.push(chess.Move.from_uci(uci))
        self._opponent_moves()

    def resign(self) -> None:
        if not self.is_over():
            self.resigned = True
            self.opponent.finish(self.winner)

    def _opponent_moves(self) -> None:
        if not self.game.is_over() and self.game.turn != self.human:
            self.game.push(self.opponent.choose_move(self.game.observation()))
        if self.game.is_over():
            self.opponent.finish(self.game.winner)

    # -- what the UI draws ---------------------------------------------------
    def state(self) -> dict:
        out = {
            "human": "white" if self.human else "black",
            "over": self.is_over(),
            "turns": self.game.num_turns(),
        }
        if self.is_over():
            winner = self.winner
            out["winner"] = None if winner is None else "white" if winner else "black"
            out["reason"] = "resignation" if self.resigned else self.game.reason
            out["frames"] = self.frames()
            return out
        obs = self.game.observation()
        out["pieces"] = self._seen_pieces(obs.own, obs.now)
        out["visible"] = _squares(obs.now.mask)
        out["moves"] = sorted(m.uci() for m in obs.moves)
        out["last"] = obs.last_move.uci() if obs.last_move else None
        out["lost"] = None if obs.lost_square is None else chess.square_name(obs.lost_square)
        return out

    def _seen_pieces(self, own: Dict[int, int], view: View) -> Dict[str, str]:
        out = {chess.square_name(sq): chess.Piece(t, self.human).symbol()
               for sq, t in own.items()}
        out.update({chess.square_name(sq): chess.Piece(t, not self.human).symbol()
                    for sq, t in view.enemy.items()})
        return out

    def frames(self) -> List[dict]:
        """The finished game: every position with what each side saw of it."""
        if not self.is_over():
            raise ValueError("the game is still running")
        n = self.game.num_turns()
        boards = [self.game.truth_board_before_move(t) for t in range(n)]
        boards.append(self.game.board)
        return [{
            "pieces": _pieces(b),
            "white": _squares(visible_mask(b, chess.WHITE)),
            "black": _squares(visible_mask(b, chess.BLACK)),
            "last": self.game.taken_move(t - 1).uci() if t else None,
        } for t, b in enumerate(boards)]
