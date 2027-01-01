"""Self-play actors.

An actor plays the current network against itself with reconchess's local arbiter
and returns the two per-player trajectories. The network is shared and queried
under no_grad in eval mode (it is the behavior policy mu).

Default is a sequential loop, which is what the smoke test exercises. For real
single-GPU training, bump TrainConfig.num_actors: `parallel_self_play` spawns
torch.multiprocessing workers, each holding a CPU copy of the latest weights, so
environment stepping (the throughput bottleneck) overlaps the GPU learner. CPU
inference for the small ResNet is cheap relative to the reconchess game logic.
"""

from __future__ import annotations

import random
from typing import List, Optional, Sequence

import chess
import numpy as np
import torch
from reconchess import LocalGame, play_local_game

from .agent import RNaDPlayer
from .config import Config
from .fow.encoding import _mask_plane
from .fow.opponents import make_fow_opponent
from .fow.play import load_openings, play_fow_game, random_opening
from .fow.player import FowPlayer
from .fow.rules import FowGame
from .network import DeepNashNet, make_net
from .replay import Trajectory


def play_one_game(net: DeepNashNet, device: torch.device, cfg: Config) -> List[Trajectory]:
    net.eval()
    if cfg.encoding.variant == "fow":
        return _play_one_fow_game(net, device, cfg)
    history = cfg.encoding.history
    white = RNaDPlayer(net, device, history=history, sample=cfg.train.selfplay_sample)
    black = RNaDPlayer(net, device, history=history, sample=cfg.train.selfplay_sample)
    game = LocalGame(seconds_per_player=cfg.train.seconds_per_player,
                     full_turn_limit=_rbc_turn_limit(cfg))
    try:
        play_local_game(white, black, game=game)
    except Exception as e:  # a bot error forfeits; skip the game's data
        print(f"[selfplay] game aborted: {type(e).__name__}: {e}")
        return []
    reason = game.get_win_reason()
    trajectories = _mark([white.trajectory, black.trajectory],
                         reason.name.lower() if reason is not None else "draw")
    if cfg.rnad.critic_truth or cfg.rnad.material:
        history = game.get_game_history()
        _note_truth(trajectories, [[history.truth_board_before_move(t) for t in history.turns(color)]
                                   for color in (chess.WHITE, chess.BLACK)], cfg)
    return trajectories


def _rbc_turn_limit(cfg: Config) -> Optional[int]:
    """Turns per player before a game is a draw, None for no limit. A turn is two decisions, a
    sense and a move, and these mixers learn from at most ``network.max_seq`` of them. About
    1 in 50,000 games of trained models is longer."""
    return cfg.network.max_seq // 2 if cfg.network.arch in ("transformer", "xlstm") else None


def _play_one_fow_game(net, device: torch.device, cfg: Config) -> List[Trajectory]:
    players = [FowPlayer(net, device, history=cfg.encoding.history,
                         sample=cfg.train.selfplay_sample) for _ in range(2)]
    learners = [0, 1]  # which of white and black are trained on
    if cfg.train.fow_opponent:
        learners = [random.randrange(2)]
        players[1 - learners[0]] = make_fow_opponent(cfg.train.fow_opponent)
    opening = []
    if random.random() < cfg.train.fow_opening_share:
        if cfg.train.fow_opening_file:
            opening = random.choice(load_openings(cfg.train.fow_opening_file))
        else:
            opening = random_opening(random.randint(1, cfg.train.fow_opening_moves))
    try:
        game = play_fow_game(*players, max_turns=cfg.train.fow_max_turns, opening=opening)
    except Exception as e:  # as above: skip the game's data
        print(f"[selfplay] game aborted: {type(e).__name__}: {e}")
        return []
    trajectories = _mark([players[i].trajectory for i in learners], game.reason or "",
                         [i == 0 for i in learners])
    if cfg.network.piece_head:
        _note_losses(trajectories, game, cfg.rnad.piece_moves)
    if cfg.rnad.critic_truth or cfg.rnad.material:
        _note_truth(trajectories, [[game.truth_board_before_move(i) for i in game.turns(t.white)]
                                   for t in trajectories], cfg)
    return trajectories


def _note_truth(trajectories: List[Trajectory], boards: Sequence[List[chess.Board]],
                cfg: Config) -> None:
    """Fill in ``Trajectory.truth`` and ``Trajectory.material`` from ``boards``, per trajectory
    the true board at each turn of its player. In RBC a turn is two steps with the same board,
    the sense and the move. Only the learner's critic and the reward use them, never the policy."""
    for traj, turns in zip(trajectories, boards):
        opening, steps = list(range(traj.context)), [s.turn for s in traj]
        if cfg.rnad.critic_truth:
            traj.truth = np.stack([[_mask_plane(b.pieces_mask(piece, not traj.white))
                                    for piece in chess.PIECE_TYPES] for b in turns])[opening + steps]
        if cfg.rnad.material:
            traj.material = np.array(
                [[len(b.pieces(piece, traj.white)) - len(b.pieces(piece, not traj.white))
                  for piece in chess.PIECE_TYPES[:5]] for b in turns], dtype=np.int8)[steps]


def _note_losses(trajectories: List[Trajectory], game: FowGame, moves: int) -> None:
    """Fill in ``Trajectory.lost``: the pieces each side loses from a decision until
    the player's ``moves``-th next turn, or the end of the game. Read from the true
    boards after the game, so it is a training target and never an input. A promotion
    counts as a lost pawn and a gained (-1 lost) piece."""
    end = game.num_turns()
    boards = [game.truth_board_before_move(i) for i in range(end)] + [game.board]
    count = np.array([[[len(b.pieces(piece, color)) for piece in chess.PIECE_TYPES]
                       for color in (chess.WHITE, chess.BLACK)] for b in boards])
    for traj, color in zip(trajectories, (chess.WHITE, chess.BLACK)):
        now = np.array(game.turns(color)[traj.context:], dtype=np.int64)
        lost = count[now] - count[np.minimum(now + 2 * moves, end)]  # [steps, side, type]
        order = [0, 1] if color == chess.WHITE else [1, 0]           # own side first
        traj.lost = lost[:, order].reshape(-1, 12).astype(np.int8)


def _mark(trajectories: List[Trajectory], end: str,
          whites: Sequence[bool] = (True, False)) -> List[Trajectory]:
    """Note how the game ended and who had white, for the game statistics."""
    for traj, white in zip(trajectories, whites):
        traj.end, traj.white = end, white
    return trajectories


def collect(net: DeepNashNet, device: torch.device, cfg: Config, n_games: int) -> List[Trajectory]:
    out: List[Trajectory] = []
    for _ in range(n_games):
        out.extend(play_one_game(net, device, cfg))
    return out


# --- optional multiprocessing path (single-GPU friendly) --------------------
def parallel_self_play(net: DeepNashNet, cfg: Config, n_games: int) -> List[Trajectory]:
    """Spawn CPU actors holding a snapshot of the weights. Returns trajectories.
    Kept deliberately simple; tune chunking for your core count."""
    import torch.multiprocessing as mp

    state = {k: v.cpu() for k, v in net.state_dict().items()}
    ctx = mp.get_context("spawn")
    per = max(1, n_games // cfg.train.num_actors)
    args = [(state, cfg, per) for _ in range(cfg.train.num_actors)]
    with ctx.Pool(cfg.train.num_actors) as pool:
        chunks = pool.starmap(_worker, args)
    out: List[Trajectory] = []
    for c in chunks:
        out.extend(c)
    return out


def _worker(state, cfg: Config, n_games: int) -> List[Trajectory]:
    # Pin each actor to a single thread: with many actors on a high-core box,
    # letting torch grab intra-op threads per worker causes oversubscription and
    # thrashing (this was the cause of the multi-actor slowdown on a desktop CPU).
    torch.set_num_threads(1)
    device = torch.device("cpu")
    net = make_net(cfg.encoding, cfg.network)
    net.load_state_dict(state)
    net.eval()
    return collect(net, device, cfg, n_games)
