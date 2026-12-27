"""Self-play game statistics in the training metrics (metrics.GameStats)."""

from __future__ import annotations

import torch

from deepnash_rbc.config import Config, apply_variant
from deepnash_rbc.metrics import GameStats
from deepnash_rbc.network import make_net
from deepnash_rbc.replay import Trajectory, Step
from deepnash_rbc.selfplay import play_one_game


def _traj(length: int, end: str, z: float, white: bool) -> Trajectory:
    t = Trajectory(z=z, end=end, white=white)
    t.steps = [None] * length  # only len() is read
    return t


def test_summary_of_lengths_endings_and_outcomes():
    stats = GameStats(window=8)
    assert stats.summary() == {}
    # two games: white wins a short one, a long one hits the turn limit
    for traj in (_traj(20, "king_capture", 1.0, True), _traj(19, "king_capture", -1.0, False),
                 _traj(300, "turn_limit", 0.0, True), _traj(300, "turn_limit", 0.0, False)):
        stats.add(traj)
    s = stats.summary()
    assert s["game_len"] == (20 + 19 + 300 + 300) / 4
    assert s["game_len_max"] == 300
    assert s["end_king_capture"] == 0.5 and s["end_turn_limit"] == 0.5
    assert s["white_win"] == 0.5 and s["draw"] == 0.5 and s["black_win"] == 0.0


def test_window_keeps_only_the_latest_games():
    stats = GameStats(window=2)
    stats.add(_traj(300, "turn_limit", 0.0, True))
    stats.add(_traj(300, "turn_limit", 0.0, False))
    stats.add(_traj(10, "king_capture", -1.0, True))
    stats.add(_traj(9, "king_capture", 1.0, False))
    s = stats.summary()
    assert s["game_len"] == 9.5 and "end_turn_limit" not in s
    assert s["black_win"] == 1.0


def test_score_against_a_fixed_opponent():
    stats = GameStats(fixed_opponent=True)
    for z, white in ((1.0, True), (1.0, False), (0.0, True), (-1.0, False)):
        stats.add(_traj(5, "king_capture", z, white))
    assert stats.summary()["win"] == 2.5 / 4
    assert "win" not in GameStats().summary()


def test_fow_self_play_marks_its_trajectories():
    cfg = Config()
    cfg.encoding.variant = "fow"
    cfg.encoding.history = 1
    cfg.network.arch = "lstm"
    cfg.network.channels = 8
    cfg.network.enc_blocks = 1
    cfg.network.mixer_dim = 16
    cfg.train.fow_max_turns = 5  # a random net rarely captures a king in 5 moves
    apply_variant(cfg)
    torch.manual_seed(0)
    net = make_net(cfg.encoding, cfg.network)
    white, black = play_one_game(net, torch.device("cpu"), cfg)
    assert (white.white, black.white) == (True, False)
    assert white.end == black.end and white.end in (
        "king_capture", "no_moves", "repetition", "move_limit", "turn_limit")
    assert len(white) <= 5


def test_old_trajectories_without_marks_still_count():
    stats = GameStats()
    t = Trajectory(z=1.0)
    t.steps = [Step.__new__(Step)] * 3
    stats.add(t)
    s = stats.summary()
    assert s["game_len"] == 3 and "white_win" not in s
