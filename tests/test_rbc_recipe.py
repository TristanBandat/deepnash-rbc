"""The recipe of Fog of War in RBC, where a turn is two decisions: a sense and a move."""

from __future__ import annotations

import chess
import numpy as np
import pytest
import torch

from deepnash_rbc import selfplay
from deepnash_rbc.agent import RNaDPlayer
from deepnash_rbc.config import Config, EncodingConfig, NetworkConfig, TrainConfig, apply_variant
from deepnash_rbc.network import make_net
from deepnash_rbc.replay import MOVE, SENSE
from deepnash_rbc.rnad.trainer import RNaDLearner
from deepnash_rbc.selfplay import collect, play_one_game

CPU = torch.device("cpu")
WEIGHTS = (0.1, 0.2, 0.2, 0.3, 0.4)


def recipe(arch="xlstm", **rnad) -> Config:
    cfg = Config(
        encoding=EncodingConfig(history=1),
        network=NetworkConfig(arch=arch, token="square", channels=16, enc_blocks=1,
                              value_hidden=16, square_dim=16, mixer_layers=2, xlstm_slstm_at=(1,),
                              xlstm_step="recurrent", aligned_moves=True, own_view=True),
        train=TrainConfig(device="cpu"))
    for k, v in dict(q_critic=True, q_correction=1.0, c_clip=0.3, material=WEIGHTS, **rnad).items():
        setattr(cfg.rnad, k, v)
    return apply_variant(cfg)


def games(cfg, n):
    torch.manual_seed(0)
    return collect(make_net(cfg.encoding, cfg.network), CPU, cfg, n)


class Scripted(RNaDPlayer):
    """Plays given moves (None: pass) and always senses around e7 or e2, but records its steps
    as the real player does."""

    script: list = []

    def handle_game_start(self, color, board, opponent_name):
        super().handle_game_start(color, board, opponent_name)
        self.moves = iter(self.script[0 if color else 1::2])

    def choose_sense(self, sense_actions, move_actions, seconds_left):
        super().choose_sense(sense_actions, move_actions, seconds_left)
        return chess.E7 if self.color else chess.E2

    def choose_move(self, move_actions, seconds_left):
        super().choose_move(move_actions, seconds_left)
        move = next(self.moves)
        return move and chess.Move.from_uci(move)


def test_true_boards_of_a_known_game(monkeypatch):
    """White takes a pawn, Black passes, and the bishop takes the king through the open diagonal."""
    Scripted.script = ["e2e4", "d7d5", "e4d5", None, "f1b5", "a7a6", "b5e8"]
    monkeypatch.setattr(selfplay, "RNaDPlayer", Scripted)
    cfg = recipe(critic_truth=True)
    white, black = play_one_game(make_net(cfg.encoding, cfg.network), CPU, cfg)
    assert white.end == "king_capture" and (white.z, black.z) == (1.0, -1.0)
    for traj, turns in ((white, 4), (black, 3)):
        assert [s.head for s in traj] == [SENSE, MOVE] * turns
        assert traj.truth.shape == (2 * turns, 6, 8, 8) and len(traj.material) == 2 * turns
        assert (traj.truth[::2] == traj.truth[1::2]).all()
        assert (traj.material[::2] == traj.material[1::2]).all()
    # pawns ahead at White's and at Black's turns: White took on d5 in its second move
    assert white.material[::2, 0].tolist() == [0, 0, 1, 1]
    assert black.material[::2, 0].tolist() == [0, -1, -1]
    assert not white.material[:, 1:].any() and not black.material[:, 1:].any()
    bishops = black.truth[4, 2]  # before Black's third turn one of them is on b5
    assert bishops.sum() == 2 and bishops[4, 1] == 1
    assert white.truth[2, 0][4, 3] == 1 and white.truth[4, 0][4, 3] == 0  # the pawn on d5


def test_the_truth_agrees_with_what_was_sensed():
    """Every enemy piece a player sensed this turn is on the true board of its move."""
    cfg = recipe("lstm", critic_truth=True)
    trajs = games(cfg, 4)
    learner = RNaDLearner(cfg, make_net(cfg.encoding, cfg.network), CPU)
    col = learner.collate(trajs)
    frames = learner._to_device_seq(col)[0]
    seen, truth = frames[:, 6:12], learner._critic_frames(col, frames)[:, :6]
    assert seen.sum() > 20 and (truth >= seen).all()
    assert truth.sum(dim=(1, 2, 3)).min() >= 1


@pytest.mark.parametrize("arch", ["lstm", "xlstm"])
@pytest.mark.parametrize("budget", [0, 60])
def test_the_full_recipe_learns(arch, budget):
    cfg = recipe(arch, critic_truth=True)
    cfg.train.max_batch_frames = budget
    trajs = games(cfg, 4)
    learner = RNaDLearner(cfg, make_net(cfg.encoding, cfg.network), CPU)
    before = {k: v.clone() for k, v in learner.net.state_dict().items()}
    for _ in range(3):
        assert np.isfinite(list(learner.update(trajs).values())).all()
    after = learner.net.state_dict()
    for head in ("sense_conv.weight", "move_conv.weight"):
        assert not torch.equal(before[head], after[head])
    for head in (learner.critic.sense_conv, learner.critic.move_conv):
        assert head.weight.any()  # starts at zero


def test_rewards_add_up_to_the_result():
    cfg = recipe("lstm")
    trajs = games(cfg, 4)
    learner = RNaDLearner(cfg, make_net(cfg.encoding, cfg.network), CPU)
    rewards = learner._rewards(learner.collate(trajs)).split([len(t) for t in trajs])
    for t, r in zip(trajs, rewards):  # at the start both sides have the same pieces
        assert float(r.sum()) == pytest.approx(t.z, abs=1e-5)
        sense = [i for i, s in enumerate(t) if s.head == SENSE]
        assert not r[sense].any()  # sensing takes nothing, and the move follows at once


@pytest.mark.parametrize("arch,limit", [("xlstm", 6), ("lstm", None)])
def test_games_fit_the_sequence_limit(arch, limit):
    """The recurrent xLSTM plays on beyond network.max_seq, but cannot learn from that."""
    cfg = recipe(arch)
    cfg.network.max_seq = 12
    assert selfplay._rbc_turn_limit(cfg) == limit
    if limit:
        trajs = games(cfg, 3)
        assert max(len(t) for t in trajs) == 12
        long = [t for t in trajs if len(t) == 12 and t.end == "turn_limit"]
        assert long and all(t.z == 0 for t in long)
        learner = RNaDLearner(cfg, make_net(cfg.encoding, cfg.network), CPU)
        assert np.isfinite(learner.update(trajs)["loss"])


def test_old_settings_still_record_nothing_new():
    cfg = apply_variant(Config(network=NetworkConfig(channels=16, blocks=1, value_hidden=16),
                               train=TrainConfig(device="cpu")))
    assert all(t.truth is None and t.material is None for t in games(cfg, 1))
