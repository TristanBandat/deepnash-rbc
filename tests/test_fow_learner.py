"""Fog of War trajectories through the (variant-agnostic) R-NaD learner."""

from __future__ import annotations

import copy
from dataclasses import asdict

import numpy as np
import pytest
import torch

from deepnash_rbc.checkpoints import checkpoint_variant, ensure_version_config
from deepnash_rbc.cli import config_from_args
from deepnash_rbc.config import Config, EncodingConfig, NetworkConfig, TrainConfig, apply_variant
from deepnash_rbc.encoding.moves import PASS_INDEX
from deepnash_rbc.fow.encoding import FOW_FRAME_CHANNELS
from deepnash_rbc.network import make_net
from deepnash_rbc.play_session import load_net
from deepnash_rbc.replay import MOVE
from deepnash_rbc.rnad.trainer import RNaDLearner
from deepnash_rbc.selfplay import collect

CPU = torch.device("cpu")


def tiny(arch="resnet", full_action=True) -> Config:
    cfg = Config(
        encoding=EncodingConfig(history=4, variant="fow"),
        network=NetworkConfig(arch=arch, channels=16, blocks=1, enc_blocks=1,
                              value_hidden=16, mixer_dim=32),
        train=TrainConfig(device="cpu", fow_max_turns=15),
    )
    cfg.rnad.full_action_neurd = full_action
    return apply_variant(cfg)


def trajectories(cfg, n_games=3):
    torch.manual_seed(0)
    trajs = collect(make_net(cfg.encoding, cfg.network), CPU, cfg, n_games)
    assert len(trajs) == 2 * n_games
    return trajs


def test_self_play_records_one_move_step_per_turn():
    for t in trajectories(tiny()):
        assert len(t) == len(t.frames) > 0
        assert {s.head for s in t} == {MOVE}
        assert [s.turn for s in t] == list(range(len(t)))
        assert all(PASS_INDEX not in s.legal and s.action in s.legal for s in t)
        assert all(np.array_equal(s.obs, f) for s, f in zip(t, t.frames))


def test_outcomes_are_zero_sum():
    trajs = trajectories(tiny(), n_games=6)
    assert all(w.z == -b.z for w, b in zip(trajs[::2], trajs[1::2]))


@pytest.mark.parametrize("full_action", [True, False])
def test_fast_matches_legacy(full_action):
    cfg = tiny(full_action=full_action)
    trajs = trajectories(cfg)
    net = make_net(cfg.encoding, cfg.network)
    out = []
    for fast in (False, True):
        learner = RNaDLearner(cfg, copy.deepcopy(net), CPU, fast=fast)
        out.append((learner.update(trajs), learner.net))
    (legacy, net_l), (fast, net_f) = out
    for k in ("loss", "policy_loss", "value_loss", "entropy"):
        assert legacy[k] == pytest.approx(fast[k], abs=1e-5)
    for p, q in zip(net_l.parameters(), net_f.parameters()):
        assert torch.allclose(p, q, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("arch", ["resnet", "gru", "lstm", "transformer", "xlstm"])
def test_every_architecture_learns_from_fow_games(arch):
    cfg = tiny(arch)
    trajs = trajectories(cfg, n_games=1)
    net = make_net(cfg.encoding, cfg.network)
    before = copy.deepcopy(net.state_dict())
    stats = RNaDLearner(cfg, net, CPU).update(trajs)
    assert np.isfinite(stats["loss"])
    assert any(not torch.equal(before[k], v) for k, v in net.state_dict().items())


def test_learner_rebuilds_the_stack_the_actor_saw():
    from deepnash_rbc.fow.play import play_fow_game
    from deepnash_rbc.fow.player import FowPlayer

    cfg = tiny()
    net = make_net(cfg.encoding, cfg.network).eval()
    seen = {True: [], False: []}

    class Spy(FowPlayer):
        def _forward(self):
            seen[self.color].append(self.encoder.tensor())
            return super()._forward()

    players = [Spy(net, CPU, history=cfg.encoding.history) for _ in range(2)]
    play_fow_game(*players, max_turns=10)
    learner = RNaDLearner(cfg, net, CPU)
    obs = learner._to_device(learner.collate([p.trajectory for p in players]))[0]
    assert np.array_equal(obs.numpy(), np.stack(seen[True] + seen[False]))


def test_checkpoint_keeps_the_variant(tmp_path):
    cfg = tiny("gru")
    net = make_net(cfg.encoding, cfg.network)
    path = tmp_path / "c.pt"
    torch.save({"net": net.state_dict(), "net_cfg": asdict(cfg.network),
                "enc_cfg": asdict(cfg.encoding)}, path)
    _, enc = load_net(str(path), CPU)
    assert (enc.variant, enc.frame_channels) == ("fow", FOW_FRAME_CHANNELS)

    ensure_version_config(str(tmp_path), cfg, version="9.0.0")
    assert checkpoint_variant(tmp_path / "v9.0.0" / "x.pt") == "fow"
    assert checkpoint_variant(path) == "rbc"  # no manifest: predates variants
    with pytest.raises(RuntimeError, match="variant"):
        rbc = copy.deepcopy(cfg)
        rbc.encoding.variant = "rbc"
        ensure_version_config(str(tmp_path), apply_variant(rbc), version="9.0.0")


def test_variant_flag_sets_dependent_fields():
    assert config_from_args([]).encoding.frame_channels == 19
    for argv in (["--variant", "fow"], ["--set", "encoding.variant=fow"]):
        cfg = config_from_args(argv)
        assert cfg.encoding.frame_channels == FOW_FRAME_CHANNELS
        assert "trout" not in cfg.train.eval_opponents
    with pytest.raises(ValueError, match="max_seq"):
        config_from_args(["--variant", "fow", "--arch", "transformer",
                          "--set", "train.fow_max_turns=600"])
    with pytest.raises(ValueError, match="variant"):
        config_from_args(["--set", "encoding.variant=nope"])
