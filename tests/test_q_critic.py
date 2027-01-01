"""rnad.q_critic: a second network scores every legal move for the policy update."""

from __future__ import annotations

import copy
import random

import chess
import numpy as np
import pytest
import torch

from deepnash_rbc.config import Config, EncodingConfig, NetworkConfig, TrainConfig, apply_variant
from deepnash_rbc.fow.rules import FowGame
from deepnash_rbc.network import make_net
from deepnash_rbc.replay import MOVE, Step, Trajectory
from deepnash_rbc.rnad.trainer import RNaDLearner
from deepnash_rbc.selfplay import _mark, _note_truth, collect

CPU = torch.device("cpu")


def tiny(arch="resnet", variant="fow", **rnad) -> Config:
    cfg = Config(
        encoding=EncodingConfig(history=4, variant=variant),
        network=NetworkConfig(arch=arch, channels=16, blocks=1, enc_blocks=1,
                              value_hidden=16, mixer_dim=32, square_dim=16),
        train=TrainConfig(device="cpu", fow_max_turns=15),
    )
    cfg.rnad.q_critic = True
    for k, v in rnad.items():
        setattr(cfg.rnad, k, v)
    return apply_variant(cfg)


def games(cfg, n=2):
    torch.manual_seed(0)
    return collect(make_net(cfg.encoding, cfg.network), CPU, cfg, n)


@pytest.mark.parametrize("arch", ["resnet", "lstm", "xlstm"])
@pytest.mark.parametrize("correction", [0.0, 1.0])
def test_both_networks_learn(arch, correction):
    cfg = tiny(arch, q_correction=correction)
    learner = RNaDLearner(cfg, make_net(cfg.encoding, cfg.network), CPU)
    before = copy.deepcopy((learner.net.state_dict(), learner.critic.state_dict()))
    trajs = games(cfg)
    for _ in range(2):  # the first step starts from scores of zero
        out = learner.update(trajs)
    assert np.isfinite(list(out.values())).all() and "q_explained" in out
    for old, net in zip(before, (learner.net, learner.critic)):
        assert any(not torch.equal(old[k], v) for k, v in net.state_dict().items())
    # the policy net's value head gets no gradient
    assert all(torch.equal(before[0][f"value_fc.{k}"], v)
               for k, v in learner.net.value_fc.state_dict().items())


def test_a_split_batch_gives_the_same_step():
    cfg = tiny("lstm", q_correction=1.0)
    trajs, net = games(cfg, 3), make_net(cfg.encoding, cfg.network)
    learners = []
    for budget in (0, 40):
        c = copy.deepcopy(cfg)
        c.train.max_batch_frames = budget
        learners.append(RNaDLearner(c, copy.deepcopy(net), CPU))
    for x, y in zip(*(l.update(trajs).items() for l in learners)):
        assert x[1] == pytest.approx(y[1], abs=1e-4)
    for a, b in ((l.net, m.net) for l, m in [learners]):
        for p, q in zip(a.parameters(), b.parameters()):
            assert torch.allclose(p, q, atol=1e-4)


def one_step_games(cfg, probs, good, n=64):
    """Games of one decision between a few moves, of which one wins. All at the same position,
    which BatchNorm would normalize away, so these tests use a sequence network."""
    rng, legal = np.random.default_rng(0), np.array([3, 40, 500, 1200, 4000])
    obs = rng.integers(0, 2, (cfg.encoding.frame_channels, 8, 8), dtype=np.uint8)
    out = []
    for _ in range(n):
        i = rng.choice(len(legal), p=probs)
        t = Trajectory(z=1.0 if i == good else -1.0)
        t.add(Step(obs, MOVE, legal, int(legal[i]), float(np.log(probs[i])), 0))
        t.frames.append(obs)
        out.append(t)
    return out, legal


def policy(learner, net, trajs, legal):
    net.eval()
    frames, layout, *_ = learner._to_device_seq(learner.collate(trajs[:1]))
    with torch.no_grad():
        return net(frames, layout=layout)[2][0, legal].log_softmax(0)


def test_learns_a_winning_move_that_is_rarely_played():
    cfg = tiny("lstm", lr=1e-3, eta=0.0)
    trajs, legal = one_step_games(cfg, [0.3, 0.3, 0.2, 0.15, 0.05], good=4)
    learner = RNaDLearner(cfg, make_net(cfg.encoding, cfg.network), CPU)
    for _ in range(150):
        out = learner.update(trajs)
    p = policy(learner, learner.net, trajs, legal).exp()
    assert out["q_explained"] > 0.5
    assert int(p.argmax()) == 4 and p[4] > 0.6


def test_the_penalty_pulls_towards_the_old_policy():
    """With equal results for all moves only the penalty is left: the policy goes back."""
    cfg = tiny("lstm", lr=1e-3, eta=1.0, iteration_steps=10 ** 6)
    trajs, legal = one_step_games(cfg, [0.2] * 5, good=-1)
    learner = RNaDLearner(cfg, make_net(cfg.encoding, cfg.network), CPU)
    def distance():
        now, old = (policy(learner, x, trajs, legal) for x in (learner.net, learner.reg_net))
        return float((now - old).abs().max())

    with torch.no_grad():
        learner.net.move_conv.bias.add_(torch.randn_like(learner.net.move_conv.bias))
    away = distance()
    for _ in range(300):
        learner.update(trajs)
    assert distance() < 0.3 * away


def test_checkpoint_keeps_the_critic(tmp_path):
    from deepnash_rbc.async_train import load_resume

    cfg = tiny()
    a, b = (RNaDLearner(cfg, make_net(cfg.encoding, cfg.network), CPU) for _ in range(2))
    a.update(games(cfg))
    state = {"net": a.net.state_dict(), "opt": a.opt.state_dict(), "step": 1,
             "reg_net": a.reg_net.state_dict()}
    torch.save(state, tmp_path / "old.pt")  # from a run without a critic: a copy of the net
    load_resume(str(tmp_path / "old.pt"), b, CPU)
    assert torch.equal(b.critic.stem[0].weight, a.net.stem[0].weight)
    assert not b.critic.move_conv.weight.any()
    torch.save(state | {"critic": a.critic.state_dict(),
                        "critic_opt": a.critic_opt.state_dict()}, tmp_path / "new.pt")
    load_resume(str(tmp_path / "new.pt"), b, CPU)
    assert all(torch.equal(v, b.critic.state_dict()[k])
               for k, v in a.critic.state_dict().items())


def test_unsupported_settings_are_refused():
    cfg = tiny(neurd_center=True)
    with pytest.raises(ValueError):
        RNaDLearner(cfg, make_net(cfg.encoding, cfg.network), CPU)


WEIGHTS = (0.1, 0.2, 0.2, 0.3, 0.4)


def test_true_boards_of_both_sides():
    """White takes a pawn, Black sees neither the bishop nor what it attacks."""
    game = FowGame()
    for move in ("e2e4", "d7d5", "e4d5", "g7g6", "f1b5"):
        game.push(chess.Move.from_uci(move))
    cfg = tiny("lstm", critic_truth=True, material=WEIGHTS)
    trajs = _mark([Trajectory(steps=[Step(None, MOVE, None, 0, 0.0, t) for t in range(n)])
                   for n in (3, 2)], "")
    _note_truth(trajs, game, cfg)
    white, black = trajs
    assert white.truth.shape == (3, 6, 8, 8) and black.truth.shape == (2, 6, 8, 8)
    assert white.material[:, 0].tolist() == [0, 0, 1] and black.material[:, 0].tolist() == [0, -1]
    assert not white.material[:, 1:].any() and not black.material[:, 1:].any()
    pawns = black.truth[1, 0]  # the enemy pawns before Black's second move
    assert pawns.sum() == 8 and pawns[4, 3] == 1 and pawns[1, 4] == 0  # d5, no longer e2
    assert white.truth[2].sum() == 15  # one pawn is gone


@pytest.mark.parametrize("arch", ["lstm", "xlstm"])
@pytest.mark.parametrize("budget", [0, 30])
def test_critic_with_the_true_board_learns(arch, budget):
    cfg = tiny(arch, critic_truth=True, material=WEIGHTS, q_correction=1.0, c_clip=0.3)
    cfg.network.token = "square"
    cfg.network.xlstm_step = "recurrent"
    cfg.train.fow_opening_share, cfg.train.max_batch_frames = 0.5, budget
    random.seed(0)
    trajs = games(cfg, 4)
    assert any(t.context for t in trajs)
    torch.manual_seed(1)
    learner = RNaDLearner(cfg, make_net(cfg.encoding, cfg.network), CPU)
    f = cfg.encoding.frame_channels
    first = learner.critic.stem[0].weight.clone()
    assert learner.net.stem[0].weight.shape[1] == f and first.shape[1] == f + 6
    assert not first[:, :6].any()
    for _ in range(3):
        assert np.isfinite(list(learner.update(trajs).values())).all()
    assert learner.critic.stem[0].weight[:, :6].any()


def test_the_wider_critic_starts_as_the_plain_one():
    cfg = tiny("lstm", critic_truth=True)
    cfg.train.fow_opening_share = 0.5
    random.seed(0)
    trajs = games(cfg, 3)
    torch.manual_seed(1)
    net = make_net(cfg.encoding, cfg.network)
    state = torch.get_rng_state()
    wide = RNaDLearner(cfg, copy.deepcopy(net), CPU)
    assert torch.equal(state, torch.get_rng_state())
    plain = RNaDLearner(tiny("lstm"), copy.deepcopy(net), CPU)
    a, b = wide.update(trajs), plain.update(trajs)
    assert a["value_loss"] == pytest.approx(b["value_loss"], rel=1e-5)
    col = wide.collate(trajs)
    frames = wide._to_device_seq(col)[0]
    seen, truth = frames[:, 6:12], wide._critic_frames(col, frames)[:, :6]
    assert (truth >= seen).all() and truth.sum() > seen.sum()  # row by row the same board


def test_material_only_moves_the_reward():
    cfg = tiny("lstm", material=WEIGHTS)
    trajs = games(cfg, 3)
    for t in trajs:  # random games of 15 moves take little
        t.material = np.random.default_rng(0).integers(-3, 4, (len(t), 5)).astype(np.int8)
    learner = RNaDLearner(cfg, make_net(cfg.encoding, cfg.network), CPU)
    rewards = learner._rewards(learner.collate(trajs)).split([len(t) for t in trajs])
    for t, r in zip(trajs, rewards):
        phi = np.tanh(t.material @ np.array(WEIGHTS))
        assert float(r.sum()) == pytest.approx(t.z - phi[0], abs=1e-5)
        assert np.allclose(r[:-1], phi[1:] - phi[:-1], atol=1e-6)
        assert float(r[-1]) == pytest.approx(t.z - phi[-1], abs=1e-5)


def test_the_additions_need_a_critic_and_fog_of_war():
    for bad in (dict(q_critic=False, critic_truth=True), dict(material=(1.0, 3.0))):
        with pytest.raises(ValueError):
            tiny("lstm", **bad)
    with pytest.raises(ValueError):
        tiny("resnet", critic_truth=True)
    with pytest.raises(ValueError):
        tiny("lstm", variant="rbc", material=WEIGHTS)


@pytest.mark.parametrize("before", [False, True])
def test_switching_the_true_board_restarts_the_critic(before, tmp_path, capsys):
    from deepnash_rbc.async_train import load_resume

    a, b = (RNaDLearner(c, make_net(c.encoding, c.network), CPU)
            for c in (tiny("lstm", critic_truth=x) for x in (before, not before)))
    torch.save({"net": a.net.state_dict(), "opt": a.opt.state_dict(), "step": 1,
                "critic": a.critic.state_dict(), "critic_opt": a.critic_opt.state_dict()},
               tmp_path / "a.pt")
    assert load_resume(str(tmp_path / "a.pt"), b, CPU)[0] == 1
    assert "critic_truth" in capsys.readouterr().out
    planes = a.net.stem[0].weight.shape[1]
    assert torch.equal(b.critic.stem[0].weight[:, -planes:], a.net.stem[0].weight)
    assert not b.critic.move_conv.weight.any()
