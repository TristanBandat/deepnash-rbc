"""rnad.q_critic: a second network scores every legal move for the policy update."""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from deepnash_rbc.config import Config, EncodingConfig, NetworkConfig, TrainConfig, apply_variant
from deepnash_rbc.network import make_net
from deepnash_rbc.replay import MOVE, Step, Trajectory
from deepnash_rbc.rnad.trainer import RNaDLearner
from deepnash_rbc.selfplay import collect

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
