"""The faster code in single precision, as in training, with inputs far from the usual ones.

The other tests compare it with the original in double precision, where nothing overflows.
On 30.12.2026 two runs broke down because of that: weights that are left out anyway became
infinite and turned the gradient into NaN."""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

os.environ.setdefault("CUDA_HOME", "/nonexistent/xlstm-vanilla-backend-no-cuda")
pytest.importorskip("xlstm")

from deepnash_rbc import xlstm_ops
from deepnash_rbc.config import Config, EncodingConfig, NetworkConfig, RNaDConfig, TrainConfig
from deepnash_rbc.network import DeepNashNet, make_net
from deepnash_rbc.replay import MOVE, Step, Trajectory
from deepnash_rbc.rnad.trainer import RNaDLearner

CPU = torch.device("cpu")
GATES = [-60.0, -8.0, 0.0, 8.0, 60.0]


def _gradients(fn, inputs, dtype):
    xs = [x.to(dtype).requires_grad_() for x in inputs]
    out = fn(*xs)
    return [out.detach(), *torch.autograd.grad(out.sum(), xs)]


@pytest.mark.parametrize("steps", [2, 200])
@pytest.mark.parametrize("forget", GATES)
@pytest.mark.parametrize("write", GATES)
def test_mlstm(write, forget, steps):
    torch.manual_seed(0)
    inputs = [torch.randn(2, 2, steps, d) for d in (4, 4, 4, 1, 1)]
    inputs[3] += write
    inputs[4] += forget
    for x in _gradients(xlstm_ops.mlstm_sequence, inputs, torch.float32):
        assert torch.isfinite(x).all()


@pytest.mark.parametrize("scale", [1.0, 5.0, 30.0])
def test_vtrace(scale):
    """Ratios down to exp(-100) and up to exp(100) in games of up to 200 steps."""
    cfg = Config(encoding=EncodingConfig(history=1), network=NetworkConfig(channels=8, blocks=1),
                 train=TrainConfig(device="cpu"))
    torch.manual_seed(0)
    lengths = [200, 1, 60]
    trajs = [Trajectory(z=z) for z in (1.0, -1.0, 0.0)]
    value, logp, logp_reg, behavior = (torch.randn(sum(lengths)) * k
                                       for k in (0.5, scale, scale, scale))
    for c_clip in (1.0, 0.3):
        cfg.rnad = RNaDConfig(eta=0.5, c_clip=c_clip)
        learner = RNaDLearner(cfg, DeepNashNet(cfg.encoding, cfg.network), CPU)
        args = trajs, lengths, value, logp, logp_reg, behavior
        for fast, loop in zip(learner._vtrace_fast(*args), learner._vtrace_legacy(*args)):
            assert torch.isfinite(fast).all()
            torch.testing.assert_close(fast, loop, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("longest", [319, 320, 321, 1400])
def test_vtrace_of_long_games_in_blocks(longest, monkeypatch):
    cfg = Config(encoding=EncodingConfig(history=1), network=NetworkConfig(channels=8, blocks=1),
                 train=TrainConfig(device="cpu"), rnad=RNaDConfig(eta=0.5))
    learner = RNaDLearner(cfg, DeepNashNet(cfg.encoding, cfg.network), CPU)
    torch.manual_seed(0)
    lengths = [longest, 1, 330, 40]
    args = ([Trajectory(z=z) for z in (1.0, -1.0, 0.0, 1.0)], lengths,
            *(torch.randn(sum(lengths)) * k for k in (0.5, 0.1, 0.1, 0.1)))
    sides, triu = [], torch.Tensor.triu
    monkeypatch.setattr(torch.Tensor, "triu", lambda x: sides.append(x.shape[1]) or triu(x))
    for fast, loop in zip(learner._vtrace_fast(*args), learner._vtrace_legacy(*args)):
        torch.testing.assert_close(fast, loop, rtol=1e-4, atol=1e-4)
    assert max(sides) <= 320  # the memory grows with the square of this, not of the length


def _learner(arch: str, token: str) -> tuple[RNaDLearner, list[Trajectory]]:
    """The full recipe in small, and games of 3 to 150 moves."""
    from deepnash_rbc.config import apply_variant

    cfg = apply_variant(Config(
        encoding=EncodingConfig(variant="fow", history=1),
        network=NetworkConfig(arch=arch, token=token, channels=16, enc_blocks=1, square_dim=8,
                              mixer_dim=16, mixer_layers=2, nhead=2, value_hidden=16,
                              aligned_moves=True, own_view=True,
                              xlstm_step="recurrent" if arch == "xlstm" else "prefix"),
        rnad=RNaDConfig(q_critic=True, q_correction=1.0, eta=0.5),
        train=TrainConfig(device="cpu")))
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    def game(n):
        frames = [rng.integers(0, 2, (cfg.encoding.frame_channels, 8, 8), dtype=np.uint8)
                  for _ in range(n)]
        legal = [np.sort(rng.choice(4672, 30, replace=False)) for _ in range(n)]
        return Trajectory([Step(obs=f, head=MOVE, legal=a, action=int(a[0]),
                                behavior_logprob=-3.4, turn=i)
                           for i, (f, a) in enumerate(zip(frames, legal))], frames, 1.0)

    return (RNaDLearner(cfg, make_net(cfg.encoding, cfg.network), CPU),
            [game(n) for n in (3, 40, 150)])


NETWORKS = [("xlstm", "square"), ("xlstm", "flatten"), ("lstm", "square")]


@pytest.mark.parametrize("arch, token", NETWORKS)
@pytest.mark.parametrize("bias", [-20.0, 20.0])
def test_learner_step_with_extreme_gates(arch, token, bias):
    """A whole learner step with every gate of the mixer almost shut or wide open."""
    learner, games = _learner(arch, token)
    gates = 0
    for net in (learner.net, learner.reg_net, learner.critic):
        for name, p in net.named_parameters():
            if "gate" in name and name.endswith("bias"):
                gates += 1
                torch.nn.init.constant_(p, bias)
    assert gates or arch != "xlstm"
    for _ in range(2):
        stats = learner.update(games)
        assert np.isfinite([v for v in stats.values()]).all()
    for net in (learner.net, learner.critic):
        assert all(bool(torch.isfinite(p).all()) for p in net.parameters())


@pytest.mark.parametrize("arch, token", NETWORKS[:1])
def test_running_out_of_memory_splits_the_batch_and_changes_nothing(arch, token, monkeypatch):
    whole, games = _learner(arch, token)
    split, _ = _learner(arch, token)
    split.net.load_state_dict(whole.net.state_dict())
    split.critic.load_state_dict(whole.critic.state_dict())
    original, sizes = split._accumulate, []

    def accumulate(col, scale):
        sizes.append(max(col.lengths) * len(col.lengths))
        out = original(col, scale)
        if sizes[-1] > 200:  # only now, so that gradients of the failed attempt are there
            raise torch.OutOfMemoryError("test")
        return out

    monkeypatch.setattr(split, "_accumulate", accumulate)
    for _ in range(2):
        want, got = whole.update(games), split.update(games)
        for k in ("loss", "policy_loss", "value_loss", "entropy"):
            assert got[k] == pytest.approx(want[k], abs=1e-4)
    assert sizes[0] == 450 and max(sizes[2:]) <= 225
    assert len([s for s in sizes if s > 200]) == 1  # the second step starts small enough
    for a, b in zip(whole.net.parameters(), split.net.parameters()):
        torch.testing.assert_close(a, b, rtol=1e-3, atol=2e-5)


def test_a_batch_that_cannot_be_split_still_fails(monkeypatch):
    learner, games = _learner("xlstm", "square")

    def accumulate(col, scale):
        raise torch.OutOfMemoryError("test")

    monkeypatch.setattr(learner, "_accumulate", accumulate)
    with pytest.raises(torch.OutOfMemoryError):
        learner.update(games)


@pytest.mark.parametrize("budget", [0, 100])
def test_a_game_too_long_on_its_own_fails_instead_of_trying_forever(budget, monkeypatch):
    learner, games = _learner("xlstm", "square")
    learner.max_frames = budget
    short, _, long = games
    games, longest, tries = [short] * 6 + [long], len(long), []

    def accumulate(col, scale):
        tries.append(len(col.lengths))
        assert len(tries) < 200, "tries forever"
        if max(col.lengths) == longest:
            raise torch.OutOfMemoryError("test")
        return torch.zeros(4)

    monkeypatch.setattr(learner, "_accumulate", accumulate)
    with pytest.raises(torch.OutOfMemoryError):
        learner.update(games)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("name", ["cuda", "cuda:0"])
def test_a_process_stays_within_its_share_of_the_gpu(name):
    from deepnash_rbc import async_train

    assert async_train.LEARNER_SHARE + async_train.ACTORS_SHARE <= 0.9
    cfg = Config(train=TrainConfig(actor_device="cuda"))
    try:
        async_train.limit_gpu_memory(cfg, torch.device(name), 0.01)
        with pytest.raises(torch.OutOfMemoryError):
            torch.empty(2**30, dtype=torch.uint8, device=name)
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0)


def test_self_play_splits_a_batch_when_memory_runs_out(monkeypatch):
    from deepnash_rbc import infer

    batcher = infer.InferenceBatcher(torch.nn.Identity(), CPU, max_batch=8)
    batcher.stop()
    served = []

    def forward(batch):
        if len(batch) > 2:
            raise torch.OutOfMemoryError("test")
        served.append([r.state for r in batch])

    monkeypatch.setattr(batcher, "_forward_one", forward)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    batcher._forward_in_parts([infer._Request(x=None, state=i) for i in range(7)])
    assert [i for part in served for i in part] == list(range(7))

    def never(batch):
        raise torch.OutOfMemoryError("test")

    monkeypatch.setattr(batcher, "_forward_one", never)
    with pytest.raises(torch.OutOfMemoryError):
        batcher._forward_in_parts([infer._Request(x=None, state=0)])
