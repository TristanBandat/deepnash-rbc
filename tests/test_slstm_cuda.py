"""The CUDA sLSTM kernels against the vanilla PyTorch loop.

Both are compared with the vanilla loop in float64 on the CPU, so the tests say how
far each is from the true value and not only from each other. Skipped without a GPU.
"""

from __future__ import annotations

import copy

import pytest
import torch

from deepnash_rbc.config import Config, check_network
from deepnash_rbc.network import make_net
from deepnash_rbc.xlstm_ops import slstm_loop

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def _inputs(t, b, k, d, started, scale=1.0):
    g = torch.Generator().manual_seed(t * 1000 + b * 100 + k * 10 + d)
    rand = lambda *s: torch.randn(*s, generator=g, dtype=torch.float64)
    s0 = torch.zeros(4, b, k * d, dtype=torch.float64)
    if started:  # a batch that mixes running games with games that have not begun
        s0 = rand(4, b, k * d)
        s0[2] = s0[2].abs() + 0.1
        s0[:, ::2] = 0.0
    return [scale * rand(t, b, 4 * k * d), scale * rand(k, 4 * d, d) / d ** 0.5,
            rand(4 * k * d), s0]


def _run(fn, inputs, device, dtype, weights):
    xs = [x.detach().to(device, dtype, copy=True).requires_grad_() for x in inputs]
    y, last = fn(*xs)
    wy, wl = (w.to(device, dtype) for w in weights)
    ((y * wy).sum() + (last * wl).sum()).backward()
    return [v.detach().double().cpu() for v in (y, last, *(x.grad for x in xs))]


def _vanilla(W, R, bias, s0):
    states, last, _ = slstm_loop(W, s0, R, bias)
    return states[0, 1:], last


@pytest.mark.parametrize("started", [False, True])
@pytest.mark.parametrize("shape", [(1, 1, 4, 64), (1, 7, 2, 16), (37, 5, 4, 16),
                                   (150, 3, 4, 64), (20, 130, 4, 16), (9, 2, 1, 256)])
def test_kernel_matches_the_loop(shape, started):
    from deepnash_rbc.slstm_cuda import slstm_sequence

    t, b, k, d = shape
    inputs = _inputs(t, b, k, d, started)
    weights = [torch.randn(t, b, k * d, dtype=torch.float64),
               torch.randn(4, b, k * d, dtype=torch.float64)]
    want = _run(_vanilla, inputs, "cpu", torch.float64, weights)
    got = _run(slstm_sequence, inputs, "cuda", torch.float32, weights)
    names = ("y", "last state", "grad W", "grad R", "grad bias", "grad s0")
    for name, a, w in zip(names, got, want):
        assert torch.isfinite(a).all(), name
        assert (a - w).norm() <= 1e-4 * w.norm() + 1e-6, name


def _cfg(backend, **overrides):
    cfg = Config()
    cfg.encoding.history = 1
    net = cfg.network
    net.channels, net.enc_blocks, net.mixer_dim, net.nhead = 16, 1, 32, 2
    net.square_dim, net.arch, net.xlstm_step = 16, "xlstm", "recurrent"
    net.xlstm_slstm_backend = backend
    for key, value in overrides.items():
        setattr(net, key, value)
    return cfg


@pytest.mark.parametrize("token", ["flatten", "square"])
@pytest.mark.parametrize("slstm_at", [(1,), (0, 1)])
def test_net_and_checkpoint_work_with_both_backends(token, slstm_at):
    nets = []
    for backend in ("vanilla", "cuda"):
        torch.manual_seed(0)
        cfg = _cfg(backend, token=token, xlstm_slstm_at=slstm_at)
        nets.append(make_net(cfg.encoding, cfg.network))
    vanilla, kernel = nets
    kernel.load_state_dict(vanilla.state_dict())  # same names, same layout
    kernel = copy.deepcopy(kernel).cuda()
    vanilla.double()
    seq = torch.randn(12, 3, cfg.encoding.frame_channels, 8, 8)
    mask = torch.ones(12, 3, dtype=torch.bool)

    grads = []
    for net, x in ((vanilla, seq.double()), (kernel, seq.cuda())):
        value, sense, move = net(x, mask.to(x.device))
        (value.sum() + sense.square().mean() + move.square().mean()).backward()
        grads.append({n: p.grad.double().cpu() for n, p in net.named_parameters()
                      if p.grad is not None})
    assert grads[0].keys() == grads[1].keys()
    assert any("slstm_cell" in n for n in grads[0])
    for n, want in grads[0].items():
        assert (grads[1][n] - want).norm() <= 1e-3 * want.norm() + 1e-5, n

    # acting step by step gives what the training forward gives
    with torch.no_grad():
        full = kernel(seq.cuda(), mask.cuda())
        state = None
        for t in range(12):
            *out, state = kernel.step(seq[t].cuda(), state)
            for a, w in zip(out, full):
                torch.testing.assert_close(a, w[t], rtol=1e-3, atol=1e-3)


def test_kernel_stays_in_float32_under_autocast():
    from deepnash_rbc.slstm_cuda import slstm_sequence

    xs = [x.float().cuda() for x in _inputs(20, 3, 4, 16, False)]
    plain, _ = slstm_sequence(*xs)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        amp, _ = slstm_sequence(*xs)
    assert amp.dtype == torch.float32
    assert torch.equal(plain, amp)


def test_unknown_backend_is_rejected():
    with pytest.raises(ValueError, match="xlstm_slstm_backend"):
        check_network(_cfg("nvcc").network)


def test_too_wide_heads_say_what_to_change():
    from deepnash_rbc.slstm_cuda import slstm_sequence

    with pytest.raises(ValueError, match="more heads"):
        slstm_sequence(*(x.float().cuda() for x in _inputs(2, 1, 1, 512, False)))
