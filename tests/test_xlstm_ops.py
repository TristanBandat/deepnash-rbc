"""Our faster xLSTM operations against the xlstm package's own (see xlstm_ops.py)."""

from __future__ import annotations

import os

import pytest
import torch

os.environ.setdefault("CUDA_HOME", "/nonexistent/xlstm-vanilla-backend-no-cuda")
pytest.importorskip("xlstm")

from xlstm.blocks.mlstm.backends import parallel_stabilized_simple
from xlstm.blocks.slstm.src.vanilla import slstm_forward, slstm_pointwise_function_registry
from xlstm.components.linear_headwise import LinearHeadwiseExpand, LinearHeadwiseExpandConfig

from deepnash_rbc import xlstm_ops

GPU = pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(),
                                                    reason="needs a GPU"))


def _with_gradients(fn, inputs):
    inputs = [x.detach().clone().requires_grad_() for x in inputs]
    out = fn(*inputs)
    weight = torch.linspace(-1, 1, out.numel(), dtype=out.dtype, device=out.device)
    return [out, *torch.autograd.grad((out * weight.view_as(out)).sum(), inputs)]


@pytest.mark.parametrize("steps", [1, 2, 40])
@pytest.mark.parametrize("scale", [0.1, 1.0, 5.0])
def test_mlstm(steps, scale):
    torch.manual_seed(steps)
    inputs = [scale * torch.randn(3, 4, steps, d, dtype=torch.float64) for d in (8, 8, 8, 1, 1)]
    want = _with_gradients(parallel_stabilized_simple, inputs)
    for a, b in zip(_with_gradients(xlstm_ops.mlstm_sequence, inputs), want):
        torch.testing.assert_close(a, b, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("device", ["cpu", GPU])
def test_headwise_linear(device, bias):
    torch.manual_seed(0)
    layer = LinearHeadwiseExpand(LinearHeadwiseExpandConfig(
        in_features=24, num_heads=6, expand_factor_up=2, bias=bias)).double()
    if bias:
        torch.nn.init.normal_(layer.bias)
    x = torch.randn(5, 7, 24, dtype=torch.float64)

    def original(x, weight):
        y = torch.einsum("bthd,hod->btho", x.view(5, 7, 6, 4), weight).flatten(2)
        return y + layer.bias if bias else y

    want = _with_gradients(original, [x, layer.weight])
    layer.to(device)

    def ours(x, weight):
        return torch.func.functional_call(layer, {"weight": weight}, (x,))

    xlstm_ops.use_fast_operations()
    for a, b in zip(_with_gradients(ours, [x.to(device), layer.weight]), want):
        torch.testing.assert_close(a.cpu(), b, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("steps", [1, 50])
def test_slstm_loop_is_bit_identical(steps):
    torch.manual_seed(0)
    heads, d, batch = 4, 16, 8
    x = torch.randn(steps, batch, 4 * heads * d)
    recurrent = 0.1 * torch.randn(heads, 4 * d, d)
    bias, empty = torch.randn(4 * heads * d), torch.zeros(4, batch, heads * d)
    want = slstm_forward(x, empty, recurrent, bias, slstm_pointwise_function_registry["slstm"])
    for a, b in zip(xlstm_ops.slstm_loop(x, empty, recurrent, bias), want):
        assert torch.equal(a, b)


@pytest.mark.parametrize("gate", [2.0, -3.0, -8.0])
def test_mlstm_gradients_stay_finite_when_much_is_forgotten(gate):
    """Steps that are left out must not reach the gradient: over 80 steps their weight
    overflows if the memory forgets a lot."""
    torch.manual_seed(0)
    B, H, T, D = 2, 2, 80, 4
    base = [torch.randn(B, H, T, D) for _ in range(3)] + [
        torch.randn(B, H, T, 1), torch.randn(B, H, T, 1) + gate]
    out, grads = [], []
    for fn, dtype in ((xlstm_ops.mlstm_sequence, torch.float32), (xlstm_ops.mlstm_sequence, torch.float64),
                      (parallel_stabilized_simple, torch.float64)):
        x = [b.to(dtype).requires_grad_() for b in base]
        y = fn(*x, lower_triangular_matrix=torch.tril(torch.ones(T, T, dtype=torch.bool)))
        grads.append(torch.autograd.grad(y.sum(), x))
        out.append(y)
    assert torch.allclose(out[1], out[2], rtol=1e-6, atol=1e-9)
    for single, exact, package in zip(*grads):
        assert single.isfinite().all() and exact.isfinite().all()
        if package.isfinite().all():
            assert torch.allclose(exact, package, rtol=1e-5, atol=1e-7)
