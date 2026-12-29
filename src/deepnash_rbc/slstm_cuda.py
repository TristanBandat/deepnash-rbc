"""CUDA kernels for the sLSTM cell (``network.xlstm_slstm_backend = "cuda"``).

An sLSTM feeds each step's output into the next step's gates, so a sequence cannot
be computed in parallel over time. The xlstm package's vanilla backend loops over
the steps in Python and launches a dozen small GPU operations per step. The kernels
here run that same loop *on* the GPU: one launch per layer for the whole sequence.

Heads and batch rows never interact inside the cell, so one GPU block owns one head
of one row and walks through time on its own, with the running state in shared
memory. ``4 * head_dim`` threads share the recurrent matrix product of a step.

Why not the package's own CUDA backend: it needs ``nvcc`` and a host compiler,
stores its weights in another layout and computes in bf16. These kernels are
compiled at first use by NVRTC, which ships with PyTorch, keep the vanilla weights
(checkpoints load either way) and compute in float32 also under autocast.

Only the kernel sees the time loop, so autograd needs an explicit backward pass:
``_SLSTMFunction.backward`` runs the loop in reverse for the gradient of every gate
input; the weight gradients follow from those with one matrix product.
"""

from __future__ import annotations

import os

import torch

MAX_HEAD_DIM = 256  # 4 threads per head unit, and a GPU block has at most 1024

# Layouts (row-major): gate inputs W and raw gates G are [T, B, 4, K, D], sequences
# [T, B, K, D], states [4, B, K, D] in the order y, c, n, m. R is [K, 4*D, D] as
# stored by the cell (output, input) and RT its [K, D, 4*D] transpose; each pass
# reads the one in which neighbouring threads read neighbouring addresses. PyTorch
# hands Python integers to a kernel as 32-bit ints, so offsets widen to long long.
_SOURCE = r"""
#define G4 (4 * D)

__device__ __forceinline__ float logsigmoid(float x) {
  return fminf(x, 0.0f) - log1pf(expf(-fabsf(x)));
}
__device__ __forceinline__ float sigmoid(float x) {
  return x >= 0.0f ? 1.0f / (1.0f + expf(-x)) : expf(x) / (1.0f + expf(x));
}
// d min(e, 1) / d e, with the tie split in half as torch.minimum does
__device__ __forceinline__ float below_one(float e) {
  return e < 1.0f ? 1.0f : (e == 1.0f ? 0.5f : 0.0f);
}

extern "C" __global__ void slstm_forward(
    const float* __restrict__ W, const float* __restrict__ RT,
    const float* __restrict__ bias, const float* __restrict__ s0,
    float* __restrict__ states, float* __restrict__ raw,
    int T, int B, int K, int save_raw) {
  __shared__ float y[D];
  __shared__ float g[G4];
  const long long b = blockIdx.x, k = blockIdx.y;
  const int q = threadIdx.x, gate = q / D, d = q % D;
  const long long row = (b * K + k) * D + d;       // [B, K, D]
  const long long N = (long long)B * K * D;
  const float bq = bias[(gate * K + k) * D + d];   // [4, K, D]
  const float* Rk = RT + k * D * G4 + q;
  float c = 0.0f, n = 0.0f, m = 0.0f;
  if (q < D) {
    y[d] = s0[row]; c = s0[N + row]; n = s0[2 * N + row]; m = s0[3 * N + row];
  }
  __syncthreads();
  for (long long t = 0; t < T; ++t) {
    const long long at = ((t * B + b) * 4 + gate) * K * D + k * D + d;
    float r = 0.0f;
    for (int i = 0; i < D; ++i) r += y[i] * Rk[i * G4];
    r = W[at] + r + bq;
    g[q] = r;
    if (save_raw) raw[at] = r;
    __syncthreads();
    if (q < D) {
      const float in = g[d], z = g[2 * D + d], o = g[3 * D + d];
      const float l = m + logsigmoid(g[D + d]);
      const float mnew = n == 0.0f ? in : fmaxf(in, l);
      const float ig = fminf(expf(in - mnew), 1.0f);
      const float fg = fminf(expf(l - mnew), 1.0f);
      c = fg * c + ig * tanhf(z);
      n = fg * n + ig;
      m = mnew;
      const float out = sigmoid(o) * c / n;
      y[d] = out;
      const long long p = t * N + row;              // [4, T, B, K, D]
      states[p] = out;
      states[T * N + p] = c;
      states[2 * T * N + p] = n;
      states[3 * T * N + p] = m;
    }
    __syncthreads();
  }
}

extern "C" __global__ void slstm_backward(
    const float* __restrict__ R, const float* __restrict__ s0,
    const float* __restrict__ states, const float* __restrict__ raw,
    const float* __restrict__ gy_seq, const float* __restrict__ g_last,
    float* __restrict__ graw, float* __restrict__ gs0,
    int T, int B, int K) {
  __shared__ float g[G4];      // gradient of this step's raw gates
  __shared__ float part[G4];   // per gate: its share of the gradient of y[t-1]
  const long long b = blockIdx.x, k = blockIdx.y;
  const int q = threadIdx.x, gate = q / D, d = q % D;
  const long long row = (b * K + k) * D + d;
  const long long N = (long long)B * K * D;
  const float* Rk = R + (k * G4 + gate * D) * D + d;
  float gy = 0.0f, gc = 0.0f, gn = 0.0f, gm = 0.0f;
  if (q < D) {
    gy = g_last[row]; gc = g_last[N + row]; gn = g_last[2 * N + row]; gm = g_last[3 * N + row];
  }
  for (long long t = T - 1; t >= 0; --t) {
    const long long at = ((t * B + b) * 4 + gate) * K * D + k * D + d;
    if (q < D) {
      const long long p = t * N + row, step = K * D;
      const float in = raw[at], f = raw[at + step], z = raw[at + 2 * step], o = raw[at + 3 * step];
      const float c1 = states[T * N + p], n1 = states[2 * T * N + p], m1 = states[3 * T * N + p];
      const float c0 = t ? states[T * N + p - N] : s0[N + row];
      const float n0 = t ? states[2 * T * N + p - N] : s0[2 * N + row];
      const float m0 = t ? states[3 * T * N + p - N] : s0[3 * N + row];
      gy += gy_seq[p];
      // y = sigmoid(o) * c1 / n1
      const float og = sigmoid(o), cn = c1 / n1;
      const float go = gy * og * sigmoid(-o) * cn;
      gc += gy * og / n1;
      gn -= gy * og * cn / n1;
      // c1 = fg * c0 + ig * tanh(z), n1 = fg * n0 + ig
      const float l = m0 + logsigmoid(f);
      const float ei = expf(in - m1), ef = expf(l - m1);
      const float ig = fminf(ei, 1.0f), fg = fminf(ef, 1.0f);
      const float th = tanhf(z);
      const float gz = gc * ig * (1.0f - th * th);
      const float ai = (gc * th + gn) * below_one(ei) * ei;
      const float af = (gc * c0 + gn * n0) * below_one(ef) * ef;
      gc *= fg;
      gn *= fg;
      // m1 = in if the row has not started, else max(in, l)
      const float rest = gm - ai - af;
      const float wi = (n0 == 0.0f || in > l) ? 1.0f : (in == l ? 0.5f : 0.0f);
      const float gl = af + (1.0f - wi) * rest;
      gm = gl;
      g[d] = ai + wi * rest;
      g[D + d] = gl * sigmoid(-f);
      g[2 * D + d] = gz;
      g[3 * D + d] = go;
    }
    __syncthreads();
    graw[at] = g[q];
    float r = 0.0f;
    for (int j = 0; j < D; ++j) r += g[gate * D + j] * Rk[j * D];
    part[q] = r;
    __syncthreads();
    if (q < D) gy = part[d] + part[D + d] + part[2 * D + d] + part[3 * D + d];
    __syncthreads();
  }
  if (q < D) {
    gs0[row] = gy; gs0[N + row] = gc; gs0[2 * N + row] = gn; gs0[3 * N + row] = gm;
  }
}
"""

_KERNELS: dict = {}  # (kernel name, head_dim, device index) -> compiled kernel


def _kernel(name: str, head_dim: int, device: torch.device):
    key = (name, head_dim, device.index)
    if key not in _KERNELS:
        # PyTorch asks for a CUDA install to add its headers; the kernels use none
        os.environ.setdefault("CUDA_HOME", "/nonexistent/xlstm-vanilla-backend-no-cuda")
        with torch.cuda.device(device):
            # a block's threads share 64K registers, so wide heads get fewer per thread
            registers = min(255, 65536 // (4 * head_dim))
            _KERNELS[key] = torch.cuda._compile_kernel(
                f"#define D {head_dim}\n{_SOURCE}", name,
                nvcc_options=[f"--maxrregcount={registers}"])
    return _KERNELS[key]


def _launch(name: str, head_dim: int, b: int, k: int, args: list) -> None:
    device = args[0].device
    with torch.cuda.device(device):
        _kernel(name, head_dim, device)(
            grid=(b, k, 1), block=(4 * head_dim, 1, 1), args=args)


class _SLSTMFunction(torch.autograd.Function):
    """``(W [T,B,4H], R [K,4D,D], bias [4H], s0 [4,B,H]) -> (y [T,B,H], last [4,B,H])``,
    everything float32 and contiguous."""

    @staticmethod
    def forward(ctx, W, R, bias, s0):
        t, b, _ = W.shape
        k, d = R.shape[0], R.shape[2]
        save = any(ctx.needs_input_grad)
        states = W.new_empty(4, t, b, k * d)
        raw = torch.empty_like(W) if save else W.new_empty(1)
        rt = R.transpose(1, 2).contiguous()
        _launch("slstm_forward", d, b, k, [W, rt, bias, s0, states, raw, t, b, k, int(save)])
        if save:
            ctx.save_for_backward(R, s0, states, raw)
        # copies: the saved states must not be reachable through an output
        return states[0].clone(), states[:, -1].clone()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, gy, g_last):
        R, s0, states, raw = ctx.saved_tensors
        t, b, _ = raw.shape
        k, d = R.shape[0], R.shape[2]
        graw, gs0 = torch.empty_like(raw), torch.empty_like(s0)
        _launch("slstm_backward", d, b, k, [
            R, s0, states, raw, gy.contiguous(), g_last.contiguous(), graw, gs0, t, b, k])
        gR = None
        if ctx.needs_input_grad[1]:
            # sum over steps and rows of (gradient of a raw gate) x (y one step before)
            y_prev = torch.cat([s0[:1], states[0, :-1]])
            # One product of full width, of which only each head with itself is needed, is
            # much faster on a GPU than one small product per head.
            full = graw.view(t * b, -1).T @ y_prev.reshape(t * b, -1)
            gR = full.view(4, k, d, k, d).diagonal(dim1=1, dim2=3)  # [4, D, D, K]
            gR = gR.permute(3, 0, 1, 2).reshape(k, 4 * d, d)
        return graw, gR, graw.sum((0, 1)), gs0


def slstm_sequence(W, R, bias, s0):
    """The sLSTM recurrence over a whole sequence on the GPU; see ``_SLSTMFunction``."""
    if R.shape[2] > MAX_HEAD_DIM:
        raise ValueError(f"the CUDA sLSTM supports at most {MAX_HEAD_DIM} units per head, "
                         f"got {R.shape[2]}; use more heads or xlstm_slstm_backend 'vanilla'")
    with torch.autocast("cuda", enabled=False):
        return _SLSTMFunction.apply(
            *(x.float().contiguous() for x in (W, R, bias, s0)))


def use_cuda_kernels(stack: torch.nn.Module) -> None:
    """Switch every sLSTM cell of an ``xLSTMBlockStack`` to the kernels. The cells keep
    their weights and still run the vanilla loop on tensors that are not on a GPU."""
    from xlstm.blocks.slstm.cell import sLSTMCell_vanilla

    for module in stack.modules():
        if isinstance(module, sLSTMCell_vanilla):
            module.__class__ = _cuda_cell_class()


_CELL_CLASS = None


def _cuda_cell_class():
    # built on demand: importing xlstm is only paid for by nets that use it
    global _CELL_CLASS
    if _CELL_CLASS is None:
        from xlstm.blocks.slstm.cell import sLSTMCell_vanilla

        class sLSTMCellKernel(sLSTMCell_vanilla):
            def forward(self, input, state=None, lengths=None):
                if not input.is_cuda:
                    return super().forward(input, state, lengths)
                self._check_input(input)
                x = self._permute_input(input)
                y, last = slstm_sequence(
                    x, self._recurrent_kernel, self._bias, self._get_state(x, state))
                return self._permute_output(y), last

        _CELL_CLASS = sLSTMCellKernel
    return _CELL_CLASS
