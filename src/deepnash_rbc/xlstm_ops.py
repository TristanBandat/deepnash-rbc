"""Faster forms of the xLSTM package's operations, with the same numbers.

``use_fast_operations`` puts them in place of the package's own. They need no other weights
and differ from the originals by rounding at most (``tests/test_xlstm_ops.py``):

- The mLSTM cell builds one [time, time] matrix for the gates instead of about ten.
- The projections of the blocks (queries, keys, values, gates) multiply small groups of
  features, 4 by 4, each on its own. A GPU is much faster with one product of full width
  whose weights outside the groups are zero.
- The sLSTM loop over time does not wait for the GPU at every step.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def use_fast_operations() -> None:
    """Replace the package's operations. Safe to call again."""
    from xlstm.blocks.mlstm import cell as mlstm_cell
    from xlstm.blocks.slstm import cell as slstm_cell
    from xlstm.components.linear_headwise import LinearHeadwiseExpand

    mlstm_cell.parallel_stabilized_simple = mlstm_sequence
    slstm_cell.slstm_forward = slstm_loop
    LinearHeadwiseExpand.forward = headwise_linear


# --- mLSTM ------------------------------------------------------------------
def mlstm_sequence(queries, keys, values, igate_preact, fgate_preact,
                   lower_triangular_matrix=None, eps: float = 1e-6, **_) -> torch.Tensor:
    """The mLSTM over whole sequences: queries, keys, values [B, heads, T, D], gates
    [B, heads, T, 1]. Same as the package's ``parallel_stabilized_simple``.

    With F(i) the sum of the log forget gates up to step i, step j counts at step i with
    exp(F(i) - F(j) + igate(j)), so the exponent is a sum of a term of i and one of j. That
    is divided by the largest one of the row, exp(F(i) + peak(i)), which removes F(i)."""
    del lower_triangular_matrix
    forget = F.logsigmoid(fgate_preact).cumsum(-2)
    entry = igate_preact - forget
    peak = entry.cummax(-2).values
    # Never above 0 for the steps up to i. Later ones are left out below, but if their weight
    # overflowed, the gradient would still be 0 * inf.
    weight = torch.exp((entry.transpose(-2, -1) - peak).clamp(max=0))
    match = queries @ (keys / math.sqrt(queries.shape[-1])).transpose(-2, -1)
    match = (match * weight).tril()  # a step sees the steps up to itself
    total = torch.maximum(match.sum(-1, keepdim=True).abs(), torch.exp(-(forget + peak)))
    return (match @ values) / (total + eps)


# --- projections in groups of features ----------------------------------------
def headwise_linear(self, x: torch.Tensor) -> torch.Tensor:
    """``LinearHeadwiseExpand.forward``: weight [groups, out, in], x [*, groups * in]."""
    groups, n_out, n_in = self.weight.shape
    if not x.is_cuda:
        y = torch.einsum("...hd,hod->...ho", x.view(*x.shape[:-1], groups, n_in), self.weight)
        y = y.reshape(*x.shape[:-1], -1)
        return y if self.bias is None else y + self.bias
    full = torch.diag_embed(self.weight.permute(1, 2, 0))  # [out, in, groups, groups]
    full = full.permute(2, 0, 3, 1).reshape(groups * n_out, groups * n_in)
    return F.linear(x, full, self.bias)


# --- sLSTM ------------------------------------------------------------------
def slstm_loop(x, states, R, b, pointwise_forward=None, constants=None):
    """The package's ``slstm_forward`` for ``function="slstm"``, the only one we use.

    The original asks at every step whether all memory is still empty, and waits for the GPU
    to answer. Here each element picks its own case. That is the same for a sequence from
    empty memory, and also right for the recurrent acting step, which batches games that
    have just started with games that have not. On a GPU slstm_cuda.py replaces this loop."""
    del pointwise_forward, constants
    steps, batch, _ = x.shape
    heads, _, head_dim = R.shape
    hidden = heads * head_dim
    gates = R.shape[1] // head_dim
    assert states.shape[1:] == (batch, hidden)

    all_gates = x.new_zeros(steps + 1, gates, batch, hidden)
    all_states = x.new_zeros(states.shape[0], steps + 1, batch, hidden)
    all_states[:, 0] = states
    recurrent = R.transpose(1, 2).reshape(1, heads, head_dim, gates * head_dim)
    for i, w in enumerate(x.unbind(dim=0)):
        r = states[0].reshape(batch, heads, 1, -1).matmul(recurrent)
        r = r.reshape(batch, heads, gates, -1).transpose(1, 2).reshape(batch, -1)
        new, all_gates[i] = _slstm_step(w + r + b, states)
        states = new.to(states.dtype)
        all_states[:, i + 1] = states
    return all_states, states, all_gates


def _slstm_step(raw: torch.Tensor, states: torch.Tensor):
    y, c, n, m = states.unbind(0)
    i, f, z, o = raw.view(raw.shape[0], 4, -1).unbind(1)
    kept = m + F.logsigmoid(f)
    m_new = torch.where(n == 0.0, i, torch.max(i, kept))  # n is 0 before the first step only
    o = torch.sigmoid(o)
    i = torch.minimum(torch.exp(i - m_new), torch.ones_like(i))
    f = torch.minimum(torch.exp(kept - m_new), torch.ones_like(i))
    c = f * c + i * torch.tanh(z)
    n = f * n + i
    return torch.stack((o * c / n, c, n, m_new)), torch.stack((i, f, z, o))
