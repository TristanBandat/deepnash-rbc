"""DeepNash-style network for RBC.

A shared convolutional torso (residual blocks at constant 8x8 resolution, the
AlphaZero board-game design) feeds three heads:
  - value:  scalar in [-1, 1]  (tanh)
  - sense:  64 logits          (distribution over sense-window centers)
  - move:   4673 logits        (AlphaZero 8x8x73 move planes + 1 pass action)

Constant-resolution ResNet is used rather than DeepNash's U-Net: on an 8x8 board
the multi-scale benefit of a U-Net is marginal and the ResNet is simpler/faster
to train on a single GPU. Swap in a U-Net torso here if local+global integration
becomes the bottleneck.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .config import NetworkConfig, EncodingConfig, check_network
from .encoding.moves import MOVE_PLANES, mirrored_planes


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = torch.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return torch.relu(x + y)


def _flatten_moves(planes: torch.Tensor, aligned: bool) -> torch.Tensor:
    """[B, 73, 8, 8] -> [B, 4672] in the order of the action index, from_square * 73 + plane.
    Without ``aligned`` in the old order, see NetworkConfig.aligned_moves."""
    planes = planes.flatten(2)
    return (planes.transpose(1, 2) if aligned else planes).flatten(1)


class OwnView(nn.Module):
    """Turns the board for Black (NetworkConfig.own_view): the ranks of the frames on the
    way in, and those of the squares and moves on the way out."""

    def __init__(self):
        super().__init__()
        self.register_buffer("planes", torch.tensor(mirrored_planes()), persistent=False)

    @staticmethod
    def black(frames: torch.Tensor) -> torch.Tensor:
        # the last channel of a Fog of War frame is the color plane, 1 for White
        return (frames[:, -1, 0, 0] < 0.5).view(-1, 1, 1, 1)

    @staticmethod
    def board(x: torch.Tensor, black: torch.Tensor) -> torch.Tensor:
        return torch.where(black, x.flip(2), x)

    def moves(self, planes: torch.Tensor, black: torch.Tensor) -> torch.Tensor:
        return torch.where(black, planes[:, self.planes].flip(2), planes)


def _piece_head(channels: int, net: NetworkConfig) -> nn.Module | None:
    """Predicts the pieces both sides lose soon (NetworkConfig.piece_head): [M, 12]."""
    if not net.piece_head:
        return None
    return nn.Sequential(
        nn.Conv2d(channels, 8, 1), nn.ReLU(inplace=True), nn.Flatten(),
        nn.Linear(8 * 64, net.value_hidden), nn.ReLU(inplace=True),
        nn.Linear(net.value_hidden, 12),
    )


class DeepNashNet(nn.Module):
    is_temporal = False

    def __init__(self, enc: EncodingConfig, net: NetworkConfig):
        super().__init__()
        c = net.channels
        self.stem = nn.Sequential(
            nn.Conv2d(enc.in_channels, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        )
        self.torso = nn.Sequential(*[ResidualBlock(c) for _ in range(net.blocks)])

        # value head: 1x1 conv -> flatten -> MLP -> tanh
        self.value_conv = nn.Sequential(
            nn.Conv2d(c, 1, 1, bias=False), nn.BatchNorm2d(1), nn.ReLU(inplace=True),
        )
        self.value_fc = nn.Sequential(
            nn.Linear(64, net.value_hidden), nn.ReLU(inplace=True),
            nn.Linear(net.value_hidden, 1), nn.Tanh(),
        )

        # sense head: 1x1 conv -> [B,1,8,8] -> 64 logits
        self.sense_conv = nn.Conv2d(c, 1, 1)

        # move head: conv -> [B,73,8,8] -> 4672 logits, + scalar pass logit
        self.move_conv = nn.Conv2d(c, MOVE_PLANES // 64, 1)  # 73 planes
        self.aligned_moves = net.aligned_moves
        self.own_view = OwnView() if net.own_view else None
        self.pass_fc = nn.Linear(c, 1)
        self.piece_head = _piece_head(c, net)

    def forward(self, x: torch.Tensor, pieces: bool = False):
        # pieces: also return the piece head's output (training only)
        black = OwnView.black(x) if self.own_view else None
        if self.own_view:
            x = self.own_view.board(x, black)
        h = self.torso(self.stem(x))
        b = h.size(0)

        value = self.value_fc(self.value_conv(h).reshape(b, 64)).squeeze(-1)

        sense_logits, move_planes = self.sense_conv(h), self.move_conv(h)
        if self.own_view:
            sense_logits = self.own_view.board(sense_logits, black)
            move_planes = self.own_view.moves(move_planes, black)
        sense_logits = sense_logits.reshape(b, 64)
        move_planes = _flatten_moves(move_planes, self.aligned_moves)  # [B, 4672]
        pooled = h.mean(dim=(2, 3))  # [B, C]
        pass_logit = self.pass_fc(pooled)  # [B, 1]
        move_logits = torch.cat([move_planes, pass_logit], dim=1)  # [B, 4673]

        out = value, sense_logits, move_logits
        return (*out, self.piece_head(h)) if pieces else out


# ---------------------------------------------------------------------------- #
#  Temporal (streaming-state) architectures: RNN / Transformer                 #
# ---------------------------------------------------------------------------- #
#
# TemporalNet processes ONE 19-channel frame per decision step and carries a
# recurrent/attention state across the whole game -- it does not stack history
# into channels, so it ignores encoding.history. A shared per-frame encoder maps
# each frame [19,8,8] -> a spatial map [C,8,8] and a pooled token [D]; a swappable
# temporal mixer (GRU/LSTM or causal Transformer) runs over the token sequence to
# a per-step context [D], which is FiLM-injected back into the spatial map before
# the (own copies of the) conv heads. GroupNorm is used throughout instead of
# BatchNorm: the training forward flattens padded [T,B,...] sequences, and acting
# runs one frame at a time -- per-sample norm keeps padded rows from touching real
# stats and makes train/eval/act numerics identical.


def _group_norm(channels: int, max_groups: int = 8) -> nn.GroupNorm:
    g = max_groups
    while channels % g != 0:
        g -= 1
    return nn.GroupNorm(g, channels)


class ResidualBlockGN(ResidualBlock):
    """ResidualBlock with GroupNorm (see TemporalNet rationale)."""

    def __init__(self, channels: int):
        nn.Module.__init__(self)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = _group_norm(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = _group_norm(channels)


class _RecurrentMixer(nn.Module):
    """GRU/LSTM over the token sequence. Same weights drive the batched training
    ``sequence`` path and the one-step acting ``step`` path."""

    # acting state is a fixed-size hidden vector, not a growing token prefix, so
    # a step costs the same at move 1 and move 100 (see state_is_prefix below)
    state_is_prefix = False

    def __init__(self, dim: int, layers: int, kind: str):
        super().__init__()
        rnn_cls = nn.GRU if kind == "gru" else nn.LSTM
        self.rnn = rnn_cls(dim, dim, num_layers=layers)  # [T, B, D]
        self.is_lstm = kind == "lstm"
        self.layers = layers
        self.dim = dim

    def sequence(self, tok: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # padded tail steps are causally after every real step -> their outputs
        # are discarded by the flat<->[T,B] gather, so no packing is needed.
        out, _ = self.rnn(tok)
        return out

    def step(self, tok: torch.Tensor, state):
        out, new_state = self.rnn(tok.unsqueeze(0), state)  # [1,B,D]
        return out.squeeze(0), new_state

    def step_batched(self, tok: torch.Tensor, states: list, rows: int = 1):
        # states are per-game h (GRU) or (h, c) (LSTM), each [layers, rows, D];
        # rows is 1 for a frame token and 64 for square tokens (one per square).
        # None at game start, which nn.RNN treats as zeros -- so we materialize
        # the zeros explicitly and concatenate along the batch axis.
        blank = tok.new_zeros(self.layers, rows, self.dim)
        if self.is_lstm:
            h = torch.cat([blank if s is None else s[0] for s in states], dim=1)
            c = torch.cat([blank if s is None else s[1] for s in states], dim=1)
            state = (h, c)
        else:
            state = torch.cat([blank if s is None else s for s in states], dim=1)
        out, new = self.rnn(tok.unsqueeze(0), state)
        if self.is_lstm:
            new_states = [
                (h.contiguous(), c.contiguous())
                for h, c in zip(new[0].split(rows, dim=1), new[1].split(rows, dim=1))
            ]
        else:
            new_states = [h.contiguous() for h in new.split(rows, dim=1)]
        return out.squeeze(0), new_states


def _pad_token_buffers(tok: torch.Tensor, states: list):
    """Right-pad per-game token buffers into one [Tmax, B, D] batch.

    ``states`` are the growing per-game buffers ``[T_i, 1, D]`` (None before the
    first step); ``tok`` is this step's token for each game. Every mixer that
    consumes a buffer is causal, so position ``T_i`` (the row we read back) can
    never see the zero padding that sits at positions ``> T_i``. That makes the
    batched call mathematically identical to the per-game ``step`` calls, with
    the ragged lengths handled by padding rather than by bucketing.

    Returns ``(buf, lengths)`` where ``lengths[i]`` is the buffer length for
    game ``i`` *including* this step's token.
    """
    lengths = [1 if s is None else s.shape[0] + 1 for s in states]
    tmax = max(lengths)
    b, d = tok.shape
    buf = tok.new_zeros(tmax, b, d)
    for i, s in enumerate(states):
        if s is not None:
            buf[: lengths[i] - 1, i] = s[:, 0]
        buf[lengths[i] - 1, i] = tok[i]
    return buf, lengths


class _TransformerMixer(nn.Module):
    """Causal Transformer encoder over the token sequence."""

    # acting state is the whole token prefix and a step re-runs it, so cost grows
    # with the move number. Batching two games at very different move numbers
    # therefore pays the longer one's cost twice; infer.py groups by length
    # instead of padding them together.
    state_is_prefix = True

    def __init__(self, dim: int, nhead: int, layers: int, max_seq: int):
        super().__init__()
        self.max_seq = max_seq
        # dropout=0: keep the forward deterministic (as the ResNet/GRU paths are),
        # so train/eval/act match and the fast==legacy learner guarantee holds.
        # dim_feedforward = 4*dim (standard ratio) rather than PyTorch's fixed 2048,
        # so the FFN scales with mixer_dim instead of dominating a small model.
        layer = nn.TransformerEncoderLayer(
            dim, nhead, dim_feedforward=4 * dim, dropout=0.0, batch_first=False
        )
        # enable_nested_tensor is a batch_first-only padding-skip optimization;
        # with batch_first=False PyTorch disables it at runtime anyway, so set it
        # explicitly to match reality and silence the spurious startup warning.
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.register_buffer("pos", self._sinusoidal(max_seq, dim), persistent=False)

    @staticmethod
    def _sinusoidal(max_seq: int, dim: int) -> torch.Tensor:
        pe = torch.zeros(max_seq, dim)
        pos = torch.arange(max_seq).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        return pe

    @staticmethod
    def _causal_mask(t: int, device) -> torch.Tensor:
        # bool [T,T]; True = disallowed (upper triangle, excluding diagonal)
        return torch.triu(torch.ones(t, t, dtype=torch.bool, device=device), diagonal=1)

    def sequence(self, tok: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        t = tok.shape[0]
        assert t <= self.max_seq, f"sequence length {t} exceeds max_seq {self.max_seq}"
        x = tok + self.pos[:t].unsqueeze(1)
        attn = self._causal_mask(t, tok.device)
        key_pad = ~mask.transpose(0, 1)  # [B, T]; True = padding
        return self.enc(x, mask=attn, src_key_padding_mask=key_pad)

    def step(self, tok: torch.Tensor, state):
        buf = tok.unsqueeze(0) if state is None else torch.cat([state, tok.unsqueeze(0)], 0)
        t = buf.shape[0]
        assert t <= self.max_seq, f"sequence length {t} exceeds max_seq {self.max_seq}"
        x = buf + self.pos[:t].unsqueeze(1)
        out = self.enc(x, mask=self._causal_mask(t, buf.device))
        return out[-1], buf  # last position is the current step's context

    def step_batched(self, tok: torch.Tensor, states: list, rows: int = 1):
        assert rows == 1, "prefix mixers take one token per frame"
        buf, lengths = _pad_token_buffers(tok, states)
        t = buf.shape[0]
        assert t <= self.max_seq, f"sequence length {t} exceeds max_seq {self.max_seq}"
        x = buf + self.pos[:t].unsqueeze(1)
        out = self.enc(x, mask=self._causal_mask(t, buf.device))
        ctx = torch.stack([out[n - 1, i] for i, n in enumerate(lengths)])
        new_states = [buf[:n, i: i + 1].clone() for i, n in enumerate(lengths)]
        return ctx, new_states


# --- sLSTM vanilla-backend perf patch (bit-identical) -----------------------
# The NX-AI vanilla sLSTM forward is a sequential Python time-loop; its pointwise
# runs ``if torch.all(n == 0.0):`` every step, which forces a device->host sync on
# every timestep of the GPU learner (~T stalls per sequence). The step-0 branch is
# the *only* place it differs: the initial n is 0 and n = fgate*n + igate is
# strictly > 0 afterwards (igate = min(exp(.), 1) > 0). So choosing the branch per
# element with ``torch.where(n == 0, ...)`` gives the same output with no sync.
# It is per element rather than by position because the recurrent xLSTM acting
# step (``_XLSTMRecurrentMixer``) runs this forward one step at a time from a
# carried, non-zero state, and batches games that have just started with games
# that have not. For a whole sequence from a zero state, as the learner and the
# prefix replay run it, the output is bit-identical to the original.
_SLSTM_NOSYNC_INSTALLED = False


def _slstm_pointwise_nosync(Wx, Ry, b, states):
    """Reimplementation of xlstm's vanilla ``slstm_forward_pointwise`` that picks
    the zero-state branch per element instead of with the ``torch.all(n == 0.0)``
    GPU reduction (which syncs). Same ops, same order."""
    from torch.nn.functional import logsigmoid

    raw = Wx + Ry + b
    y, c, n, m = torch.unbind(states.view(4, states.shape[1], -1), dim=0)
    iraw, fraw, zraw, oraw = torch.unbind(raw.view(raw.shape[0], 4, -1), dim=1)
    logfplusm = m + logsigmoid(fraw)
    mnew = torch.where(n == 0.0, iraw, torch.max(iraw, logfplusm))
    ogate = torch.sigmoid(oraw)
    igate = torch.minimum(torch.exp(iraw - mnew), torch.ones_like(iraw))
    fgate = torch.minimum(torch.exp(logfplusm - mnew), torch.ones_like(iraw))
    cnew = fgate * c + igate * torch.tanh(zraw)
    nnew = fgate * n + igate
    ynew = ogate * cnew / nnew
    return (
        torch.stack((ynew, cnew, nnew, mnew), dim=0),
        torch.stack((igate, fgate, zraw, ogate), dim=0),
    )


def _slstm_forward_nosync(x, states, R, b, pointwise_forward, constants={}):
    """Drop-in for ``xlstm.blocks.slstm.cell.slstm_forward`` with the per-timestep
    sync removed. Identical loop, shapes and return value; only the pointwise is
    swapped for the sync-free variant (valid because arch=='xlstm' blocks only ever
    use function=='slstm'). ``pointwise_forward`` is intentionally ignored."""
    del pointwise_forward, constants
    num_states = states.shape[0]
    sequence_dim = x.shape[0]
    num_gates_r = R.shape[1] // R.shape[2]
    hidden_dim = R.shape[2] * R.shape[0]
    num_gates_t = b.shape[0] // hidden_dim
    batch_dim = x.shape[1]
    num_heads = R.shape[0]
    head_dim = R.shape[2]

    assert batch_dim == states.shape[1]
    assert hidden_dim == states.shape[2]

    g = torch.zeros(
        [sequence_dim + 1, num_gates_t, batch_dim, hidden_dim],
        device=x.device, dtype=x.dtype,
    )
    states_all = torch.zeros(
        [num_states, sequence_dim + 1, batch_dim, hidden_dim],
        device=x.device, dtype=x.dtype,
    )
    states_all[:, 0] = states
    for i, Wx_t in enumerate(x.unbind(dim=0)):
        Ry = (
            states[0]
            .reshape(batch_dim, num_heads, 1, -1)
            .matmul(
                R.transpose(1, 2).reshape(1, num_heads, head_dim, num_gates_r * head_dim)
            )
            .reshape(batch_dim, num_heads, num_gates_r, -1)
            .transpose(1, 2)
            .reshape(batch_dim, -1)
        )
        sdtype = states.dtype
        states, gates = _slstm_pointwise_nosync(Wx_t, Ry, b, states)
        states = states.to(dtype=sdtype)
        g[i] = gates
        states_all[:, i + 1] = states

    return states_all, states, g


def _install_slstm_nosync_patch():
    """Idempotently swap the vanilla sLSTM training forward for the sync-free one."""
    global _SLSTM_NOSYNC_INSTALLED
    if _SLSTM_NOSYNC_INSTALLED:
        return
    from xlstm.blocks.slstm import cell as _slstm_cell

    _slstm_cell.slstm_forward = _slstm_forward_nosync
    _SLSTM_NOSYNC_INSTALLED = True


def _build_xlstm_stack(dim, num_blocks, num_heads, max_seq, slstm_at, conv_kernel):
    """Construct an NX-AI ``xLSTMBlockStack`` of alternating mLSTM/sLSTM blocks.

    Imported lazily (only when arch=="xlstm") so the other archs never pay the
    import cost. The xlstm package touches ``torch.utils.cpp_extension`` at import
    time whenever CUDA is visible (to locate the sLSTM CUDA kernel), which raises if
    CUDA_HOME is unset -- so set a harmless placeholder first. We never compile the
    package's kernel (slstm_cuda.py has our own, which run on the GPU for
    ``xlstm_slstm_backend="cuda"``): the sLSTM ``backend="vanilla"`` (pure-PyTorch) path keeps the forward
    deterministic and CPU-runnable, preserving the train==act / fast==legacy
    guarantees; the placeholder is only consulted by the (unused) CUDA compiler.
    """
    import os

    os.environ.setdefault("CUDA_HOME", "/nonexistent/xlstm-vanilla-backend-no-cuda")
    from xlstm import (
        xLSTMBlockStack, xLSTMBlockStackConfig,
        mLSTMBlockConfig, mLSTMLayerConfig,
        sLSTMBlockConfig, sLSTMLayerConfig, FeedForwardConfig,
    )

    _install_slstm_nosync_patch()  # remove the vanilla sLSTM per-timestep GPU sync

    cfg = xLSTMBlockStackConfig(
        mlstm_block=mLSTMBlockConfig(
            mlstm=mLSTMLayerConfig(num_heads=num_heads, conv1d_kernel_size=conv_kernel),
        ),
        slstm_block=sLSTMBlockConfig(
            slstm=sLSTMLayerConfig(
                num_heads=num_heads, backend="vanilla",
                conv1d_kernel_size=conv_kernel, dropout=0.0,
            ),
            feedforward=FeedForwardConfig(proj_factor=1.3, act_fn="gelu", dropout=0.0),
        ),
        num_blocks=num_blocks, embedding_dim=dim, context_length=max_seq,
        slstm_at=list(slstm_at), dropout=0.0, bias=True,
    )
    return xLSTMBlockStack(cfg)


class _XLSTMMixer(nn.Module):
    """Full xLSTM stack (alternating mLSTM/sLSTM blocks, NX-AI package) over the
    token sequence. Pure-PyTorch 'vanilla' backend + dropout=0 keep the forward
    deterministic and CPU-runnable (train==act, fast==legacy guarantees)."""

    state_is_prefix = True  # step replays the prefix; see _TransformerMixer

    def __init__(self, dim, num_blocks, num_heads, max_seq, slstm_at, conv_kernel):
        super().__init__()
        self.max_seq = max_seq
        self.stack = _build_xlstm_stack(
            dim, num_blocks, num_heads, max_seq, slstm_at, conv_kernel
        )

    def sequence(self, tok: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # xLSTM is causal and batch_first; like _RecurrentMixer the padded tail steps
        # are causally after every real step, so their outputs are discarded by the
        # flat<->[T,B] gather and no explicit mask is needed.
        t = tok.shape[0]
        assert t <= self.max_seq, f"sequence length {t} exceeds max_seq {self.max_seq}"
        return self.stack(tok.transpose(0, 1)).transpose(0, 1)  # [T,B,D]

    def step(self, tok: torch.Tensor, state):
        # buffer-reuse (as _TransformerMixer.step) for exact train==act parity: keep
        # the growing token buffer and re-run the causal stack, returning the last
        # position. Cheap because RBC games are short and acting is one game at a time.
        buf = tok.unsqueeze(0) if state is None else torch.cat([state, tok.unsqueeze(0)], 0)
        t = buf.shape[0]
        assert t <= self.max_seq, f"sequence length {t} exceeds max_seq {self.max_seq}"
        out = self.stack(buf.transpose(0, 1)).transpose(0, 1)
        return out[-1], buf

    def step_batched(self, tok: torch.Tensor, states: list, rows: int = 1):
        assert rows == 1, "prefix mixers take one token per frame"
        buf, lengths = _pad_token_buffers(tok, states)
        t = buf.shape[0]
        assert t <= self.max_seq, f"sequence length {t} exceeds max_seq {self.max_seq}"
        out = self.stack(buf.transpose(0, 1)).transpose(0, 1)
        ctx = torch.stack([out[n - 1, i] for i, n in enumerate(lengths)])
        new_states = [buf[:n, i: i + 1].clone() for i, n in enumerate(lengths)]
        return ctx, new_states


# --- recurrent xLSTM state trees --------------------------------------------
# ``xLSTMBlockStack.step`` returns its state as {"block_i": {name: leaf}}, where a
# leaf is a tensor, a tuple of tensors or None. The name says where the batch
# axis is: sLSTM states are [num_states, B, H], while the mLSTM (c, n, m) and the
# conv1d window put the batch first.


def _xlstm_batch_dim(key) -> int:
    return 1 if key == "slstm_state" else 0


def _tree_map(fn, tree, key=None):
    """``fn(tensor, key)`` on every tensor of a state tree; ``key`` is the name of
    the innermost dict entry the tensor sits under."""
    if tree is None:
        return None
    if isinstance(tree, dict):
        return {k: _tree_map(fn, v, k) for k, v in tree.items()}
    if isinstance(tree, (tuple, list)):
        return type(tree)(_tree_map(fn, v, key) for v in tree)
    return fn(tree, key)


def _tree_cat(trees: list, key=None):
    """Concatenate state trees of the same structure along each batch axis."""
    first = trees[0]
    if first is None:
        return None
    if isinstance(first, dict):
        return {k: _tree_cat([t[k] for t in trees], k) for k in first}
    if isinstance(first, (tuple, list)):
        return type(first)(_tree_cat([t[i] for t in trees], key) for i in range(len(first)))
    return torch.cat(trees, dim=_xlstm_batch_dim(key))


def _tree_split(tree, games: int, rows: int) -> list:
    """Split a batched state tree into ``games`` trees of ``rows`` rows each."""
    return [
        _tree_map(
            lambda t, k, i=i: t.narrow(_xlstm_batch_dim(k), i * rows, rows).contiguous(),
            tree,
        )
        for i in range(games)
    ]


class _XLSTMRecurrentMixer(_XLSTMMixer):
    """xLSTM stack trained in parallel but acted with its recurrent ``step``.

    ``_XLSTMMixer`` replays the whole token prefix at every acting step, which
    costs O(T) per step and O(T^2) per game: affordable for a small stack and one
    token per frame, not for a wide stack or 64 square tokens over a 300-turn Fog
    of War game. This mixer carries the stack's own recurrent state instead (the
    mLSTM matrix memory, the sLSTM cell and the causal conv window), so a step
    costs the same at move 1 and move 300.

    The parallel mLSTM form the learner trains with and the recurrent form used
    here are the same function but not the same float operations, so acting
    matches training to float tolerance, not bit for bit
    (``tests/test_temporal_tokens.py`` pins the tolerance).
    """

    state_is_prefix = False

    def step(self, tok: torch.Tensor, state):
        # xLSTMBlockStack.step writes into the dict it is given and the conv1d
        # step shifts its window in place, so hand it a copy: the caller's state
        # must stay valid.
        state = _tree_map(lambda t, _k: t.clone(), state)
        out, new_state = self.stack.step(tok.unsqueeze(1), state)  # [B,1,D]
        return out[:, 0], new_state

    def step_batched(self, tok: torch.Tensor, states: list, rows: int = 1):
        # A game that has not started has state None. The stack's own start state
        # is all zeros (mLSTM c/n/m, sLSTM states, conv window), so a started
        # game's tree filled with zeros stands in for it exactly.
        started = next((s for s in states if s is not None), None)
        batch = None
        if started is not None:
            blank = _tree_map(lambda t, _k: torch.zeros_like(t), started)
            batch = _tree_cat([blank if s is None else s for s in states])
        out, new = self.stack.step(tok.unsqueeze(1), batch)  # cat made fresh tensors
        return out[:, 0], _tree_split(new, len(states), rows)


class TemporalNet(nn.Module):
    is_temporal = True

    def __init__(self, enc: EncodingConfig, net: NetworkConfig):
        super().__init__()
        f = enc.frame_channels
        c = net.channels
        d = net.mixer_dim
        self.token = net.token
        self.square = net.token == "square"
        # the mixer's width: one token of D per frame, or one of square_dim per square
        md = net.square_dim if self.square else d
        # tokens per frame, which is how many mixer rows one game occupies
        self.rows = 64 if self.square else 1
        self.c, self.d = c, md

        # per-frame encoder (shared; applied to every frame independently)
        self.stem = nn.Sequential(
            nn.Conv2d(f, c, 3, padding=1, bias=False),
            _group_norm(c),
            nn.ReLU(inplace=True),
        )
        self.enc_blocks = nn.Sequential(*[ResidualBlockGN(c) for _ in range(net.enc_blocks)])

        # frame map -> token(s); see _encode
        if net.token == "mean":
            self.token_proj = nn.Linear(c, d)
        elif net.token == "flatten":
            self.token_proj = nn.Linear(c * 64, d)
        else:
            self.square_proj = nn.Conv2d(c, md, 1)
            # which square a token is: the mixer weights are shared across squares
            self.square_emb = nn.Parameter(torch.randn(64, md) * 0.02)
            self.global_proj = nn.Linear(c, md) if net.square_global else None

        # temporal mixer over tokens
        if net.arch in ("gru", "lstm"):
            self.mixer = _RecurrentMixer(md, net.mixer_layers, net.arch)
        elif net.arch == "xlstm":
            xlstm_cls = _XLSTMRecurrentMixer if net.xlstm_step == "recurrent" else _XLSTMMixer
            self.mixer = xlstm_cls(
                md, net.mixer_layers, net.nhead, net.max_seq,
                net.xlstm_slstm_at, net.xlstm_conv_kernel,
            )
            if net.xlstm_slstm_backend == "cuda":
                from .slstm_cuda import use_cuda_kernels

                use_cuda_kernels(self.mixer.stack)
        else:
            self.mixer = _TransformerMixer(md, net.nhead, net.mixer_layers, net.max_seq)
        # does a step's cost grow with the move number? batched acting needs to
        # know, so it can group games by prefix length instead of padding them
        self.state_is_prefix = self.mixer.state_is_prefix

        # FiLM: context -> (gamma, beta). Per channel from a frame context; per
        # channel *and square* from square contexts, after a few residual blocks
        # that let each square's memory see its neighbours' within the step.
        if self.square:
            self.readout = nn.Sequential(
                *[ResidualBlockGN(md) for _ in range(net.square_readout_blocks)]
            )
            self.film_sq = nn.Conv2d(md, 2 * c, 1)
        else:
            self.film = nn.Linear(d, 2 * c)

        # heads (own params; same design as DeepNashNet but GroupNorm not BatchNorm)
        self.value_conv = nn.Sequential(
            nn.Conv2d(c, 1, 1, bias=False), _group_norm(1), nn.ReLU(inplace=True),
        )
        self.value_fc = nn.Sequential(
            nn.Linear(64, net.value_hidden), nn.ReLU(inplace=True),
            nn.Linear(net.value_hidden, 1), nn.Tanh(),
        )
        self.sense_conv = nn.Conv2d(c, 1, 1)
        self.move_conv = nn.Conv2d(c, MOVE_PLANES // 64, 1)  # 73 planes
        self.aligned_moves = net.aligned_moves
        self.own_view = OwnView() if net.own_view else None
        self.pass_fc = nn.Linear(c, 1)
        self.piece_head = _piece_head(c, net)

    # -- shared pieces -------------------------------------------------------
    def _encode(self, frames: torch.Tensor):
        # frames: [M, F, 8, 8] -> map [M, C, 8, 8] and token [M, D] (mean,
        # flatten) or tokens [M, 64, square_dim] (square, in a1..h8 order)
        if self.own_view:
            frames = self.own_view.board(frames, OwnView.black(frames))
        h = self.enc_blocks(self.stem(frames))
        if self.token == "mean":
            tok = self.token_proj(h.mean(dim=(2, 3)))
        elif self.token == "flatten":
            tok = self.token_proj(h.flatten(1))
        else:
            tok = self.square_proj(h).flatten(2).transpose(1, 2) + self.square_emb
            if self.global_proj is not None:
                tok = tok + self.global_proj(h.mean(dim=(2, 3))).unsqueeze(1)
        return h, tok

    def _apply_film(self, spatial: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        if self.square:
            # spatial: [M, C, 8, 8]; ctx: [M, 64, square_dim]
            m = ctx.shape[0]
            cmap = self.readout(ctx.transpose(1, 2).reshape(m, self.d, 8, 8))
            gamma, beta = self.film_sq(cmap).chunk(2, dim=1)  # [M, C, 8, 8] each
            return spatial * (1 + gamma) + beta
        # spatial: [..., C, 8, 8]; ctx: [..., D]
        gamma, beta = self.film(ctx).chunk(2, dim=-1)  # [..., C] each
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return spatial * (1 + gamma) + beta

    def _heads(self, fused: torch.Tensor, frames: torch.Tensor):
        # fused: [M, C, 8, 8]; frames: the input [M, F, 8, 8], for its color plane
        m = fused.size(0)
        value = self.value_fc(self.value_conv(fused).reshape(m, 64)).squeeze(-1)
        sense_logits, move_planes = self.sense_conv(fused), self.move_conv(fused)
        if self.own_view:
            black = OwnView.black(frames)
            sense_logits = self.own_view.board(sense_logits, black)
            move_planes = self.own_view.moves(move_planes, black)
        sense_logits = sense_logits.reshape(m, 64)
        move_planes = _flatten_moves(move_planes, self.aligned_moves)  # [M, 4672]
        pass_logit = self.pass_fc(fused.mean(dim=(2, 3)))  # [M, 1]
        move_logits = torch.cat([move_planes, pass_logit], dim=1)  # [M, 4673]
        return value, sense_logits, move_logits

    # -- training entry (batched sequences) ----------------------------------
    def forward(self, seq: torch.Tensor, mask: torch.Tensor, pieces: bool = False,
                index: torch.Tensor | None = None):
        # pieces: also return the piece head's output (training only)
        # seq: [T, B, F, 8, 8]; mask (valid): [T, B] bool
        # index: positions t * B + b of the valid frames. Everything but the mixer then
        # runs on these frames only, instead of on the padding of the shorter games too,
        # and the outputs are flat, [len(index), *], in the order of index.
        t, b = seq.shape[0], seq.shape[1]
        frames = seq.reshape(t * b, *seq.shape[2:])
        if index is not None:
            frames = frames[index]
        spatial, tok = self._encode(frames)
        if index is not None:  # the mixer wants whole sequences: zeros for the padding
            tok = tok.new_zeros(t * b, *tok.shape[1:]).index_copy(0, index, tok)
        if self.square:
            # every square of every game is its own sequence for the mixer:
            # [T*B, 64, d] -> [T, B*64, d], and the mask follows its game
            tok = tok.reshape(t, b * 64, self.d)
            sq_mask = mask.unsqueeze(-1).expand(t, b, 64).reshape(t, b * 64)
            ctx = self.mixer.sequence(tok, sq_mask).reshape(t * b, 64, self.d)
        else:
            tok = tok.view(t, b, self.d)
            ctx = self.mixer.sequence(tok, mask).reshape(t * b, self.d)  # (causal)
        if index is not None:
            ctx = ctx[index]
        fused = self._apply_film(spatial, ctx)
        out = self._heads(fused, frames)
        if pieces:
            out = (*out, self.piece_head(fused))
        if index is not None:
            return out
        value, *rest = out
        return (value.view(t, b), *(x.view(t, b, -1) for x in rest))

    # -- acting entry (one frame + carried state) ----------------------------
    def _mix_step(self, tok: torch.Tensor, step_fn):
        # square tokens [B, 64, d] go through the mixer as B*64 rows
        if not self.square:
            return step_fn(tok)
        b = tok.shape[0]
        ctx, new = step_fn(tok.reshape(b * 64, self.d))
        return ctx.reshape(b, 64, self.d), new

    def step(self, frame: torch.Tensor, state):
        # frame: [B, F, 8, 8] (B is 1 at acting time)
        spatial, tok = self._encode(frame)
        ctx, new_state = self._mix_step(tok, lambda x: self.mixer.step(x, state))
        fused = self._apply_film(spatial, ctx)  # [B, C, 8, 8]
        value, sense_logits, move_logits = self._heads(fused, frame)
        return value, sense_logits, move_logits, new_state

    def step_batched(self, frames: torch.Tensor, states: list):
        """One acting step for B *independent* games at once.

        ``step`` carries a single game's state, so an actor playing one game at a
        time queries the net at batch 1 -- the worst shape for the conv encoder.
        This variant takes one frame and one mixer state per game and returns a
        state per game, letting an actor process interleave several games behind
        a single batched forward (see ``infer.InferenceBatcher``). The mixers are
        causal, so batching ragged game lengths by padding is exact, not an
        approximation -- ``tests/test_batched_actor.py`` pins that against ``step``.
        """
        spatial, tok = self._encode(frames)
        ctx, new_states = self._mix_step(
            tok, lambda x: self.mixer.step_batched(x, states, self.rows)
        )
        fused = self._apply_film(spatial, ctx)  # [B, C, 8, 8]
        value, sense_logits, move_logits = self._heads(fused, frames)
        return value, sense_logits, move_logits, new_states


def make_net(enc: EncodingConfig, net: NetworkConfig) -> nn.Module:
    """Build the network selected by ``net.arch``.

    ``resnet`` -> the original channel-stacked :class:`DeepNashNet`.
    ``gru`` / ``lstm`` / ``transformer`` / ``xlstm`` -> the whole-game
    streaming-state :class:`TemporalNet`, whose mixer is chosen by the same
    ``arch`` string.
    """
    check_network(net)
    if net.arch == "resnet":
        return DeepNashNet(enc, net)
    if net.arch in ("gru", "lstm", "transformer", "xlstm"):
        return TemporalNet(enc, net)
    raise ValueError(
        f"unknown network.arch {net.arch!r} "
        "(expected one of: resnet, gru, lstm, transformer, xlstm)"
    )
