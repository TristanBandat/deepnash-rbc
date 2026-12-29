"""Token modes of TemporalNet and the recurrent xLSTM acting step.

What is pinned here:

  1. Acting equals training: ``step`` called frame by frame gives what the
     batched training ``forward`` gives, for every token mode and xLSTM stack.
     Exact up to float noise for the LSTM/GRU paths, to a stated tolerance for the
     recurrent xLSTM, whose parallel and recurrent forms are different float ops.
  2. ``step_batched`` over games that start and end at different times equals the
     games stepped alone, including games whose state is still None.
  3. Square memory keeps its square: what happened on one square in the past does
     not reach the FiLM of a square the encoder cannot see from there.
  4. Pinned runs from before these knobs build the same network and load their
     checkpoints unchanged.
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from deepnash_rbc import network
from deepnash_rbc.config import Config, check_network, config_from_dict
from deepnash_rbc.encoding.observation import FRAME_CHANNELS
from deepnash_rbc.network import make_net

SPECS = {
    "lstm-mean": dict(arch="lstm"),
    "lstm-flatten": dict(arch="lstm", token="flatten"),
    "lstm-square": dict(arch="lstm", token="square"),
    "gru-square": dict(arch="gru", token="square", square_global=False),
    "xlstm-flatten-prefix": dict(arch="xlstm", token="flatten"),
    "xlstm-mlstm-recurrent": dict(arch="xlstm", xlstm_step="recurrent", xlstm_slstm_at=()),
    "xlstm-mixed-recurrent": dict(arch="xlstm", xlstm_step="recurrent", xlstm_slstm_at=(1,)),
    "xlstm-slstm-recurrent": dict(arch="xlstm", xlstm_step="recurrent", xlstm_slstm_at=(0, 1)),
    "xlstm-square-recurrent": dict(
        arch="xlstm", xlstm_step="recurrent", token="square", xlstm_slstm_at=(1,)),
}

# recurrent and parallel xLSTM are the same function in different float ops
TOL = {"rtol": 1e-4, "atol": 1e-4}


def _cfg(**overrides) -> Config:
    cfg = Config()
    cfg.encoding.history = 1
    net = cfg.network
    net.channels = 16
    net.blocks = 1
    net.enc_blocks = 1
    net.mixer_dim = 32
    net.mixer_layers = 2
    net.nhead = 2
    net.square_dim = 16
    for key, value in overrides.items():
        setattr(net, key, value)
    return cfg


def _net(**overrides):
    torch.manual_seed(0)
    cfg = _cfg(**overrides)
    try:
        net = make_net(cfg.encoding, cfg.network)
    except (ImportError, OSError) as e:  # xlstm is an optional dependency
        pytest.skip(f"{cfg.network.arch} unavailable: {e}")
    return net.eval()


def _frames(*shape):
    return torch.randn(*shape, FRAME_CHANNELS, 8, 8)


@pytest.mark.parametrize("spec", SPECS)
def test_steps_match_training_forward(spec):
    net = _net(**SPECS[spec])
    torch.manual_seed(1)
    t, b = 7, 3
    seq = _frames(t, b)
    with torch.no_grad():
        value, sense, move = net(seq, torch.ones(t, b, dtype=torch.bool))
        for g in range(b):
            state = None
            for i in range(t):
                v, s, m, state = net.step(seq[i, g: g + 1], state)
                torch.testing.assert_close(v, value[i, g: g + 1], **TOL)
                torch.testing.assert_close(s, sense[i, g: g + 1], **TOL)
                torch.testing.assert_close(m, move[i, g: g + 1], **TOL)


@pytest.mark.parametrize("spec", [*SPECS, "transformer"])
def test_leaving_out_the_padding_changes_nothing(spec, monkeypatch):
    """Outputs and gradients of games sorted into blocks are those of the padded calculation.
    In double precision, so that only a real difference could fail it."""
    monkeypatch.setattr(network, "BLOCK_COST", 1)
    lengths, t = [7, 2, 4, 2], 7
    mask = torch.arange(t).unsqueeze(1) < torch.tensor(lengths)
    torch.manual_seed(1)
    seq = _frames(t, 4).double() * mask.view(t, 4, 1, 1, 1)
    results = []
    for sorted_in in (False, True):
        net = _net(**SPECS.get(spec, {"arch": spec})).double()
        with torch.no_grad():
            for p in net.parameters():  # weights of zero would hide a mistake
                p.add_(0.05 * torch.ones_like(p))
        if sorted_in:
            place, blocks = network.sequence_layout(lengths, net.rows)
            assert blocks == [(2, 2), (4, 1), (7, 1)]
            frames = seq.transpose(0, 1)[mask.T]  # one game after the other
            out = net(frames, layout=(torch.from_numpy(np.concatenate(place)), blocks))
        else:
            out = [x.transpose(0, 1)[mask.T] for x in net(seq, mask)]
        sum((x * torch.linspace(0, 1, x.numel(), dtype=x.dtype).view_as(x)).sum() for x in out).backward()
        results.append((out, [p.grad for p in net.parameters()]))
    for old, new in zip(*results):
        for a, b in zip(old, new):
            assert (a is None) == (b is None)
            if a is not None:
                torch.testing.assert_close(a, b, rtol=1e-9, atol=1e-9)


def test_layout_gives_every_frame_its_own_place():
    rng = np.random.default_rng(0)
    for rows in (1, 64):
        for _ in range(20):
            lengths = rng.integers(1, 90, size=rng.integers(1, 33)).tolist()
            place, blocks = network.sequence_layout(lengths, rows)
            flat = np.concatenate(place)
            size = sum(t * b for t, b in blocks)
            assert len(set(flat)) == len(flat) == sum(lengths) and flat.max() < size
            assert size <= max(lengths) * len(lengths) and sum(b for _, b in blocks) == len(lengths)
            edges = np.cumsum([0] + [t * b for t, b in blocks])
            for p in place:  # a game stays in one column of one block, from its first row on
                k = np.searchsorted(edges, p[0], side="right") - 1
                b = blocks[k][1]
                assert p[0] - edges[k] < b and (np.diff(p) == b).all() and p[-1] < edges[k + 1]


@pytest.mark.parametrize("spec", SPECS)
def test_step_batched_with_staggered_games(spec):
    """Games join and leave the batch at different times; some states are None."""
    net = _net(**SPECS[spec])
    torch.manual_seed(2)
    starts, lengths = [0, 2, 3], [5, 4, 1]
    frames = [_frames(n, 1) for n in lengths]

    reference = []
    with torch.no_grad():
        for game in frames:
            state, outs = None, []
            for frame in game:
                v, s, m, state = net.step(frame, state)
                outs.append((v, s, m))
            reference.append(outs)

        states = [None] * len(frames)
        for t in range(max(s + n for s, n in zip(starts, lengths))):
            live = [g for g, (s, n) in enumerate(zip(starts, lengths)) if s <= t < s + n]
            if not live:
                continue
            x = torch.cat([frames[g][t - starts[g]] for g in live])
            v, s, m, new = net.step_batched(x, [states[g] for g in live])
            for slot, g in enumerate(live):
                states[g] = new[slot]
                ref = reference[g][t - starts[g]]
                for a, bb in zip(ref, (v, s, m)):
                    torch.testing.assert_close(a, bb[slot: slot + 1], **TOL)


@pytest.mark.parametrize("spec", ["lstm-square", "xlstm-mixed-recurrent"])
def test_step_leaves_the_callers_state_alone(spec):
    net = _net(**SPECS[spec])
    torch.manual_seed(3)
    with torch.no_grad():
        _, _, _, state = net.step(_frames(1), None)
        frame = _frames(1)
        first = net.step(frame, state)[:3]
        again = net.step(frame, state)[:3]
    for a, b in zip(first, again):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("arch", ["lstm", "xlstm"])
def test_square_memory_stays_on_its_square(arch):
    """A past change to a1's token moves a1's FiLM now, and not h8's.

    This pins the memory path, from the square tokens to the FiLM: with no
    readout blocks nothing in it mixes squares, so h8 is out of reach of a1. (The
    frame encoder is not local in this sense: its GroupNorm statistics span the
    board, as they do in every token mode.)
    """
    extra = {"xlstm_step": "recurrent", "xlstm_slstm_at": (1,)} if arch == "xlstm" else {}
    net = _net(arch=arch, token="square", square_global=False,
               square_readout_blocks=0, **extra)
    torch.manual_seed(4)
    tokens = torch.randn(3, 1, 64, net.d)  # [T, B, square, d]
    changed = tokens.clone()
    # first step, square a1; random, since a constant shift is lost to LayerNorm
    changed[0, 0, 0] += 3.0 * torch.randn(net.d)

    def gamma_now(x):
        state = None
        with torch.no_grad():
            for i in range(x.shape[0]):
                ctx, state = net._mix_step(x[i], lambda t: net.mixer.step(t, state))
            cmap = net.readout(ctx.transpose(1, 2).reshape(1, net.d, 8, 8))
            return net.film_sq(cmap).chunk(2, dim=1)[0][0]  # [C, 8, 8]

    before, after = gamma_now(tokens), gamma_now(changed)
    assert not torch.allclose(before[:, 0, 0], after[:, 0, 0])
    torch.testing.assert_close(before[:, 7, 7], after[:, 7, 7], rtol=0, atol=0)


@pytest.mark.parametrize(
    "overrides, message",
    [
        (dict(token="pooled"), "unknown network.token"),
        (dict(xlstm_step="replay"), "unknown network.xlstm_step"),
        (dict(arch="resnet", token="flatten"), "not resnet"),
        (dict(arch="transformer", token="square"), "needs arch gru, lstm or xlstm"),
        (dict(arch="xlstm", token="square"), "xlstm_step 'recurrent'"),
    ],
)
def test_impossible_combinations_are_rejected(overrides, message):
    with pytest.raises(ValueError, match=message):
        check_network(_cfg(**overrides).network)


def test_defaults_keep_the_old_network():
    """No new knob set: the mean token and per-channel FiLM of before."""
    net = _net(arch="xlstm")
    params = dict(net.named_parameters())
    assert params["token_proj.weight"].shape == (32, 16)
    assert params["film.weight"].shape == (2 * 16, 32)
    assert not any(k.startswith(("square_", "readout", "film_sq")) for k in params)
    assert net.state_is_prefix  # xlstm_step defaults to the prefix replay


@pytest.mark.parametrize("version", ["0.76.0", "0.77.0"])
def test_pinned_runs_still_load(version):
    """A run pinned before these knobs builds its net and loads strictly."""
    import json

    folder = os.path.join("checkpoints", f"v{version}")
    ckpts = sorted(f for f in os.listdir(folder) if f.endswith(".pt")) if os.path.isdir(folder) else []
    if not ckpts:
        pytest.skip(f"no checkpoints of v{version} here")
    with open(os.path.join(folder, "config.json")) as f:
        cfg = config_from_dict(json.load(f))
    try:
        net = make_net(cfg.encoding, cfg.network)
    except (ImportError, OSError) as e:
        pytest.skip(f"{cfg.network.arch} unavailable: {e}")
    state = torch.load(os.path.join(folder, ckpts[0]), map_location="cpu", weights_only=False)
    net.load_state_dict(state["net"])  # strict: same names, same shapes
