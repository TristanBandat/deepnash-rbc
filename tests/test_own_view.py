"""network.own_view: both colours see the board from their own side."""

from __future__ import annotations

import chess
import numpy as np
import pytest
import torch

from deepnash_rbc.config import Config, EncodingConfig, NetworkConfig, TrainConfig, apply_variant
from deepnash_rbc.encoding.moves import MOVE_ACTIONS, PASS_INDEX, move_to_index
from deepnash_rbc.network import make_net
from deepnash_rbc.replay import MOVE, SENSE
from deepnash_rbc.rnad.trainer import RNaDLearner
from deepnash_rbc.selfplay import collect

CASES = [("resnet", "mean"), ("lstm", "square"), ("xlstm", "square"), ("xlstm", "flatten")]


def tiny(arch, token, variant="fow", **kw) -> Config:
    cfg = Config(encoding=EncodingConfig(history=2, variant=variant),
                 network=NetworkConfig(arch=arch, channels=16, blocks=1, enc_blocks=1,
                                       value_hidden=16, mixer_dim=16, square_dim=16, token=token,
                                       xlstm_step="recurrent",
                                       **{"aligned_moves": True, "own_view": True, **kw}),
                 train=TrainConfig(device="cpu", fow_max_turns=15))
    return apply_variant(cfg)


def mirrored_actions():
    """index of a move -> index of the same move with the ranks turned over"""
    out = np.full(MOVE_ACTIONS, -1)
    out[PASS_INDEX] = PASS_INDEX
    moves = [chess.Move(f, t) for f in chess.SQUARES for t in chess.SQUARES if f != t]
    moves += [chess.Move(f, t, p) for f, t in ((m.from_square, m.to_square) for m in moves)
              if abs(f // 8 - t // 8) == 1 and abs(f % 8 - t % 8) <= 1 for p in (2, 3, 4)]
    for m in moves:
        try:
            i = move_to_index(m)
        except ValueError:  # no chess piece moves like that
            continue
        out[i] = move_to_index(chess.Move(chess.square_mirror(m.from_square),
                                          chess.square_mirror(m.to_square), m.promotion))
    return out


@pytest.mark.parametrize("variant", ["fow", "rbc"])
@pytest.mark.parametrize("arch,token", CASES)
def test_black_gets_the_mirrored_policy_of_white(arch, token, variant):
    torch.manual_seed(0)
    cfg = tiny(arch, token, variant)
    net = make_net(cfg.encoding, cfg.network).eval()
    f = cfg.encoding.frame_channels
    with torch.no_grad():  # all else equal, so without the color itself
        net.stem[0].weight[:, f - 1::f] = 0
    white = torch.randint(0, 2, (5, net.stem[0].in_channels, 8, 8)).float()
    white[:, f - 1::f] = 1
    black = white.flip(2)
    black[:, f - 1::f] = 0

    def run(x):
        with torch.no_grad():
            if arch == "resnet":
                return net(x)
            return [y[:, 0] for y in net(x[:, None], torch.ones(5, 1, dtype=torch.bool))]

    (v, s, m), (v_b, s_b, m_b) = run(white), run(black)
    pairs = mirrored_actions()
    known = pairs >= 0
    assert known.sum() > 1900
    assert torch.allclose(v, v_b, atol=1e-5)
    assert torch.allclose(m[:, known], m_b[:, pairs[known]], atol=1e-5)
    assert torch.allclose(s.reshape(5, 8, 8), s_b.reshape(5, 8, 8).flip(1), atol=1e-5)
    # without the option the two differ
    net.own_view = None
    assert not torch.allclose(run(white)[2][:, known], run(black)[2][:, pairs[known]], atol=1e-3)


@pytest.mark.parametrize("variant", ["fow", "rbc"])
@pytest.mark.parametrize("arch,token", CASES)
def test_acting_and_learning_agree(arch, token, variant):
    """The policy recorded in self-play is the one the learner computes for the same step."""
    cfg = tiny(arch, token, variant)
    torch.manual_seed(0)
    net = make_net(cfg.encoding, cfg.network).eval()
    trajs = collect(net, torch.device("cpu"), cfg, 1)
    learner = RNaDLearner(cfg, net, torch.device("cpu"))
    col = learner.collate(trajs)
    net.eval()
    with torch.no_grad():
        if arch == "resnet":
            _, sense, move = net(learner._to_device(col)[0])
        else:
            frames, layout, *_ = learner._to_device_seq(col)
            _, sense, move = net(frames, layout=layout)
    steps = [s for t in trajs for s in t]
    assert {s.head for s in steps} == ({SENSE, MOVE} if variant == "rbc" else {MOVE})
    for i, step in enumerate(steps):
        y = (sense if step.head == SENSE else move)[i]
        legal = torch.as_tensor(np.asarray(step.legal))
        logp = y[legal].log_softmax(0)[legal == step.action]
        assert float(logp) == pytest.approx(step.behavior_logprob, abs=1e-3)
    assert np.isfinite(learner.update(trajs)["loss"])


def test_needs_aligned_moves():
    with pytest.raises(ValueError):
        tiny("lstm", "square", aligned_moves=False)
