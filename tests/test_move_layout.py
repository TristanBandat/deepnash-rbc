"""network.aligned_moves: a move's score comes from the square the move starts from."""

from __future__ import annotations

import chess
import pytest
import torch

from deepnash_rbc.config import EncodingConfig, NetworkConfig
from deepnash_rbc.encoding.moves import MOVE_PLANES, PASS_INDEX, PLANES_PER_SQUARE, move_to_index
from deepnash_rbc.network import _flatten_moves, make_net


def test_every_action_is_read_from_its_own_square_and_plane():
    planes = torch.arange(MOVE_PLANES).reshape(1, PLANES_PER_SQUARE, 8, 8)
    flat = _flatten_moves(planes, True)[0]
    for i in range(MOVE_PLANES):
        square, plane = divmod(i, PLANES_PER_SQUARE)
        assert flat[i] == planes[0, plane, square // 8, square % 8]


def test_old_checkpoints_keep_their_order():
    planes = torch.randn(3, PLANES_PER_SQUARE, 8, 8)
    assert torch.equal(_flatten_moves(planes, False), planes.reshape(3, -1))
    assert not NetworkConfig().aligned_moves


@pytest.mark.parametrize("arch,token", [("resnet", "mean"), ("lstm", "square")])
def test_network_scores_a_move_at_its_from_square(arch, token):
    enc = EncodingConfig(history=1, variant="fow", frame_channels=28)
    net = make_net(enc, NetworkConfig(arch=arch, channels=8, blocks=1, enc_blocks=1,
                                      value_hidden=8, mixer_dim=16, square_dim=8, token=token,
                                      aligned_moves=True)).eval()
    with torch.no_grad():  # a move output that only knows the square it is computed on
        net.move_conv.weight.zero_()
        net.move_conv.register_forward_hook(
            lambda m, x, y: y + torch.arange(64.0).reshape(1, 1, 8, 8))
        net.move_conv.bias.zero_()
        x = torch.zeros(1, 28, 8, 8)
        out = (net(x) if arch == "resnet" else
               net(x[None], torch.ones(1, 1, dtype=torch.bool)))[2].reshape(-1)
    assert len(out) == PASS_INDEX + 1
    for uci in ("e2e4", "g1f3", "a1a8", "h7h8n", "b7a8q"):
        move = chess.Move.from_uci(uci)
        assert out[move_to_index(move)] == move.from_square
