"""Fog of War trajectories through the (variant-agnostic) R-NaD learner."""

from __future__ import annotations

import copy
import random
from dataclasses import asdict
from pathlib import Path

import chess
import numpy as np
import pytest
import torch

from deepnash_rbc.checkpoints import checkpoint_variant, ensure_version_config
from deepnash_rbc.cli import config_from_args
from deepnash_rbc.config import Config, EncodingConfig, NetworkConfig, TrainConfig, apply_variant
from deepnash_rbc.encoding.moves import PASS_INDEX
from deepnash_rbc.fow.encoding import FOW_FRAME_CHANNELS
from deepnash_rbc.fow.play import load_openings, play_fow_game, random_opening
from deepnash_rbc.fow.player import FowPlayer
from deepnash_rbc.fow.rules import FowGame
from deepnash_rbc.network import make_net
from deepnash_rbc.play_session import load_net
from deepnash_rbc.replay import MOVE, Step, Trajectory
from deepnash_rbc.rnad.trainer import RNaDLearner
from deepnash_rbc.selfplay import _note_losses, collect

CPU = torch.device("cpu")


def tiny(arch="resnet", full_action=True) -> Config:
    cfg = Config(
        encoding=EncodingConfig(history=4, variant="fow"),
        network=NetworkConfig(arch=arch, channels=16, blocks=1, enc_blocks=1,
                              value_hidden=16, mixer_dim=32),
        train=TrainConfig(device="cpu", fow_max_turns=15),
    )
    cfg.rnad.full_action_neurd = full_action
    return apply_variant(cfg)


def trajectories(cfg, n_games=3):
    torch.manual_seed(0)
    trajs = collect(make_net(cfg.encoding, cfg.network), CPU, cfg, n_games)
    assert len(trajs) == 2 * n_games
    return trajs


def test_self_play_records_one_move_step_per_turn():
    for t in trajectories(tiny()):
        assert len(t) == len(t.frames) > 0
        assert {s.head for s in t} == {MOVE}
        assert [s.turn for s in t] == list(range(len(t)))
        assert all(PASS_INDEX not in s.legal and s.action in s.legal for s in t)
        assert all(np.array_equal(s.obs, f) for s, f in zip(t, t.frames))


def test_outcomes_are_zero_sum():
    trajs = trajectories(tiny(), n_games=6)
    assert all(w.z == -b.z for w, b in zip(trajs[::2], trajs[1::2]))


@pytest.mark.parametrize("full_action", [True, False])
def test_fast_matches_legacy(full_action):
    cfg = tiny(full_action=full_action)
    trajs = trajectories(cfg)
    net = make_net(cfg.encoding, cfg.network)
    out = []
    for fast in (False, True):
        learner = RNaDLearner(cfg, copy.deepcopy(net), CPU, fast=fast)
        out.append((learner.update(trajs), learner.net))
    (legacy, net_l), (fast, net_f) = out
    for k in ("loss", "policy_loss", "value_loss", "entropy"):
        assert legacy[k] == pytest.approx(fast[k], abs=1e-5)
    for p, q in zip(net_l.parameters(), net_f.parameters()):
        assert torch.allclose(p, q, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("arch", ["resnet", "gru", "lstm", "transformer", "xlstm"])
def test_every_architecture_learns_from_fow_games(arch):
    cfg = tiny(arch)
    trajs = trajectories(cfg, n_games=1)
    net = make_net(cfg.encoding, cfg.network)
    before = copy.deepcopy(net.state_dict())
    stats = RNaDLearner(cfg, net, CPU).update(trajs)
    assert np.isfinite(stats["loss"])
    assert any(not torch.equal(before[k], v) for k, v in net.state_dict().items())


def test_learner_rebuilds_the_stack_the_actor_saw():
    cfg = tiny()
    net = make_net(cfg.encoding, cfg.network).eval()
    seen = {True: [], False: []}

    class Spy(FowPlayer):
        def _forward(self):
            seen[self.color].append(self.encoder.tensor())
            return super()._forward()

    players = [Spy(net, CPU, history=cfg.encoding.history) for _ in range(2)]
    play_fow_game(*players, max_turns=10)
    learner = RNaDLearner(cfg, net, CPU)
    obs = learner._to_device(learner.collate([p.trajectory for p in players]))[0]
    assert np.array_equal(obs.numpy(), np.stack(seen[True] + seen[False]))


def test_checkpoint_keeps_the_variant(tmp_path):
    cfg = tiny("gru")
    net = make_net(cfg.encoding, cfg.network)
    path = tmp_path / "c.pt"
    torch.save({"net": net.state_dict(), "net_cfg": asdict(cfg.network),
                "enc_cfg": asdict(cfg.encoding)}, path)
    _, enc = load_net(str(path), CPU)
    assert (enc.variant, enc.frame_channels) == ("fow", FOW_FRAME_CHANNELS)

    ensure_version_config(str(tmp_path), cfg, version="9.0.0")
    assert checkpoint_variant(tmp_path / "v9.0.0" / "x.pt") == "fow"
    assert checkpoint_variant(path) == "rbc"  # no manifest: predates variants
    with pytest.raises(RuntimeError, match="variant"):
        rbc = copy.deepcopy(cfg)
        rbc.encoding.variant = "rbc"
        ensure_version_config(str(tmp_path), apply_variant(rbc), version="9.0.0")


def test_variant_flag_sets_dependent_fields():
    assert config_from_args([]).encoding.frame_channels == 19
    for argv in (["--variant", "fow"], ["--set", "encoding.variant=fow"]):
        cfg = config_from_args(argv)
        assert cfg.encoding.frame_channels == FOW_FRAME_CHANNELS
        assert "trout" not in cfg.train.eval_opponents
    with pytest.raises(ValueError, match="max_seq"):
        config_from_args(["--variant", "fow", "--arch", "transformer",
                          "--set", "train.fow_max_turns=600"])
    with pytest.raises(ValueError, match="variant"):
        config_from_args(["--set", "encoding.variant=nope"])


def test_random_openings_are_history_but_not_steps():
    cfg = tiny()
    cfg.train.fow_opening_share, cfg.train.fow_opening_moves = 1.0, 6
    random.seed(0)
    trajs = trajectories(cfg, n_games=8)
    skipped = {len(t.frames) - len(t) for t in trajs}
    assert skipped <= set(range(1, 7)) and len(skipped) > 1
    for t in trajs:
        k = len(t.frames) - len(t)
        assert [s.turn for s in t] == list(range(k, len(t.frames)))
        assert all(np.array_equal(s.obs, f) for s, f in zip(t, t.frames[k:]))


def test_learner_rebuilds_the_stacks_the_actor_saw_after_an_opening():
    cfg = tiny()
    cfg.train.fow_opening_share = 1.0
    net = make_net(cfg.encoding, cfg.network).eval()
    seen = []
    net.register_forward_pre_hook(lambda _, args: seen.append(args[0].clone()))
    player_a, player_b = (FowPlayer(net, CPU, history=4) for _ in range(2))
    game = play_fow_game(player_a, player_b, max_turns=10, opening=random_opening(5))
    assert game.num_turns() > 10
    learner = RNaDLearner(cfg, net, CPU)
    for i, player in enumerate((player_a, player_b)):
        stacks = learner._to_device(learner.collate([player.trajectory]))[0]
        assert torch.equal(stacks.float(), torch.cat(seen[i::2]))


@pytest.mark.parametrize("arch, extra", [
    ("lstm", {}), ("lstm", {"token": "square"}), ("transformer", {}), ("xlstm", {}),
    ("xlstm", {"token": "square", "xlstm_step": "recurrent"}),
])
@pytest.mark.parametrize("budget", [0, 30])
def test_sequence_learner_sees_the_opening_the_actor_saw(arch, extra, budget):
    if arch == "xlstm":
        pytest.importorskip("xlstm")
    cfg = tiny(arch)
    for k, v in extra.items():
        setattr(cfg.network, k, v)
    cfg.train.fow_opening_share, cfg.train.fow_opening_moves = 0.7, 6
    cfg.train.max_batch_frames = budget
    random.seed(0)
    torch.manual_seed(0)
    net = make_net(cfg.encoding, cfg.network).eval()
    trajs = collect(net, CPU, cfg, 4)
    assert {t.context > 0 for t in trajs} == {True, False}
    learner = RNaDLearner(cfg, net, CPU)
    net.eval()
    parts = learner._split_for_budget(learner.collate(trajs))
    assert (len(parts) > 1) == (budget > 0)
    for part in parts:
        frames, layout, _, actions, logp, legals = learner._to_device_seq(part)
        assert len(actions) == sum(part.lengths)
        assert len(frames) == sum(len(t.frames) for t in part.trajectories)
        with torch.no_grad():
            moves = net(frames, layout=layout)[2]
        for logits, action, seen, legal in zip(moves, actions, logp, legals):
            legal = torch.from_numpy(legal)
            again = logits[legal].log_softmax(0)[legal == action]
            assert float(again) == pytest.approx(float(seen), abs=1e-4)


@pytest.mark.parametrize("arch", ["resnet", "lstm"])
def test_learner_accepts_random_openings(arch):
    cfg = tiny(arch)
    cfg.train.fow_opening_share = 1.0
    out = RNaDLearner(cfg, make_net(cfg.encoding, cfg.network), CPU).update(trajectories(cfg))
    assert np.isfinite(out["loss"])


def test_fixed_opponent_plays_the_other_side():
    cfg = tiny()
    cfg.train.fow_opponent = "attacker"
    apply_variant(cfg)
    random.seed(0)
    torch.manual_seed(0)
    net = make_net(cfg.encoding, cfg.network)
    trajs = collect(net, CPU, cfg, 12)
    assert len(trajs) == 12 and {t.white for t in trajs} == {True, False}
    assert all(t.end and len(t) for t in trajs)
    # an untrained net loses the decided games, so z is the network's own result
    assert sum(t.z for t in trajs) < 0
    assert np.isfinite(RNaDLearner(cfg, net, CPU).update(trajs)["loss"])


def test_fixed_opponent_is_checked():
    with pytest.raises(ValueError, match="fow_opponent"):
        config_from_args(["--set", "encoding.variant=fow", "--set", "train.fow_opponent=nope"])
    with pytest.raises(ValueError, match="fow_opponent"):
        config_from_args(["--set", "train.fow_opponent=attacker"])


@pytest.mark.parametrize("field, value", [("fow_opening_share", 1.5), ("fow_opening_moves", 0),
                                          ("fow_opening_moves", 101)])
def test_opening_settings_are_checked(field, value):
    cfg = tiny()
    cfg.train.fow_opening_share, cfg.train.fow_max_turns = 0.5, 300
    setattr(cfg.train, field, value)
    with pytest.raises(ValueError, match=field):
        apply_variant(cfg)


def test_openings_from_a_file(tmp_path):
    lines = ["e2e4 e7e5 g1f3 b8c6", "d2d4 d7d5"]
    path = tmp_path / "openings.txt"
    path.write_text("\n".join(lines) + "\n")
    cfg = tiny()
    cfg.train.fow_opening_share, cfg.train.fow_opening_file = 1.0, str(path)
    random.seed(0)
    trajs = trajectories(cfg, n_games=8)
    assert {len(t.frames) - len(t) for t in trajs} == {1, 2}


def test_empty_opening_file_is_refused(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("\n")
    with pytest.raises(ValueError, match="no openings"):
        load_openings(str(path))


@pytest.mark.parametrize("name", ["fow_balanced.txt", "fow_balanced_test.txt"])
def test_shipped_openings_can_be_played(name):
    for opening in load_openings(str(Path(__file__).parents[1] / "openings" / name)):
        game = FowGame()
        for move in opening:
            game.push(move)
        assert not game.is_over()


def test_lost_pieces_are_counted_from_each_players_side():
    game = FowGame()
    trajs = [Trajectory(), Trajectory()]
    moves = "e2e4 d7d5 e4d5 d8d5 b1c3 d5e5 f1e2 e5e2".split()
    frame = np.zeros((1, 8, 8), dtype=np.uint8)
    for i, uci in enumerate(moves):
        if i >= 2:  # the first move of each side is a decided opening
            trajs[i % 2].add(Step(frame, MOVE, np.array([0]), 0, 0.0, turn=i // 2))
        game.push(chess.Move.from_uci(uci))
    _note_losses(trajs, game, moves=1)
    white, black = trajs
    pawn, bishop, enemy = 0, 2, 6
    # white: takes a pawn and loses one, then nothing, then loses the bishop
    want = np.zeros((3, 12))
    want[0, [pawn, enemy + pawn]] = 1
    want[2, bishop] = 1
    assert np.array_equal(white.lost, want)
    # black: takes a pawn, then nothing, then takes the bishop at the end of the game
    want = np.zeros((3, 12))
    want[0, enemy + pawn] = 1
    want[2, enemy + bishop] = 1
    assert np.array_equal(black.lost, want)
    _note_losses(trajs, game, moves=50)  # looks no further than the end
    assert white.lost[0, [pawn, bishop, enemy + pawn]].tolist() == [1, 1, 1]


@pytest.mark.parametrize("arch, extra", [
    ("resnet", {}), ("lstm", {}), ("xlstm", {"token": "square", "xlstm_step": "recurrent"}),
])
@pytest.mark.parametrize("budget", [0, 30])
def test_piece_head_learns(arch, extra, budget):
    if arch == "xlstm":
        pytest.importorskip("xlstm")
    cfg = tiny(arch)
    for k, v in extra.items():
        setattr(cfg.network, k, v)
    cfg.network.piece_head = True
    cfg.train.fow_opening_share, cfg.train.max_batch_frames = 0.5, budget
    net = make_net(cfg.encoding, cfg.network)
    random.seed(0)
    trajs = trajectories(cfg)
    assert all(t.lost.shape == (len(t), 12) for t in trajs)
    learner = RNaDLearner(cfg, net, CPU)
    stats = [learner.update(trajs) for _ in range(30)]
    assert stats[-1]["piece_loss"] < stats[0]["piece_loss"]
    lost = np.concatenate([t.lost for t in trajs]).astype(float)
    average_error = ((lost - lost.mean(axis=0)) ** 2).sum(axis=1).mean()
    for s in stats:  # the same whether or not the batch was split
        assert s["piece_explained"] == pytest.approx(1 - s["piece_loss"] / average_error)


def test_piece_head_is_off_by_default():
    cfg = tiny()
    trajs = trajectories(cfg)
    net = make_net(cfg.encoding, cfg.network)
    assert all(t.lost is None for t in trajs)
    assert not any("piece" in k for k in net.state_dict())
    assert not any("piece" in k for k in RNaDLearner(cfg, net, CPU).update(trajs))


def test_piece_head_needs_fog_of_war():
    with pytest.raises(ValueError, match="piece_head"):
        config_from_args(["--set", "network.piece_head=true"])
