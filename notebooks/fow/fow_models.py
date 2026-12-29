"""Names for the Fog of War runs, shared by the notebooks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[2]


class Model(NamedTuple):
    name: str
    seed: int | None
    token: str  # "none" for a CNN, which has no mixer
    group: str  # network and token, e.g. "xLSTM square"; its models are variants


# How the groups end whose models read each move's score at the right square.
CORRECTED = ", corrected"

# Groups that only make sense next to a model from another group: that model.
BASELINES = {
    "CNN, training settings": "CNN H8 η0.5",
}

# The results of the models from before the fix. They are complete: those models have left
# the ladder and the leaderboard, which started again with the fixed ones on 29.12.2026.
ARCHIVE = "before_fix"


def describe(version: str) -> Model:
    """What a run is, from its config. The name has everything that sets it apart from
    other runs but the seed, e.g. ``xLSTM square 64 enc8 +openings``, so runs with the
    same name are seeds of one model. 4 encoder blocks, 2 mixer layers with square
    tokens, learning rate 1e-4 (CNN: 5e-5) and every option at its default are not
    mentioned. Runs with the corrected move output, and CNNs that differ only in how they
    are trained, are groups of their own."""
    path = ROOT / "checkpoints" / version / "config.json"
    if not path.exists():
        return Model(f"{version} (no config)", None, "none", "no config")
    cfg = json.loads(path.read_text())
    net, rnad = cfg["network"], cfg["rnad"]
    arch = net.get("arch") or "resnet"
    token = "none" if arch == "resnet" else net.get("token", "mean")
    if arch == "resnet":
        group = "CNN"
        name = f"CNN H{cfg['encoding']['history']} η{rnad['eta']:g}"
        usual_lr = 5e-5
    else:
        layers = net["mixer_layers"]
        if arch == "xlstm":
            at = net.get("xlstm_slstm_at", [1])
            name = "mLSTM" if not at else "sLSTM" if len(at) == layers else "xLSTM"
        else:
            name = arch.upper()
        group = f"{name} {token}"
        if token == "square":
            size = f"{net['square_dim']}" + (f"x{layers}" if layers != 2 else "")
        else:
            size = f"{net['mixer_dim']}x{layers}"
        name = f"{group} {size}"
        if net.get("enc_blocks", 4) != 4:
            name += f" enc{net['enc_blocks']}"
        usual_lr = 1e-4
    if rnad["lr"] != usual_lr:
        name += f" lr{rnad['lr']:.0e}".replace("e-0", "e-")
    settings = "".join(
        f" {label}{value:g}" for label, value, usual in (
            ("batch", cfg["train"].get("batch_trajectories", 32), 32),
            ("c_clip", rnad.get("c_clip", 1.0), 1.0),
            ("neurd_clip", rnad.get("neurd_clip", 2.5), 2.5),
            ("value", rnad.get("value_coef", 1.0), 1.0),
        ) if value != usual)
    name += settings
    if cfg["train"].get("fow_opening_share"):
        name += " +openings" if cfg["train"].get("fow_opening_file") else " +random openings"
    if net.get("aligned_moves"):
        name += " +aligned"
    if net.get("own_view"):
        name += " +own view"
    if net.get("piece_head"):
        name += " +pieces"
    if rnad.get("neurd_center"):
        name += " +centred"
    if rnad.get("q_critic"):
        name += " +critic"
        if rnad.get("q_correction"):
            name += " +played result"
    if cfg["train"].get("fow_opponent"):
        name += f" vs {cfg['train']['fow_opponent']}"
    if cfg["train"].get("fork_source"):
        name += f" from {cfg['train']['fork_source'].split('@')[0]}"
    if net.get("aligned_moves"):
        group += CORRECTED
    elif arch == "resnet" and (settings or rnad.get("neurd_center")):
        group += ", training settings"
    return Model(name, cfg["train"]["seed"], token, group)
