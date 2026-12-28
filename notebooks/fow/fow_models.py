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


def describe(version: str) -> Model:
    """What a run is, from its config. The name has everything that sets it apart from
    other runs but the seed, e.g. ``xLSTM square 64 enc8 +openings``, so runs with the
    same name are seeds of one model. 4 encoder blocks, 2 mixer layers with square
    tokens, learning rate 1e-4, no openings and no piece head are not mentioned."""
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
        if rnad["lr"] != 1e-4:
            name += f" lr{rnad['lr']:.0e}".replace("e-0", "e-")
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
    if cfg["train"].get("fow_opponent"):
        name += f" vs {cfg['train']['fow_opponent']}"
    return Model(name, cfg["train"]["seed"], token, group)
