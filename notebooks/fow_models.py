"""Names for the Fog of War runs, shared by the notebooks."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def describe(version: str) -> tuple[str, int | None, str]:
    """Model name from the run's config, e.g. ``mLSTM square 64``, its seed and
    its token (``none`` for a CNN, which has no mixer). Runs with the same name are
    treated as seeds of one model."""
    path = ROOT / "checkpoints" / version / "config.json"
    if not path.exists():
        return f"{version} (no config)", None, "none"
    cfg = json.loads(path.read_text())
    net, rnad = cfg["network"], cfg["rnad"]
    arch = net.get("arch") or "resnet"
    token = "none" if arch == "resnet" else net.get("token", "mean")
    if arch == "resnet":
        name = f"CNN H{cfg['encoding']['history']} η{rnad['eta']:g}"
    else:
        layers = net["mixer_layers"]
        if arch == "xlstm":
            at = net.get("xlstm_slstm_at", [1])
            name = "mLSTM" if not at else "sLSTM" if len(at) == layers else "xLSTM"
        else:
            name = arch.upper()
        size = net["square_dim"] if token == "square" else f"{net['mixer_dim']}x{layers}"
        name += f" {token} {size}"
        if rnad["lr"] != 1e-4:
            name += f" lr{rnad['lr']:.0e}".replace("e-0", "e-")
    return name, cfg["train"]["seed"], token
