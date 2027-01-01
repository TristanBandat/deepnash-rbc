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
    fixed: bool = False  # reads each move's score at the right square
    material: bool = False  # has material in the reward, like the final recipe


# Groups that only make sense next to a model from another group: that model.
BASELINES = {
    "CNN, training settings": "CNN H8 η0.5",
}

# The settled parts of the recipe, one letter each in the names: "[s64acpom]" has all five. What
# is still being tested is written out; once settled, it can get a letter here.
CODES = {
    "a": "**a**ligned, reads each move's score at the right square",
    "c": "**c**ritic, a second network scores every legal move during training",
    "p": "**p**layed result, corrects the critic's scores with how the played move turned out",
    "o": "**o**wn view, the board is turned to the player's own side",
    "m": "**m**aterial, the reward comes with the moves that win or lose pieces (needs c_clip 0.3)",
}
# What the memory works on, in front of those letters. The number is its width, "avg" alone is 128 wide with 2 layers.
TOKENS = {
    "s64": "one memory for every **s**quare, 64 wide",
    "f128": "one memory for the board, which is **f**lattened, 128 wide",
    "avg": "one memory for the board, from the **av**era**g**e over the squares",
}
CODES_TEXT = "; ".join(f"*{code}* = {text}" for code, text in (TOKENS | CODES).items())

# The final recipe, which the notebooks are about, and the steps that led to it.
FINAL = "xLSTM [s64acpom]"
STEPS = {
    "xLSTM [s64a]": "every move's score read at the right square",
    "xLSTM [s64ac]": "+ critic that scores every move",
    "xLSTM [s64acp]": "+ result of the played move",
    "xLSTM [s64acpo]": "+ board turned to the own side",
    "xLSTM c_clip0.3 [s64acpo]": "+ c_clip 0.3",
    FINAL: "+ material in the reward",
}
# The final recipe in other sizes (sweeps/sweep_fow_scaling.json): weights of the policy network.
SIZES = {
    "xLSTM ch88 [s44acpom]": "half, 0.69M weights",
    FINAL: "final model, 1.41M weights",
    "xLSTM ch176 [s88acpom]": "double, 2.62M weights",
}

# The results of the models from before the fix. They are complete: those models have left
# the ladder and the leaderboard, which started again with the fixed ones on 29.12.2026.
ARCHIVE = "before_fix"


def describe(version: str) -> Model:
    """What a run is, from its config. The name has everything that sets it apart from
    other runs but the seed, e.g. ``xLSTM enc8 [s64ac] +openings``, so runs with the
    same name are seeds of one model. 128 channels, 4 encoder blocks, 2 mixer layers with
    square tokens, learning rate 1e-4 (CNN: 5e-5) and every option at its default are not
    mentioned, nor is c_clip 0.3 with material. A run that continues another one says from which
    step, since it is the seed of that run. CNNs from before the fix of the move output that differ only in how they are
    trained are a group of their own."""
    path = ROOT / "checkpoints" / version / "config.json"
    if not path.exists():
        return Model(f"{version} (no config)", None, "none", "no config")
    cfg = json.loads(path.read_text())
    net, rnad = cfg["network"], cfg["rnad"]
    arch = net.get("arch") or "resnet"
    token = "none" if arch == "resnet" else net.get("token", "mean")
    size = ""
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
        width = net["square_dim"] if token == "square" else net["mixer_dim"]
        size = "avg" if token == "mean" else token[0]  # avg, s or f
        if token != "mean" or width != 128 or layers != 2:
            size += f"{width}" + (f"x{layers}" if layers != 2 else "")
        if net.get("channels", 128) != 128:
            name += f" ch{net['channels']}"
        if net.get("enc_blocks", 4) != 4:
            name += f" enc{net['enc_blocks']}"
        usual_lr = 1e-4
    if rnad["lr"] != usual_lr:
        name += f" lr{rnad['lr']:.0e}".replace("e-0", "e-")
    if rnad.get("lr_schedule", "constant") != "constant":
        name += f" lr falling to {rnad.get('lr_min', 0):.0e}".replace("e-0", "e-")
    if arch != "resnet" and rnad["eta"] != 0.5:  # a CNN's name always has it
        name += f" η{rnad['eta']:g}"
    settings = "".join(
        f" {label}{value:g}" for label, value, usual in (
            ("batch", cfg["train"].get("batch_trajectories", 32), 32),
            ("c_clip", rnad.get("c_clip", 1.0), 0.3 if rnad.get("material") else 1.0),
            ("neurd_clip", rnad.get("neurd_clip", 2.5), 2.5),
            ("value", rnad.get("value_coef", 1.0), 1.0),
        ) if value != usual)
    name += settings
    critic = rnad.get("q_critic")
    codes = "".join(letter for letter, on in (
        ("a", net.get("aligned_moves")), ("c", critic),
        ("p", critic and rnad.get("q_correction")),
        ("o", net.get("own_view")),
        ("m", rnad.get("material"))) if on)
    inside = size + codes
    if inside:
        name += f" [{inside}]"
    if cfg["train"].get("fow_opening_share"):
        name += " +openings" if cfg["train"].get("fow_opening_file") else " +random openings"
    if net.get("piece_head"):
        name += " +pieces"
    if rnad.get("neurd_center"):
        name += " +centred"
    if rnad.get("critic_truth"):
        name += " +true board"
    if cfg["train"].get("fow_opponent"):
        name += f" vs {cfg['train']['fow_opponent']}"
    if cfg["train"].get("fork_source"):
        name += f" from {int(cfg['train']['fork_source'].split('@')[1]) // 1000}k"
    fixed = bool(net.get("aligned_moves"))
    if not fixed and arch == "resnet" and (settings or rnad.get("neurd_center")):
        group += ", training settings"
    return Model(name, cfg["train"]["seed"], token, group, fixed, bool(rnad.get("material")))


def fork_of(version: str) -> tuple[str, int] | None:
    """The run that this one continues, and the step where it left it."""
    path = ROOT / "checkpoints" / version / "config.json"
    source = json.loads(path.read_text())["train"].get("fork_source") if path.exists() else None
    if not source:
        return None
    parent, step = source.split("@")
    return parent, int(step)
