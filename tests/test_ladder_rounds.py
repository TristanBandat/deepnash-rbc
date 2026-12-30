"""The second round of a ladder run leaves out weak and broken checkpoints."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("clearml")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from clearml_ladder import worth_playing  # noqa: E402


def test_only_checkpoints_worth_keeping_play_on():
    rng, rows = np.random.default_rng(0), []
    strength = {f"v0.2.0_{s * 1000}": min(12 * (s - 40), 0) for s in range(5, 105, 5)}
    for name, elo in strength.items():
        for rival in (0, 0, 50, -50, 100, -100, -300, 0, 0, 0):
            for _ in range(2):
                won = rng.random() < 1 / (1 + 10 ** ((rival - elo) / 400))
                rows.append({"white": name, "black": f"bot{rival}",
                             "winner": "white" if won else "black"})
    rows.append({"white": "v0.2.0_105000", "black": "bot0", "winner": "error"})
    focus = {*strength, "v0.2.0_105000"}
    left = worth_playing(rows, focus, focus)
    assert "v0.2.0_100000" in left and "v0.2.0_105000" not in left
    assert 2 <= len(left) <= 8
    assert not left & {"v0.2.0_5000", "v0.2.0_10000"}
