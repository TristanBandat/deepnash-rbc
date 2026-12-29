"""Who plays whom in the ladder."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import tournament as T  # noqa: E402


def test_per_run_lets_every_run_meet_and_none_play_itself():
    players = ["random", *(f"v0.{r}.0_{s}" for r in (1, 2, 3) for s in (10, 20, 30))]
    # of every run, step 30 is best and step 10 worst; all games are won against random
    rows = [{"white": p, "black": "random", "winner": "white" if g < wins else "black"}
            for p in players[1:] for wins in [{"10": 1, "20": 4, "30": 7}[p.rsplit("_")[-1]]]
            for g in range(8)]
    focus = {p for p in players if p.startswith("v0.3.0")}
    pairs = T.pairs_per_run(players, rows, focus, 2)
    best = {f"v0.{r}.0_{s}" for r in (1, 2) for s in (20, 30)}
    met = {}
    for a, b in pairs:
        a, b = (a, b) if a in focus else (b, a)
        met.setdefault(a, set()).add(b)
    assert met == {p: best | {"random"} for p in focus}
    assert len(pairs) == len(set(pairs))
