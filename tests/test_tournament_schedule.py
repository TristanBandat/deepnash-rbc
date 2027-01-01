"""Who plays whom in the ladder."""

import argparse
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


def test_openings_are_played_with_both_colours_and_resumed():
    def todo(rows, n=8):
        args = argparse.Namespace(openings=True, per_run=None, vs_top=None, seconds=1,
                                  pair_games=n)
        players = {"random": "random", "attacker": "attacker"}
        return T.schedule(args, players, rows, set(), Path("x"))

    games = todo([])
    assert len(games) == 8 and len({k for *_, k in games}) == 4
    assert all({g[0] for g in games if g[3] == k} == {"random", "attacker"}
               for *_, k in games)
    rows = [{"white": w, "black": b, "opening": k, "winner": "white"} for w, b, _, k in games]
    assert todo(rows) == []
    rows[0]["winner"] = "error"
    assert todo(rows) == [games[0]]
    rows[0]["winner"] = "draw"
    assert len(todo(rows, 12)) == 4  # more games only add openings
    assert set(todo([], 2)) < set(games)  # the first round of a gauntlet
