"""The second leaderboard: who enters, which games are missing, what is counted."""

from __future__ import annotations

import sys
from pathlib import Path

import chess
import numpy as np
import pytest

from deepnash_rbc.analysis import leaderboard as L
from deepnash_rbc.analysis.elo import bradley_terry

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))


def game(white, black, winner, **kw):
    return {"white": white, "black": black, "winner": winner, "board": "start",
            "opening": None, "moves": "", "plies": 0,
            "white_counts": [0] * 8, "black_counts": [0] * 8, **kw}


def ladder(scores):
    """Each player beats random ``wins`` times out of 10."""
    return [game(p, "random", "white" if i < wins else "black")
            for p, wins in scores.items() for i in range(10)]


def test_select_takes_the_last_and_the_two_best_others():
    rows = ladder({"v0.1.0_10": 9, "v0.1.0_20": 3, "v0.1.0_30": 8, "v0.1.0_40": 1})
    names = {r["white"] for r in rows}
    assert L.select(rows, names)["v0.1.0"]["steps"] == [10, 30, 40]
    # the last one is among the best: still three
    rows = ladder({"v0.1.0_10": 9, "v0.1.0_20": 3, "v0.1.0_30": 8, "v0.1.0_40": 7})
    assert L.select(rows, names)["v0.1.0"]["steps"] == [10, 30, 40]


def test_select_keeps_what_entered_and_skips_runs_without_games():
    rows = ladder({"v0.1.0_10": 9, "v0.1.0_20": 3, "v0.1.0_30": 8, "v0.1.0_40": 1})
    names = {r["white"] for r in rows} | {"v0.2.0_10"}
    entered = {"v0.1.0_20", "v0.1.0_40", "v0.1.0_30", "random"}
    chosen = L.select(rows, names, entered)
    assert list(chosen) == ["v0.1.0"]
    assert chosen["v0.1.0"]["steps"] == [20, 30, 40]
    # trained further since: chosen again, with the new last checkpoint
    assert L.select(rows, names, {"v0.1.0_10", "v0.1.0_20", "v0.1.0_30"}
                    )["v0.1.0"]["steps"] == [10, 30, 40]


def test_missing_games_covers_both_colours_and_resumes():
    players = ["v0.1.0_10", "v0.1.0_20", "attacker"]
    tasks = {(a, b): g for a, b, g in L.missing_games(players, [], 4, 3, 100)}
    assert len(tasks) == 3
    same_run = tasks["v0.1.0_10", "v0.1.0_20"]
    assert {b for b, *_ in same_run} == {"start"} and len(same_run) == 4
    games = tasks["attacker", "v0.1.0_10"]
    openings = {(k, w) for b, k, w in games if b == "openings"}
    assert len(openings) == 6 and len({k for k, _ in openings}) == 3

    rows = [game(w, b if w == a else a, "white", board=board, opening=k)
            for (a, b), g in tasks.items() for board, k, w in g]
    assert L.missing_games(players, rows, 4, 3, 100) == []
    rows[0]["winner"] = "error"  # played again
    assert sum(len(g) for *_, g in L.missing_games(players, rows, 4, 3, 100)) == 1
    # more openings only add games
    more = L.missing_games(players, [r for r in rows if r["winner"] != "error"], 4, 5, 100)
    assert sum(len(g) for *_, g in more) in (8, 9)


def counts(moves, color, opening=0):
    c = L.behaviour([chess.Move.from_uci(m) for m in moves.split()], opening)
    return dict(zip(L.COUNTS, c[color]))


def test_behaviour_counts_free_pieces():
    # 2...Nd4 can be taken by the f3 knight for nothing
    moves = "e2e4 b8c6 g1f3 c6d4"
    black = counts(moves, "black")
    assert (black["moves"], black["piece_left"], black["king_left"]) == (2, 1, 0)
    took, ignored = counts(moves + " f3d4", "white"), counts(moves + " a2a3", "white")
    assert (took["piece_free"], took["piece_taken"]) == (1, 1)
    assert (ignored["piece_free"], ignored["piece_taken"]) == (1, 0)
    assert counts(moves + " f3d4", "white", opening=4)["moves"] == 1


def test_behaviour_counts_kings():
    # 2.Qh5 pins f7; after 2...f6 the queen sees e8
    left = counts("e2e4 e7e5 d1h5 f7f6", "black")
    assert (left["king_left"], left["king_left_avoidable"]) == (1, 1)
    took = counts("e2e4 e7e5 d1h5 f7f6 h5e8", "white")
    assert (took["king_free"], took["king_taken"]) == (1, 1)
    assert counts("e2e4 e7e5 d1h5 f7f6 h5h4", "white")["king_taken"] == 0
    # fool's mate: the king is lost whatever white plays
    lost = counts("f2f3 e7e5 g2g4 d8h4 a2a3", "white")
    assert (lost["king_left"], lost["king_left_avoidable"]) == (1, 0)


def test_rate_matches_bradley_terry():
    rng = np.random.default_rng(0)
    players = ["v0.1.0_10", "v0.1.0_20", "v0.2.0_10", "v0.3.0_10", "attacker"]
    strength = dict(zip(players, [0, 100, -50, 200, 150]))
    rows = []
    for i, a in enumerate(players):
        for b in players[i + 1:]:
            p = 1 / (1 + 10 ** ((strength[b] - strength[a]) / 400))
            rows += [game(a, b, "white" if rng.random() < p else "black") for _ in range(200)]
    result = L.rate(rows, players, resamples=30)
    old = bradley_terry(rows, players)
    for r in result["players"]:
        assert r["elo"] == pytest.approx(old[r["player"]] - old["attacker"], abs=0.2)
        assert r["low"] <= r["elo"] <= r["high"] or r["se"] < 40
    assert result["misfit"] < 3


def test_habits_repeats_and_worst():
    a, b = "v0.1.0_10", "v0.2.0_10"
    rows = [game(a, b, "black", moves="e2e4"), game(a, b, "black", moves="e2e4"),
            game(b, a, "white", moves="e2e4"), game(a, "random", "white", moves="d2d4")]
    h = {r["player"]: r for r in L.habits(rows, [a, b, "random"])}
    assert h[a]["repeated"] == 1  # the third had the other colour
    assert h[a]["worst"] == {"opponent": "v0.2.0", "score": 0.0, "games": 3}


@pytest.mark.parametrize("variant", ["fow", "rbc"])
@pytest.mark.parametrize("opening", [None, 0])
def test_bots_play_a_recorded_game(opening, variant):
    import leaderboard as B

    B.T._WORKER.update(players={"attacker": "attacker", "random": "random"}, variant=variant)
    row = B._play("random", "attacker", "start" if opening is None else "openings", opening)
    assert row["winner"] != "error", row
    assert len(row["moves"].split()) == row["plies"] > 0
    assert row["white_counts"][0] + row["black_counts"][0] == row["plies"]


def test_missing_games_against_one_opponent():
    players = ["v0.1.0_10", "v0.1.0_20", "v0.2.0_10"]
    tasks = L.missing_games(players, [], 4, 3, 100, versus="misty")
    assert {frozenset(t[:2]) for t in tasks} == {frozenset((p, "misty")) for p in players}
    assert all(len(g) == 4 + 6 for *_, g in tasks)
    rows = [game(w, b if w == a else a, "black", board=board, opening=k)
            for a, b, g in tasks for board, k, w in g]
    assert L.missing_games(players, rows, 4, 3, 100, versus="misty") == []


def test_misty_scores_count_the_model_not_misty():
    import leaderboard as B

    rows = [game("v0.1.0_10", "misty", "white"), game("misty", "v0.1.0_20", "white"),
            game("misty", "v0.1.0_20", "draw"), game("misty", "v0.1.0_20", "error")]
    assert B.misty_scores(rows) == {"start": {"v0.1.0": (50.0, 3)}}


def test_misty_does_not_start_without_its_engine(monkeypatch):
    import leaderboard as B
    import pytest

    monkeypatch.setenv("STOCKFISH_EXECUTABLE", "/nowhere/stockfish")
    with pytest.raises(SystemExit, match="Stockfish"):
        B.check_misty()


def test_passing_does_not_take_a_king_on_a1():
    # both kings walk until the white one stands on a1, then black passes (a null move
    # has a1 as its target) and the game goes on
    moves = "a2a3 a7a6 a1a2 b7b6 b2b3 c7c6 c1b2 d7d6 d2d3 e7e6 b1d2 f7f6 d1b1 g7g6 " \
            "e1d1 h7h6 d1c1 a6a5 b1d1 b6b5 c1b1 c6c5 b2c3 d6d5 b1a1"
    black = counts(moves + " 0000 h2h3 h6h5", "black")
    assert black["king_taken"] == 0 and black["moves"] == 14


def test_rbc_plays_the_panel_and_new_runs_but_never_within_a_run():
    there = {*L.RBC_PANEL, "v0.8.0_70000", "v0.200.0_10", "v0.200.0_20", "v0.201.0_10"}
    ladder = [game("v0.201.0_10", "mht", "white")]
    assert L.entrants("fow", there, ladder) == there
    assert L.entrants("rbc", there, ladder) == {*L.RBC_PANEL, "v0.201.0_10"}
    assert L.entrants("rbc", there, [], ["v0.200.0"]) == {
        *L.RBC_PANEL, "v0.200.0_10", "v0.200.0_20"}
    tasks = L.missing_games(["v0.200.0_10", "v0.200.0_20", "mht"], [], 4, 3, 100,
                            within_runs=False)
    assert {t[:2] for t in tasks} == {("mht", "v0.200.0_10"), ("mht", "v0.200.0_20")}


def test_the_rbc_leaderboard_is_measured_from_trout(tmp_path):
    import leaderboard as B

    rows = [game(p, "trout", w, board=b, opening=0) for p, w in
            (("v0.8.0_80000", "black"), ("v0.200.0_10", "white"), ("v0.200.0_10", "black"))
            for b in L.BOARDS for _ in range(4)]
    chosen = {r: {"steps": [s]} for r, s in (("v0.8.0", 80000), ("v0.200.0", 10))}
    out = B.write_summary(rows, chosen, {}, tmp_path / "s.json", "rbc")
    elo = {r["player"]: r["elo"] for r in out["boards"]["openings"]["players"]}
    assert elo["trout"] == 0 and elo["v0.200.0_10"] > elo["v0.8.0_80000"]
