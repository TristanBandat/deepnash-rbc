"""The rule that decides which checkpoints to keep, on runs whose true strength is known."""

import numpy as np
import pytest

from deepnash_rbc.analysis.checkpoint_bands import (
    Limits, horizon, judge, judge_runs, ratings, trajectories,
)


def play(truth: dict[str, float], games: int, seed: int = 0) -> list[dict]:
    rng, rows, names = np.random.default_rng(seed), [], sorted(truth)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            p = 1 / (1 + 10 ** ((truth[b] - truth[a]) / 400))
            rows += [{"white": a, "black": b, "winner": "white" if rng.random() < p else "black"}
                     for _ in range(games)]
    return rows


def kept(checkpoints):
    return [c.step for c in checkpoints if c.keep]


def test_ratings_find_the_true_difference():
    names, elo, cov = ratings(play({"a": 0.0, "b": 200.0}, 4000))
    diff = elo[names.index("b")] - elo[names.index("a")]
    assert abs(diff - 200) < 25
    assert 3 < np.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]) < 12


def test_early_steps_go_and_a_plateau_is_one_band():
    steps = np.arange(5000, 205000, 5000)
    truth = -600 * np.exp(-steps / 25000)
    noisy = truth + np.random.default_rng(1).normal(0, 30, len(steps))
    result = judge(steps, noisy, np.eye(len(steps)) * 30.0 ** 2)
    assert all(not c.keep and c.reason == "clearly weaker" for c in result if c.step <= 20000)
    assert len({c.band for c in result if c.step >= 100000}) == 1
    assert len([c for c in result if c.keep and c.step >= 100000]) <= 4  # the top 3 and the last
    assert result[-1].keep


@pytest.mark.parametrize("seed", range(5))
def test_the_best_checkpoint_survives(seed):
    steps = np.arange(10000, 210000, 10000)
    truth = np.full(len(steps), 0.0)
    truth[:3] = -400
    truth[12] = 120
    noisy = truth + np.random.default_rng(seed).normal(0, 25, len(steps))
    result = judge(steps, noisy, np.eye(len(steps)) * 25.0 ** 2)
    assert steps[12] in kept(result)


def test_lucky_rating_with_few_games_does_not_win():
    steps, elo, var = np.arange(10000, 110000, 10000), np.zeros(10), np.full(10, 20.0 ** 2)
    elo[4], var[4] = 100, 150.0 ** 2  # few games
    elo[7], var[7] = 60, 10.0 ** 2  # many games
    result = judge(steps, elo, np.diag(var))
    assert max(result, key=lambda c: c.estimate).step == steps[7]


def test_keep_list_deleted_ones_and_wider_bands():
    truth = {f"v0.1.0_{s}": min(s / 100, 300) for s in range(10000, 90000, 10000)} | {"attacker": 0}
    rows = play(truth, 40)
    assert 10000 in kept(judge_runs(rows, always=("v0.1.0_10000",))["v0.1.0"])
    left = {n for n in truth if n != "v0.1.0_80000"}
    assert [c.step for c in judge_runs(rows, available=left)["v0.1.0"]][-1] == 70000
    wide = judge_runs(rows, Limits(width=1000, top=1))["v0.1.0"]
    assert {c.band for c in wide} == {0} and len(kept(wide)) <= 2


def test_single_checkpoint_stays():
    (c,) = judge(np.array([5000]), np.array([12.0]), np.array([[100.0]]))
    assert c.keep


def test_trajectory_carries_the_learning_curve_on():
    truth = {f"v0.1.0_{s}": 400 - 900 * np.exp(-s / 30000) for s in range(5000, 105000, 5000)}
    curve = trajectories(play(truth | {"attacker": 0.0}, 30))["v0.1.0"]
    steps, line = zip(*(curve.fitted + [p[:2] for p in curve.ahead[1:]]))
    assert steps[0] == 5000 and steps[-1] == horizon(100000) == 150000
    assert curve.fitted[-1] == pytest.approx(curve.ahead[0][:2])  # one curve, no jump
    slope = np.interp(np.arange(20000, 151000, 10000), steps, line)
    slope = np.diff(slope)
    assert slope[0] > 3 * abs(slope[-1])  # it flattens, and goes on doing so
    assert abs(line[-1] - 400) < 60
    assert horizon(200000) == 250000


def test_trajectory_of_a_fork_uses_its_parent():
    parent = {f"v0.1.0_{s}": min(s / 200, 400) for s in range(10000, 110000, 10000)}
    truth = parent | {"v0.1.1_90000": 410.0, "attacker": 0.0}  # left the parent at 80000
    rows = play(truth, 30)
    alone = trajectories(rows)["v0.1.1"]
    fork = trajectories(rows, {"v0.1.1": ("v0.1.0", 80000)})["v0.1.1"]
    assert alone.fitted[0][0] == 90000 and fork.fitted[0][0] == 10000
    assert abs(fork.fitted[-1][1] - 410) < 60
    width = lambda t: t.ahead[-1][3] - t.ahead[-1][2]  # noqa: E731
    assert width(fork) < width(alone)
    assert width(fork) > fork.ahead[0][3] - fork.ahead[0][2]
