"""Which checkpoints of a run are worth keeping, from their ladder ratings.

One rating is off by up to 100 Elo in a long run, while neighbouring checkpoints really differ
by about 30. So the ratings of a run are read together: a smooth curve over the training steps
plus a deviation of every single checkpoint (a Gaussian process). A checkpoint's estimate
follows its own games where there are many, and its neighbours where there are few.

Then, from the numbers alone:

1. A checkpoint that is almost surely more than ``near`` Elo behind the best one can go.
2. Bands: from the last checkpoint backwards, a band goes on while the curve moves by at most
   ``width`` Elo.
3. Every band keeps its best checkpoint, the band with the best one of the run keeps ``top``.
4. The last checkpoint always stays, so that the run can be trained further.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

import numpy as np

PER_LOGIT = 400 / np.log(10)
_PLAYER = re.compile(r"(v\d+(?:\.\d+)+)_(\d+)")

# Fitted by maximum likelihood to the Fog of War ladder of 30.12.2026 (12 runs, 212 checkpoints)
CURVE = 560.0  # how far a run's curve moves in Elo
LENGTH = 1.4  # how fast it bends, in log(steps + 5000)
SPREAD = 28.0  # how much single checkpoints really vary around it, in Elo


@dataclass
class Limits:
    width: float = 50.0  # Elo, the curve within one band
    near: float = 100.0  # Elo behind the run's best checkpoint ...
    chance: float = 0.05  # ... with less than this probability of being closer: clearly weaker
    top: int = 3  # checkpoints kept in the band with the best one


@dataclass
class Checkpoint:
    step: int
    rating: float  # from its own games
    margin: float  # 95%, of that rating within its run
    estimate: float  # together with its neighbours
    curve: float
    chance: float  # that it is at most Limits.near behind the best one
    band: int = -1  # 0 is the first one
    keep: bool = False
    reason: str = ""


def ratings(rows: list[dict]) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Bradley-Terry ratings in Elo of all players and the covariance of their errors."""
    rows = [r for r in rows if r["winner"] != "error"]
    names = sorted({r[side] for r in rows for side in ("white", "black")})
    at = {n: i for i, n in enumerate(names)}
    wins = np.zeros((len(names), len(names)))
    for r in rows:
        a, b = at[r["white"]], at[r["black"]]
        points = {"white": 1.0, "black": 0.0}.get(r["winner"], 0.5)
        wins[a, b] += points
        wins[b, a] += 1 - points
    games, x, prior = wins + wins.T, np.zeros(len(names)), 0.01
    for _ in range(200):
        p = 1 / (1 + np.exp(np.clip(x[None] - x[:, None], -50, 50)))
        weight = games * p * (1 - p)
        hessian = np.diag(weight.sum(1) + prior) - weight
        move = np.linalg.solve(hessian, (wins - games * p).sum(1) - prior * x)
        x += np.clip(move, -1, 1)
        if np.abs(move).max(initial=0) < 1e-8:
            break
    return names, x * PER_LOGIT, np.linalg.inv(hessian) * PER_LOGIT ** 2


def _place(steps) -> np.ndarray:
    """Where a step lies for the curve: early steps change more than late ones."""
    return np.log(np.asarray(steps, float) + 5000)


def _smooth(x: np.ndarray, y: np.ndarray, curve: float = CURVE,
            length: float = LENGTH) -> np.ndarray:
    # the large constant leaves the level of the run open
    return curve ** 2 * np.exp(-0.5 * ((x[:, None] - y[None]) / length) ** 2) + 1e6


def judge(steps: np.ndarray, elo: np.ndarray, cov: np.ndarray, limits: Limits = Limits(),
          curve: float = CURVE, length: float = LENGTH, spread: float = SPREAD,
          always: tuple[int, ...] = ()) -> list[Checkpoint]:
    """Decide on every checkpoint of one run. ``steps`` ascending, ``always`` are steps to keep."""
    n, x = len(steps), _place(steps)
    smooth = _smooth(x, x, curve, length)
    both = smooth + spread ** 2 * np.eye(n)
    gain = np.linalg.inv(both + cov)
    level = elo.mean()
    estimate = level + both @ gain @ (elo - level)
    line = level + smooth @ gain @ (elo - level)
    after = both - both @ gain @ both
    after = (after + after.T) / 2
    vals, vecs = np.linalg.eigh(after)
    draws = estimate + np.random.default_rng(0).standard_normal((4000, n)) @ (
        vecs * np.sqrt(vals.clip(0))).T
    chance = (draws >= draws.max(1, keepdims=True) - limits.near).mean(0)
    centre = np.eye(n) - 1 / n
    margin = 1.96 * np.sqrt(np.diag(centre @ cov @ centre).clip(0))
    out = [Checkpoint(int(s), *map(float, v)) for s, v in
           zip(steps, zip(elo, margin, estimate, line, chance))]

    groups = [[n - 1]]
    for i in range(n - 2, -1, -1):
        inside = line[groups[-1] + [i]]
        if np.ptp(inside) <= limits.width:
            groups[-1].append(i)
        else:
            groups.append([i])
    groups.reverse()
    best = int(np.argmax(estimate))
    for band, members in enumerate(groups):
        ranked = sorted(members, key=lambda i: -estimate[i])
        quota = limits.top if best in members else 1
        for place, i in enumerate(ranked):
            c = out[i]
            c.band = band
            if i == n - 1:
                c.keep, c.reason = True, "last"
            elif c.step in always:
                c.keep, c.reason = True, "keep list"
            elif c.chance < limits.chance:
                c.reason = "clearly weaker"
            elif place < quota:
                c.keep, c.reason = True, "best of the run" if i == best else (
                    f"top {limits.top}" if quota > 1 else "best of its band")
            else:
                c.reason = "band has a better one"
    return out


def judge_runs(rows: list[dict], limits: Limits = Limits(),
               available: Optional[set[str]] = None,
               always: tuple[str, ...] = ()) -> dict[str, list[Checkpoint]]:
    """``{"v0.139.0": checkpoints}`` for all runs with games. Only ``available`` ones
    (default: all) are judged, so deleted ones do not take a place."""
    names, elo, cov = ratings(rows)
    runs = defaultdict(list)
    for i, name in enumerate(names):
        m = _PLAYER.fullmatch(name)
        if m and (available is None or name in available):
            runs[m[1]].append((int(m[2]), i))
    out = {}
    for run in sorted(runs, key=lambda r: tuple(map(int, r[1:].split(".")))):
        steps, at = zip(*sorted(runs[run]))
        out[run] = judge(np.array(steps), elo[list(at)], cov[np.ix_(at, at)], limits,
                         always=tuple(s for s in steps if f"{run}_{s}" in always))
    return out


@dataclass
class Trajectory:
    """The smooth curve of a run, Elo with attacker = 0."""

    fitted: list[tuple[int, float]]  # at its rated checkpoints and those before the fork
    ahead: list[tuple[int, float, float, float]]  # step, curve, and -+1 sd of a checkpoint there


def horizon(step: int) -> int:
    """How far a forecast goes: half as many steps again, at most 50,000."""
    return step + min(step // 2, 50_000)


def trajectories(rows: list[dict], forks: Optional[dict[str, tuple[str, int]]] = None
                 ) -> dict[str, Trajectory]:
    """The curve of every run, and where its next checkpoints may lie if it were trained on.

    ``forks`` maps a run that continues another one to that run and the step it left it:
    up to there both are the same network, so those checkpoints count for its curve too.
    On the ladder of 30.12.2026, cut off at every checkpoint, about 70% of the later ratings
    were within 1 sd of the forecast. It knows nothing but the ratings of the run itself."""
    names, elo, cov = ratings(rows)
    if "attacker" in names:  # errors of the differences, the level of all ratings is arbitrary
        a = names.index("attacker")
        elo, cov = elo - elo[a], cov - cov[:, [a]] - cov[[a], :] + cov[a, a]
    runs = defaultdict(list)
    for i, name in enumerate(names):
        if m := _PLAYER.fullmatch(name):
            runs[m[1]].append((int(m[2]), i))
    out = {}
    for run, own in runs.items():
        parent, left = (forks or {}).get(run, (None, 0))
        before = [(s, i) for s, i in runs.get(parent, []) if s <= left]
        steps, at = map(np.array, zip(*sorted(before + own)))
        x, last = _place(steps), max(s for s, _ in own)
        gain = np.linalg.inv(_smooth(x, x) + SPREAD ** 2 * np.eye(len(x)) + cov[np.ix_(at, at)])
        later = np.linspace(last, horizon(last), 11).round().astype(int)
        points = np.concatenate([steps, later])
        y = _place(points)
        across = _smooth(y, x)
        level = elo[at].mean()
        line = level + across @ gain @ (elo[at] - level)
        sd = np.sqrt((np.diag(_smooth(y, y) - across @ gain @ across.T)).clip(0) + SPREAD ** 2)
        n = len(steps)
        out[run] = Trajectory(
            [(int(s), float(e)) for s, e in zip(points[:n], line[:n])],
            [(int(s), float(e), float(e - d), float(e + d))
             for s, e, d in zip(points[n:], line[n:], sd[n:])])
    return out
