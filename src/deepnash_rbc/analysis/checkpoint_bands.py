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


def judge(steps: np.ndarray, elo: np.ndarray, cov: np.ndarray, limits: Limits = Limits(),
          curve: float = CURVE, length: float = LENGTH, spread: float = SPREAD,
          always: tuple[int, ...] = ()) -> list[Checkpoint]:
    """Decide on every checkpoint of one run. ``steps`` ascending, ``always`` are steps to keep."""
    n, x = len(steps), np.log(np.asarray(steps, float) + 5000)
    # the large constant leaves the level of the run open
    smooth = curve ** 2 * np.exp(-0.5 * ((x[:, None] - x[None]) / length) ** 2) + 1e6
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
