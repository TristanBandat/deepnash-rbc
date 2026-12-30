"""Time estimates for a queue of training runs (see tools/clearml_eta.py).

Kept free of ClearML so it can be tested: the tool turns server tasks into
:class:`Job` objects and asks :func:`timeline` when each one starts and ends.

A job's rate comes from, in this order:

  measured  the run itself reports it (``tracking.ProgressReporter``)
  running   steps done since this run started, over the time since
  same      a finished or running run with the same model and batch
  guess     the median of the known rates, which can be far off for a model
            unlike those (an sLSTM is several times slower than an LSTM)
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field, fields
from datetime import datetime, timedelta
from typing import Callable, Optional

from .config import NetworkConfig

# what decides how fast a run trains, besides the machine
SPEED_KEYS = ("encoding.variant", "rnad.q_critic", "train.batch_trajectories",
              "train.async_actors", "train.actor_games", "train.actor_device",
              "train.drain_per_cycle")


def speed_key(overrides: dict[str, str], fmt: Callable[[object], str] = str) -> tuple:
    """The parts of a run's settings that decide its speed, comparable across runs.

    ``overrides`` maps dotted keys to the strings a queued task stores
    (``clearml_run.py`` writes them with ``fmt``). Network fields a run leaves
    out take their default, so a run pinned before a field existed matches a
    newer one that sets it to that default."""
    key = {}
    for f in fields(NetworkConfig):
        name = f"network.{f.name}"
        key[name] = overrides.get(name, fmt(getattr(NetworkConfig(), f.name)))
    for name in SPEED_KEYS:
        key[name] = overrides.get(name, "")
    return tuple(sorted(key.items()))


@dataclass
class Job:
    name: str
    queue: str
    state: str                       # running | queued | planned
    total: int                       # steps the run trains to
    done: int = 0
    key: tuple = ()
    rate: Optional[float] = None     # steps/s, when known
    source: str = ""                 # where the rate comes from
    eta_s: Optional[float] = None    # seconds left, as the run itself reports
    start: Optional[datetime] = None
    end: Optional[datetime] = None
    notes: list = field(default_factory=list)


def fill_rates(jobs: list[Job], known: dict[tuple, float]) -> None:
    """Give every job without a rate one from ``known`` (speed key -> steps/s),
    else the median of all known rates, marked as a guess."""
    pool = list(known.values()) + [j.rate for j in jobs if j.rate]
    fallback = statistics.median(pool) if pool else None
    for job in jobs:
        if job.rate:
            continue
        if job.key in known:
            job.rate, job.source = known[job.key], "same"
        elif fallback:
            job.rate, job.source = fallback, "guess"


def timeline(jobs: list[Job], now: datetime, gauntlet_s: float = 0.0) -> Optional[datetime]:
    """Set ``start``/``end`` of every job, in queue order: one job at a time per
    queue, a running job first. Returns when the last one ends plus one
    gauntlet, or None if a rate is missing."""
    free: dict[str, datetime] = {}
    last = None
    for job in jobs:
        begin = free.get(job.queue, now)
        if job.state == "running":
            begin = now
        left = job.eta_s
        if left is None:
            if not job.rate:
                return None
            left = max(0, job.total - job.done) / job.rate
        job.start = None if job.state == "running" else begin
        job.end = begin + timedelta(seconds=left)
        free[job.queue] = job.end
        last = job.end if last is None or job.end > last else last
    return None if last is None else last + timedelta(seconds=gauntlet_s)
