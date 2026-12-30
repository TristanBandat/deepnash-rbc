"""Progress reports and queue time estimates (tracking.ProgressReporter, eta)."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from deepnash_rbc import tracking
from deepnash_rbc.eta import Job, fill_rates, speed_key, timeline


class FakeTask:
    def __init__(self):
        self.progress = []
        self.props = {}

    def set_progress(self, p):
        self.progress.append(p)

    def set_user_properties(self, **props):
        self.props.update(props)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_format_duration():
    assert tracking.format_duration(59) == "1m"
    assert tracking.format_duration(3600 + 7 * 60) == "1h 07m"
    assert tracking.format_duration(3 * 86400 + 4 * 3600 + 59) == "3d 4h"


def test_progress_reports_rate_and_eta_at_most_once_a_minute():
    task, clock = FakeTask(), Clock()
    now = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
    rep = tracking.ProgressReporter(task, total=1000, clock=clock, now=lambda: now)
    rep.update(0)  # first call always writes
    assert task.progress == [0] and "eta" not in task.props
    clock.t = 30
    rep.update(300)  # within the minute: kept, not written
    assert task.progress == [0]
    clock.t = 60
    rep.update(600)
    assert task.progress == [0, 60]
    assert task.props["progress"] == "600/1000"
    assert task.props["rate"] == "10 steps/s"
    assert task.props["eta_s"] == "40" and task.props["eta"] == "1m"
    clock.t = 70
    rep.update(1000)  # the end is written at once
    assert task.progress[-1] == 100 and task.props["eta_s"] == "0"


def test_progress_rate_forgets_a_pause_outside_the_window():
    task, clock = FakeTask(), Clock()
    rep = tracking.ProgressReporter(task, total=10**6, clock=clock, window=100, every_s=0)
    rep.update(0)
    clock.t = 1000  # long pause (idle schedule), then 5 steps/s
    rep.update(0)
    for s in range(1, 41):
        clock.t = 1000 + 5 * s
        rep.update(25 * s)
    assert abs(rep.rate() - 5.0) < 1e-9


def test_progress_survives_a_failing_server():
    class Broken(FakeTask):
        def set_progress(self, p):
            raise ConnectionError("server gone")

    rep = tracking.ProgressReporter(Broken(), total=10)
    rep.update(1)  # warns, does not raise
    rep.update(2)


def test_speed_key_fills_network_defaults():
    old = speed_key({"network.arch": "lstm", "encoding.variant": "fow"})
    new = speed_key({"network.arch": "lstm", "encoding.variant": "fow",
                     "network.token": "mean"})
    assert old == new
    assert old != speed_key({"network.arch": "lstm", "encoding.variant": "fow",
                             "network.token": "square"})


def test_timeline_runs_one_job_at_a_time_and_adds_the_gauntlet():
    now = datetime(2026, 12, 21, 12, 0, tzinfo=timezone.utc)
    a, b = ("network.arch", "a"), ("network.arch", "b")
    jobs = [
        Job("running", "gpu", "running", total=1000, done=400, rate=1.0, eta_s=600),
        Job("same", "gpu", "queued", total=3600, key=(a,)),
        Job("new", "gpu", "planned", total=7200, key=(b,)),
    ]
    fill_rates(jobs, {(a,): 1.0})
    assert jobs[1].source == "same" and jobs[2].source == "guess"
    end = timeline(jobs, now, gauntlet_s=300)
    assert jobs[0].end == now + timedelta(seconds=600)
    assert jobs[1].start == jobs[0].end
    assert jobs[2].end == jobs[1].end + timedelta(hours=2)
    assert end == jobs[2].end + timedelta(minutes=5)


def test_a_continued_run_has_the_settings_of_its_version():
    pytest.importorskip("clearml")
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
    from clearml_eta import Run, job_of

    def row(name, tags=(), steps=0, status="completed", **params):
        return SimpleNamespace(
            id=name, name=f"queued {name}", status=status, tags=list(tags),
            last_iteration=steps, started=None, completed=None, execution=None,
            hyperparams={k: {x: {"value": y} for x, y in v.items()} for k, v in params.items()})

    now = datetime(2026, 12, 30, tzinfo=timezone.utc)
    first = Run(row("first", ["version:0.140.0"], 40000,
                    overrides={"network.arch": "resnet", "train.total_iters": "40000"}))
    more = Run(row("more", status="queued", run={"resume": "v0.140.0"},
                   overrides={"train.total_iters": "130000"}))
    runs = [more, first]
    job = job_of(more, runs, "gpu", "queued", now)
    assert (job.name, job.done, job.total) == ("more", 40000, 130000)
    assert job.key == job_of(first, runs, "gpu", "queued", now).key


def test_the_bar_of_a_continued_run_starts_at_zero():
    task = FakeTask()
    rep = tracking.ProgressReporter(task, total=200, every_s=0, from_first=True)
    for done in (100, 150, 200):
        rep.update(done)
    assert task.progress == [0, 50, 100]
    assert task.props["progress"] == "200/200"
