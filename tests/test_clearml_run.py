"""Sweep runs that extend an earlier run of the same sweep (scripts/clearml_run.py)."""

import argparse
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import clearml_run as R  # noqa: E402


def _sweep(tmp_path, runs):
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"defaults": {"encoding.variant": "fow",
                                             "train.total_iters": 120000}, "runs": runs}))
    return argparse.Namespace(sweep=path, run=None, dry_run=False, allow_dirty=False,
                              queue="gpu", ladder_queue="cpu")


@pytest.fixture
def created(monkeypatch):
    made = []

    def create(project, name, script, params, *a, **k):
        made.append((project, params))
        return f"id{len(made)}"

    monkeypatch.setattr(R.Q, "git_source", lambda dirty: {})
    monkeypatch.setattr(R.Q, "create_and_enqueue", create)
    return made


def test_extension_names_the_task_it_continues(tmp_path, created):
    R.enqueue(_sweep(tmp_path, [
        {"name": "a", "overrides": {"train.seed": 0}},
        {"name": "b", "overrides": {"train.seed": 1}},
        {"name": "b-long", "resume": "after:b", "overrides": {"train.total_iters": 240000}}]))
    project, params = created[2]
    assert params["run"]["resume"] == "task:id2@120000"
    assert params["overrides"] == {"train.total_iters": "240000"}
    assert project == created[1][0]
    assert created[0][1]["run"]["resume"] == ""


def test_extension_needs_an_earlier_run(tmp_path, created):
    with pytest.raises(SystemExit):
        R.enqueue(_sweep(tmp_path, [
            {"name": "b-long", "resume": "after:b", "overrides": {}},
            {"name": "b", "overrides": {}}]))
    assert not created


def test_version_is_looked_up_when_the_run_starts(monkeypatch):
    monkeypatch.setattr(R.store, "training_tasks",
                        lambda: [{"id": "x", "version": "0.9.0"}, {"id": "y", "version": "0.8.0"}])
    assert R.resolve_task("task:y@120000") == "v0.8.0@120000"
    assert R.resolve_task("v0.7.0") == "v0.7.0"
    assert R.resolve_task("") == ""
    with pytest.raises(SystemExit):
        R.resolve_task("task:z@120000")
