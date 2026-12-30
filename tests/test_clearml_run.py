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
    return argparse.Namespace(sweep=path, run=None, dry_run=False, allow_dirty=False, no_check=True,
                              queue="gpu", ladder_queue="cpu", version="")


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


def test_fixed_version_is_stored_for_one_run(tmp_path, created):
    args = _sweep(tmp_path, [{"name": "a", "overrides": {}}, {"name": "b", "overrides": {}}])
    args.version = "0.8.0"
    with pytest.raises(SystemExit):  # two runs cannot share a version
        R.enqueue(args)
    assert not created
    args.run = "b"
    R.enqueue(args)
    assert [p["run"]["version"] for _, p in created] == ["0.8.0"]


def test_fixed_version_must_be_free(monkeypatch):
    monkeypatch.setattr(R.store, "training_tasks", lambda: [{"id": "x", "version": "0.9.0"}])
    assert R.fixed_version("v0.8.0", "me") == "0.8.0"
    assert R.fixed_version("0.9.0", "x") == "0.9.0"  # the task itself, started again
    with pytest.raises(SystemExit):
        R.fixed_version("0.9.0", "me")


def test_nothing_is_queued_if_the_server_lacks_the_source(tmp_path, created, monkeypatch):
    def missing(spec):
        raise RuntimeError(f"{spec} is not on the server")

    monkeypatch.setattr(R.store, "resolve_source", missing)
    args = _sweep(tmp_path, [{"name": "a", "from": "v0.1.0@10", "overrides": {}}])
    args.no_check = False
    with pytest.raises(SystemExit):
        R.enqueue(args)
    assert not created
