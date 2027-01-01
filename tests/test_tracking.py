"""Tests for the optional ClearML tracking layer (no server, no clearml needed)."""

from __future__ import annotations

import json
import subprocess

import pytest

from deepnash_rbc import tracking
from deepnash_rbc.cli import config_from_args
from deepnash_rbc.config import Config
from deepnash_rbc.metrics import MetricsLogger


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    # setenv first so monkeypatch restores the original state at teardown even
    # when the code under test writes os.environ directly (cli --clearml does)
    for name in (tracking.ENV_ON, tracking.ENV_TRAIN_EVERY, tracking.ENV_PARENT):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


def test_off_by_default_gives_null_tracker(tmp_path):
    cfg = Config()
    cfg.train.checkpoint_dir = str(tmp_path)
    tracker = tracking.start_training(cfg, version="0.0.1")
    assert isinstance(tracker, tracking.NullTracker)
    tracker.log_metrics({"step": 1, "type": "train", "loss": 1.0})
    tracker.register_checkpoint("x.pt", 1)
    tracker.close()
    assert not (tmp_path / "v0.0.1" / tracking.TASK_FILE).exists()


def test_cli_flag_sets_env():
    config_from_args(["--clearml"])
    assert tracking.enabled()
    config_from_args(["--no-clearml"])
    assert not tracking.enabled()


def test_cli_flag_absent_leaves_env(monkeypatch):
    monkeypatch.setenv(tracking.ENV_ON, "1")
    config_from_args([])
    assert tracking.enabled()


def test_enabled_without_package_fails_loudly(monkeypatch):
    monkeypatch.setenv(tracking.ENV_ON, "1")
    monkeypatch.setitem(__import__("sys").modules, "clearml", None)
    with pytest.raises(RuntimeError, match="uv sync --extra clearml"):
        tracking._clearml()


def test_tracking_is_not_pinned_into_config():
    cfg = config_from_args(["--clearml"])
    assert "clearml" not in json.dumps(cfg.__dict__, default=lambda o: o.__dict__)


def test_scalars_from_record():
    rec = {"wall_s": 3.2, "step": 50, "type": "train", "loss": 0.5, "buffer": 64,
           "note": "x", "nan": float("nan"), "flag": True}
    got = {t: (s, v) for t, s, v in tracking.scalars_from_record(rec)}
    assert got == {"train/loss": ("loss", 0.5), "train/buffer": ("buffer", 64.0),
                   "train/flag": ("flag", 1.0)}


def test_should_report_thins_train_only():
    assert tracking.should_report({"step": 20, "type": "train"}, 10)
    assert not tracking.should_report({"step": 21, "type": "train"}, 10)
    assert tracking.should_report({"step": 21, "type": "skill"}, 10)
    assert tracking.should_report({"iter": 5, "type": "skill"}, 10)


def test_task_id_roundtrip(tmp_path):
    assert tracking.read_task_id(tmp_path) is None
    tracking.write_task_id(tmp_path, "abc123", "deepnash-rbc/fow")
    assert tracking.read_task_id(tmp_path) == "abc123"
    (tmp_path / tracking.TASK_FILE).write_text("not json")
    assert tracking.read_task_id(tmp_path) is None


class _Recorder(tracking.NullTracker):
    def __init__(self):
        self.records = []

    def log_metrics(self, record):
        self.records.append(record)


def test_metrics_logger_mirrors_to_tracker(tmp_path):
    rec = _Recorder()
    path = tmp_path / "m.jsonl"
    logger = MetricsLogger(str(path), tracker=rec)
    logger.log({"step": 1, "type": "train", "loss": 2.0})
    on_disk = [json.loads(l) for l in path.read_text().splitlines()]
    assert rec.records == on_disk  # the same record, wall_s included


class _FakeLogger:
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    def report_scalar(self, title, series, value, iteration):
        if self.fail:
            raise ConnectionError("server gone")
        self.calls.append((title, series, value, iteration))


class _FakeTask:
    def __init__(self, logger):
        self._logger = logger

    def get_logger(self):
        return self._logger


def test_training_tracker_reports_thinned(monkeypatch):
    monkeypatch.setenv(tracking.ENV_TRAIN_EVERY, "2")
    log = _FakeLogger()
    t = tracking.TrainingTracker(_FakeTask(log), upload=False)
    for step in (1, 2, 3, 4):
        t.log_metrics({"step": step, "type": "train", "loss": float(step)})
    t.log_metrics({"step": 3, "type": "skill", "vs_random": 0.9})
    assert log.calls == [("train/loss", "loss", 2.0, 2), ("train/loss", "loss", 4.0, 4),
                         ("skill/vs_random", "vs_random", 0.9, 3)]


def test_training_tracker_survives_server_errors(capsys):
    t = tracking.TrainingTracker(_FakeTask(_FakeLogger(fail=True)), upload=False)
    t.log_metrics({"step": 10, "type": "train", "loss": 1.0})
    t.log_metrics({"step": 20, "type": "train", "loss": 1.0})  # silently skipped
    assert capsys.readouterr().err.count("[clearml]") == 1


def test_queued_tasks_install_the_checked_stockfish():
    from deepnash_rbc import clearml_queue as Q

    args = Q.docker_arguments()
    assert f"STOCKFISH_EXECUTABLE={Q.STOCKFISH_PATH}" in args
    (line,) = Q.docker_setup_script()
    assert Q.STOCKFISH_URL in line and Q.STOCKFISH_SHA256 in line
    assert "'" not in line and '"' not in line  # the agent embeds it in its own shell
    # the hash is the Git LFS oid of the binary in the repository
    lfs = (Q.ROOT / "tools/stockfish/stockfish-ubuntu-x86-64-bmi2").read_bytes()[:200]
    if lfs.startswith(b"version https://git-lfs"):
        assert Q.STOCKFISH_SHA256.encode() in lfs
    else:
        import hashlib
        path = Q.ROOT / "tools/stockfish/stockfish-ubuntu-x86-64-bmi2"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == Q.STOCKFISH_SHA256


def test_queued_tasks_tell_docker_agents_to_use_uv(monkeypatch):
    from deepnash_rbc import clearml_queue as Q

    monkeypatch.delenv(Q.ENV_DOCKER, raising=False)
    assert Q.docker_image() == "python:3.12-bookworm"
    monkeypatch.setenv(Q.ENV_DOCKER, "nvidia/cuda:12.8.0-base-ubuntu24.04")
    assert Q.docker_image() == "nvidia/cuda:12.8.0-base-ubuntu24.04"

    args = Q.docker_arguments()
    assert not any(" " in a for a in args)  # the agent splits them at whitespace
    assert args[::2] == ["-e"] * (len(args) // 2)
    env = dict(a.split("=", 1) for a in args[1::2])
    assert env["CLEARML_AGENT_FORCE_UV"] == "1"
    assert env["UV_CACHE_DIR"].startswith("/root/.cache/")
    assert json.loads(env["CLEARML_AGENT__AGENT__PACKAGE_MANAGER__UV_SYNC_EXTRA_ARGS"]) \
        == ["--extra", "clearml"]


class _StatusTask:
    """A task on the server: what was done to it, in order."""

    def __init__(self, calls: list, status: str = "in_progress"):
        self.id = "t1"
        self.calls = calls
        self.status = status

    def flush(self, wait_for_uploads=False):
        self.calls.append("flush")

    def close(self):
        self.calls.append("close")
        self.status = "completed"  # what Task.close() does to the process's task

    def get_status(self):
        return self.status

    def mark_completed(self, force=False):
        self.calls.append("completed")
        self.status = "completed"

    def mark_stopped(self, force=False):
        self.calls.append("stopped")
        self.status = "stopped"

    def mark_failed(self, status_reason="", force=False):
        self.calls.append(f"failed: {status_reason}")
        self.status = "failed"


@pytest.mark.parametrize("exc, last, status", [
    (None, "close", "completed"),
    (KeyboardInterrupt(), "stopped", "stopped"),
    (RuntimeError("out of memory"), "failed: RuntimeError: out of memory", "failed"),
])
def test_finish_sets_the_status_after_close(monkeypatch, exc, last, status):
    calls: list = []
    task = _StatusTask(calls)

    class _Task:
        @staticmethod
        def get_task(task_id):
            assert task_id == "t1"
            return task

    monkeypatch.setattr(tracking, "_clearml", lambda: type("M", (), {"Task": _Task}))
    tracking.finish(task, exc)
    assert calls[:2] == ["flush", "close"]
    assert calls[-1] == last
    assert task.status == status


def test_queued_tasks_clone_over_https(monkeypatch):
    from deepnash_rbc import clearml_queue as Q

    monkeypatch.delenv("DEEPNASH_CLEARML_KEEP_SSH", raising=False)
    https = "https://github.com/TristanBandat/deepnash-rbc.git"
    assert Q.https_url("git@github.com:TristanBandat/deepnash-rbc.git") == https
    assert Q.https_url("ssh://git@github.com/TristanBandat/deepnash-rbc.git") == https
    assert Q.https_url(https) == https
    monkeypatch.setenv("DEEPNASH_CLEARML_KEEP_SSH", "1")
    assert Q.https_url("git@github.com:a/b.git") == "git@github.com:a/b.git"


def test_queued_fresh_run_carries_its_full_config(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "scripts"))
    import clearml_run
    import train_campaign as C

    run = C.Run(name="x", bump="patch", overrides={"network.arch": "lstm"})
    cfg = json.loads(clearml_run.fresh_config(run))
    assert cfg["network"]["arch"] == "lstm"
    assert cfg["train"]["total_iters"] == Config().train.total_iters
    fork = C.Run(name="y", bump="patch", overrides={}, fork_from="v0.77.0@80000")
    assert clearml_run.fresh_config(fork) is None


def _repo(tmp_path, monkeypatch):
    """A clone with the branch ``dev`` on its remote. Returns git in it."""
    from deepnash_rbc import clearml_queue as Q

    def git(*args, cwd=tmp_path / "here"):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
                              cwd=cwd, check=True, text=True, capture_output=True).stdout.strip()

    git("init", "-q", "--bare", "-b", "dev", str(tmp_path / "there"), cwd=tmp_path)
    git("clone", "-q", str(tmp_path / "there"), str(tmp_path / "here"), cwd=tmp_path)
    git("checkout", "-q", "-B", "dev")
    (tmp_path / "here/src").mkdir()
    (tmp_path / "here/src/a.py").write_text("a = 1\n")
    git("add", "src")
    git("commit", "-qm", "one")
    git("push", "-q", "-u", "origin", "dev")
    monkeypatch.setattr(Q, "ROOT", tmp_path / "here")
    monkeypatch.setattr(Q, "_CODE", ["src"])
    return git


def test_a_branch_that_was_never_pushed_can_be_queued(tmp_path, monkeypatch):
    from deepnash_rbc import clearml_queue as Q

    git = _repo(tmp_path, monkeypatch)
    pushed = git("rev-parse", "HEAD")
    git("checkout", "-q", "-b", "exp", "--no-track")
    # its commit is on the remote, but only dev can be cloned
    source = Q.git_source()
    assert (source["branch"], source["commit"], source["diff"]) == ("dev", pushed, "")
    (tmp_path / "here/src/a.py").write_text("a = 2\n")
    git("commit", "-qam", "two")
    with pytest.raises(SystemExit, match="push it first"):
        Q.git_source()
    source = Q.git_source(allow_dirty=True)
    assert (source["branch"], source["commit"]) == ("dev", pushed)
    assert "+a = 2" in source["diff"]
    # pushed without -u: now it is on the remote under its own name
    git("push", "-q", "origin", "exp")
    source = Q.git_source()
    assert (source["branch"], source["commit"]) == ("exp", git("rev-parse", "HEAD"))


def test_an_error_of_the_server_is_not_taken_for_no_runs(monkeypatch):
    from deepnash_rbc import clearml_store as store

    def query_tasks(project_name, **_):
        if project_name.endswith("fow"):
            raise ConnectionError("server away")
        return []

    monkeypatch.setattr(store, "_clearml", lambda: type("M", (), {
        "Task": type("T", (), {"query_tasks": staticmethod(query_tasks)})}))
    with pytest.raises(ConnectionError):
        store.next_free_version("minor")
    assert store.training_tasks("rbc") == []


@pytest.mark.parametrize("resume, fork, kind", [
    (None, None, "fresh"), ("a.pt", None, "resumed"), ("a.pt", "v0.1.0@5", "fork")])
def test_a_queued_run_is_tagged_by_how_it_starts(tmp_path, monkeypatch, resume, fork, kind):
    from deepnash_rbc.config import Config

    tags: list = []

    class Task:
        id, output_uri = "t1", None

        def add_tags(self, new):
            tags.extend(new)

        def set_user_properties(self, **_):
            pass

        def get_logger(self):
            return _FakeLogger()

    monkeypatch.setenv(tracking.ENV_ON, "1")
    monkeypatch.setattr(tracking, "_fork_parent", lambda cfg: None)
    monkeypatch.setattr(tracking, "_clearml", lambda: type("M", (), {
        "Task": type("T", (), {"current_task": staticmethod(Task)})}))
    cfg = Config()
    cfg.train.checkpoint_dir = str(tmp_path)
    cfg.train.resume, cfg.train.fork_source = resume, fork
    tracking.start_training(cfg, version="9.9.9")
    assert {"fresh", "resumed", "fork"} & set(tags) == {kind}


@pytest.mark.parametrize("value, on", [("yes", True), (" On ", True), ("1", True),
                                       ("0", False), ("", False), (None, False)])
def test_switches_are_read_the_same_everywhere(monkeypatch, value, on):
    from deepnash_rbc import clearml_queue as Q

    assert Q.truthy is tracking.truthy and Q.truthy(value) is on
    if value is not None:
        monkeypatch.setenv("DEEPNASH_CLEARML_KEEP_SSH", value)
        assert Q.https_url("git@github.com:a/b.git").startswith("git@") is on
