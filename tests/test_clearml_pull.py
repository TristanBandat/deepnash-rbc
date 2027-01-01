"""Tests for tools/clearml_pull.py (no server, no clearml needed)."""

from __future__ import annotations

import enum
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import clearml_pull as P  # noqa: E402


GAMES, SUMMARY = "leaderboard_fow.jsonl", "leaderboard_fow_summary.json"


@pytest.mark.parametrize("local, dry_run, ok, after", [
    ("a\n", False, True, "a\nb\n"),       # the server has more games
    (None, False, True, "a\nb\n"),        # no local file yet
    ("a\n", True, True, "a\n"),           # dry run writes nothing
    ("a\nc\n", False, False, "a\nc\n"),   # local-only game: keep the local file
    ("a\na\n", False, False, "a\na\n"),   # a repeated row counts as a game too
])
def test_update_ladder_never_loses_games(tmp_path, local, dry_run, ok, after):
    remote, out = tmp_path / "remote.jsonl", tmp_path / "results" / "t.jsonl"
    remote.write_text("a\nb\n")
    out.parent.mkdir()
    if local is not None:
        out.write_text(local)
    assert P.update_ladder(remote, out, dry_run) is ok
    assert out.read_text() == after


def test_pull_version_fetches_only_missing_steps(tmp_path, monkeypatch):
    vdir = tmp_path / "v0.1.0"
    vdir.mkdir()
    (vdir / "deepnash_async_v0.1.0_10.pt").touch()
    models = {20: "m", 10: "m"}
    calls = []
    monkeypatch.setattr(P.store, "fetch_version",
                        lambda v, root, steps, **_: calls.append((v, steps)))
    P.pull_version("v0.1.0", tmp_path, True, models, [])
    assert calls == []
    P.pull_version("v0.1.0", tmp_path, False, models, [])
    assert calls == [("0.1.0", [20])]
    # deleted on the server
    P.pull_version("v0.1.0@30", tmp_path, False, models, [])
    P.pull_version("v0.2.0", tmp_path, False, {}, [])
    assert len(calls) == 1


def test_default_takes_completed_runs_of_the_variant(monkeypatch):
    status = enum.Enum("Status", {"done": "completed", "run": "in_progress"})
    rows = {"fow": [("0.2.0", status.done), ("0.4.0", status.done), ("0.3.0", status.run)],
            "rbc": [("0.1.0", status.done)]}

    def query_tasks(project_name, **_):
        return [{"id": v, "tags": [f"version:{v}"], "status": s}
                for v, s in rows[project_name.rsplit("/", 1)[1]]]

    monkeypatch.setattr(P.store, "_clearml", lambda: SimpleNamespace(
        Task=SimpleNamespace(query_tasks=query_tasks)))
    # each version gets its own models although they are looked up in threads
    monkeypatch.setattr(P.store, "version_models", lambda v, tasks: {1: v})
    pulled = []
    monkeypatch.setattr(P, "pull_version", lambda spec, root, dry, models, tasks:
                        pulled.append((spec, models)))
    monkeypatch.setattr(sys, "argv", ["clearml_pull.py", "--no-ladder"])
    assert P.main() == 0
    assert pulled == [("0.2.0", {1: "0.2.0"}), ("0.4.0", {1: "0.4.0"})]
    # a run whose checkpoints were all deleted does not keep the others from being fetched
    monkeypatch.setattr(P.store, "version_models", lambda v, tasks: {1: v} if v == "0.4.0" else {})
    pulled.clear()
    assert P.main() == 0
    assert pulled == [("0.4.0", {1: "0.4.0"})]
    monkeypatch.setattr(sys, "argv", ["clearml_pull.py", "v9.9.9"])
    with pytest.raises(SystemExit):  # never existed
        P.main()


@pytest.mark.parametrize("local, ok, summary", [
    ("a\n", True, "new"),        # games and summary are taken together
    ("a\nc\n", False, "old"),   # games kept, so their summary is kept too
])
def test_leaderboard_summary_follows_its_games(tmp_path, monkeypatch, local, ok, summary):
    server, results = tmp_path / "server", tmp_path / "results"
    for folder, games, text in ((server, "a\nb\n", "new"), (results, local, "old")):
        folder.mkdir()
        (folder / GAMES).write_text(games)
        (folder / SUMMARY).write_text(text)
    monkeypatch.setattr(P.store, "latest_leaderboard_file", lambda _, name, have: server / name)
    assert P.pull_leaderboard(results, dry_run=False) is ok
    assert (results / SUMMARY).read_text() == summary


def test_unchanged_files_are_not_downloaded(tmp_path, monkeypatch):
    server, results = tmp_path / "server.jsonl", tmp_path / GAMES
    downloads = []

    def download(**_):
        downloads.append(1)
        return str(server)

    def pull(games):
        server.write_text(games)
        art = SimpleNamespace(hash=P.store._sha256(server), metadata={},
                              get_local_copy=download)
        monkeypatch.setattr(P.store, "_clearml", lambda: SimpleNamespace(Task=SimpleNamespace(
            query_tasks=lambda **_: ["t"],
            get_task=lambda task_id: SimpleNamespace(artifacts={GAMES: art}))))
        assert P.pull_leaderboard(tmp_path, dry_run=False)
        assert results.read_text() == games
        return len(downloads)

    assert pull("a\n") == 1       # not here yet
    assert pull("a\n") == 1       # the same file
    assert pull("a\nb\n") == 2    # a game more


def test_games_survive_the_compressed_upload(tmp_path, monkeypatch):
    out, uploaded, downloads = tmp_path / GAMES, {}, []

    def upload_artifact(name, artifact_object, wait_on_upload, metadata):
        path = tmp_path / "server.jsonl.gz"
        path.write_bytes(Path(artifact_object).read_bytes())
        uploaded[name] = SimpleNamespace(
            hash=P.store._sha256(path), metadata=metadata,
            get_local_copy=lambda **_: downloads.append(1) or str(path))

    out.write_text('{"a": 1}\n' * 1000)
    P.store.upload_games(SimpleNamespace(upload_artifact=upload_artifact), GAMES, out)
    monkeypatch.setattr(P.store, "_clearml", lambda: SimpleNamespace(Task=SimpleNamespace(
        query_tasks=lambda **_: ["t"], get_task=lambda task_id: SimpleNamespace(artifacts=uploaded))))
    assert P.store.latest_leaderboard_file("fow", GAMES, out) == out
    assert not downloads  # known by the checksum of the uncompressed file
    got = P.store.latest_leaderboard_file("fow", GAMES)
    assert got.read_bytes() == out.read_bytes() and downloads
    assert (tmp_path / "server.jsonl.gz").stat().st_size < out.stat().st_size / 10
