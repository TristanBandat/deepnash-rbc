"""tools/clearml_cleanup.py judges every checkpoint once (no server, no clearml needed)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))

import clearml_cleanup as C  # noqa: E402

RUN = "v0.1.0"


class Server:
    """One run with its checkpoints, tags and ladder games."""

    def __init__(self, path: Path):
        self.path, self.steps, self.tags, self.rated = path, set(), {}, set()
        self.stuck = False  # cannot delete

    def train(self, *steps: int) -> None:
        self.steps |= set(steps)

    def play(self, seed: int) -> None:
        """New games in which every rating moves by about 40 Elo."""
        rng = np.random.default_rng(seed)
        self.rated |= self.steps
        elo = {f"{RUN}_{s}": 400 - 900 * np.exp(-s / 25000) + rng.normal(0, 40)
               for s in self.rated} | {"attacker": 0.0}
        rows, names = [], sorted(elo)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                p = 1 / (1 + 10 ** ((elo[b] - elo[a]) / 400))
                rows += [{"white": a, "black": b, "winner": w}
                         for w in ["white"] * round(40 * p) + ["black"] * (40 - round(40 * p))]
        self.path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    def field(self, _):
        return {f"{RUN}_{s}": (RUN[1:], s, s) for s in self.steps}

    def remove_models(self, version, keep):
        gone = set() if self.stuck else self.steps - keep
        self.steps -= gone
        return len(gone)

    def mark_cleaned(self, version, step, tasks):
        self.tags[version] = max(self.tags.get(version, 0), step)


@pytest.fixture
def server(tmp_path, monkeypatch):
    s = Server(tmp_path / "games.jsonl")
    for name in ("field", "remove_models", "mark_cleaned"):
        monkeypatch.setattr(C.store, name, getattr(s, name))
    monkeypatch.setattr(C.store, "cleaned_steps", lambda _: dict(s.tags))
    monkeypatch.setattr(C.store, "training_tasks", lambda _: [])
    monkeypatch.setattr(C.store, "latest_ladder_results", lambda *_: s.path)
    monkeypatch.setattr(C.tracking, "_clearml", lambda: None)
    monkeypatch.setattr(C, "active", lambda *_: (set(), []))
    monkeypatch.setattr(C, "broken", lambda _: False)
    monkeypatch.setattr(C, "plot", lambda *_: None)
    client = types.ModuleType("client")
    client.APIClient = SimpleNamespace
    for name in ("clearml", "clearml.backend_api", "clearml.backend_api.session"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "clearml.backend_api.session.client", client)

    def clean(*args):
        monkeypatch.setattr(sys, "argv", ["clearml_cleanup.py", "--no-open", *args])
        C.main()
    s.clean = clean
    s.train(*range(5000, 125000, 5000))
    s.play(0)
    return s


def test_a_second_cleanup_deletes_nothing(server):
    server.clean("--delete")
    kept = set(server.steps)
    assert 120000 in kept and len(kept) < 24 and server.tags == {"0.1.0": 120000}
    for seed in range(1, 6):
        server.play(seed)
        server.clean("--delete")
        assert server.steps == kept
    # judged from scratch each time, as before, more and more of them go
    for seed in range(1, 6):
        server.play(seed)
        server.clean("--delete", "--again", RUN)
    assert server.steps < kept


def test_further_training_is_judged_without_the_old_ones(server):
    server.clean("--delete")
    kept = set(server.steps)
    server.train(*range(125000, 205000, 5000))
    server.play(1)
    server.clean("--delete")
    assert kept < server.steps and 200000 in server.steps
    assert len(server.steps) < len(kept) + 16
    assert server.tags == {"0.1.0": 200000}


def test_a_run_cleaned_before_the_tag_is_left_alone(server, capsys):
    server.steps -= {5000, 10000}  # deleted by an earlier version of the tool
    before = set(server.steps)
    server.clean()
    assert f"cleaned before, nothing new: {RUN}" in capsys.readouterr().out
    assert server.tags == {}  # a dry run writes nothing
    server.clean("--delete")
    assert server.steps == before and server.tags == {"0.1.0": 120000}


def test_dry_run_changes_nothing_and_a_failed_deletion_is_not_marked(server, capsys):
    before = set(server.steps)
    server.clean()
    assert server.steps == before and server.tags == {}
    server.stuck = True
    server.clean("--delete")
    assert server.tags == {} and f"go on with --again {RUN}" in capsys.readouterr().out


def test_marks_are_read_from_and_written_to_the_tags(monkeypatch):
    tags = {"a": ["version:0.1.0", "cleaned:40000"], "b": ["version:0.1.0", "cleaned:80000"],
            "c": ["version:0.2.0"]}

    def get_task(task_id):
        return SimpleNamespace(add_tags=tags[task_id].extend, get_tags=lambda: tags[task_id])
    monkeypatch.setattr(C.store, "_clearml", lambda: SimpleNamespace(Task=SimpleNamespace(
        query_tasks=lambda **_: [{"id": i, "tags": t} for i, t in tags.items()],
        get_task=get_task)))
    assert C.store.cleaned_steps("fow") == {"0.1.0": 80000}
    C.store.mark_cleaned("0.2.0", 120000, [{"id": "c", "version": "0.2.0"}])
    assert C.store.cleaned_steps("fow") == {"0.1.0": 80000, "0.2.0": 120000}
