"""RBC on the server: ladder, then the second leaderboard with mht in it, and no misty."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("clearml")
ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "tools")]

import clearml_ladder as ladder  # noqa: E402
import clearml_leaderboard as board  # noqa: E402
import clearml_misty as misty  # noqa: E402

from deepnash_rbc.analysis import leaderboard as L  # noqa: E402

NEW = ["v0.200.0_10000", "v0.200.0_20000", "v0.200.0_30000", "v0.200.0_40000"]
OLD = ["v0.8.0_70000", "v0.63.0_10000"]  # on the server, but not in the panel


class Task:
    """Keeps what a task uploads; the next one finds it."""

    id = "t"

    def __init__(self, params):
        self.params, self.files = params, {}

    def get_parameters_as_dict(self):
        return self.params

    def upload_artifact(self, name, artifact_object, **_):
        self.files[name] = Path(artifact_object).read_bytes()

    def get_logger(self):
        return SimpleNamespace(report_table=lambda *a, **k: None,
                               report_single_value=lambda *a: None)


@pytest.fixture
def server(monkeypatch, tmp_path):
    queued, files = [], {}

    def find(variant, name, have=None):
        assert variant == "rbc"
        if name not in files:
            return None
        path = tmp_path / f"server_{name}"
        path.write_bytes(files[name])
        return path

    def play(tasks, rows, out):
        new = []
        for white, black, k in tasks:
            winner = "white" if (white, black) > (black, white) else "black"
            new.append({"white": white, "black": black, "winner": winner, "opening": k})
        rows += new
        with out.open("a") as f:
            f.writelines(json.dumps(r) + "\n" for r in new)

    def play_ladder(args, tasks, players, rows, out, task):
        play([(w, b, k) for w, b, _, k in tasks], rows, out)
        return []

    def play_board(tasks, players, rows, out, workers, threshold, on_progress, variant):
        assert variant == "rbc"
        start = len(rows)
        play([(w, b if w == a else a, k) for a, b, g in tasks for _, k, w in g], rows, out)
        for r in rows[start:]:
            r |= {"board": "start" if r["opening"] is None else "openings", "moves": "",
                  "plies": 1, "white_counts": [0] * 8, "black_counts": [0] * 8}

    def create(project, name, script, params, queue, source, *_, **__):
        queued.append((name, script, params))
        return "id"

    names = [*L.RBC_PANEL, *NEW, *OLD]
    field = {n: (n.rsplit("_", 1)[0][1:], int(n.rsplit("_", 1)[1]), None) for n in names}
    for store in (ladder.store, board.store):
        monkeypatch.setattr(store, "run_dir", lambda: tmp_path / "work")
        monkeypatch.setattr(store, "field", lambda variant: dict(field))
        monkeypatch.setattr(store, "training_tasks", lambda variant: [])
        monkeypatch.setattr(store, "fetch_version", lambda *a, **k: None)
        monkeypatch.setattr(store, "latest_ladder_results", find)
        monkeypatch.setattr(store, "latest_leaderboard_file", find)
        monkeypatch.setattr(store, "upload_games",
                            lambda task, name, path: task.files.update({name: path.read_bytes()}))
    monkeypatch.setattr(ladder.T, "_play", play_ladder)
    monkeypatch.setattr(ladder.T, "report_ladder", lambda task, b, p, out, v, n:
                        task.files.update({out.name: out.read_bytes()}))
    monkeypatch.setattr(board.B, "play", play_board)
    monkeypatch.setattr(board.B, "check_engine", lambda who: None)
    monkeypatch.setattr(ladder.Q, "create_and_enqueue", create)
    monkeypatch.setattr(ladder.Q, "current_source", dict)
    for module in (ladder, board):
        monkeypatch.setattr(module.tracking, "set_enabled", lambda on: None)
        monkeypatch.setattr(module.tracking, "finish", lambda task, error: files.update(task.files))
        monkeypatch.setattr(module.tracking, "ProgressReporter",
                            lambda *a, **k: SimpleNamespace(update=lambda n: None))
    monkeypatch.setattr(board.tracking, "_clearml", lambda: SimpleNamespace(
        Task=SimpleNamespace(query_tasks=lambda **_: [])))
    monkeypatch.setattr(misty, "enqueue", lambda *a, **k: pytest.fail("misty cannot play RBC"))
    return SimpleNamespace(queued=queued, files=files)


def test_a_new_rbc_run_goes_through_the_chain(server):
    sweep = json.loads((ROOT / "sweeps" / "sweep_rbc_recipe.json").read_text())["tournament"]
    ladder.enqueue_gauntlet("0.200.0", "rbc", sweep, "cpu", {})
    name, script, params = server.queued.pop()
    assert script == ladder.SCRIPT and params["ladder"]["per_run"] == "2"
    ladder.execute(Task(params))

    rows = [json.loads(x) for x in server.files["tournament_rbc.jsonl"].splitlines()]
    met = {n: {r["black"] if r["white"] == n else r["white"] for r in rows
               if n in (r["white"], r["black"])} for n in NEW}
    bots = {"random", "attacker", "trout", "mht"}
    assert all(met[n] == {*L.RBC_PANEL, *bots} for n in NEW)
    assert all(r["opening"] is not None for r in rows)

    name, script, params = server.queued.pop()
    assert (name, script) == ("leaderboard rbc", board.SCRIPT)
    assert params["leaderboard"]["start_games"] == "4"
    board.execute(Task(params))
    assert server.queued == []  # the end of the chain
    rows = [json.loads(x) for x in server.files["leaderboard_rbc.jsonl"].splitlines()]
    players = {r[s] for r in rows for s in ("white", "black")}
    assert {*L.RBC_PANEL, *bots} < players and not players & set(OLD)
    assert len(players & set(NEW)) == 3 and NEW[-1] in players
    assert not any(L.run_of(r["white"]) == L.run_of(r["black"]) for r in rows)
    assert "leaderboard_rbc_summary.json" in server.files
