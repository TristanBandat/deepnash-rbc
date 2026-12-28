"""The sweeps must be loadable, and preflight must try every distinct setup once."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import preflight  # noqa: E402
import train_campaign  # noqa: E402

from deepnash_rbc.cli import config_from_args  # noqa: E402


def planned(name, args):
    return train_campaign.Planned(version="9.9.9", name=name, kind="fresh", args=args)


def test_distinct_ignores_only_seed_eta_and_lr():
    def args(**kw):
        return [x for k, v in kw.items() for x in ("--set", f"{k.replace('__', '.')}={v}")]

    plan = [planned("a", args(train__seed=0, rnad__eta=0.2)),
            planned("b", args(rnad__eta=0.5, train__seed=1)),
            planned("c", args(train__seed=0, encoding__history=8))]
    assert [[p.name for p in runs] for _, runs in preflight.distinct(plan)] == [["a", "b"], ["c"]]


def test_strip_resume():
    assert preflight.strip_resume(["--resume", "auto", "--set", "a=1"]) == ["--set", "a=1"]
    assert preflight.strip_resume(["--set", "a=1"]) == ["--set", "a=1"]


@pytest.mark.parametrize("path", sorted((ROOT / "sweeps").glob("sweep_fow*.json")),
                         ids=lambda p: p.stem)
def test_fow_sweeps_are_valid(path):
    runs, tournament = train_campaign.load_sweep(path)
    # an extension or a fork takes everything but its overrides from the run it continues
    cfgs = [config_from_args(train_campaign.set_args(r.overrides)) for r in runs
            if not r.resume and not r.fork_from]
    assert {c.encoding.variant for c in cfgs} <= {"fow"}  # none if all are extensions
    assert len({r.name for r in runs}) == len(runs)
    if tournament is None:  # short tests play no rating games
        return
    T = train_campaign._tournament_mod()
    assert tournament["out"] == T.DEFAULT_OUT["fow"]
    assert set(tournament["baselines"]) <= set(T.VARIANT_BASELINES["fow"])


def test_network_size_is_known_without_building_it():
    from deepnash_rbc.network import make_net

    for arch in ("resnet", "gru", "lstm", "transformer", "xlstm"):
        cfg = config_from_args(["--arch", arch, "--history", "2"])
        net = make_net(cfg.encoding, cfg.network)
        real = sum(t.numel() * t.element_size() for t in net.state_dict().values())
        assert preflight.network_bytes(cfg) == real, arch


def test_oversized_network_is_refused_before_anything_runs(monkeypatch, tmp_path):
    # ~200 GiB per copy: must be rejected from its size alone
    args = ["--arch", "lstm", "--set", "network.mixer_dim=60000"]
    monkeypatch.setattr(preflight, "run", lambda *a: pytest.fail("started a program"))
    report = preflight.Report()
    assert preflight.try_config(report, args, [], None, None, tmp_path) is None
    assert report.failed == 1


def test_stage_is_stopped_when_ram_runs_low(monkeypatch, tmp_path):
    # pretend the machine is nearly full; the program itself is harmless
    levels = iter([10 * 2**30, 9 * 2**30])
    monkeypatch.setattr(preflight, "available_ram", lambda: next(levels, 2**30))
    report = preflight.Report()
    cmd = [sys.executable, "-c", "import time; time.sleep(60)"]
    assert preflight.run(report, "x", cmd, tmp_path / "log", timeout=30) is None
    assert report.failed == 1


def test_stage_reports_errors_and_timeouts(tmp_path):
    report = preflight.Report()
    ok = [sys.executable, "-c", "print('fine')"]
    assert preflight.run(report, "x", ok, tmp_path / "log", 30) is not None
    assert report.failed == 0
    # an error in an actor, which leaves the exit code at 0
    hidden = [sys.executable, "-c", "print('Traceback (most recent call last):')"]
    assert preflight.run(report, "x", hidden, tmp_path / "log", 30) is None
    slow = [sys.executable, "-c", "import time; time.sleep(60)"]
    assert preflight.run(report, "x", slow, tmp_path / "log", 0.2) is None
    assert report.failed == 2


def test_impossible_network_is_reported(tmp_path):
    args = ["--arch", "lstm", "--set", "network.mixer_layers=0"]
    report = preflight.Report()
    assert preflight.try_config(report, args, [], None, None, tmp_path) is None
    assert report.failed == 1
