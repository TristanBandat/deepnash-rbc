#!/usr/bin/env python
"""Try out a sweep before starting it, so that it does not fail hours later.

    uv run python scripts/preflight.py --sweep sweeps/sweep_fow_resnet.json

Run it on the machine that will train. It checks the manifest and the machine, and
then takes every distinct configuration of the sweep through the real programs:

  train       deepnash-train-async with the sweep's own settings, for --steps steps
  resume      continues from the checkpoint that run wrote
  memory      one learner step on a batch of the longest possible games
  tournament  the checkpoints play the sweep's baselines

It cannot exhaust the machine's memory: a model that is too large is refused before
it is built, and a stage is stopped when little memory is left.

Runs that differ only in seed, eta or learning rate use the same code and memory,
so one of them is enough. Everything is written to a temporary folder: no version is
used up, and checkpoints/, results/ and pyproject.toml stay untouched. The exit code
is 0 only if every check passed.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import train_campaign as campaign

from deepnash_rbc.cli import config_from_args

ROOT = campaign.ROOT
# settings that change neither the code path nor the memory use
EQUIVALENT = {"train.seed", "rnad.eta", "rnad.lr", "train.total_iters",
              "train.fork_source"}


# a stage is stopped when less than this is available
RAM_RESERVE = 4 * 2**30


def available_ram() -> int:
    """Bytes of RAM that can still be used without swapping."""
    with open("/proc/meminfo") as fh:
        for line in fh:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    raise RuntimeError("no MemAvailable in /proc/meminfo")


def network_bytes(cfg) -> int:
    """Size of the network's weights, without allocating them."""
    import torch

    from deepnash_rbc.network import make_net
    with torch.device("meta"):
        net = make_net(cfg.encoding, cfg.network)
    return sum(t.numel() * t.element_size() for t in net.state_dict().values())


def longest_game(cfg) -> int:
    """Decisions of one player in the longest game to plan for. RBC has no limit of
    its own; max_seq is the longest the Transformer and xLSTM accept."""
    return cfg.train.fow_max_turns if cfg.encoding.variant == "fow" else cfg.network.max_seq


def buffer_bytes(cfg) -> int:
    """Replay buffer full of the longest games: two frames and ~1 KB per decision."""
    per_step = 2 * cfg.encoding.frame_channels * 64 + 1024
    return cfg.train.buffer_capacity * longest_game(cfg) * per_step


class Report:
    def __init__(self):
        self.failed = 0

    def ok(self, what, detail=""):
        print(f"  ok    {what}" + (f": {detail}" if detail else ""), flush=True)

    def warn(self, what, detail):
        print(f"  WARN  {what}: {detail}", flush=True)

    def fail(self, what, detail):
        self.failed += 1
        print(f"  FAIL  {what}: {detail}", flush=True)


def strip_resume(args: list[str]) -> list[str]:
    """A planned run's settings without the checkpoint it would continue."""
    if "--resume" in args:
        i = args.index("--resume")
        return args[:i] + args[i + 2:]
    return list(args)


def distinct(plan) -> list[tuple[list[str], list]]:
    """Group planned runs that exercise the same code -> [(args, runs)]."""
    groups: dict[tuple, tuple[list[str], list]] = {}
    for p in plan:
        args = strip_resume(p.args)
        settings = [a for a in args if a != "--set"]
        key = tuple(sorted(s for s in settings if s.split("=", 1)[0] not in EQUIVALENT))
        groups.setdefault(key, (args, []))[1].append(p)
    return list(groups.values())


# ------------------------------------------------------------------- machine
def check_machine(r: Report, plan, cfgs, tcfg) -> None:
    import torch

    commit = subprocess.run(["git", "log", "-1", "--format=%h %s"], cwd=ROOT,
                            capture_output=True, text=True).stdout.strip()
    print(f"  code  {commit or 'unknown'}; torch {torch.__version__}")
    if any(c.train.device.startswith("cuda") for c in cfgs):
        if not torch.cuda.is_available():
            r.fail("GPU", "CUDA is not available; training would run on the CPU")
        else:
            gpu = torch.cuda.get_device_properties(0)
            r.ok("GPU", f"{gpu.name}, {gpu.total_memory / 2**30:.0f} GiB")
            if (any(c.rnad.amp for c in cfgs)
                    and not torch.cuda.is_bf16_supported(including_emulation=False)):
                r.warn("mixed precision", "no native bf16, training will be ~10x "
                       "slower; add --set rnad.amp=false")
    cores = len(os.sched_getaffinity(0))
    actors = max(c.train.async_actors for c in cfgs)
    if actors >= cores:
        r.warn("CPU", f"{actors} actors on {cores} cores leave none for the learner")
    else:
        r.ok("CPU", f"{actors} actors on {cores} cores")

    for path in (campaign.PYPROJECT, ROOT / "uv.lock", ROOT / "results", ROOT):
        if path.exists() and not os.access(path, os.W_OK):
            r.fail("write access", str(path))
    if tcfg:
        check_tournament_config(r, cfgs, tcfg)


def check_tournament_config(r: Report, cfgs, tcfg) -> None:
    T = campaign._tournament_mod()
    for variant in {c.encoding.variant for c in cfgs}:
        names = tcfg.get("baselines", T.DEFAULT_BASELINES[variant])
        wrong = set(names) - set(T.VARIANT_BASELINES[variant])
        if wrong:
            r.fail("tournament", f"{sorted(wrong)} cannot play {variant}")
        out = ROOT / tcfg.get("out", T.DEFAULT_OUT[variant])
        if out in {ROOT / p for v, p in T.DEFAULT_OUT.items() if v != variant}:
            r.fail("tournament", f"{out.name} is not the {variant} ladder")
        if out.exists():
            with out.open() as fh:
                first = fh.readline()
            if first.startswith("version https://git-lfs"):
                r.fail("tournament", f"{out.name} is a Git LFS pointer; run `git lfs pull`")
    import chess.engine

    from deepnash_rbc.analysis.engine import resolve_engine_path
    path = resolve_engine_path()
    try:
        with chess.engine.SimpleEngine.popen_uci(path) as engine:
            r.ok("Stockfish", engine.id.get("name", path))
    except Exception as e:  # missing, not executable, or an LFS pointer
        r.fail("Stockfish", f"{path}: {type(e).__name__} (try `git lfs pull`)")


# -------------------------------------------------------------------- stages
def run(r: Report, what: str, cmd: list[str], log: Path, timeout: float):
    """Run one program with its output in ``log``.

    -> (seconds, bytes of RAM it took at its peak), or None if it failed."""
    env = {**os.environ, "DEEPNASH_IGNORE_IDLE": "1", "PYTHONUNBUFFERED": "1"}
    t0 = time.time()
    before = lowest = available_ram()
    stopped = None
    with log.open("w") as fh:
        # own session, so that stopping it also ends the actor processes
        p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=fh,
                             stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while p.poll() is None and stopped is None:
                lowest = min(lowest, available_ram())
                if lowest < RAM_RESERVE:
                    stopped = "stopped, the machine was running out of RAM"
                elif time.time() - t0 > timeout:
                    stopped = f"stopped after {timeout:.0f} s"
                time.sleep(0.05)
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
            code = p.wait()
    text = log.read_text(errors="replace")
    # an actor's error does not stop the learner, so look for it as well
    if stopped or code != 0 or "Traceback (most recent call last)" in text \
            or "game aborted" in text:
        why = stopped or f"exit code {code}"
        if "OutOfMemoryError" in text:
            why = ("the GPU's memory is too small; lower train.batch_trajectories, or set "
                   "train.max_batch_frames for a sequence model")
        r.fail(what, why)
        for line in text.strip().splitlines()[-6:]:
            print(f"        {line[:160]}")
        print(f"        full output: {log}", flush=True)
        return None
    return time.time() - t0, before - lowest


def steps_per_second(metrics: Path) -> float | None:
    rows = [json.loads(line) for line in metrics.read_text().splitlines()]
    rows = [x for x in rows if x.get("type") == "train"]
    rows = rows[len(rows) // 2:]  # the first steps include the start-up
    if len(rows) < 2 or rows[-1]["wall_s"] <= rows[0]["wall_s"]:
        return None
    return (rows[-1]["step"] - rows[0]["step"]) / (rows[-1]["wall_s"] - rows[0]["wall_s"])


def try_config(r: Report, args: list[str], runs, opts, tcfg, tmp: Path):
    """All stages for one configuration. -> (steps/s, checkpoint bytes)."""
    cfg = config_from_args(args)
    # every actor has a copy; the learner has the network, the frozen one, the
    # gradients, Adam's two averages and the block it shares
    copies = cfg.train.async_actors + 6
    try:
        need = copies * network_bytes(cfg)
    except Exception as e:  # settings the network cannot be built with
        r.fail("network", f"{type(e).__name__}: {e}")
        return None
    if need > available_ram() - RAM_RESERVE:
        r.fail("RAM", f"{copies} copies of the network need {need / 2**30:.0f} GiB, "
               f"{available_ram() / 2**30:.0f} GiB are available")
        return None
    py = sys.executable
    train = [py, "-m", "deepnash_rbc.async_train", *args, "--no-progress",
             "--checkpoint-dir", str(tmp / "checkpoints"),
             "--set", "train.metrics_path=" + str(tmp / "metrics.jsonl"),
             "--set", f"train.checkpoint_every={opts.steps}"]
    total = f"train.total_iters={opts.steps}"
    result = run(r, "train", [*train, "--set", total], tmp / "train.log", opts.timeout)
    if result is None:
        return None
    secs, ram = result
    speed = steps_per_second(tmp / "metrics.jsonl")
    r.ok("train", f"{opts.steps} steps in {secs:.0f} s"
         + (f", about {speed:.1f} steps/s" if speed else ""))

    later = ram + buffer_bytes(cfg)
    (r.ok if later < available_ram() - RAM_RESERVE else r.fail)(
        "RAM", f"{ram / 2**30:.1f} GiB used, up to {later / 2**30:.0f} GiB with a full "
        f"replay buffer, {available_ram() / 2**30:.0f} GiB available")

    total = f"train.total_iters={2 * opts.steps}"
    if run(r, "resume", [*train, "--resume", "--set", total],
           tmp / "resume.log", opts.timeout) is not None:
        r.ok("resume")

    if cfg.train.device.startswith("cuda"):
        log = tmp / "memory.log"
        if run(r, "memory", [py, __file__, "--memory-check", *args], log,
               opts.timeout) is not None:
            r.ok("memory", log.read_text().strip().splitlines()[-1])

    points = sorted((tmp / "checkpoints").glob("v*/*.pt"))
    if tcfg:
        T = campaign._tournament_mod()
        variant = cfg.encoding.variant
        names = tcfg.get("baselines", T.DEFAULT_BASELINES[variant])
        out = tmp / "games.jsonl"
        cmd = [py, "tools/tournament.py", *map(str, points), *names,
               "--variant", variant, "--pair-games", "2",
               "--workers", str(tcfg.get("workers", 8)),
               "--threshold", str(tcfg.get("threshold", 0.05)), "--out", str(out)]
        if run(r, "tournament", cmd, tmp / "tournament.log", opts.timeout) is not None:
            games = [json.loads(line) for line in out.read_text().splitlines()]
            errors = [g["reason"] for g in games if g["winner"] == "error"]
            if errors:
                r.fail("tournament", f"{len(errors)} of {len(games)} games: {errors[0]}")
            else:
                r.ok("tournament", f"{len(games)} games")
    return speed, points[0].stat().st_size


def synthetic_game(cfg, steps: int):
    """A game of ``steps`` decisions with random frames."""
    import numpy as np

    from deepnash_rbc.replay import MOVE, SENSE, Step, Trajectory

    fow = cfg.encoding.variant == "fow"
    per_turn = 1 if fow else 2
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 2, (cfg.encoding.frame_channels, 8, 8), dtype=np.uint8)

    def step(i: int) -> Step:
        sense = not fow and i % 2 == 0
        legal = np.sort(rng.choice(64 if sense else 4672, 40, replace=False))
        return Step(obs=frame, head=SENSE if sense else MOVE, legal=legal,
                    action=int(legal[0]), behavior_logprob=-3.7, turn=i // per_turn)

    game = Trajectory([step(i) for i in range(steps)], [frame] * (steps // per_turn), 1.0)
    if cfg.rnad.critic_truth:
        game.truth = rng.integers(0, 2, (steps, 6, 8, 8), dtype=np.uint8)
    if cfg.rnad.material:
        game.material = rng.integers(-2, 3, (steps, 5), dtype=np.int8)
    return game


def memory_check(args: list[str]) -> None:
    """Two learner steps on a full batch of games of maximum length."""
    import torch

    from deepnash_rbc.network import make_net
    from deepnash_rbc.rnad.trainer import RNaDLearner

    cfg = config_from_args(args)
    steps = longest_game(cfg)
    game = synthetic_game(cfg, steps)
    device = torch.device("cuda")
    learner = RNaDLearner(cfg, make_net(cfg.encoding, cfg.network).to(device), device)
    for _ in range(2):  # Adam allocates its state in the first
        learner.update([game] * cfg.train.batch_trajectories)
    used = torch.cuda.max_memory_reserved() / 2**30
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    print(f"{used:.1f} of {total:.0f} GiB for {cfg.train.batch_trajectories} games "
          f"of {steps} decisions")


# ----------------------------------------------- before a run goes into the queue
SERVER_GPU = 44 * 2**30  # bytes a program can use there
SMALL = {"train.async_actors": 2, "train.actor_games": 8, "train.min_buffer_to_train": 32,
         "train.batch_trajectories": 8, "train.max_batch_frames": 300,
         "rnad.amp": "false"}  # for a small GPU without bf16


def memory_estimate(args: list[str]) -> None:
    """GPU memory of the learner on the server, from two small batches here."""
    import torch

    from deepnash_rbc.async_train import LEARNER_SHARE
    from deepnash_rbc.network import make_net
    from deepnash_rbc.rnad.trainer import RNaDLearner

    cfg = config_from_args(args)
    device = torch.device("cuda")
    learner = RNaDLearner(cfg, make_net(cfg.encoding, cfg.network).to(device), device)
    peaks = []
    for games in (2, 2, 6):  # the first allocates Adam's state
        torch.cuda.reset_peak_memory_stats()
        learner.update([synthetic_game(cfg, 32)] * games)
        peaks.append(torch.cuda.max_memory_allocated())
    frame = (peaks[2] - peaks[1]) / (4 * 32)
    longest, batch = longest_game(cfg), cfg.train.batch_trajectories
    share = LEARNER_SHARE if cfg.train.actor_device.startswith("cuda") else 0.95
    # what cannot be split: one game of a sequence model, the whole batch of the ResNet
    least = longest * (batch if cfg.network.arch == "resnet" else 1)
    need, limit = peaks[1] + frame * least, share * SERVER_GPU
    print(f"the smallest possible part of a batch, {least} frames, needs up to "
          f"{need / 2**30:.1f} of {limit / 2**30:.0f} GiB")
    if need > limit:
        sys.exit("too large for the server")


def check_before_queueing(name: str, args: list[str], steps: int = 30,
                          timeout: float = 240) -> bool:
    """Train the configuration here for a few steps with little self-play, continue it from
    its own checkpoint, and estimate its memory on the server. False if anything fails."""
    r, tmp = Report(), Path(tempfile.mkdtemp(prefix="preflight-"))
    print(f"check {name}", flush=True)
    small = [x for k, v in SMALL.items() for x in ("--set", f"{k}={v}")]
    train = [sys.executable, "-m", "deepnash_rbc.async_train", *args, *small, "--no-progress",
             "--checkpoint-dir", str(tmp / "checkpoints"),
             "--set", f"train.metrics_path={tmp / 'metrics.jsonl'}",
             "--set", f"train.checkpoint_every={steps}"]
    for what, total, more in (("train", steps, []), ("resume", 2 * steps, ["--resume"])):
        if r.failed:
            break
        cmd = [*train, *more, "--set", f"train.total_iters={total}"]
        done = run(r, what, cmd, tmp / f"{what}.log", timeout)
        if done is None:
            break
        if not list((tmp / "checkpoints").glob(f"v*/*_{total}.pt")):
            r.fail(what, f"no checkpoint at step {total}, see {tmp / what}.log")
        else:
            r.ok(what, f"{steps} steps in {done[0]:.0f} s")
    if not r.failed:
        log = tmp / "memory.log"
        cmd = [sys.executable, __file__, "--memory-estimate", *args, "--set", "rnad.amp=false"]
        if run(r, "memory", cmd, log, timeout) is not None:
            r.ok("memory", log.read_text().strip().splitlines()[-1])
    if r.failed:
        shutil.rmtree(tmp / "checkpoints", ignore_errors=True)
    else:
        shutil.rmtree(tmp)
    return not r.failed


# ---------------------------------------------------------------------- main
def main() -> int:
    if sys.argv[1:2] == ["--memory-check"]:  # internal: own process, clean GPU memory
        memory_check(sys.argv[2:])
        return 0
    if sys.argv[1:2] == ["--memory-estimate"]:
        memory_estimate(sys.argv[2:])
        return 0
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=100, help="learner steps per stage")
    ap.add_argument("--timeout", type=float, default=900, help="seconds per stage")
    ap.add_argument("--set", dest="overrides", action="append", default=[],
                    metavar="PATH=VALUE", help="change a setting for this check only")
    opts = ap.parse_args()

    r = Report()
    print(f"{opts.sweep}")
    runs, tcfg = campaign.load_sweep(opts.sweep)  # exits on unknown settings
    plan = campaign.plan_versions(runs)
    if not plan:
        print("  nothing to do: every run has reached its horizon")
        return 1
    extra = [x for o in opts.overrides for x in ("--set", o)]
    groups = [(args + extra, members) for args, members in distinct(plan)]
    cfgs = [config_from_args(args) for args, _ in groups]
    r.ok("manifest", f"{len(plan)} runs, {len(groups)} distinct configurations")
    check_machine(r, plan, cfgs, tcfg)

    hours = size = 0.0
    for (args, members), cfg in zip(groups, cfgs):
        print(f"{', '.join(p.name for p in members)}")
        tmp = Path(tempfile.mkdtemp(prefix="preflight-"))
        before = r.failed
        result = try_config(r, args, members, opts, tcfg, tmp)
        if result is not None:
            speed, ckpt = result
            for p in members:
                c = config_from_args(strip_resume(p.args))
                todo = c.train.total_iters - (p.step or 0)
                size += todo / c.train.checkpoint_every * ckpt
                hours += todo / speed / 3600 if speed else 0
        if r.failed == before:
            shutil.rmtree(tmp)
        else:  # keep the logs, not the checkpoints
            shutil.rmtree(tmp / "checkpoints", ignore_errors=True)

    print("sweep")
    free = shutil.disk_usage(ROOT).free
    (r.ok if free > 1.5 * size else r.fail)(
        "disk", f"needs about {size / 2**30:.1f} GiB, {free / 2**30:.0f} GiB free")
    if hours:
        print(f"  time  very roughly {hours:.0f} h of training. Games get longer or "
              "shorter as the agents learn, and tournaments come on top")
    print("\nFAILED: do not start this sweep yet" if r.failed else "\nAll checks passed")
    return 1 if r.failed else 0


if __name__ == "__main__":
    sys.exit(main())
