#!/usr/bin/env python
"""Time the training of a checkpoint's model on this computer, in about three minutes.

    uv run python scripts/bench_training.py checkpoints/v0.136.0/deepnash_async_v0.136.0_120000.pt \
        --limits 0 3000 1000 --actors 8 14 --no-amp

- Learner: the time and GPU memory of a step for several limits of ``train.max_batch_frames``
  and values of ``network.BLOCK_COST``, and how long the CPU needs to launch it. If that is
  close to the time of the step, the GPU waits for the CPU. The games are played with the
  checkpoint, so their lengths are real.
- Loop: learner and self-play together, for several numbers of self-play processes. ``8x64``
  is 8 processes with 64 games each, which ``--actor-device cuda`` needs.
  ``--games-per-step`` limits the new trajectories per step, as in a real run
  (``train.drain_per_cycle``).

With ``--queue gpu`` a clearml-agent does it, and the checkpoint is named v<version>@<step>.
The results are the task's artifact ``results``:

    uv run --extra clearml python scripts/bench_training.py v0.136.0@120000 --queue gpu
"""

from __future__ import annotations

import argparse
import os
import platform
import time

import numpy as np

LIMITS = [0, 3000]
BLOCK_COSTS = [6400, 100000]  # besides the one in use
ACTORS = ["12", "16", "20", "24"]
PROCESSES = [1, 8, 16, 24, 32, 64]  # to find out how many cores this computer really gives


def bench(checkpoint: str, limits: list[int], block_costs: list[int], actors: list[str],
          games: int, amp: bool, actor_device: str = "cpu", games_per_step: int = 64) -> dict:
    os.environ.setdefault("CUDA_HOME", "/nonexistent")  # the xlstm package asks for it
    import torch

    from deepnash_rbc import network
    from deepnash_rbc.bench import measure_cores, measure_training
    from deepnash_rbc.config import Config, NetworkConfig, RNaDConfig, apply_variant
    from deepnash_rbc.play_session import load_net
    from deepnash_rbc.rnad.trainer import RNaDLearner
    from deepnash_rbc.selfplay import collect

    device = torch.device("cuda")
    net, enc = load_net(checkpoint, device)
    if not net.is_temporal:
        limits, block_costs = [0], []  # a ResNet has no padding
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = apply_variant(Config(encoding=enc, network=NetworkConfig(**saved["net_cfg"]),
                               rnad=RNaDConfig(q_critic=True, q_correction=1.0, amp=amp)))
    computer = {"cpu": cpu_name(), "cores": os.cpu_count(),
                "cores and speed by processes": {n: measure_cores(n) for n in PROCESSES},
                "gpu": torch.cuda.get_device_name(), "ms per move, 1 core": move_time(cfg, net)}
    print(computer, flush=True)
    torch.manual_seed(0)
    trajs = collect(net, device, cfg, games)
    rng = np.random.default_rng(0)
    batches = [[trajs[i] for i in rng.choice(len(trajs), cfg.train.batch_trajectories)]
               for _ in range(12)]
    rows = []
    in_use = network.BLOCK_COST
    for limit, block_cost in [(x, in_use) for x in limits] + [(limits[0], x) for x in block_costs]:
        cfg.train.max_batch_frames, network.BLOCK_COST = limit, block_cost
        net, _ = load_net(checkpoint, device)
        learner, times, launch, parts = RNaDLearner(cfg, net, device), [], [], []
        accumulate = learner._accumulate

        def timed(*args):
            begin = time.perf_counter()
            out = accumulate(*args)
            launch[-1] += time.perf_counter() - begin
            return out

        learner._accumulate = timed
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            for batch in batches[:3] + batches:  # the first three only warm up
                torch.cuda.synchronize()
                start = time.perf_counter()
                col = learner.collate(batch)
                parts.append(len(learner._split_for_budget(col)))
                launch.append(0.0)
                learner.update_collated(col)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - start)
        except torch.cuda.OutOfMemoryError:
            print(f"limit {limit}: out of memory", flush=True)
            continue
        rows.append({"limit": limit, "block cost": block_cost,
                     "ms": round(1e3 * float(np.mean(times[3:])), 1),
                     "cpu ms": round(1e3 * float(np.mean(launch[3:])), 1),
                     "pieces": round(float(np.mean(parts[3:])), 1),
                     "peak GB": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
        print(rows[-1], flush=True)
        del learner, net
    torch.cuda.empty_cache()
    cfg.train.max_batch_frames, network.BLOCK_COST = limits[0], in_use
    loop = []
    cfg.train.actor_device, cfg.train.drain_per_cycle = actor_device, games_per_step
    for processes in actors:
        n, _, per_process = processes.partition("x")
        cfg.train.actor_games = int(per_process or 1)
        full = measure_training(cfg, int(n), warmup_s=12.0, measure_s=20.0, weights=checkpoint)
        loop.append({"processes": processes} | {k: full[k] for k in (
            "steps_per_s", "traj_per_s", "cores_used", "fresh_per_step",
            "gpu_step_ms", "host_ms", "data_wait_frac")})
        print(loop[-1], flush=True)
    return {"computer": computer, "learner": rows, "loop": loop}


def cpu_name() -> str:
    if os.path.exists("/proc/cpuinfo"):
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    return platform.processor()


def move_time(cfg, net) -> float:
    """Milliseconds per move of one self-play process while the other cores are idle."""
    import copy

    import torch

    from deepnash_rbc.selfplay import play_one_game

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    cpu, moves, net = torch.device("cpu"), 0, copy.deepcopy(net).cpu()
    play_one_game(net, cpu, cfg)
    start = time.perf_counter()
    while time.perf_counter() - start < 5.0:
        moves += sum(len(t) for t in play_one_game(net, cpu, cfg))
    spent = time.perf_counter() - start
    torch.set_num_threads(threads)
    return round(1e3 * spent / max(moves, 1), 2)


def execute(task) -> None:
    from deepnash_rbc import clearml_store as store

    p = task.get_parameters_as_dict()["bench"]
    version, step = store.resolve_source(p["checkpoint"])
    vdir = store.fetch_version(version, store.run_dir() / "checkpoints", [step])
    results = bench(str(vdir / f"deepnash_async_v{version}_{step}.pt"),
                    [int(x) for x in p["limits"].split()],
                    [int(x) for x in p["block_costs"].split()],
                    p["actors"].split(), int(p["games"]), amp=True,
                    actor_device=p["actor_device"], games_per_step=int(p["games_per_step"]))
    task.upload_artifact("results", results, wait_on_upload=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", nargs="?", help="a file, or v<version>@<step> with --queue")
    ap.add_argument("--limits", type=int, nargs="+", default=LIMITS)
    ap.add_argument("--block-costs", type=int, nargs="*", default=BLOCK_COSTS)
    ap.add_argument("--actors", nargs="*", default=ACTORS,
                    help="processes, or processes x games per process, such as 8x64")
    ap.add_argument("--actor-device", default="cpu", choices=["cpu", "cuda"],
                    help="where the processes calculate the network")
    ap.add_argument("--games-per-step", type=int, default=64)
    ap.add_argument("--games", type=int, default=100, help="games to time the learner with")
    ap.add_argument("--no-amp", action="store_true", help="needed on older GPUs")
    ap.add_argument("--queue", help="queue it on ClearML instead of running it here")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    if args.checkpoint and not args.queue:
        bench(args.checkpoint, args.limits, args.block_costs, args.actors, args.games,
              not args.no_amp, args.actor_device, args.games_per_step)
        return
    from deepnash_rbc import clearml_queue as Q
    from deepnash_rbc import tracking

    if args.checkpoint:
        tid = Q.create_and_enqueue(
            f"{tracking.base_project()}/fow/bench", f"training speed {args.checkpoint}",
            "scripts/bench_training.py",
            {"bench": Q.str_params({"checkpoint": args.checkpoint, "games": args.games,
                                    "limits": " ".join(map(str, args.limits)),
                                    "block_costs": " ".join(map(str, args.block_costs)),
                                    "actors": " ".join(args.actors),
                                    "actor_device": args.actor_device,
                                    "games_per_step": args.games_per_step})},
            args.queue, Q.git_source(args.allow_dirty), "testing", ["variant:fow", "queued"])
        print(f"task {tid} -> queue {args.queue}")
        return
    clearml = tracking._clearml()
    if clearml.Task.running_locally():
        ap.error("name a checkpoint")
    task = clearml.Task.init(auto_connect_arg_parser=False, auto_connect_frameworks=False)
    exc = None
    try:
        execute(task)
    except BaseException as e:
        exc = e
        raise
    finally:
        tracking.finish(task, exc)


if __name__ == "__main__":
    main()
