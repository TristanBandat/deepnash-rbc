#!/usr/bin/env python
"""Time a sequence model's learner step for several limits of ``train.max_batch_frames``.

    uv run python scripts/bench_learner.py checkpoints/v0.136.0/deepnash_async_v0.136.0_120000.pt \
        --limits 0 3000 1500 800 400 --no-amp

A batch over the limit is split into pieces of games of similar length. Small pieces hold
less padding, which the memory part of the network (the mixer) still calculates, but each
piece has a fixed cost. The result of the step is the same, only the time and the GPU memory
differ. The games are played with the checkpoint, so their lengths are the real ones.

With ``--queue gpu`` a clearml-agent does it, and the checkpoint is named v<version>@<step>:

    uv run --extra clearml python scripts/bench_learner.py v0.136.0@120000 --queue gpu
"""

from __future__ import annotations

import argparse
import os
import time

import numpy as np

LIMITS = [0, 3000, 2000, 1500, 1000, 700, 400]


def bench(checkpoint: str, limits: list[int], games: int, amp: bool) -> list[dict]:
    os.environ.setdefault("CUDA_HOME", "/nonexistent")  # the xlstm package asks for it
    import torch

    from deepnash_rbc.config import Config, NetworkConfig, RNaDConfig, apply_variant
    from deepnash_rbc.play_session import load_net
    from deepnash_rbc.rnad.trainer import RNaDLearner
    from deepnash_rbc.selfplay import collect

    device = torch.device("cuda")
    net, enc = load_net(checkpoint, device)
    if not net.is_temporal:
        raise SystemExit("a ResNet has no padding, so the limit does not matter")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = apply_variant(Config(encoding=enc, network=NetworkConfig(**saved["net_cfg"]),
                               rnad=RNaDConfig(q_critic=True, q_correction=1.0, amp=amp)))
    torch.manual_seed(0)
    trajs = collect(net, device, cfg, games)
    rng = np.random.default_rng(0)
    batches = [[trajs[i] for i in rng.choice(len(trajs), cfg.train.batch_trajectories)]
               for _ in range(12)]
    rows = []
    for limit in limits:
        cfg.train.max_batch_frames = limit
        net, _ = load_net(checkpoint, device)
        learner, times, parts = RNaDLearner(cfg, net, device), [], []
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            for batch in batches[:3] + batches:  # the first three only warm up
                torch.cuda.synchronize()
                start = time.perf_counter()
                col = learner.collate(batch)
                parts.append(len(learner._split_for_budget(col)))
                learner.update_collated(col)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - start)
        except torch.cuda.OutOfMemoryError:
            print(f"limit {limit}: out of memory", flush=True)
            continue
        rows.append({"limit": limit, "ms": round(1e3 * float(np.mean(times[3:])), 1),
                     "pieces": round(float(np.mean(parts[3:])), 1),
                     "peak GB": round(torch.cuda.max_memory_allocated() / 1e9, 2)})
        print(rows[-1], flush=True)
        del learner, net
    return rows


def execute(task) -> None:
    from deepnash_rbc import clearml_store as store

    p = task.get_parameters_as_dict()["bench"]
    version, step = store.resolve_source(p["checkpoint"])
    vdir = store.fetch_version(version, store.run_dir() / "checkpoints", [step])
    rows = bench(str(vdir / f"deepnash_async_v{version}_{step}.pt"),
                 [int(x) for x in p["limits"].split()], int(p["games"]), amp=True)
    task.upload_artifact("results", rows, wait_on_upload=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", nargs="?", help="a file, or v<version>@<step> with --queue")
    ap.add_argument("--limits", type=int, nargs="+", default=LIMITS)
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--no-amp", action="store_true", help="needed on older GPUs")
    ap.add_argument("--queue", help="queue it on ClearML instead of running it here")
    ap.add_argument("--allow-dirty", action="store_true")
    args = ap.parse_args()

    if args.checkpoint and not args.queue:
        bench(args.checkpoint, args.limits, args.games, not args.no_amp)
        return
    from deepnash_rbc import clearml_queue as Q
    from deepnash_rbc import tracking

    if args.checkpoint:
        tid = Q.create_and_enqueue(
            f"{tracking.base_project()}/fow/bench", f"learner step {args.checkpoint}",
            "scripts/bench_learner.py",
            {"bench": Q.str_params({"checkpoint": args.checkpoint, "games": args.games,
                                    "limits": " ".join(map(str, args.limits))})},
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
