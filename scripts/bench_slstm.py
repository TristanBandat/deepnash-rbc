#!/usr/bin/env python
"""Benchmark the ways to run an sLSTM block on a GPU, for speed and accuracy.

    uv run python scripts/bench_slstm.py                 # vanilla and our kernels
    uv run python scripts/bench_slstm.py --official      # and the xlstm package's

``vanilla`` is the package's PyTorch loop, ``ours`` is ``deepnash_rbc.slstm_cuda``,
``official`` the package's CUDA backend in bf16 (its default) and float32. The
official one is compiled here and needs ``g++``; ``nvcc`` is installed into the
running environment as a Python package, so use ``--official`` only in an
environment that may change (the container of a clearml-agent task).

Two measurements: the cell alone (time of forward and backward, and the distance of
outputs and gradients from the vanilla loop in float64), and whole learner steps on
Fog of War games with the settings of the queued sweeps.

As a ClearML task it reads ``bench/official`` and uploads the results.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def install_toolkit() -> None:
    """Point CUDA_HOME at a toolkit assembled from NVIDIA's Python packages. Has to
    run before torch.utils.cpp_extension is imported, which reads CUDA_HOME once."""
    if not shutil.which("g++"):
        sys.exit("--official needs g++")
    version = importlib.metadata.version("cuda-toolkit")
    uv = os.environ.get("UV") or "uv"  # uv run names itself; an agent's is not on PATH
    subprocess.run([uv, "pip", "install", "--python", sys.executable,
                    f"cuda-toolkit[nvcc]=={version}"], check=True)
    root = Path(importlib.util.find_spec("nvidia").submodule_search_locations[0])
    nvcc = next(root.glob("*/bin/nvcc"))
    src = nvcc.parent.parent
    home = Path(tempfile.mkdtemp(prefix="cuda_home_"))
    for entry in src.iterdir():
        if entry.name not in ("lib", "lib64"):
            (home / entry.name).symlink_to(entry)
    (home / "lib").mkdir()
    for lib in (src / "lib").iterdir():
        (home / "lib" / lib.name).symlink_to(lib)
        plain = home / "lib" / (lib.name.split(".so")[0] + ".so")  # what -l looks for
        if ".so." in lib.name and not plain.exists():
            plain.symlink_to(lib)
    (home / "lib64").symlink_to(home / "lib")
    os.environ["CUDA_HOME"] = str(home)
    os.environ["PATH"] = f"{home / 'bin'}:{os.environ['PATH']}"
    print(subprocess.run([str(home / "bin" / "nvcc"), "--version"], check=True,
                         capture_output=True, text=True).stdout.strip().splitlines()[-1])


def allow_old_gpu() -> None:
    """The package builds for compute capability 8.0; build for this GPU if older."""
    import torch
    from xlstm.blocks.slstm.src import cuda_init

    major, minor = torch.cuda.get_device_capability()
    if major >= 8:
        return
    load, cap = cuda_init._load, f"{major}{minor}"

    def patched(*args, **kw):
        kw["extra_cuda_cflags"] = [f.replace("_80", f"_{cap}") for f in kw["extra_cuda_cflags"]]
        return load(*args, **kw)

    cuda_init._load = patched


def official_cell(cell, dtype: str):
    """The package's CUDA cell with the weights of a vanilla ``cell``."""
    import torch
    from xlstm.blocks.slstm.cell import sLSTMCell_cuda, sLSTMCellConfig

    c = cell.config
    out = sLSTMCell_cuda(sLSTMCellConfig(
        hidden_size=c.hidden_size, num_heads=c.num_heads, backend="cuda", dtype=dtype,
        _block_idx=c._block_idx, _num_blocks=c._num_blocks))
    with torch.no_grad():
        out._recurrent_kernel_.data = out._recurrent_kernel_ext2int(
            cell._recurrent_kernel_int2ext(cell._recurrent_kernel_)).contiguous().clone()
        out._bias_.data = out._bias_ext2int(
            cell._bias_int2ext(cell._bias_)).contiguous().clone()
    return out.to(cell._bias_.device)


def convert(model, impl: str) -> None:
    """Switch every sLSTM cell in a vanilla ``model`` to ``impl``."""
    from deepnash_rbc.slstm_cuda import use_cuda_kernels

    if impl == "ours":
        use_cuda_kernels(model)
    elif impl.startswith("official"):
        dtype = {"official-bf16": "bfloat16", "official-fp32": "float32"}[impl]
        for module in list(model.modules()):
            if hasattr(module, "slstm_cell"):
                module.slstm_cell = official_cell(module.slstm_cell, dtype)


def timed(fn, reps: int) -> float:
    """Median milliseconds of ``fn`` after two warm-up calls."""
    import torch

    times = []
    for _ in range(reps + 2):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    return sorted(times[2:])[reps // 2]


def bench_cell(impls: list[str]) -> list[dict]:
    import torch
    from xlstm.blocks.slstm.cell import sLSTMCell_vanilla, sLSTMCellConfig

    from deepnash_rbc.network import _install_slstm_nosync_patch

    _install_slstm_nosync_patch()
    rows = []
    for label, t, b, k, h in (("flat 256", 200, 32, 4, 256), ("square 64", 90, 2048, 4, 64)):
        torch.manual_seed(0)
        base = torch.nn.ModuleDict({"slstm_cell": sLSTMCell_vanilla(sLSTMCellConfig(
            hidden_size=h, num_heads=k, backend="vanilla", _block_idx=1, _num_blocks=4))})
        cell = base["slstm_cell"]
        with torch.no_grad():  # the recurrent weights start at zero; make them matter
            cell._recurrent_kernel_.normal_(0, 0.5 / (h // k) ** 0.5)
        x = torch.randn(b, t, 4 * h)

        def run(cell, x):
            x = x.detach().requires_grad_()
            cell.zero_grad()
            y, _ = cell(x)
            (y.float() if x.dtype == torch.float32 else y).square().sum().backward()
            return (y, x.grad, cell._recurrent_kernel_int2ext(cell._recurrent_kernel_.grad),
                    cell._bias_int2ext(cell._bias_.grad))

        import copy
        few = min(b, 32)  # the float64 reference runs on the CPU
        want = [v.detach() for v in run(copy.deepcopy(cell).double(), x[:few].double())]
        for impl in impls:
            holder = copy.deepcopy(base).cuda()
            if impl.startswith("official"):
                holder["slstm_cell"] = official_cell(
                    holder["slstm_cell"], "bfloat16" if impl.endswith("bf16") else "float32")
            else:
                convert(holder, impl)
            c = holder["slstm_cell"]
            got = [v.detach().double().cpu() for v in run(c, x[:few].cuda())]
            err = {n: float((g - w).norm() / w.norm())
                   for n, g, w in zip(("y", "grad x", "grad R", "grad bias"), got, want)}
            gx = x.cuda()
            torch.cuda.reset_peak_memory_stats()
            ms = timed(lambda: run(c, gx), 5)
            rows.append({"test": f"cell {label}", "impl": impl, "ms": round(ms, 2),
                         "peak GB": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                         **{f"err {n}": float(f"{e:.1e}") for n, e in err.items()}})
            print(rows[-1], flush=True)
            del holder, c, got, gx
            torch.cuda.empty_cache()
    return rows


def bench_learner(impls: list[str], games: int, copies: int, amp: bool) -> list[dict]:
    import torch

    from deepnash_rbc.config import (Config, EncodingConfig, NetworkConfig, TrainConfig,
                                     apply_variant)
    from deepnash_rbc.network import make_net
    from deepnash_rbc.rnad.trainer import RNaDLearner
    from deepnash_rbc.selfplay import collect

    device, rows = torch.device("cuda"), []
    for label, net_args, budget in (
        ("mixed flat 256x4", dict(token="flatten", mixer_dim=256, mixer_layers=4,
                                  xlstm_slstm_at=(1, 3)), 0),
        ("mixed square 64", dict(token="square", xlstm_slstm_at=(1,)), 6000),
        ("sLSTM flat 256x4", dict(token="flatten", mixer_dim=256, mixer_layers=4,
                                  xlstm_slstm_at=(0, 1, 2, 3)), 0),
    ):
        cfg = apply_variant(Config(
            encoding=EncodingConfig(history=1, variant="fow"),
            network=NetworkConfig(arch="xlstm", xlstm_step="recurrent", **net_args),
            train=TrainConfig(device="cuda", fow_max_turns=100, max_batch_frames=budget)))
        cfg.rnad.amp = amp
        torch.manual_seed(0)
        start = make_net(cfg.encoding, cfg.network).to(device)
        trajs = collect(start, device, cfg, games) * copies
        frames = max(len(t) for t in trajs) * len(trajs)
        for impl in impls:
            net = make_net(cfg.encoding, cfg.network).to(device)
            net.load_state_dict(start.state_dict())
            convert(net, impl)
            learner = RNaDLearner(cfg, net, device)
            torch.cuda.reset_peak_memory_stats()
            losses = []
            ms = timed(lambda: losses.append(float(learner.update(trajs)["loss"])), 5)
            rows.append({"test": f"learner {label}", "impl": impl, "ms": round(ms, 1),
                         "peak GB": round(torch.cuda.max_memory_allocated() / 1e9, 2),
                         "frames": frames, "losses": [round(x, 4) for x in losses[:3]]})
            print(rows[-1], flush=True)
            del learner, net
            torch.cuda.empty_cache()
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--official", action="store_true")
    ap.add_argument("--games", type=int, default=4, help="self-play games to train on")
    ap.add_argument("--copies", type=int, default=4, help="times each game is in the batch")
    ap.add_argument("--no-amp", action="store_true")
    args = ap.parse_args()

    task = None
    try:
        from clearml import Task
    except ImportError:
        Task = None
    if Task is not None and not Task.running_locally():
        task = Task.init(auto_connect_arg_parser=False, auto_connect_frameworks=False)
        params = task.get_parameters_as_dict().get("bench", {})
        args.official = str(params.get("official", "")).lower() == "true"
    if args.official:
        install_toolkit()
    os.environ.setdefault("CUDA_HOME", "/nonexistent/xlstm-vanilla-backend-no-cuda")

    import torch

    impls = ["vanilla", "ours"]
    if args.official:
        allow_old_gpu()
        impls += ["official-bf16", "official-fp32"]
    print(torch.cuda.get_device_name(), "torch", torch.__version__, flush=True)
    rows = bench_cell(impls) + bench_learner(impls, args.games, args.copies, not args.no_amp)
    print("RESULTS " + json.dumps(rows))
    if task:
        task.upload_artifact("results", rows, wait_on_upload=True)
        task.close()


if __name__ == "__main__":
    main()
