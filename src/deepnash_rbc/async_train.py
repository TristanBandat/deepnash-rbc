"""Persistent async actor/learner training (IMPALA / DeepNash topology).

Workers are spawned ONCE and run continuously: each holds a copy of the
network, plays self-play games, and pushes finished trajectories into a shared
queue. When that is full, they pause. The GPU learner pulls from the queue into its
replay buffer and trains without interruption, periodically broadcasting fresh weights
back to the actors.

This decouples self-play (parallel across many processes) from the learner. The actors necessarily play with slightly stale
weights -- that off-policy lag is exactly what v-trace's importance correction is
for, so it is principled here rather than a hack.

Why this and not `selfplay.parallel_self_play`: that helper rebuilds its process
pool every iteration (spawn + torch re-import each time), which dominates cost at
this scale. Here the pool is persistent and the learner never blocks on it.

Two knobs set the actor topology, and they are not interchangeable:
  * ``async_actors`` -- processes, i.e. how many cores go to self-play.
  * ``actor_games``  -- concurrent games *inside* each process. Above 1 the
    process interleaves that many games on threads and serves them from a single
    batched forward (``infer.InferenceBatcher``). Total concurrent games is the product.
With ``actor_device = "cuda"`` that forward runs on the learner's GPU. A few processes with
many games each then play several times as much as one process per core.
Weights reach every actor through one shared slab (``weights.WeightBus``) rather
than one pickle per actor, so broadcast cost no longer grows with actor count.

Counters note: in async mode `total_iters`, `eval_every`, and `checkpoint_every`
count LEARNER STEPS (not outer iterations).

Run:  uv run deepnash-train-async   (or: python -m deepnash_rbc.async_train)
"""

from __future__ import annotations

import math
import os
import queue
import sys
import threading
import time
from collections import deque
from dataclasses import asdict
from typing import Dict, List, Optional

import torch
import torch.multiprocessing as mp
from tqdm import tqdm

from .checkpoints import (
    checkpoint_path,
    ensure_version_config,
    find_latest_checkpoint,
    metrics_path,
    version_dir,
)
from .cli import config_from_args
from .config import Config, apply_variant
from .eval import evaluate
from .infer import InferenceBatcher, play_games_forever, resolve_batch_size
from .metrics import GameStats, MetricsLogger, resume_metrics
from .network import make_net
from .replay import ReplayBuffer
from .rnad.trainer import CollatedBatch, RNaDLearner
from .schedule import wait_until_allowed
from .fow.play import load_openings
from .selfplay import play_one_game
from . import tracking
from .train import resolve_device
from .weights import WeightBus

GAME_STATS_EVERY = 100  # learner steps between game statistics in the metrics


# -- checkpoint resume -------------------------------------------------------
def load_resume(
    path: str, learner: RNaDLearner, device: torch.device
) -> tuple[int, int]:
    """Restore a learner from a checkpoint, tolerating older (net+step only)
    formats. Returns ``(step, games_seen)`` to resume the loop counters from
    (games_seen is 0 for older checkpoints that didn't record it)."""
    ck = torch.load(path, map_location=device)
    learner.net.load_state_dict(ck["net"])
    step = int(ck.get("step", ck.get("iter", 0)))
    learner.steps = step

    if "opt" in ck:
        learner.opt.load_state_dict(ck["opt"])
    else:
        print("[resume] checkpoint has no optimizer state; Adam moments reset")
    if "reg_net" in ck:
        learner.reg_net.load_state_dict(ck["reg_net"])
    else:
        learner.reg_net.load_state_dict(learner.net.state_dict())
        print("[resume] checkpoint has no pi_reg; seeding it from the resumed net")
    learner.reg_net.eval()
    if learner.critic is not None:
        saved = ck.get("critic")
        shapes = {k: v.shape for k, v in learner.critic.state_dict().items()}
        if saved is not None and shapes == {k: v.shape for k, v in saved.items()}:
            learner.critic.load_state_dict(saved)
            learner.critic_opt.load_state_dict(ck["critic_opt"])
        else:
            learner.start_critic()
            print("[resume] checkpoint has no critic "
                  + ("" if saved is None else "of this shape (rnad.critic_truth changed?)")
                  + "; starting it from the resumed net")
    learner.iteration = int(
        ck.get("iteration", step // max(1, learner.cfg.rnad.iteration_steps))
    )
    return step, int(ck.get("games_seen", 0))


# -- actor process -----------------------------------------------------------
def deliver(traj_q, traj, should_stop) -> None:
    """Hand a game to the learner. If the learner has enough waiting, so does this game:
    playing on would only take time on the CPU or GPU that the learner needs."""
    while not should_stop():
        try:
            traj_q.put(traj, timeout=1.0)
            return
        except queue.Full:
            pass


def actor_loop(actor_id, bus: WeightBus, cfg: Config, traj_q, stop_event,
               pause_event):
    torch.set_num_threads(1)  # one thread per actor: avoid oversubscription
    device = torch.device(cfg.train.actor_device)
    limit_gpu_memory(cfg, device, ACTORS_SHARE / max(1, cfg.train.async_actors))
    net = make_net(cfg.encoding, cfg.network).to(device)
    bus.wait_for_weights(net)
    net.eval()

    if cfg.train.actor_games > 1 or device.type != "cpu":
        _batched_actor_loop(net, device, cfg, traj_q, stop_event, pause_event, bus)
        return

    def should_stop() -> bool:
        return stop_event.is_set() or pause_event.is_set()

    while not stop_event.is_set():
        # paused during an idle window: stop self-play so the rig stays quiet
        if pause_event.is_set():
            time.sleep(1.0)
            continue
        bus.load_into(net)
        for traj in play_one_game(net, device, cfg):
            deliver(traj_q, traj, should_stop)


def _batched_actor_loop(net, device, cfg: Config, traj_q, stop_event, pause_event,
                        bus: WeightBus) -> None:
    """``actor_games > 1``: interleave several games behind one batched forward.

    The game threads never touch the net directly -- only the batcher thread
    does -- so weights are refreshed there, between batches, where no forward is
    in flight. A game therefore still sees one consistent set of weights per
    decision, exactly as in the one-game loop.
    """
    n_games = max(1, cfg.train.actor_games)

    def should_stop() -> bool:
        return stop_event.is_set() or pause_event.is_set()

    def before_batch() -> None:
        # If the learner has enough games waiting, all games of this process pause here
        # together. Those that finish would wait anyway (see deliver), and the others would
        # go on in ever smaller batches, which take the learner's GPU far more time.
        if traj_q.full():
            while _still_full(traj_q, cfg.train.traj_queue_size) and not should_stop():
                time.sleep(0.01)
        bus.load_into(net)

    batcher = InferenceBatcher(
        net, device,
        max_batch=resolve_batch_size(cfg),
        max_wait_s=cfg.train.actor_batch_wait_ms / 1000.0,
        on_batch=before_batch,
    )

    try:
        while not stop_event.is_set():
            # paused during an idle window: stop self-play so the rig stays quiet
            if pause_event.is_set():
                time.sleep(1.0)
                continue
            play_games_forever(batcher, cfg, n_games,
                               lambda traj: deliver(traj_q, traj, should_stop), should_stop)
    finally:
        batcher.stop()


def _still_full(traj_q, size: int) -> bool:
    """Whether more than half of a queue that was full is left."""
    try:
        return traj_q.qsize() > size // 2
    except NotImplementedError:  # macOS cannot count
        return traj_q.full()


# -- receiving games (learner-side thread) -------------------------------------
class GameInbox:
    """Takes the games off the actors' queue all the time, on a thread of its own.

    The pipe behind the queue holds 64 KB, about one game, and the next one only gets in
    after the last has been read. A learner that looks into the queue once per step finds a
    few games however many are waiting, so with many or fast actors these would spend most of
    their time waiting for room. At most ``limit`` games wait here; then the queue fills up
    and the actors wait. Like for the queue itself, 0 or less means no limit."""

    def __init__(self, traj_q, limit: int):
        self._queue = traj_q
        self._limit = limit if limit > 0 else float("inf")
        self._games: deque = deque()
        self._error: Optional[BaseException] = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="game-inbox", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        try:
            while not self._stop.is_set():
                if len(self._games) >= self._limit:
                    time.sleep(0.005)
                    continue
                try:
                    self._games.append(self._queue.get(timeout=0.2))
                except queue.Empty:
                    pass
        except BaseException as e:  # noqa: BLE001 -- raised again in take()
            self._error = e

    def take(self, most: int) -> List:
        """The games that have arrived, oldest first, at most ``most`` of them."""
        if self._error is not None:
            raise RuntimeError("receiving games failed") from self._error
        return [self._games.popleft() for _ in range(min(most, len(self._games)))]

    def __len__(self) -> int:
        return len(self._games)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3)


# -- batch prefetch (learner-side thread) --------------------------------------
class BatchPrefetcher:
    """Stages the CPU half of the next learner step(s) on a background thread.

    Sampling from the buffer and collating (flatten + pin_memory of the
    deduplicated observations, see replay.py) used to sit on the learner's
    critical path, idling the GPU. The thread overlaps them with the current
    GPU step; the queue holds at most ``depth`` collated batches, so a batch is
    sampled at most ``depth`` steps before it is consumed -- negligible
    staleness next to the buffer's reuse window.
    """

    def __init__(self, learner: RNaDLearner, buffer: ReplayBuffer,
                 batch_size: int, min_fill: int, depth: int, pool: int = 1):
        self._learner = learner
        self._buffer = buffer
        self._batch_size = batch_size
        self._pool = pool
        self._min_fill = min_fill
        self._q: "queue.Queue[CollatedBatch]" = queue.Queue(maxsize=depth)
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._loop, name="batch-prefetch", daemon=True
        )
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            if len(self._buffer) < self._min_fill:
                time.sleep(0.05)  # warmup: don't collate tiny early batches
                continue
            col = self._learner.collate(
                self._buffer.sample(self._batch_size, self._pool)
            )
            while not self._stop.is_set():
                try:
                    self._q.put(col, timeout=0.5)
                    break
                except queue.Full:
                    continue

    def get(self, timeout: float) -> Optional[CollatedBatch]:
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3)


# -- learner (main process) --------------------------------------------------
def check_losses(stats: Dict) -> None:
    """Stop a run whose training broke down. Without this it goes on to its last step."""
    bad = {k: v for k, v in stats.items() if isinstance(v, float) and not math.isfinite(v)}
    if bad:
        raise FloatingPointError(f"training broke down at step {stats['steps']}: {bad}")


def check_weights(nets: Dict[str, Optional[torch.nn.Module]], step: int) -> None:
    """Never save a checkpoint with invalid numbers: the last good one is worth more."""
    for name, module in nets.items():
        for key, x in (module.state_dict() if module is not None else {}).items():
            if x.is_floating_point() and not bool(torch.isfinite(x).all()):
                raise FloatingPointError(f"invalid numbers in {name}.{key} at step {step}")


# Of the GPU memory, if self-play runs on the learner's GPU. The rest is for what CUDA itself
# needs in every process.
LEARNER_SHARE, ACTORS_SHARE = 0.5, 0.4


def limit_gpu_memory(cfg: Config, device: torch.device, share: float) -> None:
    """Give this process at most ``share`` of the GPU, if learner and self-play are both on it.
    PyTorch keeps memory it no longer uses, so without limits the GPU fills up until one of
    the processes fails. At its limit a process first reuses that memory, and then works in
    smaller parts (RNaDLearner.update, InferenceBatcher)."""
    if device.type == "cuda" and cfg.train.actor_device.startswith("cuda"):
        torch.cuda.set_per_process_memory_fraction(share, device.index or 0)


def run_async(cfg: Config | None = None) -> None:
    cfg = apply_variant(cfg or Config())
    if cfg.train.fow_opening_file:
        load_openings(cfg.train.fow_opening_file)  # a bad file fails here, not in the actors
    torch.manual_seed(cfg.train.seed)
    device = resolve_device(cfg.train.device)
    limit_gpu_memory(cfg, device, LEARNER_SHARE)
    ctx = mp.get_context("spawn")

    net = make_net(cfg.encoding, cfg.network).to(device)
    learner = RNaDLearner(cfg, net, device)
    buffer = ReplayBuffer(cfg.train.buffer_capacity)
    os.makedirs(version_dir(cfg.train.checkpoint_dir), exist_ok=True)
    cfg_path = ensure_version_config(cfg.train.checkpoint_dir, cfg)
    print(f"[async] version config: {cfg_path}")

    metrics_file = cfg.train.metrics_path or metrics_path(cfg.train.checkpoint_dir)

    # resume before snapshotting init weights so actors start from the resumed net
    start_step = 0
    start_games_seen = 0
    resume_wall = 0.0
    if cfg.train.resume:
        path = cfg.train.resume
        if path == "auto":
            path = find_latest_checkpoint(cfg.train.checkpoint_dir)
            if path is None:
                raise RuntimeError(
                    "--resume: no deepnash_async_v*_*.pt found in "
                    f"{cfg.train.checkpoint_dir} for the current version"
                )
        start_step, start_games_seen = load_resume(path, learner, device)
        # Continue the metrics log from this checkpoint: read its wall_s and drop
        # any entries logged after it (the previous run may have run on past it).
        resume_wall = resume_metrics(metrics_file, start_step)
        print(
            f"[async] resumed from {path} at step {start_step} "
            f"(wall_s={resume_wall:.1f})"
        )

    tracker = tracking.start_training(cfg)
    metrics = MetricsLogger(metrics_file, resume_wall_s=resume_wall, tracker=tracker)

    n_actors = max(1, cfg.train.async_actors)
    n_games = max(1, cfg.train.actor_games)
    traj_q = ctx.Queue(maxsize=cfg.train.traj_queue_size)
    stop_event = ctx.Event()
    pause_event = ctx.Event()  # set during idle windows to halt self-play

    # one shared weight slab for every actor (cost independent of actor count);
    # published before the actors start so they never run on random init weights
    bus = WeightBus.create(net, ctx)
    bus.publish(net)

    procs: List[mp.Process] = []
    for i in range(n_actors):
        p = ctx.Process(target=actor_loop,
                        args=(i, bus, cfg, traj_q, stop_event, pause_event),
                        daemon=True)
        p.start()
        procs.append(p)

    inbox = GameInbox(traj_q, cfg.train.traj_queue_size)

    def _broadcast():
        bus.publish(net)

    def _save_checkpoint(note: str = ""):
        check_weights({"net": net, "reg_net": learner.reg_net, "critic": learner.critic}, step)
        path = checkpoint_path(cfg.train.checkpoint_dir, step, prefix="deepnash_async")
        torch.save({"net": net.state_dict(), "step": step,
                    "opt": learner.opt.state_dict(),
                    "reg_net": learner.reg_net.state_dict(),
                    "iteration": learner.iteration,
                    "games_seen": games_seen,
                    **({} if learner.critic is None else {
                        "critic": learner.critic.state_dict(),
                        "critic_opt": learner.critic_opt.state_dict()}),
                    "net_cfg": asdict(cfg.network), "enc_cfg": asdict(cfg.encoding)}, path)
        tqdm.write(f"[async] saved {path}{note}")
        tracker.register_checkpoint(path, step)

    def _on_idle():
        # pause actors, then checkpoint so a long idle is crash-safe
        pause_event.set()
        if step > 0:
            _save_checkpoint(" (pre-idle)")
        pbar.set_postfix_str("idle")

    def _on_resume():
        pause_event.clear()
        _broadcast()  # actors held stale weights while paused

    prefetcher = (
        BatchPrefetcher(learner, buffer, cfg.train.batch_trajectories,
                        cfg.train.min_buffer_to_train, cfg.train.prefetch_depth,
                        cfg.train.length_bucket_pool)
        if cfg.train.prefetch_depth > 0 else None
    )

    n_params = sum(p.numel() for p in net.parameters())
    print(f"[async] device={device} actors={n_actors}x{n_games} games "
          f"(batch<={resolve_batch_size(cfg) if n_games > 1 else 1}) "
          f"params={n_params:,} prefetch_depth={cfg.train.prefetch_depth}")

    step = start_step
    last: Dict = {}
    last_log = 0.0
    games_seen = start_games_seen  # cumulative across resumes (see checkpoint save)
    game_stats = GameStats(fixed_opponent=bool(cfg.train.fow_opponent))
    warmup_start = time.time()
    # Sticky bottom progress bar; all in-loop logging goes through tqdm.write so it
    # scrolls above the bar instead of mangling it. Disabled off a TTY (redirected
    # logs) or via --no-progress.
    pbar = tqdm(
        total=cfg.train.total_iters, initial=start_step, unit="step", desc="train",
        dynamic_ncols=True, smoothing=0.05,
        disable=not (cfg.train.progress and sys.stdout.isatty()),
    )
    exc: Optional[BaseException] = None
    try:
        while step < cfg.train.total_iters:
            # 0) idle outside the training window (pause actors, sleep the learner)
            if wait_until_allowed(
                cfg, log=tqdm.write, on_idle=_on_idle, on_resume=_on_resume
            ):
                warmup_start = time.time()  # reset deadlock timer after a long idle
                last_log = 0.0

            # 1) drain finished trajectories into the buffer
            games = inbox.take(cfg.train.drain_per_cycle)
            for traj in games:
                buffer.add(traj)
                game_stats.add(traj)
            drained = len(games)
            games_seen += drained

            # 2) warmup gate (with deadlock detection)
            if len(buffer) < cfg.train.min_buffer_to_train:
                alive = [p.is_alive() for p in procs]
                if not any(alive):
                    codes = [p.exitcode for p in procs]
                    raise RuntimeError(f"all actors died before warmup (exitcodes={codes})")
                if games_seen == 0 and time.time() - warmup_start > 120:
                    raise RuntimeError("no trajectories after 120s; actors may be stuck")
                time.sleep(0.05)
                continue

            # 3) one learner step (batch collated on the prefetch thread so the
            #    np.stack/pin_memory host work overlapped the previous GPU step)
            if prefetcher is not None:
                stats = learner.update_collated(prefetcher.get(timeout=1.0))
            else:
                stats = learner.update(
                    buffer.sample(cfg.train.batch_trajectories,
                                  cfg.train.length_bucket_pool)
                )
            if stats:
                last = stats
                step = last["steps"]
                check_losses(last)
                # game statistics every GAME_STATS_EVERY steps keep the JSONL small
                stats_of_games = game_stats.summary() if step % GAME_STATS_EVERY == 0 else {}
                metrics.log({"step": step, "type": "train", "drained": drained,
                             "games_seen": games_seen, "buffer": len(buffer), **last,
                             **stats_of_games})
                pbar.update(step - pbar.n)  # advance bar to the current step

            # 4) broadcast fresh weights to actors
            if step % cfg.train.weight_broadcast_every == 0:
                _broadcast()

            # 5) skill eval (pauses training briefly; runs on the learner net)
            if cfg.train.eval_every and step > 0 and step % cfg.train.eval_every == 0:
                skill = evaluate(net, device, cfg)
                metrics.log({"step": step, "type": "skill", **skill})
                wr = " ".join(f"{k}={v}" for k, v in skill.items()
                              if k.startswith("vs_") and not k.endswith(("_draw", "_plies", "_n")))
                tqdm.write(f"[eval step {step}] {wr}")

            # 6) checkpoint
            if step > 0 and step % cfg.train.checkpoint_every == 0:
                _save_checkpoint()

            if time.time() - last_log > 10:
                tqdm.write(f"[async step {step}] buffer={len(buffer)} "
                           f"waiting={len(inbox)} games_seen={games_seen} {last}")
                pbar.set_postfix(buf=len(buffer), q=len(inbox),
                                 games=games_seen, loss=round(last.get("loss", 0.0), 3))
                last_log = time.time()
    except BaseException as e:
        exc = e
        raise
    finally:
        pbar.close()
        if prefetcher is not None:
            prefetcher.stop()
        inbox.stop()
        stop_event.set()
        # terminate actors directly (they may be mid-game and not checking the
        # event); they are stateless self-play workers so this is safe.
        for p in procs:
            p.terminate()
        # avoid feeder-thread join deadlocks on the queue
        try:
            traj_q.cancel_join_thread()
        except Exception:
            pass
        for p in procs:
            p.join(timeout=3)
        tracker.close(exc)
        print("[async] stopped")


def main(cfg: Config | None = None) -> None:
    run_async(cfg or config_from_args(prog="deepnash-train-async"))


if __name__ == "__main__":
    main()
