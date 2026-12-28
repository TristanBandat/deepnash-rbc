#!/usr/bin/env python
"""Where does the push towards taking a free piece get lost? A diagnosis, not a training run.

Continues a Fog of War checkpoint in the normal training loop (async_train.run_async, same
settings, its own self-play) and watches held-out games of the same self-play:

  * after every learner step: score gap (captures of a free piece minus the other legal
    moves) and log probability of taking it, and the same for taking the king;
  * every ``--every`` steps: which part of the update moved them. The gradient is split into
    the policy loss on decisions with a free piece / with a king to take / all others, and the
    value loss. A part's effect is ``-lr * clip * <h, g / (sqrt(v) + eps)>``, with ``h`` the
    gradient of the watched number and ``v`` Adam's second moment: what the part does once its
    momentum has played out. What the steps really did minus their linear effect is the
    curvature (large noisy steps), and BatchNorm's running statistics are listed on their own.

At the end the network is trained with labels on free captures, to see if it can learn them.

    uv run --extra clearml python scripts/clearml_trace.py --queue gpu --allow-dirty v0.66.0@80000
    uv run python scripts/clearml_trace.py --local --steps 40 v0.66.0@80000

It has no version, saves no checkpoint and queues no games. The rows go to the artifact
``trace`` (one JSON object per step) and the summary to the log.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent

from deepnash_rbc import async_train as A  # noqa: E402
from deepnash_rbc import clearml_queue as Q  # noqa: E402
from deepnash_rbc import tracking  # noqa: E402
from deepnash_rbc.replay import ReplayBuffer  # noqa: E402
from deepnash_rbc.rnad.trainer import RNaDLearner  # noqa: E402

SCRIPT = "scripts/clearml_trace.py"
DEFAULTS = {"steps": 4000, "every": 10, "holdout": 320, "fill": 4000, "learn_s": 240,
            "frames": 0}
WATCH = ("free_gap", "free_logp", "king_gap", "king_logp")
PARTS = ("free", "king", "other", "value", "free_nolimit", "other_nolimit", "policy_nopenalty")


# ------------------------------------------------------------------- actors
def label(game, trajectories) -> None:
    """Per decision: the action indices that take a free (undefended) piece worth 3 or more,
    and those that take the king. Read from the true board, as in runs/math_check/gen.py."""
    from deepnash_rbc.encoding.moves import build_move_index
    from deepnash_rbc.fow.rules import legal_moves

    gid = random.getrandbits(48)
    for traj in trajectories:
        color = bool(traj.white)
        free, king = [], []
        for i in game.turns(color)[traj.context:]:
            board = game.truth_board_before_move(i)
            index = build_move_index(legal_moves(board))
            k = [a for a, m in index.items() if board.piece_type_at(m.to_square) == 6]
            f = [] if k else [
                a for a, m in index.items()
                if board.piece_type_at(m.to_square) in (2, 3, 4, 5)
                and not board.attackers(not color, m.to_square)]
            free.append(f)
            king.append(k)
        assert len(free) == len(traj)
        traj.free, traj.king, traj.game = free, king, gid


def traced_actor(*args):
    """async_train.actor_loop, with labelled trajectories."""
    from deepnash_rbc import selfplay

    play, one, last = selfplay.play_fow_game, A.play_one_game, {}

    def play_and_keep(*a, **k):
        last["game"] = play(*a, **k)
        return last["game"]

    def one_labelled(*a, **k):
        last.clear()
        out = one(*a, **k)
        if out:
            label(last["game"], out)
        return out

    selfplay.play_fow_game, A.play_one_game = play_and_keep, one_labelled
    ACTOR(*args)


ACTOR = A.actor_loop


class HoldoutBuffer(ReplayBuffer):
    """Keeps whole games back for the measurement; they are never trained on."""

    size, held, current = 0, [], None

    def __init__(self, capacity):
        super().__init__(capacity)
        self.seen = 0
        HoldoutBuffer.held, HoldoutBuffer.current = [], self

    def add(self, traj):
        self.seen += 1
        if traj.game % 8 == 0:
            # the first games to finish are the short ones, so skip them
            if self.seen > 500 and len(self.held) < self.size and len(traj) <= 150:
                self.held.append(traj)
            return
        super().add(traj)


# ------------------------------------------------------------------ learner
class Probe:
    """Fixed positions on the device, in chunks, and the watched numbers on them."""

    def __init__(self, learner, trajs, frames):
        self.net, self.chunks, self.n = learner.net, [], [0, 0]
        trajs = sorted((t for t in trajs if any(t.free) or any(t.king)),
                       key=lambda t: t.context + len(t))
        i = 0
        while i < len(trajs):
            j = i + 1
            while j < len(trajs) and (trajs[j].context + len(trajs[j])) * (j - i + 1) <= frames:
                j += 1
            self._add(learner, trajs[i:j])
            i = j

    def _add(self, learner, ts):
        col = learner.collate(ts)
        free, king = ([x for t in ts for x in getattr(t, k)] for k in ("free", "king"))
        keep = [i for i in range(len(col.legals))
                if 0 < len(free[i] or king[i]) < len(col.legals[i])]
        if not keep:
            return
        dev = learner.device
        legal = torch.zeros((len(keep), learner.cfg.network.move_actions), dtype=torch.bool)
        good = legal.clone()
        for r, i in enumerate(keep):
            legal[r, torch.as_tensor(col.legals[i])] = True
            good[r, torch.as_tensor(free[i] or king[i])] = True
        is_king = torch.tensor([bool(king[i]) for i in keep], device=dev)
        ix = torch.tensor(keep, device=dev)
        if learner.arch == "resnet":
            net_in = (learner._to_device(col)[0][ix],)
            pick = None
        else:
            seq, valid, (rows, cols), *_ = learner._to_device_seq(col)
            net_in, pick = (seq, valid), (rows[ix], cols[ix])
        self.chunks.append((net_in, pick, legal.to(dev), good.to(dev), is_king))
        self.n[0] += int((~is_king).sum())
        self.n[1] += int(is_king.sum())

    def _numbers(self, chunk):
        """The chunk's share of each watched mean, in float32 as the actors compute it."""
        net_in, pick, legal, good, is_king = chunk
        y = self.net(*net_in)[2].float()
        if pick is not None:
            y = y[pick]
        rest = legal & ~good
        gap = (y * good).sum(1) / good.sum(1) - (y * rest).sum(1) / rest.sum(1)
        low = torch.finfo(y.dtype).min
        logp = (y.masked_fill(~good, low).logsumexp(1) - y.masked_fill(~legal, low).logsumexp(1))
        nf, nk = max(self.n[0], 1), max(self.n[1], 1)
        return torch.stack([(gap * ~is_king).sum() / nf, (logp * ~is_king).sum() / nf,
                            (gap * is_king).sum() / nk, (logp * is_king).sum() / nk])

    def measure(self) -> np.ndarray:
        self.net.eval()
        with torch.no_grad():
            return sum(self._numbers(c).double() for c in self.chunks).cpu().numpy()

    def gradients(self, params) -> torch.Tensor:
        """[watched, parameters]"""
        self.net.eval()
        out = 0.0
        for c in self.chunks:
            v = self._numbers(c)
            out = out + torch.stack([flat_grad(v[i], params, i < len(v) - 1)
                                     for i in range(len(v))])
        return out


def flat_grad(loss, params, retain: bool) -> torch.Tensor:
    gs = torch.autograd.grad(loss, params, retain_graph=retain, allow_unused=True)
    return torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1).float()
                      for g, p in zip(gs, params)])


def flat(tensors) -> torch.Tensor:
    return torch.cat([t.detach().reshape(-1).float() for t in tensors])


def policy_terms(logits, logp, mask, taken, adv, beta) -> torch.Tensor:
    """rnad.neurd.all_actions_neurd_loss per decision, not summed."""
    rows = torch.arange(len(logits), device=logits.device)
    pi = logp.exp().detach()
    q = torch.zeros_like(pi)
    q[rows, taken] = adv
    a = q - (pi[rows, taken] * adv).unsqueeze(1)
    y = logits.detach()
    ok = ((y < beta) | (a < 0)) & ((y > -beta) | (a > 0))
    return -(ok * a * logits).masked_fill(~mask, 0.0).sum(1)


class TracedLearner(RNaDLearner):
    opts: dict = {}
    report = None

    def __init__(self, cfg, net, device, fast=None):
        super().__init__(cfg, net, device, fast)
        assert not self.piece_head and not cfg.rnad.neurd_center and self.fast
        self.rows, self.probe, self.split, self.col = [], None, None, None
        self.params = [p for p in self.net.parameters() if p.requires_grad]
        self.norms = [m for m in self.net.modules()
                      if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
        self.frames = self.opts["frames"] or (
            1500 if self.arch == "resnet" else max(500, cfg.train.max_batch_frames // 3))

    # -- the gradient in parts ----------------------------------------------
    def _accumulate(self, col, scale):
        self.col = col
        return super()._accumulate(col, scale)

    def _vtrace_fast(self, *a):
        out = super()._vtrace_fast(*a)
        if self.split is not None:
            eta, self.cfg.rnad.eta = self.cfg.rnad.eta, 0.0
            self.adv_nopenalty = super()._vtrace_fast(*a)[0]
            self.cfg.rnad.eta = eta
        return out

    def _losses_and_backward(self, value, vs, adv, taken, entropy, heads, scale, piece=None):
        if self.split is None:
            return super()._losses_and_backward(value, vs, adv, taken, entropy, heads, scale,
                                                piece)
        (sel, logits, mask, logp, acts), = heads  # Fog of War has the move head only
        free = [x for t in self.col.trajectories for x in t.free]
        king = [x for t in self.col.trajectories for x in t.king]
        kind = np.array([1 if king[i] else 2 if 0 < len(free[i]) < len(self.col.legals[i])
                         else 0 for i in sel.tolist()])
        n, beta = len(value), self.cfg.rnad.neurd_clip
        is_free, is_king = (torch.from_numpy(kind == k).to(self.device) for k in (2, 1))
        t = policy_terms(logits, logp, mask, acts, adv[sel], beta) / n
        u = policy_terms(logits, logp, mask, acts, adv[sel], 1e9) / n
        w = policy_terms(logits, logp, mask, acts, self.adv_nopenalty[sel], beta) / n
        other = ~is_free & ~is_king
        losses = [t[is_free].sum(), t[is_king].sum(), t[other].sum(),
                  self.cfg.rnad.value_coef * ((value - vs) ** 2).mean(),
                  u[is_free].sum(), u[other].sum(), w.sum()]
        self.split += scale * torch.stack([flat_grad(x, self.params, i < len(losses) - 1)
                                           for i, x in enumerate(losses)])
        # advantage of the played move where a free piece could be taken
        for i in np.flatnonzero(kind == 2):
            self.seen[int(acts[i]) in free[int(sel[i])]].append(float(adv[sel[i]]))
        return torch.zeros(4, device=self.device)

    def gradient_parts(self, col) -> torch.Tensor:
        self.net.train()
        momentum = [m.momentum for m in self.norms]
        for m in self.norms:
            m.momentum = 0.0  # this forward must not count twice in the running statistics
        self.split = torch.zeros((len(PARTS), sum(p.numel() for p in self.params)),
                                 device=self.device)
        self.seen = {True: [], False: []}
        total = sum(col.lengths)
        for sub in self._split_for_budget(col):
            self._accumulate(sub, sum(sub.lengths) / total)
        parts, self.split = self.split, None
        for m, x in zip(self.norms, momentum):
            m.momentum = x
        return parts

    # -- one step --------------------------------------------------------------
    def update_collated(self, col):
        if col is None:
            return {}
        if self.probe is None:
            held = HoldoutBuffer.held
            self.probe = Probe(self, held, self.frames)
            assert min(self.probe.n) > 0, 'no held-out positions: raise --fill or --holdout'
            self.first, self.t0 = self.steps, time.time()
            self.now = self.probe.measure()
            print(f"[trace] {len(held)} held-out trajectories, {self.probe.n[0]} positions with "
                  f"a free piece, {self.probe.n[1]} with a king; start "
                  f"{dict(zip(WATCH, self.now.round(4).tolist()))}", flush=True)
        k = self.steps - self.first
        row = {"step": self.steps + 1}
        detail = k % self.opts["every"] == 0
        if detail:
            parts = self.gradient_parts(col)
            h = self.probe.gradients(self.params)
            own = Probe(self, col.trajectories, self.frames)
            has_own = own.n[0] > 0
            own_h = own.gradients(self.params)[0] if has_own else None
            own_before = own.measure()[0] if has_own else None
            before = flat(self.params)
            buffers = [(m.running_mean.clone(), m.running_var.clone()) for m in self.norms]
        out = super().update_collated(col)
        new = self.probe.measure()
        row["value"] = new.tolist()
        row["delta"] = (new - self.now).tolist()
        self.now = new
        if detail:
            row.update(self.explain(parts, h, before, buffers, new, row["delta"]))
            if has_own:
                scale = self.scale
                row["own_n"] = own.n[0]
                row["own_delta"] = float(own.measure()[0] - own_before)
                row["own_effect"] = [float(scale @ (own_h * g)) for g in parts]
            row["adv_taken"], row["adv_not"] = ([sum(x), len(x)] for x in
                                                (self.seen[True], self.seen[False]))
        row["value_loss"], row["entropy"] = out["value_loss"], out["entropy"]
        self.rows.append(row)
        if (k + 1) % 200 == 0:
            r = (k + 1) / (time.time() - self.t0)
            print(f"[trace] {k + 1} steps, {r:.1f}/s, {dict(zip(WATCH, new.round(4).tolist()))}",
                  flush=True)
            if self.report:
                self.report(self.steps, dict(zip(WATCH, new)))
        if k + 1 == self.opts["steps"] and self.opts["learn_s"] > 0:
            self.learn()
        return out

    def explain(self, parts, h, before, buffers, new, delta) -> dict:
        clipped = flat(p.grad if p.grad is not None else torch.zeros_like(p)
                       for p in self.params)
        full = parts[:4].sum(0)
        norm = float(full.norm())
        clip = min(1.0, self.cfg.rnad.grad_clip / (norm + 1e-6))
        group = self.opt.param_groups[0]
        eps, beta2 = group["eps"], group["betas"][1]
        # a tensor that never had a gradient (the sense head) has no state and does not move
        v = flat(self.opt.state[p]["exp_avg_sq"] if p in self.opt.state
                 else torch.full_like(p, float("inf")) for p in self.params)
        count = max(int(s["step"]) for s in self.opt.state.values())
        self.scale = -group["lr"] * clip / ((v / (1 - beta2 ** count)).sqrt() + eps)
        moved = flat(self.params) - before
        out = {
            "effect": [[float(self.scale @ (hw * g)) for g in parts] for hw in h],
            "linear": [float(hw @ moved) for hw in h],
            "grad_norm": norm, "part_norm": parts.norm(dim=1).tolist(),
            "check": float((full * clip - clipped).norm() / clipped.norm()),
            "bn": [0.0] * len(WATCH),
        }
        if self.norms:  # the same weights with the running statistics from before the step
            now = [(m.running_mean.clone(), m.running_var.clone()) for m in self.norms]
            self._set_norms(buffers)
            out["bn"] = (new - self.probe.measure()).tolist()
            self._set_norms(now)
        return out

    def _set_norms(self, values):
        for m, (mean, var) in zip(self.norms, values):
            m.running_mean.copy_(mean)
            m.running_var.copy_(var)

    # -- can the network learn it from labels? -----------------------------------
    def learn(self):
        from deepnash_rbc.network import make_net

        state = {k: v.clone() for k, v in self.net.state_dict().items()}
        pool = [t for t in HoldoutBuffer.current._buf if any(t.free) and len(t) <= 150]
        for start in ("checkpoint", "new"):
            if start == "new":
                torch.manual_seed(0)
                fresh = make_net(self.cfg.encoding, self.cfg.network).state_dict()
                self.net.load_state_dict(fresh)
            opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg.rnad.lr)
            rng, t0, n, res = random.Random(1), time.time(), 0, []

            def note():
                gap, logp, *_ = self.probe.measure()
                res.append([n, float(gap), float(logp), self.probability()])
                print(f"[learn] {start}: {n} steps, probability {res[-1][3]:.3f}", flush=True)

            note()
            while time.time() - t0 < self.opts["learn_s"] / 2:
                batch = Probe(self, rng.sample(pool, 32), self.frames)
                opt.zero_grad()
                self.net.train()
                for c in batch.chunks:
                    (-batch._numbers(c)[1]).backward()
                opt.step()
                n += 1
                if n in (100, 300, 1000, 3000):
                    note()
            note()
            self.rows.append({"learn": start, "curve": res})
        self.net.load_state_dict(state)

    def probability(self) -> float:
        """Mean probability of taking the free piece on the held-out positions."""
        self.net.eval()
        total = 0.0
        with torch.no_grad():
            for net_in, pick, legal, good, is_king in self.probe.chunks:
                y = self.net(*net_in)[2].float()
                y = y if pick is None else y[pick]
                p = y.masked_fill(~legal, torch.finfo(y.dtype).min).softmax(1)
                total += float(((p * good).sum(1) * ~is_king).sum())
        return total / max(self.probe.n[0], 1)


# ------------------------------------------------------------------ summary
def summary(rows, opts) -> str:
    steps = [r for r in rows if "delta" in r]
    det = [r for r in steps if "effect" in r]
    per = 1000.0

    def ms(x):
        """mean and error of the mean per 1000 steps, from 20 blocks of steps"""
        x = np.asarray(x, float)
        b = np.array([c.mean() for c in np.array_split(x, min(20, len(x)))])
        return f"{per * x.mean():+8.3f} +- {per * b.std(ddof=1) / len(b) ** .5:.3f}"

    lines = [f"{len(steps)} steps, {len(det)} taken apart; change per 1000 steps; gradient check "
             f"{np.median([r['check'] for r in det]):.3f}, clipped in "
             f"{100 * np.mean([r['grad_norm'] > 10 for r in det]):.0f}%"]
    for w, name in enumerate(WATCH):
        v = [r["value"][w] for r in steps]
        lines.append(f"== {name}: {np.mean(v[:50]):.3f} -> {np.mean(v[-50:]):.3f}")
        lines.append(f"   what happened, all steps      {ms([r['delta'][w] for r in steps])}")
        d = np.array([r["delta"][w] for r in det])
        lin, bn = (np.array([r[k][w] for r in det]) for k in ("linear", "bn"))
        lines.append(f"   same, the steps taken apart   {ms(d)}")
        lines.append(f"     linear effect of the step   {ms(lin)}")
        lines.append(f"     running statistics          {ms(bn)}")
        lines.append(f"     curvature (the rest)        {ms(d - lin - bn)}")
        e = np.array([r["effect"][w] for r in det])
        lines.append(f"   parts of the gradient, sum    {ms(e[:, :4].sum(1))}")
        for i, p in enumerate(PARTS):
            lines.append(f"     {p:27s} {ms(e[:, i])}")
        lines.append(f"     penalty (all policy)        {ms(e[:, :3].sum(1) - e[:, 6])}")
    own = [r for r in det if "own_delta" in r]
    lines.append("== free_gap on the batch's own positions, change per step x1000")
    lines.append(f"   what happened                 {ms([r['own_delta'] for r in own])}")
    for i, p in enumerate(PARTS):
        lines.append(f"     {p:27s} {ms([r['own_effect'][i] for r in own])}")
    a, b = (np.sum([r[k] for r in det], 0) for k in ("adv_taken", "adv_not"))
    lines.append(f"advantage where a free piece can be taken: taken {a[0] / max(a[1], 1):+.3f} "
                 f"(n {a[1]:.0f}), not taken {b[0] / max(b[1], 1):+.3f} (n {b[1]:.0f})")
    for r in rows:
        if "learn" in r:
            lines.append(f"labels from {r['learn']}: " + ", ".join(
                f"{n} steps {p:.2f}" for n, _, _, p in r["curve"]))
    return "\n".join(lines)


# ------------------------------------------------------------------ running
def run(source: str, opts: dict, root: Path, report=None) -> list[dict]:
    from deepnash_rbc.config import config_from_dict

    version, _, step = source.lstrip("v").partition("@")
    vdir = root / f"v{version}"
    cfg = config_from_dict(json.loads((vdir / "config.json").read_text()))
    work = tempfile.mkdtemp(prefix="trace_")
    t = cfg.train
    t.checkpoint_dir, t.metrics_path = work, None
    t.resume = str(vdir / f"deepnash_async_v{version}_{step}.pt")
    t.total_iters = int(step) + int(opts["steps"])
    t.checkpoint_every, t.eval_every, t.progress = 10 ** 9, 0, False
    t.min_buffer_to_train = int(opts["fill"])
    if opts["frames"] and t.max_batch_frames:
        t.max_batch_frames = int(opts["frames"])
    os.environ["DEEPNASH_VERSION"] = "0.0.0"  # only names the temporary folder
    os.environ["DEEPNASH_IGNORE_IDLE"] = "1"
    tracking.set_enabled(False)  # run_async must not touch the ClearML task
    made = []

    def learner(*a, **k):
        made.append(TracedLearner(*a, **k))
        return made[0]

    TracedLearner.opts, TracedLearner.report = opts, staticmethod(report) if report else None
    HoldoutBuffer.size = int(opts["holdout"])
    A.RNaDLearner, A.ReplayBuffer, A.actor_loop = learner, HoldoutBuffer, traced_actor
    A.run_async(cfg)
    return made[0].rows


def execute(task) -> None:
    from deepnash_rbc import clearml_store as store

    p = task.get_parameters_as_dict()["trace"]
    opts = {k: int(p.get(k, v)) for k, v in DEFAULTS.items()}
    root = store.run_dir() / "checkpoints"
    version, step = store.resolve_source(p["source"])
    store.fetch_version(version, root, [step])
    log = task.get_logger()

    def report(step, values):
        for k, v in values.items():
            log.report_scalar(k, k, float(v), step)

    rows = run(f"v{version}@{step}", opts, root, report)
    text = summary(rows, opts)
    print(text, flush=True)
    path = Path(tempfile.mkdtemp()) / "trace.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    task.upload_artifact("trace", str(path), wait_on_upload=True)
    task.upload_artifact("summary", {"text": text}, wait_on_upload=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="*", help="v<version>@<step>, one task each")
    ap.add_argument("--queue", default="gpu")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--local", action="store_true", help="run here instead of queueing")
    ap.add_argument("--out", type=Path, help="with --local: write the rows here")
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=int, default=v)
    args = ap.parse_args()
    opts = {k: getattr(args, k) for k in DEFAULTS}

    if args.local:
        for s in args.source:
            rows = run(s, opts, ROOT / "checkpoints")
            print(summary(rows, opts))
            if args.out:
                args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return
    clearml = tracking._clearml()
    if not clearml.Task.running_locally():
        task = clearml.Task.init(auto_connect_arg_parser=False, auto_connect_frameworks=False)
        exc = None
        try:
            execute(task)
        except BaseException as e:
            exc = e
            raise
        finally:
            tracking.finish(task, exc)
        return
    if not args.source:
        ap.error("name at least one checkpoint")
    source = Q.git_source(args.allow_dirty)
    for s in args.source:
        tid = Q.create_and_enqueue(
            f"{tracking.base_project()}/fow/trace", f"trace {s}", SCRIPT,
            {"trace": Q.str_params({"source": s, **opts})}, args.queue, source, "testing",
            ["variant:fow", "queued", "diagnosis"])
        print(f"{s}: task {tid} -> queue {args.queue}")


if __name__ == "__main__":
    main()
