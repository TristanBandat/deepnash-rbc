#!/usr/bin/env python
"""Does self-play keep a skill that it never finds on its own? A diagnosis, not a training run.

The Fog of War models hardly ever take a free (undefended) piece. This test teaches a copy of a
checkpoint a habit with labels, then lets it go on in the normal training loop
(async_train.run_async, same settings, its own self-play) and watches whether the habit stays:

  * ``free``: take the free piece;
  * ``edge``, the control: on the same kind of position, move an a- or h-pawn instead. It has no
    special value, so it shows how fast any taught habit fades.

Both are taught for the same number of steps and held at the same probability on held-out games
(the label loss fades out when a batch reaches the aim, and the aim follows the held-out games).
On all other decisions the policy
is held to the old one, and so is the value estimate everywhere. The regularization policy is set
to the taught network, so the penalty does not pull it back, Adam's state is the checkpoint's, and
the replay buffer is emptied, so only games of the taught network are trained on.

If ``free`` stays and ``edge`` fades, self-play rewards the skill and only fails to find it. If
``free`` fades as fast as ``edge``, the reward for it is too weak to hold it.

    uv run --extra clearml python scripts/clearml_teach.py --queue gpu --allow-dirty v0.66.0@80000
    uv run python scripts/clearml_teach.py --local --steps 40 --fill 600 --holdout 40 v0.66.0@80000

It uses labels, so its networks are never candidates: no version, no rating games. The rows go to
the artifact ``teach``, the networks to ``net_<skill>_<steps after teaching>``.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

import clearml_trace as T
from deepnash_rbc import async_train as A
from deepnash_rbc import clearml_queue as Q
from deepnash_rbc import tracking
from deepnash_rbc.rnad.trainer import RNaDLearner

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = "scripts/clearml_teach.py"
SKILLS = ("free", "edge")
DEFAULTS = {"steps": 20000, "every": 100, "holdout": 320, "fill": 4000, "target": 50,
            "teach": 2000, "frames": 0}
SAVE_AT = (0, 2000, 5000)  # steps after teaching; the last step is always saved
LOW = torch.finfo(torch.float32).min


# ------------------------------------------------------------------- actors
def label(game, trajectories) -> None:
    """clearml_trace.label, and per decision with a free piece the moves of an a- or h-pawn."""
    from deepnash_rbc.encoding.moves import build_move_index
    from deepnash_rbc.fow.rules import legal_moves

    LABEL(game, trajectories)
    for traj in trajectories:
        traj.edge = []
        for i, free in zip(game.turns(bool(traj.white))[traj.context:], traj.free):
            if not free:
                traj.edge.append([])
                continue
            board = game.truth_board_before_move(i)
            traj.edge.append([
                a for a, m in build_move_index(legal_moves(board)).items()
                if board.piece_type_at(m.from_square) == 1 and m.from_square % 8 in (0, 7)
                and a not in free])


LABEL = T.label


def teach_actor(*args):
    """async_train.actor_loop, with labelled trajectories that know when their game began."""
    one, T.label = A.play_one_game, label

    def timed(*a, **k):
        born = time.time()
        out = one(*a, **k)
        for traj in out:
            traj.born = born
        return out

    A.play_one_game = timed
    T.traced_actor(*args)


class TeachBuffer(T.HoldoutBuffer):
    """Holds games back before the teaching; afterwards drops games of the old network and
    counts what the actors do."""

    since, count = None, None

    def __init__(self, capacity):
        super().__init__(capacity)
        TeachBuffer.since = None
        TeachBuffer.count = np.zeros(8, dtype=np.int64)

    def restart(self):
        with self._lock:
            self._buf.clear()
        TeachBuffer.since = time.time()

    def add(self, traj):
        if self.since is None:
            return super().add(traj)
        if traj.born < self.since:
            return
        c = self.count
        c[6] += 1
        c[7] += len(traj)
        for s, f, e, k in zip(traj.steps, traj.free, traj.edge, traj.king):
            for j, good in enumerate((f, e, k)):
                if 0 < len(good) < len(s.legal):
                    c[2 * j] += s.action in good
                    c[2 * j + 1] += 1
        if traj.game % 8:  # as before the teaching, so the reuse of games is the same
            super(T.HoldoutBuffer, self).add(traj)


# ------------------------------------------------------------------ positions
class Positions:
    """All decisions of some trajectories on the device, in chunks, with the old network's
    policy and value on them."""

    def __init__(self, learner, trajs, frames):
        self.chunks = []
        trajs = sorted((t for t in trajs if len(t)), key=lambda t: t.context + len(t))
        i = 0
        while i < len(trajs):
            j = i + 1
            while j < len(trajs) and (trajs[j].context + len(trajs[j])) * (j - i + 1) <= frames:
                j += 1
            self.chunks.append(self._chunk(learner, trajs[i:j]))
            i = j

    @staticmethod
    def _chunk(learner, ts):
        col, dev = learner.collate(ts), learner.device
        c = {}
        if learner.arch == "resnet":
            c["in"], c["pick"] = (learner._to_device(col)[0],), None
        else:
            frames, layout, *_ = learner._to_device_seq(col)
            c["in"], c["pick"] = (frames, None, False, layout), slice(len(col.legals))
        n = len(col.legals)

        def mask(lists):
            m = torch.zeros((n, learner.cfg.network.move_actions), dtype=torch.bool)
            for r, x in enumerate(lists):
                m[r, torch.as_tensor(np.asarray(x, dtype=np.int64))] = True
            return m.to(dev)

        c["legal"] = mask(col.legals)
        for name in ("free", "edge", "king"):
            lists = [x for t in ts for x in getattr(t, name)]
            c[name] = mask(lists)
            c["has_" + name] = torch.tensor(
                [0 < len(x) < len(l) for x, l in zip(lists, col.legals)], device=dev)
        with torch.no_grad():
            c["old_value"], c["old_logp"] = forward(learner.old, c)
        return c


def forward(net, c):
    """value and log policy of every decision of a chunk, in float32"""
    value, _, y = net(*c["in"])[:3]
    if c["pick"] is not None:
        value, y = value[c["pick"]], y[c["pick"]]
    return value.float(), y.float().masked_fill(~c["legal"], LOW).log_softmax(1)


def good_logp(logp, c, name):
    return logp.masked_fill(~c[name], LOW).logsumexp(1)


def distance(logp, c):
    """KL(old || now) per decision"""
    return (c["old_logp"].exp() * (c["old_logp"] - logp)).masked_fill(~c["legal"], 0.0).sum(1)


# ------------------------------------------------------------------ learner
class TaughtLearner(RNaDLearner):
    opts: dict = {}
    skill = "free"
    folder = None
    report = None

    def __init__(self, cfg, net, device, fast=None):
        super().__init__(cfg, net, device, fast)
        assert not self.piece_head and cfg.encoding.variant == "fow"
        self.rows, self.phase, self.saved = [], "teach", []
        self.frames = 1500 if self.arch == "resnet" else max(500, cfg.train.max_batch_frames // 3)

    def update_collated(self, col):
        if col is None:
            return {}
        if self.phase == "teach":
            self.teach()
            self.phase = "publish"  # the loop now sends the taught weights to the actors
            return {}
        if self.phase == "publish":
            TeachBuffer.current.restart()
            self.phase = "train"
            return {}
        if any(t.born < TeachBuffer.since for t in col.trajectories):
            return {}  # a batch that was prepared before the restart
        out = super().update_collated(col)
        k = self.steps - self.first
        if k % self.opts["every"] == 0:
            self.note(k, out)
        if k in SAVE_AT or k == self.opts["steps"]:
            self.save(k)
        return out

    def measure(self) -> dict:
        self.net.eval()
        s = {}

        def add(name, x, on):
            a, b = s.get(name, (0.0, 0))
            s[name] = (a + float(x[on].sum()), b + int(on.sum()))

        with torch.no_grad():
            for c in self.probe.chunks:
                value, logp = forward(self.net, c)
                for name in ("free", "edge", "king"):
                    add(name, good_logp(logp, c, name).exp(), c["has_" + name])
                rest = ~(c["has_free"] | c["has_king"])
                add("kl_rest", distance(logp, c), rest)
                add("value_diff", (value - c["old_value"]).abs(), torch.ones_like(rest))
        return {k: a / max(b, 1) for k, (a, b) in s.items()} | {"n": {k: b for k, (_, b)
                                                                     in s.items()}}

    def note(self, k, out=None, phase="train"):
        m = self.measure()
        c = TeachBuffer.count
        row = {"skill": self.skill, "phase": phase, "step": k, **m, "games": c.tolist(),
               "seconds": round(time.time() - self.t0, 1)}
        if out:
            row["value_loss"], row["entropy"] = out["value_loss"], out["entropy"]
        self.rows.append(row)
        if k % (250 if phase == "teach" else 1000) == 0:
            print(f"[{phase}] {self.skill} {k}: " + " ".join(
                f"{n} {m[n]:.3f}" for n in ("free", "edge", "king", "kl_rest", "value_diff")),
                flush=True)
        if self.report and phase == "train":
            self.report(self.skill, k, m)
        return m

    def save(self, k):
        path = Path(self.folder) / f"net_{self.skill}_{k}.pt"
        torch.save({"net": self.net.state_dict(), "step": self.steps,
                    "net_cfg": asdict(self.cfg.network),
                    "enc_cfg": asdict(self.cfg.encoding)}, path)
        self.saved.append(path)

    def teach(self):
        self.t0, self.first = time.time(), self.steps
        self.old = copy.deepcopy(self.net).eval()
        held = TeachBuffer.held
        self.probe = Positions(self, held, self.frames)
        pool = [t for t in TeachBuffer.current._buf if len(t) <= 150]
        m = self.note(0, phase="teach")
        print(f"[teach] {self.skill}: {len(held)} held-out trajectories, positions {m['n']}, "
              f"{len(pool)} to learn from", flush=True)
        assert min(m["n"].values()) > 0, "no held-out positions: raise --fill or --holdout"
        opt = torch.optim.Adam(self.net.parameters(), lr=self.cfg.rnad.lr)
        rng, target = random.Random(1), self.opts["target"] / 100
        aim = target
        for n in range(1, self.opts["teach"] + 1):
            batch = Positions(self, rng.sample(pool, min(32, len(pool))), self.frames)
            on = [c["has_" + self.skill] for c in batch.chunks]
            taught = max(sum(int(x.sum()) for x in on), 1)
            total = sum(len(x) for x in on)
            self.net.train()
            opt.zero_grad(set_to_none=True)
            for c, x in zip(batch.chunks, on):
                value, logp = forward(self.net, c)
                good = good_logp(logp, c, self.skill)[x]
                push = float(((aim - good.detach().exp().mean()) / 0.1).clamp(0, 1)) if len(
                    good) else 0.0
                loss = (-push * good.sum() / taught
                        + distance(logp, c)[~x].sum() / max(total - taught, 1)
                        + ((value - c["old_value"]) ** 2).sum() / total)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.rnad.grad_clip)
            opt.step()
            if n % 25 == 0:
                m = self.note(n, phase="teach")
                aim = min(0.95, max(0.05, aim + 0.2 * (target - m[self.skill])))
        self.reg_net.load_state_dict(self.net.state_dict())
        self.reg_net.eval()
        self.note(0)
        self.save(0)


# ------------------------------------------------------------------ summary
def summary(rows) -> str:
    lines = []
    for skill in dict.fromkeys(r["skill"] for r in rows):
        mine = [r for r in rows if r["skill"] == skill]
        teach = [r for r in mine if r["phase"] == "teach"]
        train = [r for r in mine if r["phase"] == "train"]
        lines.append(f"== taught: {skill}, {teach[-1]['step']} steps with labels, positions "
                     f"{teach[0]['n']}; before: free {teach[0]['free']:.3f} edge "
                     f"{teach[0]['edge']:.3f} king {teach[0]['king']:.3f}")
        lines.append("   steps | held-out positions: free edge king, KL elsewhere, value moved"
                     " | own games since the last line: free edge king, decisions per game")
        last = np.zeros(8)
        want = {0, 100, 200, 500, 1000, 2000, 3000, 5000, 7500, 10000, 15000, 20000,
                train[-1]["step"]}
        for r in train:
            if r["step"] not in want:
                continue
            c = np.array(r["games"], float)
            d, last = c - last, c
            own = " ".join(f"{d[2 * j] / max(d[2 * j + 1], 1):.3f}" for j in range(3))
            lines.append(f"   {r['step']:5d} | {r['free']:.3f} {r['edge']:.3f} {r['king']:.3f} "
                         f"{r['kl_rest']:.3f} {r['value_diff']:.3f} | {own} "
                         f"{d[7] / max(d[6], 1):.1f}")
    return "\n".join(lines)


# ------------------------------------------------------------------ running
def run(source: str, opts: dict, root: Path, folder: Path, report=None, amp=True):
    """Both skills one after the other, from the same checkpoint."""
    from deepnash_rbc.config import config_from_dict

    version, _, step = source.lstrip("v").partition("@")
    vdir = root / f"v{version}"
    rows, saved, made = [], [], []
    os.environ["DEEPNASH_VERSION"] = "0.0.0"  # only names the temporary folder
    os.environ["DEEPNASH_IGNORE_IDLE"] = "1"
    tracking.set_enabled(False)  # run_async must not touch the ClearML task

    def learner(*a, **k):
        made.append(TaughtLearner(*a, **k))
        return made[-1]

    TaughtLearner.opts, TaughtLearner.folder = opts, folder
    TaughtLearner.report = staticmethod(report) if report else None
    TeachBuffer.size = int(opts["holdout"])
    A.RNaDLearner, A.ReplayBuffer, A.actor_loop = learner, TeachBuffer, teach_actor
    for skill in SKILLS:
        cfg = config_from_dict(json.loads((vdir / "config.json").read_text()))
        cfg.rnad.amp = cfg.rnad.amp and amp
        t = cfg.train
        t.checkpoint_dir, t.metrics_path = tempfile.mkdtemp(prefix="teach_"), None
        t.resume = str(vdir / f"deepnash_async_v{version}_{step}.pt")
        t.total_iters = int(step) + int(opts["steps"])
        t.checkpoint_every, t.eval_every, t.progress = 10 ** 9, 0, False
        t.min_buffer_to_train = int(opts["fill"])
        if opts["frames"] and t.max_batch_frames:  # for a small GPU
            t.max_batch_frames = int(opts["frames"])
        TaughtLearner.skill = skill
        A.run_async(cfg)
        rows += made[-1].rows
        saved += made[-1].saved
        made.clear()
        torch.cuda.empty_cache()
    return rows, saved


def execute(task) -> None:
    from deepnash_rbc import clearml_store as store

    p = task.get_parameters_as_dict()["teach"]
    opts = {k: int(p.get(k, v)) for k, v in DEFAULTS.items()}
    root = store.run_dir() / "checkpoints"
    version, step = store.resolve_source(p["source"])
    store.fetch_version(version, root, [step])
    log = task.get_logger()

    def report(skill, k, m):
        for name in ("free", "edge", "king", "kl_rest", "value_diff"):
            log.report_scalar(name, f"taught {skill}", float(m[name]), k)

    folder = Path(tempfile.mkdtemp())
    rows, saved = run(f"v{version}@{step}", opts, root, folder, report)
    text = summary(rows)
    print(text, flush=True)
    path = folder / "teach.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    task.upload_artifact("teach", str(path), wait_on_upload=True)
    task.upload_artifact("summary", {"text": text}, wait_on_upload=True)
    for f in saved:
        task.upload_artifact(f.stem, str(f), wait_on_upload=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="*", help="v<version>@<step>, one task each")
    ap.add_argument("--queue", default="gpu")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--local", action="store_true", help="run here instead of queueing, without amp")
    ap.add_argument("--out", type=Path, help="with --local: folder for the rows and networks")
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=int, default=v)
    args = ap.parse_args()
    opts = {k: getattr(args, k) for k in DEFAULTS}

    if args.local:
        folder = args.out or Path(tempfile.mkdtemp())
        folder.mkdir(parents=True, exist_ok=True)
        for s in args.source:
            rows, _ = run(s, opts, ROOT / "checkpoints", folder, amp=False)
            print(summary(rows))
            (folder / f"teach_{s}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows))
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
            f"{tracking.base_project()}/fow/trace", f"teach {s}", SCRIPT,
            {"teach": Q.str_params({"source": s, **opts})}, args.queue, source, "testing",
            ["variant:fow", "queued", "diagnosis"])
        print(f"{s}: task {tid} -> queue {args.queue}")


if __name__ == "__main__":
    main()
