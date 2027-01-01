"""R-NaD learner (batched / vectorized).

Ties the three R-NaD stages together for the deep, model-free setting:

  (1) reward transformation  -- penalize divergence from pi_reg (transform.py)
  (2) dynamics               -- v-trace value targets + NeuRD logit-space policy
                                update; iterated, this converges to the fixed
                                point of the *regularized* game
  (3) update                 -- every `iteration_steps` learner steps, set
                                pi_reg <- current policy (one R-NaD iteration).

Performance: a learner step does ONE forward over every step in the whole batch
(current net + frozen reg net), then computes masked log-probs for both policy
heads in two batched log_softmax calls rather than a Python loop over steps.

Two learner code paths share that structure:

  * ``fast=True`` (default) additionally vectorizes the two remaining per-step
    Python bottlenecks -- the legal-mask fill (scatter, not a per-row loop) and
    the v-trace recurrence (one matrix product per batch, not a Python loop per
    trajectory with many tiny kernel launches). The result is that of the legacy
    path up to rounding; it only removes host overhead so the GPU stops idling.

  * ``fast=False`` is the original per-trajectory implementation, kept so
    ``deepnash-bench --compare`` can A/B the two on the real training loop.

``compile_net`` / ``amp`` (bf16) are separate toggles that change numerics by more
than that (kernel fusion / reduced precision) -- benchmark them on the GPU before
trusting them.
"""

from __future__ import annotations

import copy
import math
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from ..config import Config
from ..replay import Trajectory
from ..encoding.moves import MOVE_ACTIONS
from ..network import make_net, sequence_layout
from .neurd import all_actions_neurd_loss, neurd_loss, thresholded_loss
from .transform import transform_rewards
from .vtrace import vtrace

SENSE_SIZE = 64
_VTRACE_BLOCK = 320  # steps at once in the fast v-trace; Fog of War games are shorter


def lr_at_step(step: int, r, total_iters: int) -> float:
    """Learning rate at 0-indexed learner ``step`` for the configured schedule.

    Derived purely from ``step`` (and static config), so a resumed run continues
    the same curve with no scheduler state to checkpoint -- see RNaDConfig's lr
    schedule docs. ``r`` is the RNaDConfig. Shapes:
      * warmup: linear 0 -> ``lr`` over ``lr_warmup`` steps (shared by all decays)
      * constant: ``lr`` after warmup
      * cosine/linear: decay ``lr`` -> ``lr_min`` from warmup end to ``total_iters``
      * wsd: hold ``lr`` until ``lr_decay_start``, then cosine-decay to ``lr_min``
    """
    peak = r.lr
    if step < r.lr_warmup:  # linear warmup (no-op when lr_warmup == 0)
        return peak * (step + 1) / r.lr_warmup
    if r.lr_schedule == "constant":
        return peak
    decay_start = r.lr_decay_start if r.lr_schedule == "wsd" else r.lr_warmup
    if step < decay_start:  # wsd stable phase
        return peak
    end = max(total_iters, decay_start + 1)
    frac = min(max((step - decay_start) / (end - decay_start), 0.0), 1.0)
    if r.lr_schedule == "linear":
        return peak + (r.lr_min - peak) * frac
    # cosine + wsd tail: smooth anneal peak -> lr_min
    return r.lr_min + 0.5 * (peak - r.lr_min) * (1.0 + math.cos(math.pi * frac))


@dataclass
class CollatedBatch:
    """CPU-side flattened batch: everything ``update_collated`` needs, built
    without touching the GPU so a prefetch thread can produce it while the
    device runs the previous step.

    Observations travel *deduplicated* (see replay.py): ``frames`` holds every
    committed frame of the batch once (row 0 is the blank left-pad frame),
    ``cur`` the per-step in-progress frame, and ``gather_idx`` maps each step to
    the (history-1) committed rows of its stack. ``_to_device`` rebuilds the
    full [N, history*F, 8, 8] input on the device -- ~history x less H2D traffic
    than shipping prebuilt stacks. All uint8/int64 and (on CUDA) pinned."""

    trajectories: List[Trajectory]
    lengths: List[int]
    cur: torch.Tensor            # [N, F, 8, 8] uint8, pinned when CUDA
    frames: torch.Tensor         # [K, F, 8, 8] uint8, pinned when CUDA; row 0 = blank
    gather_idx: torch.Tensor     # [N, history-1] int64 rows into ``frames``
    heads: torch.Tensor          # [N] int64 (CPU)
    actions: torch.Tensor        # [N] int64 (CPU)
    behavior_logp: torch.Tensor  # [N] float32 (CPU)
    legals: list                 # ragged, by global step index


class RNaDLearner:
    def __init__(
        self,
        cfg: Config,
        net: torch.nn.Module,
        device: torch.device,
        fast: bool | None = None,
    ):
        self.cfg = cfg
        self.device = device
        self.piece_head = cfg.network.piece_head
        self.arch = cfg.network.arch  # "resnet" -> channel-stacked; else temporal
        self.history = cfg.encoding.history  # stack depth for obs reconstruction (resnet)
        self.net = net.to(device)
        self.reg_net = copy.deepcopy(net).to(device).eval()
        for p in self.reg_net.parameters():
            p.requires_grad_(False)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.rnad.lr)
        self.steps = 0
        self.iteration = 0
        self.max_frames = int(cfg.train.max_batch_frames or 0)  # smaller once memory ran out
        self.critic = self.critic_opt = None
        if cfg.rnad.q_critic:
            if self.piece_head or cfg.rnad.neurd_center or not cfg.rnad.full_action_neurd:
                raise ValueError("rnad.q_critic needs all-actions NeuRD and does not "
                                 "support network.piece_head or rnad.neurd_center")
            self.start_critic()

        self.fast = cfg.rnad.fast_learner if fast is None else fast
        self.amp = bool(cfg.rnad.amp) and device.type == "cuda"
        # torch.compile wraps a *callable* sharing the eager module's params, so
        # self.net/self.reg_net stay eager (clean state_dict for checkpoint/resume,
        # and the optimizer + reg swap keep working on the eager parameters).
        if cfg.rnad.compile_net and hasattr(torch, "compile"):
            self._fwd = torch.compile(self.net)
            self._reg_fwd = torch.compile(self.reg_net)
        else:
            self._fwd = self.net
            self._reg_fwd = self.reg_net
        if self.critic is not None and not self.fast:
            raise ValueError("rnad.q_critic needs rnad.fast_learner")

    def start_critic(self) -> None:
        """The judge of rnad.q_critic: a copy of the policy net whose action scores, read
        as Q minus the value, start at zero."""
        self.critic = (self._wider_copy() if self.cfg.rnad.critic_truth
                       else copy.deepcopy(self.net))
        for head in (self.critic.sense_conv, self.critic.move_conv, self.critic.pass_fc):
            torch.nn.init.zeros_(head.weight)
            torch.nn.init.zeros_(head.bias)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.cfg.rnad.lr)

    def _wider_copy(self) -> torch.nn.Module:
        """The policy net with 6 more input planes in front, for rnad.critic_truth. Their
        weights start at zero, so that it starts as the plain copy."""
        enc = self.cfg.encoding
        with torch.random.fork_rng(devices=[]):  # the weights drawn here are not used
            wide = make_net(replace(enc, frame_channels=enc.frame_channels + 6), self.cfg.network)
        state = dict(self.net.state_dict())
        first = state["stem.0.weight"]
        state["stem.0.weight"] = torch.cat([first.new_zeros(len(first), 6, 3, 3), first], dim=1)
        wide.load_state_dict(state)
        return wide.to(self.device)

    # -- outer loop: regularization-policy swap ------------------------------
    def maybe_swap_reg(self) -> None:
        if self.steps > 0 and self.steps % self.cfg.rnad.iteration_steps == 0:
            self.reg_net.load_state_dict(self.net.state_dict())
            self.reg_net.eval()
            self.iteration += 1

    # -- one learner step over a batch of trajectories -----------------------
    def update(self, trajectories: List[Trajectory]) -> dict:
        return self.update_collated(self.collate(trajectories))

    def update_collated(self, col: Optional[CollatedBatch]) -> dict:
        if col is None:
            return {}
        self.net.train()
        if self.critic is not None:
            self.critic.train()

        # A batch over train.max_batch_frames is split into micro-batches of games of
        # similar length, whose gradients are summed. Since trajectories are independent
        # (v-trace, the legal masks and both losses are all per-trajectory or per-step),
        # that is the unsplit batch's gradient, up to float summation order.
        while True:
            parts = self._split_for_budget(col)
            try:
                totals = self._gradients(parts)
                break
            except torch.OutOfMemoryError:
                if not self._smaller_parts(parts):
                    raise
            # out here the failed attempt's tensors are gone, so its memory can be freed
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        out = self._apply_update(totals, len(parts))
        if self.piece_head:
            # share of the variance in this batch that the piece head explains: 0 is no
            # better than always predicting the batch's average, 1 is perfect
            spread = np.concatenate([t.lost for t in col.trajectories]).var(axis=0).sum()
            if spread > 0:
                out["piece_explained"] = 1.0 - out["piece_loss"] / float(spread)
        return out

    def _gradients(self, parts: List[CollatedBatch]) -> torch.Tensor:
        """The whole batch's gradient from its parts, from zero. Returns the logged scalars."""
        self.opt.zero_grad(set_to_none=True)
        if self.critic is not None:
            self.critic_opt.zero_grad(set_to_none=True)
        n_total = sum(sum(sub.lengths) for sub in parts)
        return sum(self._accumulate(sub, sum(sub.lengths) / n_total) for sub in parts)

    def _smaller_parts(self, parts: List[CollatedBatch]) -> bool:
        """After the GPU ran out of memory: halve the frames per part, for this step and all
        later ones. False if the batch cannot be split any further. The ResNet's never is: with
        batch normalization the parts would not add up to the whole batch. Only parts of
        several games count: a long game on its own stays as large however often it is tried."""
        sizes = [len(sub.lengths) * max(t.context + n for t, n in zip(sub.trajectories, sub.lengths))
                 for sub in parts if len(sub.lengths) > 1]
        if self.arch == "resnet" or not sizes:
            return False
        largest = max(sizes)
        self.max_frames = max(1, largest // 2)
        print(f"[learner] GPU memory ran out with {largest} frames at once; going on with "
              f"at most {self.max_frames}", flush=True)
        return True

    def _accumulate(self, col: CollatedBatch, scale: float) -> torch.Tensor:
        """Forward + backward one (micro-)batch, adding into ``.grad``.

        ``scale`` is the micro-batch's share of the full batch's steps: the losses
        below are per-step means over *this* micro-batch, so weighting by that
        share turns the sum over micro-batches back into the full batch's mean.
        Returns the logged scalars, likewise weighted, so summing them over
        micro-batches gives the full batch's values (exact no-op at scale 1.0).
        """
        trajectories, lengths = col.trajectories, col.lengths
        # with network.piece_head the current net returns a fourth output
        extra = {"pieces": True} if self.piece_head else {}

        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
            if self.amp
            else nullcontext()
        )
        if self.arch == "resnet":
            obs, heads, actions, behavior_logp, legals = self._to_device(col)
            with amp_ctx:
                value, sense_logits, move_logits, *lost = self._fwd(obs, **extra)  # current policy
                judged = self.critic(obs) if self.critic is not None else None
                with torch.no_grad():
                    _, sense_reg, move_reg = self._reg_fwd(obs)      # regularization
        else:
            # the nets return flat [N, *] outputs of the real frames, the steps first in
            # trajectory-step (glob) order, so everything below is identical to the
            # resnet path. Behind them come the frames of openings, which are not trained.
            frames, layout, heads, actions, behavior_logp, legals = self._to_device_seq(col)
            n = len(heads)
            with amp_ctx:
                value, sense_logits, move_logits, *lost = self._fwd(
                    frames, layout=layout, **extra)
                judged = (self.critic(self._critic_frames(col, frames), layout=layout)
                          if self.critic is not None else None)
                with torch.no_grad():
                    _, sense_reg, move_reg = self._reg_fwd(frames, layout=layout)
            value, sense_logits, move_logits = value[:n], sense_logits[:n], move_logits[:n]
            sense_reg, move_reg = sense_reg[:n], move_reg[:n]
            lost = [x[:n] for x in lost]
            if judged is not None:
                judged = [x[:n] for x in judged]
        value = value.float()
        sense_logits, move_logits = sense_logits.float(), move_logits.float()
        sense_reg, move_reg = sense_reg.float(), move_reg.float()

        if self.fast:
            # legal masks depend only on heads/actions/legals -> build once, reuse
            # for both the current and the regularization grouping.
            head_sel = self._build_head_sel(col, actions)
            logp, taken_logit, entropy, head_data = self._grouped_fast(
                {0: sense_logits, 1: move_logits}, head_sel, want_extra=True
            )
            logp_reg, _, _, reg_data = self._grouped_fast(
                {0: sense_reg, 1: move_reg}, head_sel, want_extra=judged is not None
            )
            if judged is not None:
                return self._judged_backward(
                    col, judged, logp, logp_reg, behavior_logp, head_data, reg_data,
                    entropy, scale)
            adv_g, vs_g = self._vtrace_fast(
                trajectories, lengths, value, logp, logp_reg, behavior_logp
            )
        else:
            logp, taken_logit, entropy, head_data = self._grouped(
                sense_logits, move_logits, heads, actions, legals, want_extra=True
            )
            logp_reg, _, _, _ = self._grouped(
                sense_reg, move_reg, heads, actions, legals, want_extra=False
            )
            adv_g, vs_g = self._vtrace_legacy(
                trajectories, lengths, value, logp, logp_reg, behavior_logp
            )

        piece_loss = None
        if self.piece_head:
            target = torch.from_numpy(np.concatenate([t.lost for t in trajectories]))
            error = lost[0].float() - target.to(self.device).float()
            piece_loss = (error ** 2).sum(dim=1).mean()

        return self._losses_and_backward(
            value, vs_g, adv_g, taken_logit, entropy, head_data, scale, piece_loss
        )

    # -- micro-batching (padded-frame budget) --------------------------------
    def _split_for_budget(self, col: CollatedBatch) -> List[CollatedBatch]:
        """Split an oversized temporal batch into micro-batches of at most
        ``train.max_batch_frames`` padded frames each.

        Returns ``[col]`` unchanged when the budget is off (0), the arch is the
        channel-stacked resnet (no time padding at all) or the batch already
        fits -- so a run that never oversubscribes is untouched. Trajectories are
        grouped in ascending length order, which both bounds ``Tmax * B`` per
        micro-batch and makes each one length-homogeneous, so the split costs far
        less padded compute than the single oversized batch it replaces.
        """
        budget = self.max_frames
        lengths = [t.context + n for t, n in zip(col.trajectories, col.lengths)]
        if budget <= 0 or self.arch == "resnet" or len(lengths) <= 1:
            return [col]
        if max(lengths) * len(lengths) <= budget:
            return [col]

        groups: List[List[int]] = []
        cur: List[int] = []
        for i in sorted(range(len(lengths)), key=lambda j: lengths[j]):
            # ascending length -> lengths[i] is the group's Tmax once added
            if cur and lengths[i] * (len(cur) + 1) > budget:
                groups.append(cur)
                cur = []
            cur.append(i)
        groups.append(cur)

        longest = max(lengths)
        if longest > budget:  # a single trajectory over budget cannot be split
            print(
                f"[learner] trajectory of {longest} steps exceeds "
                f"max_batch_frames={budget}; running it alone (may still OOM)"
            )
        return [self._subset(col, g) for g in groups]

    def _subset(self, col: CollatedBatch, idx: List[int]) -> CollatedBatch:
        """The sub-batch holding trajectories ``idx`` (flat per-step rows gathered
        in trajectory order, so ``lengths`` still describes the flat layout)."""
        offs = np.cumsum([0] + list(col.lengths))
        sel_np = np.concatenate([np.arange(offs[i], offs[i + 1]) for i in idx])
        sel = torch.from_numpy(sel_np)
        return CollatedBatch(
            trajectories=[col.trajectories[i] for i in idx],
            lengths=[col.lengths[i] for i in idx],
            cur=col.cur[sel],            # gather: the sub-batch loses pinning, but
            frames=col.frames,           # this path only runs on oversized batches
            gather_idx=None if col.gather_idx is None else col.gather_idx[sel],
            heads=col.heads[sel],
            actions=col.actions[sel],
            behavior_logp=col.behavior_logp[sel],
            legals=[col.legals[j] for j in sel_np],
        )

    # -- batch flattening (shared; bit-identical values to the old inline build) --
    def collate(self, trajectories: List[Trajectory]) -> Optional[CollatedBatch]:
        """CPU half of the batch build: flatten and pin the *deduplicated*
        observations (each committed frame once + per-step in-progress frames,
        see replay.py) plus the gather indices ``_to_device`` uses to rebuild
        the full stacks on the device. Runs on the prefetch thread in async
        mode; cost no longer scales with history size."""
        trajectories = [t for t in trajectories if len(t) > 0]
        if not trajectories:
            return None
        steps = [s for t in trajectories for s in t.steps]
        N = len(steps)
        cur_np = np.stack([s.obs for s in steps])                   # [N, F, 8, 8]
        cur_t = torch.from_numpy(cur_np)

        if self.arch == "resnet":
            # deduplicated committed frames + per-step gather window (the stack
            # ObservationEncoder.tensor() emits, blank-padded on the left).
            committed = [f for t in trajectories for f in t.frames]
            frames_np = np.zeros((1 + len(committed), *cur_np.shape[1:]), dtype=cur_np.dtype)
            if committed:
                frames_np[1:] = np.stack(committed)                 # row 0 stays blank
            # global row of each trajectory's first committed frame (0 = blank pad)
            starts = np.cumsum([1] + [len(t.frames) for t in trajectories[:-1]])
            start_per_step = np.repeat(starts, [len(t) for t in trajectories])
            turns = np.fromiter((s.turn for s in steps), dtype=np.int64, count=N)
            rel = turns[:, None] + np.arange(-(self.history - 1), 0, dtype=np.int64)
            gather_idx = np.where(rel < 0, 0, rel + start_per_step[:, None])
            frames_t = torch.from_numpy(frames_np)
            idx_t = torch.from_numpy(gather_idx)
            if self.device.type == "cuda":
                cur_t, frames_t, idx_t = (
                    x.pin_memory() for x in (cur_t, frames_t, idx_t)
                )
        else:
            # temporal archs consume the ordered per-step frame sequence directly;
            # no history stacking, so the dedup/gather machinery is unused.
            frames_t = None
            idx_t = None
            if self.device.type == "cuda":
                cur_t = cur_t.pin_memory()
        heads = torch.from_numpy(
            np.fromiter((s.head for s in steps), dtype=np.int64, count=len(steps))
        )
        actions = torch.from_numpy(
            np.fromiter((s.action for s in steps), dtype=np.int64, count=len(steps))
        )
        behavior_logp = torch.from_numpy(
            np.fromiter((s.behavior_logprob for s in steps),
                        dtype=np.float32, count=len(steps))
        )
        legals = [s.legal for s in steps]                          # ragged, by global idx
        return CollatedBatch(
            trajectories, [len(t) for t in trajectories],
            cur_t, frames_t, idx_t, heads, actions, behavior_logp, legals,
        )

    def _to_device(self, col: CollatedBatch):
        # rebuild the [N, history*F, 8, 8] stacks on-device: one gather over the
        # deduplicated committed frames + the per-step in-progress frame. Values
        # are bit-identical to stacking ObservationEncoder.tensor() per step.
        cur = self._put(col.cur)                                   # [N, F, 8, 8]
        frames = self._put(col.frames)                             # [K, F, 8, 8]
        idx = self._put(col.gather_idx)                            # [N, H-1]
        N = cur.shape[0]
        hist = frames[idx.reshape(-1)].reshape(N, idx.shape[1], *cur.shape[1:])
        obs = torch.cat([hist, cur.unsqueeze(1)], dim=1)           # [N, H, F, 8, 8]
        obs = obs.reshape(N, -1, 8, 8).float()
        return (obs, self._put(col.heads), self._put(col.actions),
                self._put(col.behavior_logp), col.legals)

    def _to_device_seq(self, col: CollatedBatch):
        """The frames of a batch for a sequence model, [N, F, 8, 8] in trajectory-step order,
        and where the mixer finds them (network.sequence_layout). The mixer also reads the
        frames of an opening, a trajectory's context. They stand behind the N steps."""
        context = [t.context for t in col.trajectories]
        place, blocks = sequence_layout(
            [k + n for k, n in zip(context, col.lengths)], self.net.rows)
        place = [p[k:] for p, k in zip(place, context)] + [
            p[:k] for p, k in zip(place, context)]
        frames = self._put(col.cur)
        if any(context):
            opening = [f for t, k in zip(col.trajectories, context) for f in t.frames[:k]]
            frames = torch.cat([frames, self._put(np.stack(opening))])
        return (frames.float(), (self._put(np.concatenate(place)), blocks),
                self._put(col.heads), self._put(col.actions), self._put(col.behavior_logp),
                col.legals)

    def _critic_frames(self, col: CollatedBatch, frames: torch.Tensor) -> torch.Tensor:
        """With rnad.critic_truth the true enemy pieces in front of the frames, in the order
        of ``_to_device_seq``: all steps, then the openings."""
        if not self.cfg.rnad.critic_truth:
            return frames
        games = col.trajectories
        truth = np.concatenate([t.truth[t.context:] for t in games]
                               + [t.truth[:t.context] for t in games])
        return torch.cat([self._put(truth).float(), frames], dim=1)

    def _rewards(self, col: CollatedBatch) -> torch.Tensor:
        """Per step: the result at the end of each game, and with rnad.material the change of
        Phi from this decision to the next. The critic's value is then the result minus Phi."""
        last = np.cumsum(col.lengths) - 1
        rewards = np.zeros(sum(col.lengths), dtype=np.float32)
        rewards[last] = [t.z for t in col.trajectories]
        if self.cfg.rnad.material:
            phi = np.tanh(np.concatenate([t.material for t in col.trajectories])
                          @ np.array(self.cfg.rnad.material, dtype=np.float32))
            after = np.append(phi[1:], 0.0)
            after[last] = 0.0
            rewards += self.cfg.rnad.gamma * after - phi
        return self._put(rewards.astype(np.float32))

    def _put(self, x) -> torch.Tensor:
        """To the learner's device. From pinned memory a GPU copies it when its turn comes,
        while from other memory the CPU waits until the GPU has finished everything before."""
        x = torch.as_tensor(x)
        if self.device.type != "cuda":
            return x.to(self.device)
        return (x if x.is_pinned() else x.pin_memory()).to(self.device, non_blocking=True)

    # -- losses + backward (shared by both paths) ----------------------------
    def _losses_and_backward(
        self, value, vs_g, adv_g, taken_logit, entropy, head_data, scale: float,
        piece_loss: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        N = value.shape[0]
        # value loss: global per-step MSE against the v-trace targets
        value_loss = torch.mean((value - vs_g) ** 2)

        # policy loss: all-actions NeuRD (faithful) or single-sample, both averaged
        # over all decision steps so the two paths share scale.
        beta = self.cfg.rnad.neurd_clip
        if self.cfg.rnad.full_action_neurd:
            policy_loss = torch.zeros((), device=self.device)
            for sel, Lg, mask, logp_all, acts in head_data:
                policy_loss = policy_loss + all_actions_neurd_loss(
                    Lg, logp_all, mask, acts, adv_g[sel], beta=beta,
                    center=self.cfg.rnad.neurd_center,
                )
            policy_loss = policy_loss / max(N, 1)
        else:
            policy_loss = neurd_loss(taken_logit, adv_g, beta=beta)

        loss = policy_loss + self.cfg.rnad.value_coef * value_loss
        if piece_loss is not None:
            loss = loss + self.cfg.rnad.piece_coef * piece_loss

        (loss if scale == 1.0 else loss * scale).backward()

        # kept on-device and summed across micro-batches; read back once, after
        # the optimizer step, so a normal (unsplit) step still costs one sync
        logged = [loss, policy_loss, value_loss, entropy]
        if piece_loss is not None:
            logged.append(piece_loss)
        stats = torch.stack([x.detach() for x in logged])
        return stats if scale == 1.0 else stats * scale

    def _judged_backward(self, col, judged, logp, logp_reg, behavior_logp, head_data,
                         reg_data, entropy, scale: float) -> torch.Tensor:
        """Losses of rnad.q_critic. For every legal action a of a step

            Q(a) = v + A(a) - sum_b pi(b) A(b)          v, A: the critic's outputs
            advantage(a) = Q(a) - v - eta * (log pi(a)/pi_reg(a) - KL(pi || pi_reg))

        so the penalty of the step itself is exact, not sampled. The value for v-trace is
        V = v - eta * KL. Q of the played action learns r_t + gamma * v_{t+1}, the v-trace
        target of the next step (the result z after the last one). r_t: see ``_rewards``."""
        r = self.cfg.rnad
        n = len(logp)
        v = judged[0].float()
        scores = {0: judged[1], 1: judged[2]}
        head_of = {id(sel): h for h, (sel, *_) in zip(self._heads_present(col), head_data)}
        parts, state_value = [], torch.empty(n, device=self.device)
        q_taken = torch.empty(n, device=self.device)
        for (sel, logits, mask, logp_all, acts), (_, _, _, reg_all, _) in zip(head_data, reg_data):
            rows = torch.arange(len(sel), device=self.device)
            pi = logp_all.detach().exp()
            a = scores[head_of[id(sel)]][sel].float().masked_fill(~mask, 0.0)
            rel = a - (pi * a).sum(1, keepdim=True)                       # Q - v
            q_taken[sel] = v[sel] + rel[rows, acts]
            ratio = (logp_all.detach() - reg_all).masked_fill(~mask, 0.0)
            kl = (pi * ratio).sum(1, keepdim=True)
            state_value[sel] = (v[sel].detach() - r.eta * kl[:, 0])
            adv = (rel.detach() - r.eta * (ratio - kl)).masked_fill(~mask, 0.0)
            parts.append((sel, logits, mask, pi, rows, acts, adv))
        rewards = self._rewards(col)
        _, vs = self._vtrace_fast(col.trajectories, col.lengths, state_value, logp, logp_reg,
                                  behavior_logp, rewards)
        last = self._put(np.cumsum(col.lengths) - 1)
        after = torch.zeros(n, device=self.device)
        after[:-1] = r.gamma * vs[1:]
        after[last] = 0.0
        target = rewards + after
        critic_loss = ((target - q_taken) ** 2).mean()

        policy_loss = torch.zeros((), device=self.device)
        for sel, logits, mask, pi, rows, acts, adv in parts:
            if r.q_correction:
                miss = r.q_correction * (target - q_taken.detach())[sel] * torch.exp(
                    (logp.detach() - behavior_logp)[sel]).clamp(max=r.rho_clip)
                adv = adv - pi * miss.unsqueeze(1)
                adv[rows, acts] += miss
            policy_loss = policy_loss + thresholded_loss(logits, mask, adv, r.neurd_clip)
        policy_loss = policy_loss / max(n, 1)
        loss = policy_loss + r.value_coef * critic_loss
        (loss * scale).backward()
        return scale * torch.stack([x.detach() for x in (
            loss, policy_loss, critic_loss, entropy, target.mean(), (target ** 2).mean())])

    @staticmethod
    def _heads_present(col) -> List[int]:
        return [h for h in (0, 1) if bool((col.heads == h).any())]

    # -- optimizer step (once per learner step, after every micro-batch) ------
    def _apply_update(self, totals: torch.Tensor, n_parts: int) -> dict:
        torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.rnad.grad_clip)
        # step-derived lr (self.steps is the 0-indexed step being taken); constant
        # schedule reproduces the fixed cfg.rnad.lr exactly.
        lr = lr_at_step(self.steps, self.cfg.rnad, self.cfg.train.total_iters)
        for g in self.opt.param_groups:
            g["lr"] = lr
        self.opt.step()
        if self.critic is not None:
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.rnad.grad_clip)
            for g in self.critic_opt.param_groups:
                g["lr"] = lr
            self.critic_opt.step()

        self.steps += 1
        self.maybe_swap_reg()

        l, pl, vl, ent, *piece = totals.tolist()
        out = {
            "loss": l,
            "policy_loss": pl,
            "value_loss": vl,
            "entropy": ent,
            "lr": lr,
            "iteration": self.iteration,
            "steps": self.steps,
        }
        if self.critic is not None:
            # share of the variance of its targets that the critic explains
            mean, square = piece
            out["q_explained"] = 1.0 - vl / max(square - mean ** 2, 1e-6)
        elif piece:
            out["piece_loss"] = piece[0]
        if n_parts > 1:  # only logged when the frame budget actually split a batch
            out["micro_batches"] = n_parts
        return out

    # ====================================================================== #
    #  FAST PATH                                                             #
    # ====================================================================== #

    def _build_head_sel(self, col: CollatedBatch, actions) -> Dict[int, tuple]:
        """Precompute, per head: selected global indices, the [n, H] legal mask
        (one scatter, not a per-row loop), and the taken actions. Everything that depends
        on the data is read on the CPU, so that it does not wait for the GPU."""
        out: Dict[int, tuple] = {}
        for h, H in ((0, SENSE_SIZE), (1, MOVE_ACTIONS)):
            sel = (col.heads == h).nonzero(as_tuple=True)[0]
            if sel.numel() == 0:
                continue
            legals = [col.legals[g] for g in sel.tolist()]
            rows = np.repeat(np.arange(len(legals)), [len(x) for x in legals])
            legal = self._put(rows * H + np.concatenate(legals))
            mask = torch.zeros(len(legals) * H, dtype=torch.bool, device=self.device)
            mask = mask.index_fill_(0, legal, True).view(-1, H)
            sel = self._put(sel)
            out[h] = (sel, mask, actions[sel], H)
        return out

    def _grouped_fast(self, logits_by_head, head_sel, want_extra: bool):
        N = sum(t[0].numel() for t in head_sel.values())
        logp = torch.empty(N, device=self.device)
        taken_logit = torch.empty(N, device=self.device) if want_extra else None
        ent_terms: List[torch.Tensor] = []
        head_data: list = []
        for h in (0, 1):                                           # fixed order, as in _grouped
            if h not in head_sel:
                continue
            sel, mask, acts, _H = head_sel[h]
            Lg = logits_by_head[h][sel]                            # [n, H]
            n = Lg.shape[0]
            neg_inf = torch.finfo(Lg.dtype).min
            masked = torch.where(mask, Lg, torch.full_like(Lg, neg_inf))
            logp_all = torch.log_softmax(masked, dim=1)
            rows = torch.arange(n, device=self.device)
            logp[sel] = logp_all[rows, acts]
            if want_extra:
                taken_logit[sel] = Lg[rows, acts]
                p = logp_all.exp()
                ent = -(p * logp_all).masked_fill(~mask, 0.0).sum(dim=1)
                ent_terms.append(ent)
                head_data.append((sel, Lg, mask, logp_all, acts))
        entropy = torch.cat(ent_terms).mean() if ent_terms else torch.zeros((), device=self.device)
        return logp, taken_logit, entropy, head_data

    def _vtrace_fast(self, trajectories, lengths, value, logp, logp_reg, behavior_logp,
                     rewards=None):
        """Batched v-trace: the per-trajectory sequences padded into [Tmax, B], and the
        sum over later steps (see vtrace.py) as one matrix product instead of a loop.
        delta_s counts at step t with the product of gamma * c_i over the steps from t to
        s, which is a difference of running sums of logarithms. Padding has delta 0.
        Longer games go through in blocks of ``_VTRACE_BLOCK`` steps, from the last one to
        the first, since the matrix grows with the square of the length.
        ``rewards`` per step, without them the result of each game after its last one."""
        device = self.device
        B = len(trajectories)
        Tmax = max(lengths)
        eta = self.cfg.rnad.eta
        gamma = self.cfg.rnad.gamma
        rho_clip = self.cfg.rnad.rho_clip
        c_clip = self.cfg.rnad.c_clip

        # map flat global index -> (row t, col b); left-aligned sequences
        r_list, c_list, g_list = [], [], []
        off = 0
        for b, L in enumerate(lengths):
            r_list.append(np.arange(L, dtype=np.int64))
            c_list.append(np.full(L, b, dtype=np.int64))
            g_list.append(np.arange(off, off + L, dtype=np.int64))
            off += L
        rows = self._put(np.concatenate(r_list))
        cols = self._put(np.concatenate(c_list))
        glob = self._put(np.concatenate(g_list))
        arangeB = torch.arange(B, device=device)
        last_idx = self._put([L - 1 for L in lengths])

        def pad(x1d):
            p = torch.zeros((Tmax, B), device=device, dtype=x1d.dtype)
            p[rows, cols] = x1d
            return p

        valid = torch.zeros((Tmax, B), dtype=torch.bool, device=device)
        valid[rows, cols] = True
        is_last = torch.zeros((Tmax, B), dtype=torch.bool, device=device)
        is_last[last_idx, arangeB] = True

        values_p = pad(value.detach())
        logp_p = pad(logp.detach())
        logpreg_p = pad(logp_reg.detach())
        behav_p = pad(behavior_logp)

        rewards_p = torch.zeros((Tmax, B), device=device)
        z = self._put(np.array([t.z for t in trajectories], dtype=np.float32))
        rewards_p[last_idx, arangeB] = z.to(rewards_p.dtype)
        if rewards is not None:
            rewards_p = pad(rewards)

        r_t = rewards_p - eta * (logp_p - logpreg_p)               # transform_rewards
        ratios = torch.exp(logp_p - behav_p)
        zero = torch.zeros((Tmax, B), device=device)
        rho = torch.where(valid, torch.clamp(ratios, max=rho_clip), zero)

        # V_{t+1}: shift up within column; 0 at last-valid (bootstrap) and padding
        v_next = torch.zeros((Tmax, B), device=device)
        v_next[:-1] = values_p[1:]
        v_next = torch.where(is_last | ~valid, zero, v_next)
        deltas = torch.where(valid, rho * (r_t + gamma * v_next - values_p), zero)

        log_gamma, log_clip = (math.log(max(x, 1e-30)) for x in (gamma, c_clip))
        log_c = torch.where(valid, (logp_p - behav_p).clamp(max=log_clip) + log_gamma, zero)
        sums, later = [], None                       # later: the sum at the next block's start
        for start in reversed(range(0, Tmax, _VTRACE_BLOCK)):
            block = slice(start, start + _VTRACE_BLOCK)
            upto = log_c[block].cumsum(0)
            before = (upto - log_c[block]).T                       # [B, T], steps before t
            weight = torch.exp(before.unsqueeze(1) - before.unsqueeze(2)).triu()   # [B, t, s]
            total = (weight @ deltas[block].T.unsqueeze(2)).squeeze(2).T
            if later is not None:
                total = total + torch.exp(upto[-1] - before.T) * later
            later = total[0]
            sums.append(total)
        vs_p = values_p + torch.cat(sums[::-1])

        vs_next = torch.zeros((Tmax, B), device=device)
        vs_next[:-1] = vs_p[1:]
        vs_next = torch.where(is_last | ~valid, zero, vs_next)
        adv_p = rho * (r_t + gamma * vs_next - values_p)

        adv_g = torch.empty_like(value)
        vs_g = torch.empty_like(value)
        adv_g[glob] = adv_p[rows, cols]
        vs_g[glob] = vs_p[rows, cols]
        return adv_g.detach(), vs_g.detach()

    # ====================================================================== #
    #  LEGACY PATH (original per-trajectory implementation; A/B baseline)    #
    # ====================================================================== #

    def _vtrace_legacy(self, trajectories, lengths, value, logp, logp_reg, behavior_logp):
        N = value.shape[0]
        adv_g = torch.empty(N, device=self.device)
        vs_g = torch.empty(N, device=self.device)
        off = 0
        for traj, L in zip(trajectories, lengths):
            sl = slice(off, off + L)
            off += L
            rewards = torch.zeros(L, device=self.device)
            rewards[-1] = traj.z
            r_t = transform_rewards(rewards, logp[sl].detach(), logp_reg[sl], self.cfg.rnad.eta)
            ratios = torch.exp(logp[sl].detach() - behavior_logp[sl])
            vs, adv = vtrace(
                r_t, value[sl].detach(), ratios,
                gamma=self.cfg.rnad.gamma, rho_clip=self.cfg.rnad.rho_clip,
                c_clip=self.cfg.rnad.c_clip, bootstrap=0.0,
            )
            adv_g[sl] = adv
            vs_g[sl] = vs
        return adv_g, vs_g

    # -- vectorized masked log-probs for both heads (original) ---------------
    def _grouped(
        self,
        sense_logits: torch.Tensor,
        move_logits: torch.Tensor,
        heads: torch.Tensor,
        actions: torch.Tensor,
        legals: List[np.ndarray],
        want_extra: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, list]:
        N = heads.shape[0]
        logp = torch.empty(N, device=self.device)
        taken_logit = torch.empty(N, device=self.device) if want_extra else None
        ent_terms: List[torch.Tensor] = []
        head_data: list = []

        for h, head_logits, H in ((0, sense_logits, SENSE_SIZE), (1, move_logits, MOVE_ACTIONS)):
            sel = (heads == h).nonzero(as_tuple=True)[0]
            if sel.numel() == 0:
                continue
            Lg = head_logits[sel]                                  # [n, H]
            n = Lg.shape[0]
            mask = torch.zeros((n, H), dtype=torch.bool, device=self.device)
            for i, gidx in enumerate(sel.tolist()):                # ragged fill, no autograd
                mask[i, legals[gidx]] = True
            neg_inf = torch.finfo(Lg.dtype).min
            masked = torch.where(mask, Lg, torch.full_like(Lg, neg_inf))
            logp_all = torch.log_softmax(masked, dim=1)            # [n, H]
            rows = torch.arange(n, device=self.device)
            acts = actions[sel]
            logp[sel] = logp_all[rows, acts]
            if want_extra:
                taken_logit[sel] = Lg[rows, acts]
                p = logp_all.exp()
                ent = -(p * logp_all).masked_fill(~mask, 0.0).sum(dim=1)
                ent_terms.append(ent)
                head_data.append((sel, Lg, mask, logp_all, acts))

        entropy = torch.cat(ent_terms).mean() if ent_terms else torch.zeros((), device=self.device)
        return logp, taken_logit, entropy, head_data
