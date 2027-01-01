"""Configuration for the DeepNash-RBC agent and R-NaD trainer.

All knobs live here so the rest of the code reads cleanly. Defaults target a
single consumer NVIDIA GPU (e.g. 8-16 GB): a ~6-block, 128-channel ResNet that
trains end-to-end.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .encoding.observation import FRAME_CHANNELS
from .encoding.moves import MOVE_ACTIONS, SENSE_ACTIONS
from .fow.encoding import FOW_FRAME_CHANNELS

# game variant -> planes per observation frame
VARIANTS = {"rbc": FRAME_CHANNELS, "fow": FOW_FRAME_CHANNELS}


@dataclass
class EncodingConfig:
    history: int = (
        128  # number of past observation frames stacked into the input tensor
    )
    frame_channels: int = FRAME_CHANNELS  # follows variant, see apply_variant
    variant: str = "rbc"  # rbc | fow (Fog of War chess)

    @property
    def in_channels(self) -> int:
        return self.history * self.frame_channels


@dataclass
class NetworkConfig:
    channels: int = 128
    blocks: int = 6
    value_hidden: int = 128
    move_actions: int = MOVE_ACTIONS  # 73*64 + 1 (pass)
    sense_actions: int = SENSE_ACTIONS  # 64
    # --- architecture selection ---
    # "resnet" is the original channel-stacked ResNet (DeepNashNet). The temporal
    # archs (gru/lstm/transformer/xlstm) are whole-game streaming-state models built
    # by TemporalNet: they process one 19-channel frame per decision step and carry a
    # recurrent/attention state across the game, so they ignore encoding.history
    # (no channel stacking). See network.make_net.
    arch: str = "resnet"  # resnet | gru | lstm | transformer | xlstm
    # The following are read only by the temporal archs (ignored by resnet):
    enc_blocks: int = 4  # per-frame encoder residual depth (on one [19,8,8] frame)
    mixer_dim: int = 128  # token / recurrent-context dim D
    mixer_layers: int = 2  # GRU/LSTM layers, transformer encoder layers, or xLSTM blocks
    nhead: int = 4  # transformer / xlstm attention heads (ignored by gru/lstm)
    max_seq: int = 512  # transformer/xlstm positional/context cap; assert Tmax <= max_seq
    # --- xlstm-only (ignored by every other arch) ---
    # Which block indices in the mixer_layers-deep stack are sLSTM blocks (the rest
    # are mLSTM); the paper alternates a few mLSTM per sLSTM. Default (1,) => a 2-block
    # [mLSTM, sLSTM] stack. Kept as a tuple so it is sweepable via train_campaign.
    xlstm_slstm_at: tuple = (1,)
    xlstm_conv_kernel: int = 4  # causal conv1d kernel inside the xLSTM blocks (paper default)
    # How an xLSTM acts: "prefix" re-runs the stack over the game so far at every
    # step (exactly the training forward, but O(T^2) per game); "recurrent" carries
    # the stack's own state, at constant cost per step and float-tolerance parity.
    # The default stays "prefix" so the runs pinned before this knob act as before.
    xlstm_step: str = "prefix"  # prefix | recurrent
    # What runs the sLSTM blocks on a GPU: "vanilla" is the package's PyTorch loop over
    # the steps, "cuda" our kernels that run the loop on the GPU (slstm_cuda.py). Same
    # weights and function, so a checkpoint loads under either; "cuda" stays in float32
    # under amp, where "vanilla" rounds its state to bf16. On a CPU both are "vanilla".
    xlstm_slstm_backend: str = "vanilla"  # vanilla | cuda
    # --- what the temporal mixer sees (temporal archs) ---
    # "mean": the frame map averaged over the squares, then Linear(C -> mixer_dim).
    # "flatten": the whole frame map, Linear(C*64 -> mixer_dim), so square detail
    #   reaches the mixer. FiLM back into the map stays per channel in both.
    # "square": one token per square (square_dim wide, plus a square embedding); the
    #   mixer runs over each square's history with weights shared across squares,
    #   and FiLM comes back per channel and square. mixer_dim is unused then.
    token: str = "mean"  # mean | flatten | square
    square_dim: int = 64  # width of a square token and of the mixer in "square"
    square_global: bool = True  # add the projected mean frame token to every square token
    square_readout_blocks: int = 1  # residual blocks over the square context map
    # Read a move's score at the square the move starts from. The action index counts 73
    # planes per square, the convolution gives 64 squares per plane, and up to v0.132 the
    # output was flattened without swapping the two, so nearly every score came from an
    # unrelated square. Off by default because checkpoints without this field were trained
    # that way; new runs should switch it on.
    aligned_moves: bool = False
    # Fog of War only: turn the board to the player's own side, so that both colours share
    # what they learn (their pawns move the same way). Done inside the network: frames,
    # moves and the replay buffer are unchanged. Needs aligned_moves.
    own_view: bool = False
    # Fog of War only: a training-only head that predicts how many pieces of each type
    # both sides lose over the next rnad.piece_moves moves. The targets are counts from
    # the self-play games themselves, no piece values. Acting never uses it.
    piece_head: bool = False


@dataclass
class RNaDConfig:
    # --- regularization (the "R" in R-NaD) ---
    eta: float = 0.2  # regularization strength on the log-ratio reward transform
    # how many learner steps between regularization-policy swaps (one R-NaD iteration)
    iteration_steps: int = 1000
    # --- v-trace ---
    gamma: float = 1.0  # episodic, no discount
    rho_clip: float = 1.0  # v-trace rho-bar
    c_clip: float = 1.0  # v-trace c-bar
    # --- NeuRD ---
    # Logit threshold (beta). This is the mechanism that prevents logit runaway;
    # the huge old default effectively disabled it. ~2-3 matches NeuRD/OpenSpiel.
    neurd_clip: float = 2.5
    # Subtract the mean score of the legal moves before the threshold, as OpenSpiel's
    # R-NaD does. Without it the scores can drift to -beta together, where the threshold
    # drops much of the update. All-actions NeuRD only; off = every run up to v0.116.
    neurd_center: bool = False
    value_coef: float = 1.0
    # A second network of the same shape judges the moves: it learns one value per legal
    # action (Q) from the results of the actions played, and the policy update uses it for
    # every legal action. Without it only the played action gives a signal, so a rare action
    # is learned in proportion to its probability. The policy net's value head is then
    # unused and untrained. Needs fast_learner and all-actions NeuRD; roughly doubles the
    # learner's work and memory, the actors are not affected.
    q_critic: bool = False
    # Weight of what the played action's result adds to its Q in the policy update
    # (0: the judge's estimate only, 1: corrects the judge's errors, with more noise).
    q_correction: float = 0.0
    # Fog of War only: the critic also gets the true position of the enemy pieces, so it can
    # tell a mistake from bad luck with a hidden piece. The policy never sees them, and only
    # the learner runs the critic. Needs q_critic and a sequence model.
    critic_truth: bool = False
    # Fog of War only: moves the result to the moves that win or lose pieces. With Phi =
    # tanh(sum of weight * (own - enemy pieces)) on the true board, each step's reward gets
    # Phi(next decision) - Phi(this one), and Phi is 0 after the game. That adds up to a
    # constant, so the best strategy stays the same. Weights of pawn, knight, bishop, rook
    # and queen, () = off. Needs q_critic, and a c_clip below 1 to have much effect.
    material: tuple[float, ...] = ()
    # --- piece loss prediction (only with network.piece_head) ---
    piece_coef: float = 0.5  # weight of its squared error, summed over the piece types
    piece_moves: int = 4  # how many of the player's own moves it looks ahead
    # All-actions NeuRD (DeepNash) vs single-sample actor-critic NeuRD. When True,
    # the policy update distributes over EVERY legal action with a pi-weighted
    # baseline (lower variance, the faithful form); when False, only the taken
    # action's logit is updated. Toggle for a clean flag-off/flag-on ablation.
    full_action_neurd: bool = True
    # --- optimization ---
    lr: float = 5e-5  # peak learning rate (the value the schedule warms up to)
    grad_clip: float = 10.0
    # --- learning-rate schedule (step-derived, so it resumes correctly) ---
    # The lr applied at learner step ``s`` is computed from ``s`` alone (see
    # ``trainer.lr_at_step``); nothing is stored in the optimizer/checkpoint, so a
    # resumed run picks the schedule back up at its restored step with no drift.
    #   constant -> always ``lr`` (default; reproduces the pre-schedule behavior)
    #   linear   -> warm up to ``lr`` over ``lr_warmup``, then decay to ``lr_min``
    #   cosine   -> warm up, then cosine-anneal to ``lr_min``
    #   wsd      -> warm up, hold ``lr`` until ``lr_decay_start``, then cosine-decay
    #               to ``lr_min`` (warmup-stable-decay; decay onset is empirical)
    # Decay spans from the decay start to ``train.total_iters``.
    lr_schedule: str = "constant"
    lr_warmup: int = 0  # linear warmup steps from 0 -> lr (0 disables warmup)
    lr_decay_start: int = 0  # wsd only: hold lr until this step, then decay
    lr_min: float = 0.0  # floor the decay lands on at train.total_iters
    # --- learner performance (model-neutral unless noted) ---
    # fast_learner: vectorized learner step (batched v-trace, scatter-built legal
    # masks). The legacy path's result up to rounding, without its Python and
    # per-trajectory overhead, so that the GPU stops idling. The
    # legacy path is kept for A/B benchmarking (deepnash-bench --compare).
    fast_learner: bool = True
    # compile_net / amp DO touch numerics (kernel fusion / bf16), so they are
    # not covered by that -- A/B them on the GPU.
    compile_net: bool = False  # torch.compile the forward (eager state_dict kept)
    amp: bool = True  # bf16 autocast on the forward (L40S-friendly)


@dataclass
class TrainConfig:
    games_per_iter: int = 8  # self-play games before each learner update batch
    learner_steps_per_iter: int = 4
    total_iters: int = 80_000
    batch_trajectories: int = 32  # trajectories sampled from buffer per learner step
    # Memory limit of a sequence model's learner step: at most this many positions
    # per forward, counted as if every game were as long as the longest one; 0 is
    # no limit. RBC lengths are heavy-tailed (median ~26 steps, p99.9 ~1400), so
    # without a limit one batch with an outlier can run out of memory. A batch over
    # the limit is split into micro-batches of games of similar length whose
    # gradients are added up: same gradient, bounded memory (see
    # RNaDLearner._split_for_budget). Each micro-batch has a fixed cost, so set the
    # limit as high as the GPU's memory allows.
    max_batch_frames: int = 0
    # Length-bucketed batch sampling: draw ``length_bucket_pool * batch``
    # trajectories uniformly, sort them by length and return one of the
    # ``length_bucket_pool`` contiguous blocks, chosen uniformly. 1 disables
    # (plain uniform sampling). Every trajectory keeps the same marginal
    # probability of landing in a batch (uniform pool x uniform block), but a
    # batch now holds games of similar length, which is what actually cuts the
    # padding: at batch 64 a uniform draw wastes ~80% of the padded grid on zeros.
    # NOTE this correlates the games within a batch by length, so consecutive
    # gradients are no longer i.i.d. batches of the buffer -- an intentional
    # trade, and a difference worth stating when a run using it is compared
    # against one that did not.
    length_bucket_pool: int = 1
    buffer_capacity: int = 4096
    num_actors: int = 1  # >1 uses torch.multiprocessing (see selfplay.py)
    # Self-play action selection: True = sample the masked softmax (required for
    # R-NaD exploration). False = argmax (greedy) -- deterministic trajectories,
    # collapses exploration; experiment-only, do not use for real training runs.
    selfplay_sample: bool = True
    device: str = "cuda"  # falls back to cpu automatically if unavailable
    seconds_per_player: float = 900.0
    # Fog of War only: moves per player before a game is a draw. One move is one
    # decision step, so this must not exceed network.max_seq (prefix archs).
    fow_max_turns: int = 300
    # Fog of War only: share of self-play games that begin with random moves, and
    # the most such moves per player (drawn uniformly from 1 to this). They put the
    # pieces in places self-play rarely reaches. The players see them happen, but
    # they are not training steps. 0 = every game starts from the initial position.
    fow_opening_share: float = 0.0
    fow_opening_moves: int = 8
    # Fog of War only: take the openings of those games from this file instead of
    # playing random moves (one per line, UCI moves; see tools/make_fow_openings.py).
    fow_opening_file: str | None = None
    # Fog of War only, for a diagnosis and never for a real model: the network plays
    # every game against this fixed opponent (a name from fow/opponents.py) instead of
    # itself, with a random color. Only its own moves are trained on. None = self-play.
    fow_opponent: str | None = None
    checkpoint_every: int = 10_000
    checkpoint_dir: str = "checkpoints"
    seed: int = 0
    # resume: None = fresh start; "auto" = latest checkpoint in checkpoint_dir;
    # or an explicit checkpoint path. Set via --resume on deepnash-train-async.
    resume: str | None = None
    # Provenance: when this run was FORKED off another run's checkpoint (see
    # scripts/train_campaign.py "from"), this records the source as
    # "v<version>@<step>" so eval can reconstruct lineage from config.json alone.
    # None for fresh runs and in-place resumes.
    fork_source: str | None = None
    # --- evaluation / skill metrics ---
    eval_every: int = 0  # run a skill eval every N iterations (0 disables)
    eval_games: int = 50  # games per opponent (split evenly across colors)
    # Eval action selection: False = argmax (greedy, deterministic -- current
    # default). True = sample the masked softmax at eval time.
    eval_sample: bool = False
    eval_opponents: tuple = (
        "random",
        "attacker",
        "trout",
    )  # add "trout" if Stockfish present
    # None -> derived at runtime as <checkpoint_dir>/v<version>/metrics_v<version>.jsonl
    # (see checkpoints.metrics_path). Set explicitly via --metrics-path to override.
    metrics_path: str | None = None
    # Show a tqdm progress bar over total_iters during training (auto-suppressed
    # when stdout isn't a TTY so it doesn't spam redirected logs). --no-progress
    # turns it off entirely.
    progress: bool = True
    # --- idle schedule (sound / electricity) ---
    # When idle_schedule is True, training pauses during working hours on the
    # listed WORKING days (local time): on those days it only runs inside
    # [train_start_hour, train_stop_hour), which may wrap midnight (start > stop).
    # Days not listed have no working hours, so training runs around the clock.
    # The default 19:00->06:00 on Mon-Fri means "quiet during weekday working
    # hours": weekday nights and the whole weekend train. While idle the learner
    # sleeps and the async actors are paused so the rig is quiet and draws little
    # power. Hour granularity.
    # Override for a one-off run without editing this file: DEEPNASH_IGNORE_IDLE=1.
    idle_schedule: bool = True
    train_start_hour: int = 19  # window opens (training resumes) at 19:00
    train_stop_hour: int = 6  # window closes (training pauses) at 06:00
    train_days: tuple = (0, 1, 2, 3, 4)  # working days Mon-Fri (Mon=0 .. Sun=6)
    # --- async actor/learner (deepnash-train-async) ---
    # In async mode, eval_every / checkpoint_every / total_iters count LEARNER
    # STEPS, not outer iterations.
    async_actors: int = 16  # persistent CPU self-play workers
    # Concurrent self-play games per actor PROCESS. Above 1 the actor plays this
    # many games on as many threads, and one batched forward answers all of them
    # (see infer.py). Total concurrent games is async_actors * actor_games. Bench it
    # on the training box (deepnash-bench --actor-games).
    actor_games: int = 1
    # Where the self-play processes calculate the network. On the "cpu" that is over 90% of
    # their work. With "cuda" they share the learner's GPU, and a few processes with many
    # games each (actor_games 128) play several times as much as all cores together.
    actor_device: str = "cpu"
    # Cap on requests per batched forward; 0 => actor_games (batch everything
    # that is in flight). Lower it to trade throughput for fresher weights.
    actor_max_batch: int = 0
    # How long the batcher waits for a straggler game still in Python before
    # running the forward without it. Only paid when a game is slow: the batcher
    # fires immediately once every in-flight game is waiting on it.
    actor_batch_wait_ms: float = 2.0
    # Games waiting for the learner, in the queue and again as many in its inbox
    # (async_train.GameInbox). Beyond that the actors wait.
    traj_queue_size: int = 256
    min_buffer_to_train: int = 64  # warmup: learner waits for this many trajectories
    drain_per_cycle: int = 64  # max trajectories added to the buffer per learner step
    weight_broadcast_every: int = 20  # push fresh weights to actors every N learner steps
    # Batch prefetch: sample + collate the next batch (flatten + pin_memory of
    # the deduplicated observations, see replay.py) on a background thread so it
    # overlaps the GPU step. Depth = max batches staged ahead; 0 disables
    # (collate inline, pre-prefetch behavior).
    prefetch_depth: int = 2


@dataclass
class Config:
    encoding: EncodingConfig = field(default_factory=EncodingConfig)
    network: NetworkConfig = field(default_factory=NetworkConfig)
    rnad: RNaDConfig = field(default_factory=RNaDConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def check_network(net: NetworkConfig) -> None:
    """Reject combinations of the temporal knobs that cannot be built."""
    if net.token not in ("mean", "flatten", "square"):
        raise ValueError(f"unknown network.token {net.token!r} "
                         "(expected one of: mean, flatten, square)")
    if net.xlstm_step not in ("prefix", "recurrent"):
        raise ValueError(f"unknown network.xlstm_step {net.xlstm_step!r} "
                         "(expected one of: prefix, recurrent)")
    if net.xlstm_slstm_backend not in ("vanilla", "cuda"):
        raise ValueError(f"unknown network.xlstm_slstm_backend {net.xlstm_slstm_backend!r} "
                         "(expected one of: vanilla, cuda)")
    if net.arch == "resnet" and net.token != "mean":
        raise ValueError("network.token applies to the temporal archs, not resnet")
    if net.token == "square":
        # 64 tokens per frame: the prefix mixers would replay 64x the tokens at
        # every acting step, so only the constant-cost recurrent ones are allowed
        if net.arch not in ("gru", "lstm", "xlstm"):
            raise ValueError(
                f"network.token 'square' needs arch gru, lstm or xlstm, not {net.arch!r}")
        if net.arch == "xlstm" and net.xlstm_step != "recurrent":
            raise ValueError(
                "network.token 'square' with xlstm needs network.xlstm_step 'recurrent'")


def apply_variant(cfg: Config) -> Config:
    """Make the fields that depend on ``encoding.variant`` consistent with it.

    Called once overrides are in place, before a net or an actor is built."""
    variant = cfg.encoding.variant
    if variant not in VARIANTS:
        raise ValueError(f"unknown encoding.variant {variant!r} "
                         f"(expected one of: {', '.join(VARIANTS)})")
    cfg.encoding.frame_channels = VARIANTS[variant]
    check_network(cfg.network)
    if cfg.network.own_view and (variant != "fow" or not cfg.network.aligned_moves):
        raise ValueError("network.own_view needs encoding.variant 'fow' and "
                         "network.aligned_moves")
    if cfg.network.piece_head:
        if variant != "fow":
            raise ValueError("network.piece_head is only built for encoding.variant 'fow'")
        if cfg.rnad.piece_moves < 1:
            raise ValueError("rnad.piece_moves must be at least 1")
    if cfg.rnad.critic_truth or cfg.rnad.material:
        if variant != "fow" or not cfg.rnad.q_critic:
            raise ValueError("rnad.critic_truth and rnad.material need encoding.variant 'fow' "
                             "and rnad.q_critic")
        if cfg.rnad.critic_truth and cfg.network.arch == "resnet":
            raise ValueError("rnad.critic_truth needs a sequence model, not resnet")
        if cfg.rnad.material and len(cfg.rnad.material) != 5:
            raise ValueError("rnad.material needs 5 weights: pawn, knight, bishop, rook, queen")
    if cfg.train.fow_opponent and variant != "fow":
        raise ValueError("train.fow_opponent is only built for encoding.variant 'fow'")
    if variant == "fow":
        if not 0.0 <= cfg.train.fow_opening_share <= 1.0:
            raise ValueError("train.fow_opening_share must be between 0 and 1")
        if (cfg.train.fow_opening_share > 0 and not cfg.train.fow_opening_file
                and not 1 <= cfg.train.fow_opening_moves < min(101, cfg.train.fow_max_turns)):
            # random games seldom last much longer, and they are played again until one does
            raise ValueError("train.fow_opening_moves must be from 1 to 100 and below "
                             "train.fow_max_turns")
        if cfg.train.fow_opponent:
            from .fow.opponents import FOW_BASELINES

            if cfg.train.fow_opponent not in FOW_BASELINES:
                raise ValueError(f"unknown train.fow_opponent {cfg.train.fow_opponent!r} "
                                 f"(expected one of: {', '.join(FOW_BASELINES)})")
            if cfg.network.piece_head:
                raise ValueError("network.piece_head needs self-play, not train.fow_opponent")
        if cfg.train.eval_opponents == TrainConfig().eval_opponents:
            cfg.train.eval_opponents = ("random", "attacker", "stockfish")
        if (cfg.network.arch in ("transformer", "xlstm")
                and cfg.train.fow_max_turns > cfg.network.max_seq):
            raise ValueError(
                f"train.fow_max_turns ({cfg.train.fow_max_turns}) exceeds "
                f"network.max_seq ({cfg.network.max_seq})")
    return cfg


def config_from_dict(data: dict) -> Config:
    """Rebuild a :class:`Config` from a saved ``v<version>/config.json`` manifest.

    Overlays the manifest onto current defaults rather than requiring an exact
    match, so a manifest pinned before a field existed still loads (that field
    keeps its default -- see ``checkpoints.ensure_version_config``). JSON has no
    tuples, so list values are restored to tuples where the default is one.

    This is what lets ``deepnash-bench`` measure the model a run *actually* uses
    instead of the library defaults; benchmarking the wrong architecture gives
    numbers that say nothing about the run you care about.
    """
    from dataclasses import fields, is_dataclass

    cfg = Config()
    for section_field in fields(cfg):
        section = getattr(cfg, section_field.name)
        saved = data.get(section_field.name)
        if not isinstance(saved, dict) or not is_dataclass(section):
            continue
        known = {f.name: f for f in fields(section)}
        for key, value in saved.items():
            if key not in known:
                continue  # manifest from a newer/older schema; ignore extras
            current = getattr(section, key)
            if isinstance(current, tuple) and isinstance(value, list):
                value = tuple(value)
            setattr(section, key, value)
    return cfg
