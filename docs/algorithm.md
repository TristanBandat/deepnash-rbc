# The algorithm in detail

The exact form of everything on [How it works](how-it-works.md), with the formulas
and the code they are in. Read that page first. Defaults are those of
[`config.py`](configuration.md); paths are relative to `src/deepnash_rbc/`.

## Notation

| Symbol | Meaning |
|---|---|
| `t = 0 … T−1` | The decisions of one player in one game. In RBC, senses and moves alternate |
| `o_t`, `a_t` | Observation and chosen action |
| `π` | Current policy: softmax over the legal actions |
| `μ` | The policy that played the game, with slightly older weights |
| `π_reg` | Regularization policy, a frozen older copy of the network |
| `V_t` | Value output for `o_t` |
| `z` | Result for this player: +1, 0 or −1 |

The only reward is the result: `r_t = 0`, except `r_{T−1} = z`. Nothing is discounted
(`γ = 1`).

## Observations

| | RBC | Fog of War |
|---|---|---|
| Planes per frame | 19 ([list](how-it-works.md#what-the-network-sees)) | 28 ([list](fog-of-war.md#what-the-network-sees)) |
| Decisions per turn | 2 | 1 |
| Code | `encoding/observation.py` | `fow/encoding.py` |

The board is not turned around for Black; a plane tells the network its color. With
`own_view = true` the network turns the frames itself for Black, and its move
outputs back again.

The ResNet's input is the last `history` frames stacked, `[history · planes, 8, 8]`,
with empty frames before the start of the game. With 16 frames of RBC that is 304
planes. Each finished turn is stored once, and the learner rebuilds the stacks on the
GPU. The sequence models get one frame per decision.

## Actions

**Sense:** 64 outputs, one for each square the 3×3 window can be centered on.

**Move:** 4673 outputs, `64 · 73 + 1`:

| Per square | Moves |
|---|---|
| 56 | 8 directions × 7 distances: queen, rook, bishop, king and pawn moves, and promotion to a queen |
| 8 | Knight moves |
| 9 | Promotion to knight, bishop or rook × 3 directions |
| + 1 in total | Passing |

Outputs of illegal actions are set to −∞ before the softmax. RBC supplies the legal
actions of each turn, and `fow/rules.py` does so for Fog of War.

Code: `encoding/moves.py`.

## Network

**ResNet.** `Conv3×3 → BatchNorm → ReLU`, then 6 residual blocks of 128 channels,
each `Conv3×3 → BatchNorm → ReLU → Conv3×3 → BatchNorm`, plus the input, then ReLU.

**Sequence models.** The same kind of encoder with 4 blocks, applied to each frame. Its
average over the board becomes a vector of 128 numbers, which goes through the GRU,
LSTM, Transformer or xLSTM. The result scales and shifts the channels of the
encoder's output (FiLM). They use GroupNorm, so that playing one step at a time gives
the same numbers as training on whole games.

**Outputs**, for both:

| Output | Layers |
|---|---|
| Value | `Conv1×1 → norm → ReLU → Linear(64, 128) → ReLU → Linear(128, 1) → tanh` |
| Sense | `Conv1×1`, one channel |
| Move | `Conv1×1`, 73 channels; passing is a `Linear` on the average over the board. With `aligned_moves = true` the output of a square scores the moves that start there; the default keeps the mixed-up order of the models up to v0.132 |

| Parameters | RBC | Fog of War |
|---|---|---|
| ResNet, 16 frames | 2.14 million | 2.31 million |
| GRU | 1.47 million | 1.48 million |
| LSTM | 1.54 million | 1.55 million |
| Transformer | 1.67 million | 1.68 million |
| xLSTM | 1.49 million | 1.50 million |

Code: `network.py`.

## Reward transformation

```
r'_t = r_t − η · ( log π(a_t|o_t) − log π_reg(a_t|o_t) )        η = eta = 0.2
```

The penalty gives each regularized game a single fixed point. No gradient flows
through it: it only changes the targets below.

Code: `rnad/transform.py`.

## v-trace

It runs backward along each player's own decisions:

```
ρ_t = min( π(a_t|o_t) / μ(a_t|o_t), rho_clip )                  rho_clip = 1
c_t = min( π(a_t|o_t) / μ(a_t|o_t), c_clip )                    c_clip = 1

δ_t = ρ_t · ( r'_t + γ · V_{t+1} − V_t )                        V_T = 0
v_t = V_t + δ_t + γ · c_t · ( v_{t+1} − V_{t+1} )

A_t = ρ_t · ( r'_t + γ · v_{t+1} − V_t )
```

`v_t` is the target for the value output, and `A_t` the advantage of the chosen
action. Both are constants for the gradient.

Code: `rnad/vtrace.py`; the learner's batched version is `_vtrace_fast` in
`rnad/trainer.py`.

## NeuRD

Replicator dynamics make an action more likely when it is better than the average:

```
d/dt π(a) = π(a) · ( Q(a) − Σ_b π(b) · Q(b) )
```

NeuRD follows them by changing the logits `y_a` directly. The loss for one decision is

```
L = − Σ_a  clip_a · adv_a · y_a                                  over legal actions
```

where only `y_a` carries a gradient. A network with a value output alone has no `Q` for
every action, so it is estimated from the chosen one: `Q − V` is `A_t` there and 0
elsewhere. Subtracting the average under π gives

```
adv(chosen) =  A_t · ( 1 − π(chosen) )
adv(other)  = −A_t · π(chosen)                                   Σ_a π(a) · adv_a = 0
```

The clip stops logits from running away. `clip_a` is 0 when `y_a` is beyond ±β and
`adv_a` would push it further, and 1 otherwise (`β = neurd_clip = 2.5`).

With `neurd_center = true`, the average of `y` over the legal actions is subtracted from
each `y_a` first. The clip then depends on the differences between moves and not on a
level they all share. It is off by default.

With `full_action_neurd = false`, only the chosen action is updated, with `A_t` itself.

Code: `rnad/neurd.py`.

### A separate critic

The estimate above gives an action a signal only when it is played. On average the push on
an action is therefore multiplied by its probability, so a good move that is played 7% of
the time is learned at 7% of the speed that NeuRD asks for. With `q_critic = true` a second
network of the same shape, the critic, gives a value `v` and a score `A(a)` for every legal
action:

```
Q(a)   = v + A(a) − Σ_b π(b) · A(b)
adv(a) = Q(a) − v − η · ( log π(a)/π_reg(a) − KL(π ‖ π_reg) )
```

The penalty of the decision itself is exact here, for every action. `Q` of the chosen action
learns `r_t + γ · v_{t+1}` (squared error, weight `value_coef`), where `v_{t+1}` is the
v-trace target of the next decision, computed with `V = v − η · KL`. `q_correction` adds that
fraction of the critic's error on the chosen action to the policy update.

The critic shares no layers with the policy and has its own Adam. The actors never see it.
The policy network's own value output is not trained then. It is off by default, and
continuing a run that had no critic starts one from the policy network.

Two additions, both off by default, tell the critic more about lost pieces:

- `critic_truth = true` also shows it where the enemy pieces really are. A piece that was left
  hanging is then a mistake it can see, and not bad luck, even if the attacker was hidden.
  Only the learner uses the critic, so the policy still sees nothing but its own view. In RBC
  the sense and the move of a turn get the same true board.
- `material` gives weights to the pieces and moves the result to the moves that win or lose
  them. With `Φ = tanh( Σ weight · (own − enemy pieces) )`, each decision's reward gets
  `γ · Φ_{t+1} − Φ_t`, where `Φ` is 0 after the game. Over a game this adds up to `−Φ` of its
  first decision, whatever is played, so the best strategy stays the same. With `c_clip = 1` the
  critic's targets follow the final result and the terms cancel, so it needs a smaller `c_clip`.

Code: `_judged_backward`, `_critic_frames` and `_rewards` in `rnad/trainer.py`, and
`_note_truth` in `selfplay.py`.

## Loss and optimizer

```
loss = ( Σ L ) / N  +  value_coef · ( Σ ( V_t − v_t )² ) / N     value_coef = 1
```

`N` is the number of decisions in the batch, senses and moves together. The gradient's
norm is limited to `grad_clip = 10`, and Adam takes the step with `lr = 5e-5` or the
[schedule](configuration.md#rnad) you set. The rate depends only on the step number,
so a continued run follows the same curve.

A batch is 32 whole trajectories of different lengths. The memory part of a sequence model
calculates whole sequences, so games of similar length are put into blocks, padded to the
longest of the block. All other layers see the real positions only. With `max_batch_frames`,
large batches are split into several with games of similar length, whose gradients are added
up. That gives the same step with less memory.

Code: `_losses_and_backward` and `_apply_update` in `rnad/trainer.py`.

## Changing the regularization policy

Every `iteration_steps = 1000` steps, `π_reg ← π`. One such round approximately solves
one regularized game. In theory the sequence of their fixed points converges to a Nash
equilibrium of the original game (Perolat et al.); with a neural network, and rounds
of fixed length, this is an approximation.

## Two implementations

The learner has a fast, batched version and a plain one that handles each trajectory
separately. `tests/test_learner_equivalence.py` and `tests/test_fow_learner.py` check
that both give the same losses and weights. `--no-fast-learner` uses the plain one.
