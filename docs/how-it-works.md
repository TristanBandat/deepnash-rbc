# How it works

In a game with hidden information there is usually no single best move: whoever
always does the same can be read. The goal is a **Nash equilibrium**, a mixture of
actions that no opponent can exploit. Plain self-play tends to run in circles
instead, like a player going from rock to paper to scissors. DeepNash's answer is
**R-NaD** (Regularized Nash Dynamics), and this project applies it to RBC.

This page gives the idea; [the algorithm in detail](algorithm.md) has every formula.

## The big picture

```mermaid
flowchart LR
  subgraph CPU["Actors (many processes)"]
    G["Self-play games<br>current network on both sides"]
  end
  subgraph GPU["Learner (GPU)"]
    B["Replay buffer<br>4096 trajectories"] --> L["R-NaD step<br>32 trajectories"]
    L --> N["Network"]
    N -. "every 1000 steps" .-> R["Regularization<br>policy"]
    R --> L
  end
  G -- "trajectories" --> B
  N -- "weights, every 20 steps" --> G
```

Actors send finished games to the learner, which trains without waiting for them. They
pause only while the learner has enough games waiting. They calculate the network on the
CPU or, much faster, on the learner's GPU
([training](training.md#using-the-machine-well)). New weights go into one block of shared
memory that all actors read. The actors are therefore always slightly behind; step 2 below
corrects for that.

Code: `async_train.py`, `selfplay.py`, `infer.py`, `weights.py`, `replay.py`.

## What the network sees

For RBC, each decision is described by 19 planes of 8×8, all zeros and ones:

| Planes | Contents |
|---|---|
| 0–5 | Own pieces, by type |
| 6–11, 12 | Enemy pieces found by the latest sense; the squares it covered |
| 13, 14 | Where we just lost a piece; where we captured one |
| 15, 16 | Our last move, from and to |
| 17 | The last move was cut short |
| 18 | Our color |

Own pieces are always known. Enemy pieces appear only when sensed, and nothing
estimates where the others are. A single frame is not enough to play well, so the
network needs a memory: the ResNet gets the last frames stacked, and the sequence
models (GRU, LSTM, Transformer, xLSTM) keep a state through the game.

Code: `encoding/observation.py`. For Fog of War, see [its page](fog-of-war.md#what-the-network-sees).

## What the network answers

```
frames -> residual blocks -> value   1 number in [-1, 1]: who is winning
                          -> sense   64 numbers: where to look
                          -> move    4673 numbers: what to play
```

Moves use AlphaZero's encoding: 73 kinds of move from each of the 64 squares, plus
one for passing. Impossible actions are removed, and the rest become probabilities
from which the agent draws. Fog of War uses neither the sense output nor the pass.

Code: `network.py`, `encoding/moves.py`, `agent.py`.

## From a game to training data

Each player's decisions in one game form a *trajectory*. Every step stores what was
seen, what was allowed, what was chosen and how likely that was. The only reward
comes at the end: +1, 0 or −1.

Click a diagram to see it in full size.

[![Anatomy of a trajectory](assets/05-trajectory-anatomy.svg){ style="background: white" }](assets/05-trajectory-anatomy.svg)

## One learning step

[![One learner step](assets/03-rnad-learner-step.svg){ style="background: white" }](assets/03-rnad-learner-step.svg)

The diagrams use the settings of the strongest model, such as η = 0.5; the default
in the code is 0.2.

### 1. Change the reward

```
r'_t = r_t − η · ( log π(a_t) − log π_reg(a_t) )
```

Moving away from a fixed older policy, π_reg, costs something. That gives the changed
game a single solution that learning settles on instead of circling. η says how strong
the pull is.

Code: `rnad/transform.py`.

### 2. Estimate and improve

**v-trace** works out how good each decision was. The games come from slightly older
weights, so each step is weighted by how likely the current policy would have made the
same choice. The weights are limited to 1.

**NeuRD** then raises the outputs of good actions and lowers the others. It changes the
raw outputs rather than the probabilities, so an action that has become rare can still
return quickly. From the advantage `A` of the chosen action, every allowed one is
updated:

```
chosen action:   A · (1 − π(chosen))
other actions:  −A · π(chosen)
```

An output that is already beyond ±β (2.5) is not pushed further, which keeps the
policy from becoming too certain.

The value output learns from the same targets, with a squared error.

Code: `rnad/vtrace.py`, `rnad/neurd.py`, `rnad/trainer.py`.

??? note "v-trace in detail"

    [![v-trace step by step](assets/08-vtrace-math.svg){ style="background: white" }](assets/08-vtrace-math.svg)

### 3. Move the target

Every 1000 steps, π_reg becomes the current policy. Each such round solves one
changed game, and the sequence of their solutions leads towards an equilibrium of the
real one. That holds in theory; with a neural network it is an approximation.

## Differences from DeepNash

- A ResNet instead of a U-Net, since a chessboard is small.
- v-trace runs along each player's own decisions, instead of DeepNash's two-player
  version.
- Optional sequence models instead of stacked frames.
- A single GPU.
