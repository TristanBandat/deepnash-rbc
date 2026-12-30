# Training

```sh
uv run deepnash-train-async --history 16 --set rnad.eta=0.5
```

This trains a ResNet on RBC for 80,000 steps with the settings of the strongest
model so far. For a new model, also add `--set network.aligned_moves=true`: it corrects
[how moves are scored](configuration.md#network). `--variant fow` trains on [Fog of War](fog-of-war.md) instead.

!!! warning "It pauses during working hours"

    By default training stops from 6:00 to 19:00, Monday to Friday, so that the
    computer is quiet. To train right away, set `DEEPNASH_IGNORE_IDLE=1`. To turn
    it off for good, use `--set train.idle_schedule=false`.

!!! tip "Older GPUs"

    Cards without native bf16, such as the RTX 20 series, train about 10 times
    faster with `--no-amp`.

## Changing settings

Common settings have their own option, and every field of the
[configuration](configuration.md) can be set by its path:

```sh
uv run deepnash-train-async \
    --set rnad.eta=0.5 --set train.total_iters=160000 \
    --history 16 --channels 128 --blocks 6 \
    --async-actors 16 --device cuda
```

## Architectures

| `--arch` | Memory of the game |
|---|---|
| `resnet` (default) | The last `--history` observations, stacked |
| `gru`, `lstm` | A hidden state, updated with every decision |
| `transformer` | Attention over all earlier decisions |
| `xlstm` | A stack of xLSTM blocks |

All but `resnet` see the whole game and ignore `--history`:

```sh
uv run deepnash-train-async --arch gru --set network.mixer_dim=256
uv run deepnash-train-async --arch transformer --set network.mixer_layers=2
```

### What the memory sees

By default each decision reaches the memory as one token: the encoder's 8×8 map
averaged over the squares. The memory can then remember *that* a knight was seen,
but not *where*. `network.token` changes that:

| `token` | Into the memory | Back into the board |
|---|---|---|
| `mean` (default) | The map averaged over the squares | One scale and shift per channel |
| `flatten` | The whole map | One scale and shift per channel |
| `square` | One token per square, each with its own memory | A scale and shift per channel *and* square |

`flatten` matters when the memory is wide: a 512-wide memory behind a 128-number
average has little to work with. With `square`, `network.square_dim` sets the width
of each square's memory and `mixer_dim` is unused. It works with `gru`, `lstm` and
`xlstm`:

```sh
uv run deepnash-train-async --variant fow --arch lstm --set network.token=square
uv run deepnash-train-async --variant fow --arch xlstm --set network.token=flatten \
    --set network.mixer_dim=256 --set network.mixer_layers=4 --set network.xlstm_step=recurrent
```

`network.xlstm_step=recurrent` lets an xLSTM play from its own state, so a move
costs the same at the start and the end of a game. The default, `prefix`, runs the
whole game through the network again for every move. That matches training
exactly, while `recurrent` matches it to rounding, but at move 300 it is about six
times slower. Runs from before this setting keep `prefix`.

Measured on the RTX 2080 (fp32, a learner step of 4 games × 150 decisions, acting on
one CPU thread). The L40S is faster, but the ratios hold:

| Fog of War model | Parameters | Learner step | Memory | Move 1 | Move 300 |
|---|---|---|---|---|---|
| LSTM 128×2, `mean` | 1.55 M | 52 ms | 0.59 GB | 1.0 ms | 1.0 ms |
| LSTM 256×4, `flatten` | 5.50 M | 65 ms | 0.67 GB | 2.2 ms | 1.8 ms |
| LSTM 512×4, `flatten` | 13.96 M | 82 ms | 0.83 GB | 5.9 ms | 5.7 ms |
| LSTM, `square` 64×2 | 1.41 M | 58 ms | 0.79 GB | 1.2 ms | 1.1 ms |
| LSTM, `square` 128×2 | 1.87 M | 84 ms | 1.03 GB | 1.4 ms | 1.3 ms |
| xLSTM 128×2, one sLSTM, `prefix` | 1.50 M | 121 ms | 0.65 GB | 1.8 ms | 13.3 ms |
| xLSTM 256×4, `flatten`, mLSTM only | 5.07 M | 54 ms | 0.77 GB | 2.2 ms | 2.1 ms |
| xLSTM 512×6, `flatten`, mLSTM only | 15.30 M | 80 ms | 1.19 GB | 5.4 ms | 5.0 ms |
| xLSTM 256×4, `flatten`, two sLSTM | 5.09 M | 53 ms (217) | 0.74 GB | 2.2 ms | 2.0 ms |
| xLSTM 256×4, `flatten`, sLSTM only | 5.11 M | 51 ms (399) | 0.71 GB | 2.1 ms | 1.9 ms |
| xLSTM, `square` 64×2, mLSTM only | 1.41 M | 114 ms | 2.41 GB | 2.0 ms | 2.0 ms |
| xLSTM, `square` 64×2, one sLSTM | 1.41 M | 95 ms (180) | 2.00 GB | 2.0 ms | 1.9 ms |

An sLSTM block runs its decisions one after another. The learner steps above use our GPU
kernels for that (`network.xlstm_slstm_backend=cuda`), in brackets is the PyTorch loop that is
the default. An xLSTM with `square` needs about three times the memory of the others. If a
batch does not fit, set `train.max_batch_frames`.

## What a run writes

Everything goes to `checkpoints/v<version>/`, where the version is the one in
`pyproject.toml`:

| File | Contents |
|---|---|
| `deepnash_async_v<version>_<step>.pt` | Weights, optimizer and counters, every 10,000 steps |
| `metrics_v<version>.jsonl` | Losses and win rates, one line per step |
| `config.json` | All settings of the run |

A checkpoint only fits the architecture it was trained with. **Raise the version
in `pyproject.toml` before training a different one.** If you forget, the run stops
with an error instead of mixing the two. [Campaigns](#campaigns) do this for you.

The losses tell you whether training is stable, not whether the agent gets
better: both players change at once. For that, [rate the checkpoints](evaluation.md).

## Continuing a run

```sh
uv run deepnash-train-async --resume          # the latest checkpoint of this version
uv run deepnash-train-async --resume PATH     # a certain one
```

Give the same architecture options as before.

## Campaigns

`scripts/train_campaign.py` trains several configurations one after the other and
gives each its own version. A JSON file describes them; `sweeps/` has those used so
far.

```sh
uv run python scripts/train_campaign.py --write-template my-sweep.json
uv run python scripts/train_campaign.py --sweep my-sweep.json --dry-run
uv run python scripts/preflight.py --sweep my-sweep.json
uv run python scripts/train_campaign.py --sweep my-sweep.json
```

`preflight.py` finds errors before a long campaign does. Run it on the computer that
will train. It takes every distinct configuration through training, continuing, the
largest possible batch and a small tournament, and estimates disk space and time. It
writes only to a temporary folder.

`clearml_run.py` does a short form of this by itself on your own computer before it puts a
run into the queue: it trains every run for 30 steps with little self-play, continues it from
its checkpoint, and estimates the GPU memory on the server. If one check fails, nothing is
queued. `--no-check` skips it.

If self-play runs on the learner's GPU, the learner uses at most half of the memory and the
self-play processes 40% together. Whoever needs more works in smaller parts and goes on, with
the same result up to rounding. Only the learner step of the ResNet cannot be split.

```json
{
  "defaults": {"encoding.history": 16, "rnad.eta": 0.5},
  "runs": [
    {"name": "baseline", "bump": "minor", "overrides": {"train.seed": 0}},
    {"name": "longer", "resume": "v0.14.0", "overrides": {"train.total_iters": 160000}},
    {"name": "branch", "from": "v0.14.0@70000", "overrides": {"rnad.lr": 1e-5}}
  ],
  "tournament": {"pair_games": 8, "workers": 8}
}
```

| Key | Meaning |
|---|---|
| `overrides` alone | A new run, with `defaults` applied first |
| `bump` | Which part of the version a new run raises: `minor` (default), `major` or `patch` |
| `resume` | Continues a version in place |
| `from` | Starts a new version from one checkpoint of another |
| `tournament` | Rates each run when it is done. With `keep_top`, **deletes** all but its best checkpoints |

`resume` and `from` take their settings from the original run, not from `defaults`.
Campaigns ignore the working hours above unless you add `--honour-idle`. While one
runs, it changes the version in `pyproject.toml`, and restores it at the end.

## Tracking runs in ClearML

Training, campaigns and the ladder can also report to a ClearML server. This is
off by default, and the files above stay the source of truth.

```sh
uv sync --extra clearml
uv run clearml-init                                   # once per machine: server and keys
uv run deepnash-train-async --clearml                 # one run
uv run python scripts/train_campaign.py --sweep my-sweep.json --clearml
uv run python tools/clearml_backfill.py --since 0.64.0   # import finished runs
```

Every run becomes a task in `deepnash-rbc/<variant>`, with its settings, the
metrics as plots and the checkpoints as models. A campaign is a task in
`deepnash-rbc/campaigns`, with its runs and tournaments as child tasks. The task
id is kept in `checkpoints/v<version>/clearml_task.json`, so `--resume` continues
the same task. Setting `DEEPNASH_CLEARML=1` does the same as `--clearml`. The
other `DEEPNASH_CLEARML_*` settings are described in `src/deepnash_rbc/tracking.py`.
For example, `DEEPNASH_CLEARML_UPLOAD=1` uploads the checkpoints instead of
recording only their path.

### Queued runs

Runs can also wait in a queue on the ClearML server until a `clearml-agent`
worker picks them up. `tools/clearml_agents.sh` sets up two such workers on the
training computer: `gpu` for training and `cpu` for tournaments. The worker
checks out the commit a task names, so push it first.

An agent in Docker mode, such as a shared ClearML installation, needs none of
that setup: each queued task names its image (`python:3.12-bookworm`, or
`DEEPNASH_CLEARML_DOCKER`) and tells the agent in the container to install from
`uv.lock` with the `clearml` extra.

```sh
uv run --extra clearml python scripts/clearml_run.py --sweep my-sweep.json --dry-run
uv run --extra clearml python scripts/clearml_run.py --sweep my-sweep.json --queue gpu
uv run --extra clearml python scripts/clearml_ladder.py --variant fow --model v0.80.0 --queue cpu
```

Each run of the sweep file becomes a task. Its `run` and `overrides` parameters
can be edited in the web interface, so a task can be cloned, changed and queued
again. A queued run gets its version when a worker starts it: the largest
version on the server, raised by the run's `bump`. To repeat a lost run under its old
number, remove the `version:` tag from the old task and queue the run with
`--run NAME --version 0.108.0`. A queued run also
uploads its checkpoints to the ClearML file server. A resume or fork downloads
its starting checkpoint from there. To extend a run of the same sweep, whose version is
not known yet, give the later run `"resume": "after:NAME"`. It then continues the last
checkpoint that the earlier run was meant to reach, and fails if that is missing. With a `tournament` section, each finished
run queues its tournament on `cpu`, which then keeps only its best `keep_top`
checkpoints.

Give short test runs, such as a 2000-step check of a new configuration before
a sweep, `"bump": "patch"` and no `tournament` section. They then get
versions like v0.83.1, and the minor versions stay for real runs.

The SpiraTec ClearML installation also has a project *Queue status* with the
progress and the expected finish time of the whole `gpu` queue.

Before the first queued tournament, put the existing results on the server once
with `tools/tournament.py --variant fow --leaderboard-only --clearml`. Put the
existing checkpoints there with `tools/clearml_backfill.py`.

### Downloading runs

`tools/clearml_pull.py` copies finished runs from the ClearML server to this
computer: the checkpoints, `config.json` and `clearml_task.json` of each run, and
the tournament games in `results/`, with the
[second leaderboard](evaluation.md#second-leaderboard) for Fog of War.

```sh
uv run --extra clearml python tools/clearml_pull.py --dry-run   # list what is missing here
uv run --extra clearml python tools/clearml_pull.py             # every completed Fog of War run
uv run --extra clearml python tools/clearml_pull.py v0.91.0     # one run, or v0.91.0@120000
uv run --extra clearml python tools/clearml_pull.py --ladder-only
```

Add `--variant rbc` for RBC runs. It downloads only what is missing and deletes
nothing. If the local tournament file has games the server does not know, it is
left as it is and the script says so. The `metrics` file is not downloaded: its
curves are in the web interface.

## Using the machine well

Over 90% of self-play is the network, so it matters where that is calculated. This is the
best Fog of War xLSTM on a server with 64 cores and an L40S. A trajectory is one side of a
game:

| Self-play | Learner steps per second | New trajectories per second | Per learner step |
|---|---|---|---|
| 16 processes on the CPU | 15.8 | 135 | 8 |
| 24 processes on the CPU | 13.2 | 176 | 13 |
| 40 processes on the CPU | 7.8 | 128 | 16 |
| 5 processes with 64 games each on the GPU | 13.5 | 190 | 14 |
| 9 processes with 64 games each on the GPU | 11.2 | 318 | 28 |
| 5 processes with 128 games each on the GPU | 13.8 | 219 | 16 |

- `train.actor_device`: `cuda` lets the processes use the learner's GPU, the last three
  rows. It needs `train.actor_games` 64 or 128. More games in fewer processes leave more of
  the GPU to the learner. They also
  need more memory: 7 processes with 128 games and the learner take 32 GB with the usual xLSTM,
  and a larger network ran out of 44 GB. Use 64 games for those.
- `--async-actors`: the number of processes. On the CPU each needs a core, and beyond some
  number, 24 here, they only slow each other and the learner down.
- `--actor-games`: games per process, which share one network call. On the CPU, 4 games
  make a process at most a third faster, and slower if all cores are busy.
- `train.drain_per_cycle`: the most new trajectories a learner step takes. If self-play
  delivers more, it pauses from time to time. Every step then gets exactly this many, and
  runs stay comparable however busy the computer is.
- `train.max_batch_frames`: limits GPU memory for the sequence models by splitting
  large batches. The result stays the same.

To time a model on the server, queue a measurement of a few minutes. It times the learner
step and the whole training with different numbers of processes, and how many cores the
server really gives:

```sh
uv run --extra clearml python scripts/bench_training.py v0.136.0@120000 --queue gpu \
    --actors 5x64 7x64 9x64 --actor-device cuda
```

`deepnash-bench` compares numbers of processes in more detail, on your own computer. Give it
a version, so that it measures your model and not the defaults:

```sh
uv run deepnash-bench --version 0.59.0 --counts 8,16,30 --actor-games 1,2,4
```

`deepnash-train` is a simpler trainer in a single process. It is much slower, but
easier to debug.
