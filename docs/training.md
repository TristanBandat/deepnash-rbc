# Training

```sh
uv run deepnash-train-async --history 16 --set rnad.eta=0.5
```

This trains a ResNet on RBC for 80,000 steps with the settings of the strongest
model so far. `--variant fow` trains on [Fog of War](fog-of-war.md) instead.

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
again. A queued run gets the next version that no task on the server has, and
uploads its checkpoints to the ClearML file server. A resume or fork downloads
its starting checkpoint from there. With a `tournament` section, each finished
run queues its tournament on `cpu`, which then keeps only its best `keep_top`
checkpoints.

Before the first queued tournament, put the existing results on the server once
with `tools/tournament.py --variant fow --leaderboard-only --clearml`. Put the
existing checkpoints there with `tools/clearml_backfill.py`.

## Using the machine well

`deepnash-bench` measures how many actors your computer should run. Give it a
version, so that it measures your model and not the defaults:

```sh
uv run deepnash-bench --version 0.59.0 --counts 8,16,30 --actor-games 1,2,4
```

- `--async-actors`: processes playing games, one core each.
- `--actor-games`: games per process. They share one network call, which helps the
  ResNet a lot and the transformer little.
- `train.max_batch_frames`: limits GPU memory for the sequence models by splitting
  large batches. The result stays the same.

`deepnash-train` is a simpler trainer in a single process. It is much slower, but
easier to debug.
