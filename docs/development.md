# Development

```sh
uv run pytest            # all tests, a few seconds
uv run deepnash-smoke    # the whole chain on the CPU
```

Tests for misty are skipped unless [it is installed](fog-of-war.md#misty).

## Where things are

| Path | Contents |
|---|---|
| `src/deepnash_rbc/` | The package |
| `encoding/` in it | Observations and moves as numbers |
| `rnad/` in it | The learning method |
| `fow/` in it | Fog of War: rules, observations, player, opponents |
| `analysis/` in it | Stockfish grading, Elo, game archives |
| `scripts/` | Campaigns and the connection to the RBC server |
| `tools/` | Tournament, measurements, Stockfish |
| `sweeps/` | Campaign files |
| `notebooks/` | Interactive analysis |
| `checkpoints/` | One folder for each run |
| `results/` | Tournament games and reports |
| `third_party/` | StrangeFish2 |
| `docs/` | This website |

[How it works](how-it-works.md) names the files behind each part of the method.

## Notebooks

They are [marimo](https://marimo.io) notebooks:

```sh
uv run --group notebooks marimo edit notebooks/rbc/tournament_elo.py
```

`notebooks/rbc/` is for RBC, `notebooks/fow/` for Fog of War.

| Notebook | Shows |
|---|---|
| `rbc/rbc_elo.py` | How the rating of the new RBC runs develops, with model cards, learning curves and "what if" ratings |
| `rbc/tournament_elo.py` | The same for the old RBC runs, from before the fix of the move output |
| `fow/fow_elo.py` | How the rating develops for the Fog of War runs, with a chart per group of variants, model cards, "what if" ratings and games against a checkpoint |
| `fow/fow_leaderboard.py` | The second Fog of War leaderboard, one question per chart |
| `rbc/rbc_leaderboard.py` | The second leaderboard for the new RBC models, against a fixed panel of old ones |
| `rbc/policy_eval.py` | Drawing actions at random against always taking the best |
| `rbc/sense_behavior.py` | Where a model looks, and when |
| `rbc/rbc_games_explore.py` | The bot's games on the RBC server |
| `rbc/rbc_stats.py` | Statistics over all games on the RBC server |

`metrics_to_tensorboard.py` directly in `notebooks/` works for both and converts a run's metrics for
TensorBoard. `metrics_explore.py` and `clean_legacy_metrics.py` in `rbc/` are for metrics files
from before v0.3.0.

## Smaller scripts

Those not described on another page. Each explains its options at the top of the file.

| Script | What it does |
|---|---|
| `scripts/clearml_teach.py` | Diagnosis: teaches a model a habit with labels and watches whether self-play keeps it |
| `scripts/clearml_trace.py` | Diagnosis: measures what each learner step does to the scores of good moves |
| `scripts/bench_training.py` | Time of the learner step and of the whole training by number of self-play processes, here or on the server |
| `scripts/bench_slstm.py` | Speed and accuracy of the ways to run sLSTM blocks on a GPU |
| `scripts/resume_campaign.py` | RBC: trains finished runs on to more steps, by default four sequence models to 240,000. A [campaign](training.md#campaigns) with `resume` is the general way |
| `tools/clearml_eta.py` | When the queued ClearML runs will finish |
| `tools/sync_server.sh` | Copies runs from the training computer without ClearML |
| `tools/sweep_curve.py` | RBC: move quality of each checkpoint of a run |
| `tools/verify_color.py` | RBC: does a model play worse with Black? |
| `tools/tournament_top20.py` | Tournament among the best players of an earlier one |

## This website

It is made from `docs/` with [Zensical](https://zensical.org), and updates itself when
a change reaches `main`. To preview it:

```sh
uvx zensical serve
```

The diagrams come from `docs/diagrams/`, made with [draw.io](https://www.drawio.com).
After changing one that the website shows, export it again:

```sh
drawio --export --format svg --theme light --embed-svg-fonts false --optimize-svg \
    --border 10 --output docs/assets/03-rnad-learner-step.svg \
    docs/diagrams/03-rnad-learner-step.drawio
```

Diagrams 01 and 02 are older than the shared memory for weights: they still show one
queue per actor.
