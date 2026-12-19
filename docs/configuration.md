# Configuration

Every setting is a field in `src/deepnash_rbc/config.py`, where comments explain them
in more detail. Set one with `--set section.field=value`, or in a
[campaign](training.md#campaigns). The settings of a finished run are in its
`config.json`.

## `encoding`

| Field | Default | Meaning |
|---|---|---|
| `variant` | `rbc` | The game: `rbc` or `fow`. Also `--variant` |
| `history` | 128 | Frames the ResNet sees. The strongest models use 16. Also `--history` |

## `network`

| Field | Default | Meaning |
|---|---|---|
| `arch` | `resnet` | `resnet`, `gru`, `lstm`, `transformer` or `xlstm`. Also `--arch` |
| `channels` | 128 | Width. Also `--channels` |
| `blocks` | 6 | Depth of the ResNet. Also `--blocks` |
| `enc_blocks` | 4 | Depth of the sequence models' encoder |
| `mixer_dim`, `mixer_layers` | 128, 2 | Size of their memory |
| `nhead` | 4 | Attention heads (`transformer`, `xlstm`) |
| `max_seq` | 512 | Longest game in decisions (`transformer`, `xlstm`) |

## `rnad`

| Field | Default | Meaning |
|---|---|---|
| `eta` | 0.2 | Pull towards the older policy. The strongest model uses 0.5 |
| `iteration_steps` | 1000 | Steps until that policy is replaced |
| `neurd_clip` | 2.5 | Limit for the network's outputs (β) |
| `full_action_neurd` | true | Update all actions, not only the chosen one |
| `rho_clip`, `c_clip` | 1, 1 | Limits for v-trace |
| `lr` | 5e-5 | Learning rate |
| `lr_schedule` | `constant` | `constant`, `linear`, `cosine` or `wsd` (hold, then decay) |
| `lr_warmup`, `lr_decay_start`, `lr_min` | 0 | Details of the schedule |
| `amp` | true | Mixed precision (bf16). Also `--no-amp` |
| `compile_net` | false | Use `torch.compile`. Also `--compile` |

## `train`

| Field | Default | Meaning |
|---|---|---|
| `total_iters` | 80,000 | Learning steps |
| `batch_trajectories` | 32 | Trajectories per step |
| `buffer_capacity` | 4096 | Trajectories kept |
| `async_actors` | 16 | Processes that play. Also `--async-actors` |
| `actor_games` | 1 | Games per process. Also `--actor-games` |
| `max_batch_frames` | 0 | Memory limit for sequence models; 0 is none |
| `weight_broadcast_every` | 20 | Steps between new weights for the actors |
| `checkpoint_every` | 10,000 | Steps between checkpoints |
| `eval_every` | 0 | Steps between test games; 0 is never |
| `fow_max_turns` | 300 | Fog of War: moves per player until a draw |
| `idle_schedule` | true | Pause during working hours |
| `train_start_hour`, `train_stop_hour` | 19, 6 | On working days, train between these hours |
| `train_days` | 0–4 | The working days; Monday is 0 |
| `seed` | 0 | Random seed. Also `--seed` |

## Environment variables

| Variable | Meaning |
|---|---|
| `DEEPNASH_IGNORE_IDLE=1` | Train during working hours too |
| `DEEPNASH_FULL_ACTION_NEURD` | Same as `full_action_neurd` |
| `STOCKFISH_EXECUTABLE` | Path to another Stockfish |
| `RBC_USERNAME`, `RBC_PASSWORD` | Account for the [RBC server](playing.md#on-the-rbc-server) |
