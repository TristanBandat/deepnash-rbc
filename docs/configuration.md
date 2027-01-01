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
| `max_seq` | 512 | Longest game in decisions (`transformer`, `xlstm`). RBC self-play ends in a draw there, after 256 turns per player |
| `token` | `mean` | What their memory sees: `mean`, `flatten` or `square`. See [training](training.md#what-the-memory-sees) |
| `square_dim` | 64 | Width of each square's memory (`token` `square`) |
| `square_global` | true | Also give each square the averaged map (`token` `square`) |
| `square_readout_blocks` | 1 | Residual blocks over the squares' memories before they reach the board (`token` `square`) |
| `aligned_moves` | false | Read a move's score at the square it starts from. **Switch it on for new runs.** Without it nearly every score is read from an unrelated square, which is how every model up to v0.132 was trained. It stays off by default so that those checkpoints keep working |
| `own_view` | false | Turn the board to the player's own side inside the network, so that both colours share what they learn. Needs `aligned_moves` |
| `value_hidden` | 128 | Width of the hidden layer in the value output |
| `piece_head` | false | Fog of War: also predict which pieces both sides lose soon. Only used in training. The targets are piece counts from the self-play games, without piece values. Logged as `piece_loss` (error) and `piece_explained` (0: no better than always guessing the average, 1: perfect) |
| `xlstm_slstm_at` | `[1]` | Which xLSTM blocks are sLSTM; the rest are mLSTM |
| `xlstm_slstm_backend` | `vanilla` | What runs sLSTM blocks on a GPU: `vanilla` (PyTorch, slow) or `cuda` (own kernels, much faster). Checkpoints work with both |
| `xlstm_conv_kernel` | 4 | Decisions the small convolution inside the xLSTM blocks sees |
| `xlstm_step` | `prefix` | How an xLSTM plays: `prefix` (replays the game) or `recurrent` (keeps its state) |

## `rnad`

| Field | Default | Meaning |
|---|---|---|
| `eta` | 0.2 | Pull towards the older policy. The strongest model uses 0.5 |
| `iteration_steps` | 1000 | Steps until that policy is replaced |
| `neurd_clip` | 2.5 | Limit for the network's outputs (β) |
| `neurd_center` | false | Subtract the average output of the legal moves before that limit (only with `full_action_neurd`) |
| `full_action_neurd` | true | Update all actions, not only the chosen one |
| `q_critic` | false | A second network scores every legal action for the policy update ([algorithm](algorithm.md#a-separate-critic)). About twice the learner's work and memory |
| `q_correction` | 0 | How much the result of the chosen action corrects that score in the policy update, 0 to 1 (`q_critic`) |
| `critic_truth` | false | The critic also sees where the enemy pieces really are. Only the learner uses it, the policy never sees them (`q_critic`) |
| `material` | () | Weights of pawn, knight, bishop, rook and queen. Moves the result to the moves that win or lose pieces, without changing the best strategy ([algorithm](algorithm.md#a-separate-critic)) (`q_critic`) |
| `piece_coef` | 0.5 | Weight of that prediction in the loss (`piece_head`) |
| `piece_moves` | 4 | How many of the player's own moves it looks ahead (`piece_head`) |
| `rho_clip`, `c_clip` | 1, 1 | Limits for v-trace |
| `value_coef` | 1 | Weight of the value loss |
| `gamma` | 1 | Discount per decision; 1 is none |
| `grad_clip` | 10 | Limit for the norm of the gradient |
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
| `actor_device` | `cpu` | Where these processes calculate the network. With `cuda` and 64 games each, a few processes play several times as much as all cores ([training](training.md#using-the-machine-well)) |
| `max_batch_frames` | 0 | Memory limit for sequence models; 0 is none |
| `drain_per_cycle` | 64 | The most new trajectories a learning step takes from self-play |
| `weight_broadcast_every` | 20 | Steps between new weights for the actors |
| `length_bucket_pool` | 1 | Above 1, each batch holds games of similar length, which saves padding for sequence models |
| `checkpoint_every` | 10,000 | Steps between checkpoints |
| `eval_every` | 0 | Steps between test games; 0 is never |
| `eval_games`, `eval_opponents` | 50, three bots | Test games against each opponent, and the opponents |
| `fow_max_turns` | 300 | Fog of War: moves per player until a draw |
| `fow_opening_share` | 0 | Fog of War: share of self-play games that begin with random moves. These moves are not trained on |
| `fow_opening_moves` | 8 | Most random moves per player in such a game; the number is drawn from 1 to this |
| `fow_opening_file` | none | Take the openings of these games from a file instead, such as `openings/fow_balanced.txt` |
| `fow_opponent` | none | Fog of War, only for a diagnosis: play every game against this fixed opponent (`random`, `attacker`, `stockfish` or `misty`) instead of self-play |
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
