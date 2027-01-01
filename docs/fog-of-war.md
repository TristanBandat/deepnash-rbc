# Fog of War

The same agent can be trained on Fog of War chess, as played on Chess.com. This part
is newer than the thesis and still being worked on. The strongest model so far is v0.139.0
at 200,000 steps, an xLSTM with all of the [recommended settings](#recommended-settings).

```sh
uv run python scripts/train_campaign.py --sweep sweeps/sweep_fow_acpo_design.json --dry-run
uv run python tools/tournament.py --variant fow --dry-run
uv run deepnash-stockfish-eval -c CHECKPOINT --mq-opponent attacker stockfish
```

!!! warning "Switch on `network.aligned_moves`"

    Up to v0.132 the network read nearly every move's score from an unrelated square.
    `--set network.aligned_moves=true` corrects that. It is off by default only so that
    older checkpoints keep playing as they were trained, and the results of the earlier
    sweeps below were measured without it.

## Recommended settings

Four settings make up the recipe. All are off by default, so switch them on in new runs:

| Setting | What it does | Gain in direct games at 40,000 steps |
|---|---|---|
| `network.aligned_moves` true | Reads each move's score at the square it starts from | 86 of 100 against the same model without it (at 120,000 steps), two seeds |
| `rnad.q_critic` true | A second network scores every legal move, only in training | 59 of 100, one seed |
| `rnad.q_correction` 1.0 | How the played move turned out corrects those scores | 82 of 100, one seed |
| `network.own_view` true | Turns the board to the player's own side | 58 to 63 of 100, two seeds |

Each row is compared with the settings of the rows above it. The second network makes a
learner step take about twice as long, and it needs a smaller `train.max_batch_frames`.

Training pays off until about 160,000 steps. At 120,000, v0.139.0 scores 75 of 100 against
itself at 40,000. At 200,000 it scores 57 against itself at 120,000, but only 51
against itself at 160,000. v0.136.0, trained without the last setting, stopped improving at a
similar point. On a server, let self-play
[use the GPU](training.md#using-the-machine-well), which makes training about twice as fast.

The network is an xLSTM with a memory of width 64 for every square
(`network.token` `square`). With the first three settings, the ResNet scores 25 to 31 of 100
against it after as many steps, but trains 3.3 times as fast. A deeper encoder (8 instead of
4 blocks) brought nothing at 40,000 steps. The [learning rule](algorithm.md) page explains the
second network, and [Evaluation](evaluation.md#names-of-the-models) the letters `[acpo]` that
stand for these settings in the model names.

## Sweeps

The [campaigns](training.md#campaigns) so far, all in `sweeps/`:

**Network and memory**

| Sweep | Runs | Question |
|---|---|---|
| `sweep_fow_resnet.json` | 10 | Do the ResNet findings from RBC hold here? η 0.5 or 0.2; 8, 16 or 32 frames |
| `sweep_fow_lstm.json` | 8 | LSTM and xLSTM, each with two learning rates |
| `sweep_fow_bigger_mixer.json` | 10 | Does a bigger memory, or one per square, play better? LSTM and xLSTM (mLSTM only, mixed, sLSTM only) |
| `sweep_fow_token_replication.json` | 10 | More seeds for the most important runs of `sweep_fow_bigger_mixer.json` |
| `sweep_fow_encoder_depth.json` | 6 | Does a deeper encoder play better? The model and openings of `sweep_fow_openings.json`, which has 4 residual blocks, with 8 or 16 |
| `sweep_fow_larger_xlstm.json` | 3 | The model with 8 encoder blocks and a larger xLSTM (128 per square, 4 blocks) |
| `sweep_fow_enc16_240k.json` | 1 | v0.108.0, a model with 16 encoder blocks, trained on from 120,000 to 240,000 steps |

**Starting positions**

| Sweep | Runs | Question |
|---|---|---|
| `sweep_fow_openings.json` | 3 | Does an xLSTM play better if half of its games start from [balanced openings](#training-from-balanced-openings)? |
| `sweep_fow_random_openings.json` | 3 | Does an xLSTM learn as much without the balanced openings? The model with 8 encoder blocks from `sweep_fow_encoder_depth.json`, with up to 30 random moves in half of its games, and it also predicts which pieces are lost soon |

**Learning rule**

| Sweep | Runs | Question |
|---|---|---|
| `sweep_fow_piece_head.json` | 1 | Does a small ResNet (the settings of v0.66.0) learn more if it also predicts which pieces are lost soon? |
| `sweep_fow_centred_scores.json` | 2 | Does a small ResNet (the settings of v0.66.0) learn more if the outputs are centred before their limit (`rnad.neurd_center`)? |
| `sweep_fow_batch128_timing.json` | 1 | Only a timing test for `sweep_fow_batch128.json` |
| `sweep_fow_batch128.json` | 2 | Does a small ResNet (the settings of v0.66.0) learn more with 128 instead of 32 trajectories per learner step? |
| `sweep_fow_batch128_160k.json` | 1 | v0.120.0, a run with 128 trajectories per learner step, trained on from 80,000 to 160,000 steps |
| `sweep_fow_cclip.json` | 2 | Does a small ResNet (the settings of v0.66.0) learn more if moves are judged more by the value estimate and less by the final result (`rnad.c_clip` 0.6)? |
| `sweep_fow_learning_rule.json` | 10 | The same model with a looser score limit (`rnad.neurd_clip`), a lower `rnad.c_clip`, both, or a weaker value loss (`rnad.value_coef`), and a third seed |
| `sweep_fow_low_lr.json` | 4 | v0.66.0 and v0.92.0 trained on for 20,000 steps, with a fifth of their learning rate and with the unchanged one. Short tests |

**With the corrected move output**

| Sweep | Runs | Question |
|---|---|---|
| `sweep_fow_aligned.json` | 3 | Do the xLSTM of v0.92.0 and the ResNet of v0.66.0 learn more if every move is scored at the square it starts from (`network.aligned_moves`)? |
| `sweep_fow_q_critic.json` | 2 | Does the corrected xLSTM learn more if a second network scores every legal move (`rnad.q_critic`)? Short tests |
| `sweep_fow_q_correction_120k.json` | 2 | The second network together with the played move's result (`rnad.q_correction`): longer, and a second seed |
| `sweep_fow_q_correction_own_view.json` | 4 | That recipe with the board turned to the player's own side: a second seed, and longer |
| `sweep_fow_resnet_130k.json` | 1 | Is the xLSTM still ahead of the ResNet after the same training time? |
| `sweep_fow_q_correction_240k.json` | 1 | Does even longer training help that recipe? |
| `sweep_fow_q_correction_design.json` | 6 | Which setting learns most with that recipe? Short runs: the board turned to the player's own side, the ResNet, `c_clip` 0.3, a deeper encoder, one memory for the whole board, or larger squares |
| `sweep_fow_acpo_design.json` | 7 | What still helps on top of the full recipe, with the board turned to the player's own side? Short runs: `c_clip` 0.3, one memory for the whole board, larger squares, or an LSTM |
| `sweep_fow_acpo_deeper_240k.json` | 1 | Does the full recipe get further with 8 instead of 4 encoder blocks over 240,000 steps? |
| `sweep_fow_scaling.json` | 4 | Does strength grow with the size of the network and the number of games? The final recipe with half and double the weights, two seeds each |
| `sweep_fow_games_per_step.json` | 1 | Does the full recipe learn more with 40 instead of 20 new games per learner step? |

**Diagnosis only**

| Sweep | Runs | Question |
|---|---|---|
| `sweep_fow_vs_attacker.json` | 1 | A diagnosis, not a self-play model: can v0.66.0 learn to beat `attacker` if it trains only against it (`train.fow_opponent`)? |

Checkpoints know which game they were trained on. The two games have separate
ladders, and a checkpoint is refused on the wrong one.

## Rules

- You see your own squares and every square your pieces can move to.
- A piece that blocks your pawn stays hidden. You only notice that the pawn can't
  move.
- If you can capture en passant, you see the pawn for that turn.
- There is no check. You may leave your king in danger, and castle out of, through
  and into it.
- Capturing the king wins.

Chess.com's pages do not cover two cases. They follow the
[Obscuro paper](https://arxiv.org/abs/2506.01242), and are constants in
`src/deepnash_rbc/fow/rules.py`:

- The third repetition of a position, and 50 moves without a capture or pawn move,
  are draws at once. Bare kings play on.
- A player who has no move loses.

In training, a game also ends as a draw after 300 moves per player
(`train.fow_max_turns`).

## Starting positions

By default every self-play game starts from the normal position. Two options let a share
of the games (`train.fow_opening_share`) begin with moves that are already decided:
random ones, or openings from a file (`train.fow_opening_file`). Both players see these
moves as history, but they are never trained on.

`openings/fow_balanced.txt` holds balanced positions after 4 to 12 moves per side, in
which Stockfish chose the moves. Training with it uses outside chess knowledge for the
starting positions, though not for any move the network learns from.
`openings/fow_balanced_test.txt` is kept for testing and shares no position with it.

```sh
uv run python tools/make_fow_openings.py --out openings/fow_balanced.txt \
    --exclude openings/fow_balanced_test.txt
```

### Training from balanced openings

From the normal start, half of the games between two models are over by move 6, and about
40% are exact repeats of earlier ones. A model can win many of them with a few memorised
lines, and it sees few other positions. `sweeps/sweep_fow_openings.json` tests whether
other starting positions help. It has three runs, with seeds 0, 1 and 2:

- **Model**: the same as v0.92.0, an xLSTM with one mLSTM and one sLSTM block and a memory
  of width 64 for each square, trained for 120,000 steps.
- **Change**: half of the self-play games (`train.fow_opening_share` 0.5) start from
  `openings/fow_balanced.txt`, the other half from the normal position.
- **Openings**: 5,000 lines of 4 to 12 moves per side, 7.6 on average, with White to move.
  Each move was drawn from Stockfish's five best, at most 0.35 pawns below the best one.
  Material is level, nobody is in check, and Stockfish rates the position within half a
  pawn of equal. It sees the whole board, so in Fog of War one side may still have the
  easier game.

Compare them with v0.92.0 on the *openings* board of the
[second leaderboard](evaluation.md#second-leaderboard), whose 100 test openings are not used
for training. Besides the score, look at how often a model takes a free piece and how it
does against `attacker`: better openings alone need not improve these. v0.92.0 is a single
run, and two seeds of one model are typically 5 points out of 100 apart, so a small
difference shows nothing.

## What the network sees

One frame per turn, of 28 planes of 8×8:

| Planes | Contents |
|---|---|
| 0–5 | Own pieces, by type |
| 6–11, 12 | Enemy pieces visible now; all squares visible now |
| 13–18, 19 | The same right after our last move |
| 20, 21 | Where we just lost a piece; where we captured one |
| 22, 23 | Our last move, from and to |
| 24 | En passant square, if we can capture there |
| 25, 26 | Our castling rights |
| 27 | Our color |

Both views are needed: a piece seen right after our move may be hidden again when it
is our turn. Players are handed only these observations, never the board.

## Opponents

| Bot | What it does |
|---|---|
| `random` | Random moves |
| `attacker` | Takes a visible king, else the most valuable visible piece |
| `stockfish` | Plays Stockfish's move on one guessed board: what it sees, and the rest where it was last seen |
| `misty` | Searches over the possible positions |

### misty

[misty](https://github.com/brianhliou/misty) is a separate program modelled on
Obscuro. It is the strongest opponent here, and optional: installing it compiles its
Rust part, so it needs `cargo`. Its license is GPL-3.0, unlike the MIT license of this
repository.

```sh
uv sync --all-extras --group fow-bench
uv run --group fow-bench python tools/tournament.py --variant fow \
    random attacker stockfish misty --pair-games 8
```
