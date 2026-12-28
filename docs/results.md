# Results

All for RBC, as of [version 1.0.0](https://github.com/TristanBandat/deepnash-rbc/releases/tag/v1.0.0). [Fog of War](fog-of-war.md) is still being worked on and has no results here yet.

## Internal ladder

Every checkpoint against every other and the bots, about 1.3 million games.
`random` is 0. The nine strongest runs, each with its best checkpoint, and the bots:

| Player | Elo | Model |
|---|---|---|
| v0.14.0, step 70,000 | **894** | ResNet, η = 0.5 |
| v0.8.0, step 80,000 | 871 | ResNet, η = 0.2 |
| v0.22.0, step 50,000 | 871 | ResNet, η = 0.2, learning rate 1e-4 |
| v0.23.0, step 70,000 | 852 | ResNet, η = 0.2, seed 2 |
| v0.52.0, step 50,000 | 842 | ResNet, η = 0.5 |
| v0.13.0, step 60,000 | 837 | ResNet, η = 0.3 |
| v0.36.0, step 80,000 | 835 | ResNet with 192 channels, η = 0.2 |
| v0.62.0, step 30,000 | 835 | Transformer, η = 0.5, seed 1 |
| v0.42.0, step 100,000 | 835 | Transformer, η = 0.5 |
| `mht` | 811 | Bot: many boards and Stockfish |
| `trout` | 339 | Bot: one board and Stockfish |
| `random` | 0 | Bot |

Unless noted, the ResNets have 6 blocks of 128 channels. They see the last 16 frames. The full list
is in `results/tournament_leaderboard.txt`.

!!! note "`mht` is still the stronger player"

    The ladder says how well a player does against the whole field, most of which are
    checkpoints of this project. In direct games `mht` is ahead: it won 64 of 100
    against v0.14.0, and it leads a second ladder of only the top 20 clearly
    (`results/tournament_top20_leaderboard.txt`).

## Move quality

v0.14.0 at step 70,000, always playing its most likely action, 100 games against
each bot:

| Opponent | Won | Average loss per move | Blunders | Stockfish's first choice |
|---|---|---|---|---|
| `trout` | 83% | 224 | 41.7% | 8.9% |
| `mht` | 36% | 172 | 34.5% | 3.9% |

Loss is in hundredths of a pawn, on the true board. The agent doesn't see that board,
so a high number is expected; see [how to read these](evaluation.md#move-quality).
Reports on other checkpoints are in `results/`.

## What to keep in mind

- **Seeds matter.** v0.52.0 and v0.53.0 differ only in the seed, yet peak at 842
  (step 50,000) and 813 (step 100,000).
- **The last checkpoint is rarely the best one.** v0.14.0 was trained for 80,000 steps
  and peaked at 70,000.
- The Elo scale belongs to this ladder. It can't be compared with the ratings on the
  RBC server.
