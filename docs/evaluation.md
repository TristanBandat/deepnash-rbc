# Evaluation

## Tournament

`tools/tournament.py` lets checkpoints and bots play each other and computes an Elo
rating for each. `random` is fixed at 0.

```sh
uv run python tools/tournament.py --model v0.14.0 --dry-run    # how many games?
uv run python tools/tournament.py --model v0.14.0 --workers 8  # one run against all
uv run python tools/tournament.py --model v0.14.0 --vs-top 20  # against the best 20
uv run python tools/tournament.py --leaderboard-only
```

Every game is added to `results/tournament.jsonl`. Running a command again only
plays the games that are missing, so you can stop at any time. Without arguments,
every checkpoint plays every other, which takes long.

| Bot | What it does |
|---|---|
| `random` | Random senses and moves |
| `attacker` | Heads straight for the king |
| `trout` | Plays Stockfish's move on one guessed board |
| `mht` | Follows many possible boards and lets Stockfish vote |

Checkpoints draw their moves at random from their policy, without those below 5%
(`--threshold 0.05`). `--greedy` always takes the most likely move. A good policy
for a game with hidden information is a mixture, and a player without surprises can
be exploited; `tools/policy_eval.py` measures the difference.

[Fog of War](fog-of-war.md) has its own ladder, `--variant fow`. Ratings from the
two cannot be compared.

With `--clearml`, a tournament becomes a ClearML task in
`deepnash-rbc/<variant>/ladder`, with its progress, the leaderboard and the
results file. Each checkpoint's Elo also goes to its training run's task as
`ladder/elo`. `--leaderboard-only --clearml` refreshes those numbers without
playing.

## Move quality

`deepnash-stockfish-eval` plays games and then has Stockfish grade each move on the
true board, which the agent never saw:

```sh
uv run deepnash-stockfish-eval \
    -c checkpoints/v0.14.0/deepnash_async_v0.14.0_70000.pt \
    --num-games 100 --mq-opponent trout mht --json results/eval.json
```

| Column | Meaning |
|---|---|
| `ACPL` | Average loss per move, in hundredths of a pawn. Lower is better |
| `blunder%` | Moves losing at least 200 |
| `top1%` | Moves that were Stockfish's first choice |
| `no-eval` | Positions Stockfish cannot judge, such as a king left in check |

For RBC it also estimates what missing information cost: **A** compares the true
board with a simple guess of what the agent could have believed, **B** the move it
asked for with the one that happened.

These numbers describe chess, not the hidden game: a strong bluff can look like a
blunder. Read them together with the win rate. `--ladder` adds win rates against
Stockfish at different skill levels.

## During training

`--eval-every 10000` plays a few games against the simple bots while training. It is
off by default, because the GPU waits meanwhile.

## Reading the results

- Compare checkpoints, not only the last one. Strength often peaks before the end.
- Train with several seeds. Runs that differ only in their seed can end up further
  apart than runs with different settings.
