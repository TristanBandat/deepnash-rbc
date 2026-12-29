# Evaluation

## Tournament

`tools/tournament.py` lets checkpoints and bots play each other and computes an Elo
rating for each. `random` is fixed at 0.

```sh
uv run python tools/tournament.py --model v0.14.0 --dry-run    # how many games?
uv run python tools/tournament.py --model v0.14.0 --workers 8  # one run against all
uv run python tools/tournament.py --model v0.14.0 --vs-top 20  # against the best 20
uv run python tools/tournament.py --model v0.14.0 --per-run 2  # against the best 2 of every run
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

## Second leaderboard

The tournament plays a new run against a few opponents, always from the normal start,
where many games repeat one memorised line. `tools/leaderboard.py` is a smaller and
stricter comparison for Fog of War:

- Each run enters with three checkpoints: the last one and its two best others in the
  tournament. A run keeps them once it has entered.
- All of them play each other and the bots, 8 games per pairing from the normal start.
- They also play from the held-out openings in `openings/fow_balanced_test.txt`, with
  both colours and never against their own run: 10 of the 100 openings per pairing,
  other ones for each pairing. `--openings-per-pair 100` plays them all.
- The error bars come from drawing the pairings of runs again.
- It also counts how often a model takes a free piece or the king, leaves its own open,
  repeats a game, and whom it loses to most.

```sh
uv run python tools/leaderboard.py --dry-run
uv run python tools/leaderboard.py --workers 16
uv run --group notebooks marimo edit notebooks/fow/fow_leaderboard.py
```

The notebook starts with a short summary in words and then answers one question per chart, in
points out of 100 games. Runs that differ only in the seed count as one model. The Elo with its
error bars and every single checkpoint are at the end, under Details.

### Names of the models

The notebooks name a model after its settings, for example `xLSTM square 64 enc8 [acpo]`: network,
tokens, size, and whatever differs from the usual settings. The letters in brackets are the parts of
the recipe that have proven themselves:

| Letter | Meaning | Setting |
|---|---|---|
| `a` | aligned: each move's score is read at the square it starts from | `network.aligned_moves` |
| `c` | critic: a second network scores every legal move during training | `rnad.q_critic` |
| `p` | played result: how the played move turned out corrects the critic's scores | `rnad.q_correction` |
| `o` | own view: the board is turned to the player's own side | `network.own_view` |

What is still being tested is written out, such as `c_clip0.3` or `+openings`. Once it has proven itself,
give it a letter in `CODES` in `notebooks/fow/fow_models.py` and a row here. Models from before the
corrected move output have no brackets.

### Files

The games are in `results/leaderboard_fow.jsonl` and what is made from them in
`results/leaderboard_fow_summary.json`. Only missing games are played. On ClearML,
every Fog of War tournament queues `scripts/clearml_leaderboard.py`, which adds the new
run, and `tools/clearml_pull.py` downloads both files.

`scripts/clearml_all_openings.py` plays the other 90 openings for the players the leaderboard has
when it is started. It works in chunks of 30 minutes with low priority: only one chunk is in the
queue at a time, and it stops early when another task waits. `--status` shows how far it is,
`--collect` downloads the games and writes `results/leaderboard_fow_all_summary.json` (ratings) and
`results/leaderboard_fow_all_pairs.json`, which "Who beats whom?" in the notebook uses.

On 29 December 2026 the ladder, the leaderboard and the misty games started again with the models that
have the corrected move output (`network.aligned_moves`, v0.133.0 on) and the bots. The results of the
models before that are in `results/before_fix/`; both notebooks show them in a section of their own.
Their checkpoints are no longer on the ClearML server.

The same checkpoints and bots also play [misty](fog-of-war.md#misty), as many games as against
any other opponent. misty needs a second per move, so its games are in a file of their own,
`results/leaderboard_fow_misty.jsonl`, and not in the ratings. On ClearML, every leaderboard
task queues `scripts/clearml_misty.py` for the games that are missing.

```sh
uv run --group fow-bench python tools/leaderboard.py --misty --workers 8
```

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
