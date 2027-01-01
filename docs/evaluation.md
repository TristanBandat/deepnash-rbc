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

## Which checkpoints to keep

The rating of a single checkpoint is off by up to 100 Elo, while neighbours differ by about
30. So `analysis/checkpoint_bands.py` fits a smooth curve through the ratings of a run and
judges every checkpoint by its own games and its neighbours together:

- A checkpoint goes if it is almost surely more than 100 Elo behind the run's best.
- The steps are split into bands in which the curve moves by at most 50 Elo. Each band keeps
  its best checkpoint, the band with the run's best one keeps three.
- The last checkpoint always stays, so that the run can be trained further.

With `--per-run`, `scripts/clearml_ladder.py` first plays 2 games per pairing with every new
checkpoint, and the rest only with those worth keeping. To delete the others from the ClearML
server:

```sh
uv run --extra clearml --group notebooks python tools/clearml_cleanup.py           # dry run
uv run --extra clearml --group notebooks python tools/clearml_cleanup.py --delete
```

The dry run lists every checkpoint with the reason and draws all runs into
`runs/cleanup/checkpoints.png`, which it opens. Runs in use are left alone, and local copies are never deleted.

Every checkpoint is judged only once. Ratings move with each new game, so judging the kept
ones again would delete a few more every time. `--delete` tags the run with the last judged
step (`cleaned:<step>`). After that, only checkpoints from further training are judged.
`--again v0.139.0` judges a run from scratch.

## Second leaderboard

The tournament plays a new run against a few opponents, always from the normal start,
where many games repeat one memorised line. `tools/leaderboard.py` is a smaller and
stricter comparison, described here for Fog of War ([RBC](#rbc) is below):

- Each run enters with three checkpoints: the last one and its two best others in the
  tournament. A run keeps them until it is trained further, then they are chosen again.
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

While a notebook is open, it watches its files in `results/`: when `tools/clearml_pull.py` fetches new
games, the charts that use them are made again.

The notebook starts with a short summary in words and then answers one question per chart, in
points out of 100 games. Runs that differ only in the seed count as one model. The Elo with its
error bars and every single checkpoint are at the end, under Details.

### Names of the models

The notebooks name a model after its settings, for example `xLSTM enc8 [s64acpom]`: network,
and whatever differs from the usual settings. The letters in brackets are the parts of
the recipe that have proven themselves:

| Letter | Meaning | Setting |
|---|---|---|
| `a` | aligned: each move's score is read at the square it starts from | `network.aligned_moves` |
| `c` | critic: a second network scores every legal move during training | `rnad.q_critic` |
| `p` | played result: how the played move turned out corrects the critic's scores | `rnad.q_correction` |
| `o` | own view: the board is turned to the player's own side | `network.own_view` |
| `m` | material: the reward comes with the moves that win or lose pieces | `rnad.material`, with `rnad.c_clip` 0.3 |

`xLSTM [s64acpom]` is the final recipe. Both notebooks start with it and the steps that led to it.

Before the letters stands what the memory works on, and how wide it is:

| Code | Meaning | Setting |
|---|---|---|
| `s64` | one memory for every square, 64 wide | `network.token` square, `network.square_dim` 64 |
| `f128` | one memory for the board, which is flattened, 128 wide | `network.token` flatten, `network.mixer_dim` 128 |
| `avg` | one memory for the board, from the average over the squares | `network.token` mean |

`avg` alone is 128 wide. Two layers are not mentioned, `f256x4` has 4.

What is still being tested is written out, such as `c_clip0.3` or `+openings`. `ch176` means 176 channels
instead of 128, and `η0.2 from 150k` that the run continues one of the same seed from there with another setting. Once it has proven itself,
give it a letter in `CODES` in `notebooks/fow/fow_models.py` and a row here. Models from before the
corrected move output have no letters in the brackets.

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

### RBC

RBC runs go through the same steps on ClearML when their sweep file has a `tournament`
section: the tournament plays the new run, then `scripts/clearml_leaderboard.py --variant rbc`
adds it to the second leaderboard. `tools/clearml_pull.py --variant rbc --ladder-only` downloads
the results. Four things differ:

- **Openings in the tournament too.** From the normal start, RBC models repeat nearly the
  same game, so more games add little. Both sides play the given moves, but sense as they like.
- **mht instead of misty.** mht, the strongest bot, needs only seconds per game. It plays in
  the leaderboard itself, so there is no third step. The zero of the ratings is trout, which
  is about as strong as the old models.
- **A fixed panel of old runs.** There are more than 50, so ten of them stand for all
  (`RBC_PANEL` in `src/deepnash_rbc/analysis/leaderboard.py`).
- **No games within a run.** Its checkpoints exploit each other: v0.8.0 at 80k won 200 of 200
  games against its own 70k.

The notebook shows points against the panel, where every opponent counts the same, because in
RBC the result depends a lot on who plays:

```sh
uv run --group notebooks marimo edit notebooks/rbc/rbc_leaderboard.py
```

`notebooks/rbc/rbc_elo.py` shows the tournament: the rating of every checkpoint of the new runs, with
the range of the old runs as a grey band.

The games are in `results/tournament_rbc.jsonl` and `results/leaderboard_rbc.jsonl`. The older
`results/tournament.jsonl` holds the 738 models from before the corrected move output and is not
continued on ClearML.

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
