# Playing

## Against a checkpoint, in the browser

```sh
uv run deepnash-play --checkpoint-dir checkpoints
```

Then open <http://127.0.0.1:8000>. Each turn you first click where to look, then
make your move. Enemy pieces are shown where you last saw them. This is for RBC
only, and needs the `ui` extra (`uv sync --all-extras`).

## Fog of War, in a notebook

```sh
uv run --group notebooks marimo edit notebooks/fow/fow_elo.py
```

Pick a checkpoint and a colour under *Play against a model*. When the game is over,
you can step through it and see what each side saw.

## On the RBC server

The bot can play on the [official ladder](https://rbc.jhuapl.edu/). Put your bot
account into a file called `.env` in the repository, which git ignores:

```sh
RBC_USERNAME=<your bot account>
RBC_PASSWORD=<your password>
```

Without a password there, you are asked for it. Then:

```sh
uv run python scripts/rc_connect.py
```

Which checkpoint plays, and how, is in `rbc_connect.json`. That file is in git, so
its history shows what was playing when.

| Key | Meaning |
|---|---|
| `checkpoint` | The model |
| `device` | `cuda`, `cpu`, or `null` to choose by itself |
| `greedy` | `true` always takes the most likely action |
| `sample_threshold` | Leaves out actions below this probability |
| `server_url` | The server |
| `ranked` | Play ranked games |
| `keep_version` | Don't report a new version of the bot |
| `max_concurrent_games` | Games at the same time |

For a single start, `DEEPNASH_CKPT`, `DEEPNASH_DEVICE`, `DEEPNASH_GREEDY` and
`DEEPNASH_SAMPLE_THRESHOLD` replace the values in the file.
