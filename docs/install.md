# Installation

You need:

- **Linux.** It is developed there, and the bundled Stockfish is a Linux program.
- **[uv](https://docs.astral.sh/uv/)**, which installs Python (3.11 to 3.13) and
  all packages.
- **[Git LFS](https://git-lfs.com)**, because Stockfish, two checkpoints and the
  tournament log are stored with it.
- **An NVIDIA GPU** for training. Everything else also runs on the CPU, slower.

```sh
git clone --recurse-submodules https://github.com/TristanBandat/deepnash-rbc.git
cd deepnash-rbc
uv sync --all-extras
uv run deepnash-smoke
```

The last command checks the whole chain on the CPU: it plays a game, runs a
training step and grades a move with Stockfish.

`--recurse-submodules` also fetches StrangeFish2, one of the RBC opponents. If you
cloned without it:

```sh
git submodule update --init third_party/strangefish2
```

## Optional parts

| Command | Adds |
|---|---|
| `uv sync --all-extras` | Flask, for [playing in the browser](playing.md) |
| `uv sync --group notebooks` | TensorBoard, pandas and matplotlib for the [notebooks](development.md#notebooks) |
| `uv sync --group fow-bench` | misty, a strong [Fog of War opponent](fog-of-war.md#misty). Needs `cargo` |

`uv sync` removes what you don't name, so give all the parts you want in one
command.

## Stockfish

A copy is in `tools/stockfish/` and is found by itself. To use another one, set
`STOCKFISH_EXECUTABLE` to its path, or put `stockfish` on your `PATH`; both take
precedence over the bundled copy.

## Checkpoints

The repository contains two old checkpoints, in `checkpoints/v0.2.0/`. Later ones
are not published; their results are on the [results page](results.md).
