[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![Pull Requests][pulls-shield]][pulls-url]
[![MIT License][license-shield]][license-url]
[![closed Pull Requests][closed_pulls-shield]][closed_pulls-url]
[![closed Issues][closed_issues-shield]][closed_issues-url]

<!-- PROJECT LOGO -->
<p align="center">
  <h3 align="center">DeepNash for RBC</h3>
  <p align="center">
    A model-free multi-agent reinforcement learning agent for Reconnaissance Blind Chess (RBC) and Fog of War chess<br/>
    <a href="https://tristanbandat.github.io/deepnash-rbc/"><strong>Explore the docs »</strong></a>
    <br />
    <br />
    <a href="https://github.com/TristanBandat/deepnash-rbc/issues">Report Bug</a>
    ·
    <a href="https://github.com/TristanBandat/deepnash-rbc/issues">Request Feature</a>
  </p>

<!-- TABLE OF CONTENTS -->
<details open="open">
  <summary><h2 style="display: inline-block">Table of Contents</h2></summary>
  <ol>
    <li>
      <a href="#about-the-project">About The Project</a>
      <ul>
        <li><a href="#built-with">Built With</a></li>
      </ul>
    </li>
    <li>
      <a href="#getting-started">Getting Started</a>
      <ul>
        <li><a href="#prerequisites">Prerequisites</a></li>
        <li><a href="#installation">Installation</a></li>
      </ul>
    </li>
    <li><a href="#usage">Usage</a></li>
    <li><a href="#documentation">Documentation</a></li>
    <li><a href="#repository-layout">Repository Layout</a></li>
    <li><a href="#contributing">Contributing</a></li>
    <li><a href="#license">License</a></li>
    <li><a href="#contact">Contact</a></li>
  </ol>
</details>

<!-- ABOUT THE PROJECT -->
## About The Project

The project began as Tristan Bandat's bachelor thesis in the AI program at Johannes
Kepler University Linz, "Regularized Nash Dynamics for Reconnaissance Blind Chess"
(2026). The thesis refers to [version 1.0.0](https://github.com/TristanBandat/deepnash-rbc/releases/tag/v1.0.0);
development continues from there.

The article [Mastering the game of Stratego with model-free multiagent reinforcement
learning](https://www.science.org/doi/10.1126/science.add4679) [[1]](#1) serves as the basis.

> Reconnaissance Blind Chess (RBC) is a chess variant designed for new research in artificial intelligence (AI).
> RBC includes imperfect information, long-term strategy, explicit observations, and almost no common knowledge.
> These features appear in real-world scenarios, and challenge even state of the art algorithms.[[2]](#2)

### Built With

* [PyCharm](https://www.jetbrains.com/pycharm/)
* [Pytorch](https://pytorch.org/)
* [Vim](https://www.vim.org/)

<!-- GETTING STARTED -->
## Getting Started

### Prerequisites

* **Python 3.11–3.13** (developed and run on 3.12).
* **[uv](https://docs.astral.sh/uv/)** for dependency management — the lockfile
  (`uv.lock`) is what makes an environment reproducible.
* **An NVIDIA GPU** for training. Everything else (self-play, evaluation, playing
  against a checkpoint) runs on CPU as well, just slower — pass `--device cpu`
  or `--set train.device=cpu`.
* **Stockfish** is *not* a separate install: a Linux build ships in
  `tools/stockfish/` and is found automatically. Set `STOCKFISH_EXECUTABLE` to
  use your own binary instead. It backs the `trout` and StrangeFish2 opponents
  and the move-quality grading.

### Installation

```sh
git clone --recurse-submodules https://github.com/TristanBandat/deepnash-rbc.git
cd deepnash-rbc
uv sync --all-extras     # locked environment, incl. the local play UI (Flask)
uv run deepnash-smoke    # end-to-end check on CPU
```

`--recurse-submodules` pulls in `third_party/strangefish2`, the vendored
StrangeFish2 bot used as an evaluation opponent. If you already cloned without
it:

```sh
git submodule update --init third_party/strangefish2
```

`uv sync` alone is enough if you do not need the local play UI. The test suite
runs with `uv run pytest`.

<!-- USAGE EXAMPLES -->
## Usage

```sh
uv run deepnash-train-async --history 16 --set rnad.eta=0.5   # train on RBC
uv run deepnash-train-async --variant fow --arch gru          # train on Fog of War chess
uv run python tools/tournament.py --model v0.14.0 --vs-top 20 # rate a run
uv run deepnash-play --checkpoint-dir checkpoints             # play against a model
```

By default, training pauses on weekdays from 6:00 to 19:00. Set
`DEEPNASH_IGNORE_IDLE=1` to train right away.

## Documentation

**Website: https://tristanbandat.github.io/deepnash-rbc/**

- [Installation](docs/install.md)
- [Training](docs/training.md): architectures, continuing runs, campaigns
- [Evaluation](docs/evaluation.md): tournament and move quality
- [Playing](docs/playing.md) in the browser and on the RBC server
- [Fog of War](docs/fog-of-war.md): rules, observations, opponents
- [How it works](docs/how-it-works.md): the method, step by step
- [The algorithm in detail](docs/algorithm.md): all formulas, and where they are in the code
- [Results](docs/results.md)
- [Configuration](docs/configuration.md): all important settings
- [Development](docs/development.md): tests, notebooks, this website

<!-- REPOSITORY LAYOUT -->
## Repository Layout

| Path | Contents |
| --- | --- |
| `src/deepnash_rbc/` | The package: encodings, network, R-NaD learner, actors, evaluation |
| `scripts/` | Campaign driver, ladder connector, the reconchess bot entry point |
| `tools/` | Tournament / Elo tooling, analysis helpers, bundled Stockfish |
| `sweeps/` | Campaign manifests, one per experiment round |
| `checkpoints/` | Per-run `v<version>/` folders: weights, metrics, pinned `config.json` |
| `results/` | Tournament game log and evaluation reports |
| `third_party/` | Vendored opponent bots (StrangeFish2, as a submodule) |
| `tests/` | pytest suite |
| `docs/` | The website |

<!-- ROADMAP -->
## Roadmap

See the [open issues](https://github.com/TristanBandat/deepnash-rbc/issues) for a list of proposed features (and known issues).

<!-- CONTRIBUTING -->
## Contributing

Contributions are what make the open source community such an amazing place to learn, inspire, and create.<br>
Any contributions you make are **greatly appreciated**.

1. Fork the Project
2. Create your Feature Branch (`git checkout -b feature/AmazingFeature`)
3. Commit your Changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the Branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

Distributed under the MIT License. See `LICENSE` for more information.

<!-- CONTACT -->
## Contact

Tristan Bandat - [@TBandat](https://twitter.com/TBandat)

Project Link: [https://github.com/TristanBandat/deepnash-rbc](https://github.com/TristanBandat/deepnash-rbc)

<!-- ACKNOWLEDGEMENTS 
## Acknowledgements

* []()
* []()
* []()

-->

<!-- References -->

## References

<a id="1">[1]</a>
Julien Perolat et al. ,Mastering the game of Stratego with model-free multiagent reinforcement learning.<br>
Science378,990-996(2022).DOI: [10.1126/science.add4679](https://www.science.org/doi/10.1126/science.add4679)

<a id="2">[2]</a>
Reconnaissance Blind Chess (RBC) by The Johns Hopkins University Applied Physics Laboratory LLC.<br>
More information: [https://rbc.jhuapl.edu/](https://rbc.jhuapl.edu/)

<!-- MARKDOWN LINKS & IMAGES -->
<!-- https://www.markdownguide.org/basic-syntax/#reference-style-links -->
[contributors-shield]: https://img.shields.io/github/contributors/TristanBandat/deepnash-rbc.svg?style=for-the-badge
[contributors-url]: https://github.com/TristanBandat/deepnash-rbc/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/TristanBandat/deepnash-rbc.svg?style=for-the-badge
[forks-url]: https://github.com/TristanBandat/deepnash-rbc/network/members
[stars-shield]: https://img.shields.io/github/stars/TristanBandat/deepnash-rbc.svg?style=for-the-badge
[stars-url]: https://github.com/TristanBandat/deepnash-rbc/stargazers
[issues-shield]: https://img.shields.io/github/issues/TristanBandat/deepnash-rbc.svg?style=for-the-badge
[issues-url]: https://github.com/TristanBandat/deepnash-rbc/issues
[pulls-shield]: https://img.shields.io/github/issues-pr/TristanBandat/deepnash-rbc.svg?style=for-the-badge
[pulls-url]: https://github.com/TristanBandat/deepnash-rbc/pulls
[license-shield]: https://img.shields.io/github/license/TristanBandat/deepnash-rbc.svg?style=for-the-badge
[license-url]: https://github.com/TristanBandat/deepnash-rbc/blob/main/LICENSE
[closed_pulls-shield]: https://img.shields.io/github/issues-pr-closed/TristanBandat/deepnash-rbc?style=for-the-badge
[closed_pulls-url]: https://github.com/TristanBandat/deepnash-rbc/pulls?q=is%3Apr+is%3Aclosed
[closed_issues-shield]: https://img.shields.io/github/issues-closed/TristanBandat/deepnash-rbc?style=for-the-badge
[closed_issues-url]: https://github.com/TristanBandat/deepnash-rbc/issues?q=is%3Aissue+is%3Aclosed
