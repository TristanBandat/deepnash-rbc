"""Skill evaluation against fixed baseline opponents.

This is the metric that actually measures whether the agent is getting better at
RBC (unlike the self-play losses, which are relative to a moving target). We play
the current network -- by default GREEDILY (argmax), so evaluation is deterministic
given the opponent; set ``train.eval_sample=True`` to sample the masked softmax
instead -- against reconchess's bundled bots, as both White and Black,
and report win/draw/loss rates plus average game length.

Baselines:
  random   -- RandomBot: random legal sense + move. The floor; should be crushed
              quickly once anything is learned.
  attacker -- AttackerBot: makes a beeline for the king. Weak but not trivial.
  trout    -- TroutBot: Stockfish-backed, explicitly pinned to UCI Skill Level 20
              (maximum strength). Used whenever a Stockfish binary can be
              resolved -- STOCKFISH_EXECUTABLE, `stockfish` on PATH, or the copy
              bundled in tools/stockfish/ -- which is then exported as
              STOCKFISH_EXECUTABLE so reconchess's TroutBot picks it up.
              This is the meaningful "is it actually playing chess" bar.
Heavyweight opponents -- NOT training baselines (too slow for the in-training
loop; deliberately kept out of eval_opponents). They are available through
_make_opponent for the stockfish-eval move-quality report only, i.e.
`deepnash-stockfish-eval --mq-opponent <name>`:
  mht          -- reconchess-tools MhtBot: exhaustive multi-hypothesis board
                  tracking + a Stockfish ranked-choice vote. The open reference
                  implementation of the RBC "Oracle"-class algorithm.
  strangefish2 -- StrangeFish2, NeurIPS 2021 (ginoperrotta/reconchess-strangefish2).
                  Ships no PyPI package, so it is vendored as a git submodule under
                  third_party/ (run `git submodule update --init` once).
Both need Stockfish.
"""

from __future__ import annotations

import os
from typing import Dict, List

import chess
import torch
from reconchess import LocalGame, play_local_game
from reconchess.bots.attacker_bot import AttackerBot
from reconchess.bots.random_bot import RandomBot

from .agent import RNaDPlayer
from .config import Config
from .fow.opponents import make_fow_opponent
from .fow.play import play_fow_game
from .fow.player import FowPlayer
from .network import DeepNashNet


def _ensure_stockfish() -> str | None:
    """Resolve a Stockfish binary (env var, PATH, or the bundled tools/stockfish/)
    and export STOCKFISH_EXECUTABLE so reconchess's TroutBot finds it. Returns the
    path, or None if no engine is available. A user-set env var is left untouched."""
    from .analysis.engine import STOCKFISH_ENV_VAR, resolve_engine_path

    path = resolve_engine_path()
    if path:
        os.environ.setdefault(STOCKFISH_ENV_VAR, path)
    return path


def _make_trout():
    """Build the default TroutBot opponent, explicitly at maximum strength.

    We reuse ``TunableTroutBot`` (analysis/ladder.py) pinned to UCI Skill Level 20
    so the headline "vs trout" stats are always measured against a full-strength
    engine -- configured explicitly rather than trusting Stockfish's default.
    TunableTroutBot also hardens stock TroutBot for RBC: belief boards are
    frequently illegal as standard chess (missing enemy king, side-not-to-move
    left in check, ...) and Stockfish *segfaults* on many such positions, so it
    gates every engine query behind ``board.is_valid()`` (falling back to a
    random legal move) and revives a dead engine mid-game instead of silently
    passing for the rest of the game."""
    _ensure_stockfish()
    from .analysis.ladder import TunableTroutBot

    return TunableTroutBot(skill_level=20)


def _make_mht():
    """Build reconchess_tools' MhtBot, hardened the same way as trout.

    Stock MhtBot has two fatal failure modes, both rooted in MHT hypothesis
    boards (its ``vote()`` grades every hypothesis with Stockfish):

      * a hypothesis in which one of our earlier captures happened to take the
        enemy king is kept by the tracker (only the capture *square* is checked),
        so ``board.king()`` returns None and ``board.attackers(..., None)``
        raises ``TypeError: list indices must be integers ...``, aborting the game;
      * hypotheses that are illegal as standard chess without being
        opponent-in-check (e.g. impossible check configurations RBC produces)
        reach ``engine.analyse`` unguarded; Stockfish segfaults on them
        (exit code -11) and MhtBot never restarts its engine.

    We prune such boards before each move -- keeping otherwise-invalid boards on
    which the enemy king is capturable, since ``vote()`` resolves those without
    consulting the engine -- and revive a dead engine instead of aborting.
    Dropping hypotheses is already MhtBot policy (it truncates to 3000 boards)."""
    import random

    import chess.engine

    _ensure_stockfish()  # reconchess_tools.stockfish reads the env var at import
    from reconchess_tools.example_bot import bot
    from reconchess_tools.example_bot.bot import MhtBot
    from reconchess_tools.stockfish import create_engine

    bot.tqdm = iter  # it draws a progress bar for every move

    class SafeMhtBot(MhtBot):
        @staticmethod
        def _usable(board: chess.Board) -> bool:
            enemy_king = board.king(not board.turn)
            if enemy_king is None or board.king(board.turn) is None:
                return False
            if board.attackers(board.turn, enemy_king):
                return True  # king-capture branch: vote() never queries the engine
            return board.is_valid()

        def _revive_engine(self) -> None:
            try:
                self.engine.close()
            except Exception:
                pass
            self.engine = create_engine()

        def choose_move(self, move_actions, seconds_left):
            self.mht.boards = [b for b in self.mht.boards if self._usable(b)]
            possible = self.mht.boards
            # vote() fails on boards where we are mated: they give no move to vote for
            self.mht.boards = [b for b in possible if any(b.legal_moves)]
            try:
                return self._choose(move_actions, seconds_left)
            finally:
                self.mht.boards = possible  # they stay possible

        def _choose(self, move_actions, seconds_left):
            for attempt in (1, 2):  # one retry after reviving a dead engine
                try:
                    return super().choose_move(move_actions, seconds_left)
                except chess.engine.EngineTerminatedError:
                    if attempt == 1:
                        self._revive_engine()
                        continue
                except chess.engine.EngineError:
                    break  # bad position state -> fall through to a safe move
            return random.choice(move_actions) if move_actions else None

    return SafeMhtBot()


# Opponents that need a Stockfish binary; skipped in evaluate() when none is found.
ENGINE_OPPONENTS = ("trout", "mht", "strangefish2", "stockfish", "misty")


def _third_party_path(name: str) -> str:
    """Locate a vendored bot submodule ``third_party/<name>/`` (which contains a
    ``strangefish`` package). Mirrors bundled_stockfish's repo-root inference so it
    works under ``uv run`` from the project dir even though ``third_party/`` is not
    part of the installed package."""
    from pathlib import Path

    for root in (Path(__file__).resolve().parents[2], Path.cwd()):
        cand = root / "third_party" / name
        if (cand / "strangefish").is_dir():
            return str(cand)
    raise FileNotFoundError(
        f"third_party/{name} not found -- initialise the submodule with "
        f"`git submodule update --init third_party/{name}`."
    )


def _compat_random_sample_sets() -> None:
    """StrangeFish2 predates Python 3.11, where ``random.sample()`` stopped accepting
    sets/dicts. It calls ``random.sample(<set>, k)`` in a hot path (its board set),
    including inside forked pool workers, which inherit this patch. Install a one-time,
    behaviour-preserving shim that coerces a non-sequence population to a list --
    matching pre-3.11 semantics -- so the vendored code runs unmodified. We use
    ``list()`` not ``sorted()`` because the board set holds unsortable ``chess.Board``
    objects. Transparent for sequence inputs (our code, reconchess)."""
    import random

    if getattr(random.sample, "_deepnash_setsafe", False):
        return
    _orig = random.sample

    def sample(population, k, *args, **kwargs):
        if isinstance(population, (set, frozenset, dict)):
            population = list(population)
        return _orig(population, k, *args, **kwargs)

    sample._deepnash_setsafe = True
    random.sample = sample


def _make_strangefish2():
    """StrangeFish2 (NeurIPS 2021, ginoperrotta/reconchess-strangefish2). Vendored as a
    git submodule since it ships no PyPI package; imported lazily so its Stockfish env
    check and the random.sample compat shim run first."""
    import sys

    _ensure_stockfish()  # strangefish.utilities.stockfish reads the env var at import
    _compat_random_sample_sets()
    path = _third_party_path("strangefish2")
    if path not in sys.path:
        sys.path.insert(0, path)
    from strangefish.strangefish_strategy import StrangeFish2

    return StrangeFish2(game_id="deepnash-eval")


def _make_opponent(name: str):
    if name == "random":
        return RandomBot()
    if name == "attacker":
        bot = AttackerBot()
        # As white it takes its moves out of a list that all games of the process share:
        # without a copy it only passes after a few games.
        bot.move_sequence = list(bot.move_sequence)
        return bot
    if name == "trout":
        return _make_trout()
    if name == "mht":
        return _make_mht()
    if name == "strangefish2":
        return _make_strangefish2()
    raise ValueError(f"unknown opponent: {name}")


def _play_eval_game(net, device, cfg: Config, opponent, agent_is_white: bool):
    """One game of the current net against ``opponent`` -> (winner, plies)."""
    history, sample = cfg.encoding.history, cfg.train.eval_sample
    if cfg.encoding.variant == "fow":
        agent = FowPlayer(net, device, history=history, sample=sample)
        white, black = (agent, opponent) if agent_is_white else (opponent, agent)
        game = play_fow_game(white, black, max_turns=cfg.train.fow_max_turns)
        return game.winner, game.num_turns()
    agent = RNaDPlayer(net, device, history=history, sample=sample)
    white, black = (agent, opponent) if agent_is_white else (opponent, agent)
    game = LocalGame(seconds_per_player=cfg.train.seconds_per_player)
    winner, _reason, hist = play_local_game(white, black, game=game)
    return winner, _num_moves(hist)


def evaluate(
    net: DeepNashNet,
    device: torch.device,
    cfg: Config,
    opponents: List[str] | None = None,
    games_per_opponent: int | None = None,
) -> Dict[str, float]:
    net.eval()
    opponents = list(opponents or cfg.train.eval_opponents)
    if any(o in ENGINE_OPPONENTS for o in opponents) and not _ensure_stockfish():
        opponents = [o for o in opponents if o not in ENGINE_OPPONENTS]  # skip if no engine
    n = games_per_opponent or cfg.train.eval_games
    make = make_fow_opponent if cfg.encoding.variant == "fow" else _make_opponent

    results: Dict[str, float] = {}
    for opp_name in opponents:
        wins = draws = losses = 0
        total_plies = 0
        played = 0
        for g in range(n):
            try:
                opponent = make(opp_name)
            except Exception as e:
                print(f"[eval] cannot build opponent {opp_name}: {e}")
                break
            agent_is_white = (g % 2 == 0)  # alternate colors
            try:
                winner, plies = _play_eval_game(net, device, cfg, opponent, agent_is_white)
            except Exception as e:
                print(f"[eval] game vs {opp_name} aborted: {type(e).__name__}: {e}")
                continue
            played += 1
            total_plies += plies
            agent_color = chess.WHITE if agent_is_white else chess.BLACK
            if winner is None:
                draws += 1
            elif winner == agent_color:
                wins += 1
            else:
                losses += 1
        if played:
            results[f"vs_{opp_name}"] = round(wins / played, 4)
            results[f"vs_{opp_name}_draw"] = round(draws / played, 4)
            results[f"vs_{opp_name}_plies"] = round(total_plies / played, 1)
            results[f"vs_{opp_name}_n"] = played
    return results


def _num_moves(history) -> int:
    try:
        return int(history.num_turns())
    except Exception:
        return 0
