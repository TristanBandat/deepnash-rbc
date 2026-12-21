"""Optional ClearML experiment tracking for training and ladder runs.

Tracking is OFF unless switched on, and ``clearml`` is an optional extra
(``uv sync --extra clearml``), so runs, tests and machines without a ClearML
server behave exactly as before. The JSONL files (metrics, tournament results)
stay the source of truth; ClearML is a mirror for browsing and comparing runs.

Switches (environment, so they reach the subprocesses a campaign starts):

    DEEPNASH_CLEARML=1                  turn tracking on (--clearml sets it)
    DEEPNASH_CLEARML_PROJECT=name       base project (default "deepnash-rbc");
                                        runs go to <base>/<variant>, ladders to
                                        <base>/<variant>/ladder
    DEEPNASH_CLEARML_NAME=text          appended to the task name
    DEEPNASH_CLEARML_TAGS=a,b           extra tags
    DEEPNASH_CLEARML_PARENT=<task id>   parent task (set by train_campaign.py)
    DEEPNASH_CLEARML_TRAIN_EVERY=N      report every Nth train record (default 10;
                                        skill records are always reported)
    DEEPNASH_CLEARML_UPLOAD=1           upload checkpoints to the ClearML file
                                        server; by default only their path on
                                        the training machine is registered

The server address and credentials come from ``~/clearml.conf`` (run
``clearml-init`` once per machine) and never go into the repository.

A training run stores its task id in ``<checkpoint_dir>/v<version>/clearml_task.json``,
so a resume continues the same task (and the same curves), a fork names its
source run's task as parent, and the ladder can report Elo back to the run.
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Optional

if TYPE_CHECKING:
    from .config import Config

ENV_ON = "DEEPNASH_CLEARML"
ENV_PROJECT = "DEEPNASH_CLEARML_PROJECT"
ENV_NAME = "DEEPNASH_CLEARML_NAME"
ENV_TAGS = "DEEPNASH_CLEARML_TAGS"
ENV_PARENT = "DEEPNASH_CLEARML_PARENT"
ENV_TRAIN_EVERY = "DEEPNASH_CLEARML_TRAIN_EVERY"
ENV_UPLOAD = "DEEPNASH_CLEARML_UPLOAD"

DEFAULT_PROJECT = "deepnash-rbc"
TASK_FILE = "clearml_task.json"
VERSION_TAG = "version:"  # every training task carries version:<X.Y.Z>
# record fields that are bookkeeping, not metrics
_SKIP_KEYS = {"step", "iter", "type", "wall_s"}


def _truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def enabled() -> bool:
    return _truthy(ENV_ON)


def set_enabled(on: bool) -> None:
    """Switch tracking for this process and every subprocess it starts."""
    os.environ[ENV_ON] = "1" if on else "0"


def base_project() -> str:
    return os.environ.get(ENV_PROJECT) or DEFAULT_PROJECT


def env_tags() -> list[str]:
    return [t.strip() for t in os.environ.get(ENV_TAGS, "").split(",") if t.strip()]


def train_every() -> int:
    try:
        return max(1, int(os.environ.get(ENV_TRAIN_EVERY, "10")))
    except ValueError:
        return 10


def _clearml():
    try:
        import clearml
    except ImportError as e:  # asked for tracking but the extra is missing
        raise RuntimeError(
            "ClearML tracking is on (--clearml / DEEPNASH_CLEARML=1) but the "
            "clearml package is not installed: run `uv sync --extra clearml`"
        ) from e
    return clearml


# ----------------------------------------------------------------- helpers
def scalars_from_record(record: dict) -> list[tuple[str, str, float]]:
    """``(title, series, value)`` for every numeric field of a metrics record.

    The title is ``<type>/<key>`` (e.g. ``train/loss``, ``skill/vs_random``), so
    each metric gets its own plot and the same metric of different runs
    overlays when tasks are compared."""
    rtype = str(record.get("type", "metrics"))
    out = []
    for key, value in record.items():
        if key in _SKIP_KEYS or isinstance(value, str):
            continue
        if isinstance(value, bool):
            value = float(value)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            continue
        out.append((f"{rtype}/{key}", key, float(value)))
    return out


def record_step(record: dict) -> Optional[int]:
    for key in ("step", "iter"):
        if key in record:
            return int(record[key])
    return None


def should_report(record: dict, every: int) -> bool:
    """Skill records always; train records every ``every`` steps."""
    if record.get("type") != "train":
        return True
    step = record_step(record)
    return step is None or step % every == 0


def read_task_id(version_dir: str | os.PathLike) -> Optional[str]:
    path = Path(version_dir) / TASK_FILE
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text()).get("id")
    except (json.JSONDecodeError, OSError):
        return None


def write_task_id(version_dir: str | os.PathLike, task_id: str, project: str) -> None:
    path = Path(version_dir) / TASK_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"id": task_id, "project": project}, indent=2) + "\n")


def _warn(what: str, err: Exception) -> None:
    print(f"[clearml] {what} failed: {type(err).__name__}: {err}", file=sys.stderr)


def init_task(project: str, name: str, task_type: str, tags: Iterable[str] = (),
              continue_id: Optional[str] = None, parent: Optional[str] = None,
              upload: bool = False):
    """``Task.init`` with the settings every task here shares: no automatic
    argparse/framework capture (we report explicitly, and actors or ladder
    workers must never start tasks of their own), console and resource
    monitoring kept."""
    clearml = _clearml()
    kwargs = dict(
        project_name=project, task_name=name, task_type=task_type,
        tags=sorted(set(tags)) or None,
        reuse_last_task_id=False,
        auto_connect_arg_parser=False,
        auto_connect_frameworks=False,
    )
    if continue_id:
        kwargs["continue_last_task"] = continue_id
    if upload:
        kwargs["output_uri"] = True  # the server's default file storage
    task = clearml.Task.init(**kwargs)
    if continue_id:
        # we report absolute steps; don't let ClearML offset them by the last one
        task.set_initial_iteration(0)
    if parent and not continue_id:
        try:
            task.set_parent(parent)
        except Exception as e:
            _warn("set_parent", e)
    return task


def finish(task, exc: Optional[BaseException]) -> None:
    """Close ``task`` and mark it completed / stopped / failed from how its run
    ended.

    The status is set only after ``close()``: for the process's own task,
    ``close()`` sets the status itself (completed, unless the interpreter is
    already exiting with an exception), and while the task is open the SDK
    takes a status change as a user abort. So setting failed first was
    overwritten with completed, depending on timing."""
    task_id = task.id
    try:
        task.flush(wait_for_uploads=True)
        task.close()
    except Exception as e:
        _warn("close", e)
    try:
        closed = _clearml().Task.get_task(task_id=task_id)
        if exc is None:
            if closed.get_status() != "completed":
                closed.mark_completed(force=True)
        elif isinstance(exc, KeyboardInterrupt):
            closed.mark_stopped(force=True)
        else:
            closed.mark_failed(status_reason=f"{type(exc).__name__}: {exc}"[:255],
                               force=True)
    except Exception as e:
        _warn("setting the final status", e)


# ------------------------------------------------------------ training runs
class NullTracker:
    """Does nothing; used when tracking is off."""

    task = None

    def log_metrics(self, record: dict) -> None:
        pass

    def register_checkpoint(self, path: str, step: int) -> None:
        pass

    def close(self, exc: Optional[BaseException] = None) -> None:
        pass


class TrainingTracker(NullTracker):
    def __init__(self, task, upload: bool):
        self.task = task
        self.logger = task.get_logger()
        self.upload = upload
        self.every = train_every()
        self._broken = False

    def log_metrics(self, record: dict) -> None:
        if self._broken or not should_report(record, self.every):
            return
        step = record_step(record) or 0
        try:
            for title, series, value in scalars_from_record(record):
                self.logger.report_scalar(title, series, value, iteration=step)
        except Exception as e:  # tracking must never stop training
            self._broken = True
            _warn("reporting metrics (no more reports this run)", e)

    def register_checkpoint(self, path: str, step: int) -> None:
        from clearml import OutputModel

        try:
            model = OutputModel(task=self.task, name=Path(path).name,
                                framework="PyTorch", tags=[f"step:{step}"])
            if self.upload:
                model.update_weights(weights_filename=path, iteration=step,
                                     auto_delete_file=False)
            else:
                model.update_weights(register_uri=Path(path).resolve().as_uri(),
                                     iteration=step)
        except Exception as e:
            _warn(f"registering {path}", e)

    def close(self, exc: Optional[BaseException] = None) -> None:
        finish(self.task, exc)


def _fork_parent(cfg: "Config") -> Optional[str]:
    """Task id of the run a fork started from (``train.fork_source``)."""
    src = cfg.train.fork_source
    if not src:
        return None
    version = src.split("@", 1)[0]
    return read_task_id(Path(cfg.train.checkpoint_dir) / version)


def start_training(cfg: "Config", version: Optional[str] = None,
                   kind: Optional[str] = None):
    """Start (or continue) the ClearML task of a training run.

    Returns a :class:`NullTracker` when tracking is off. A run resumed in place
    (``train.resume`` set and this version already has a task) continues that
    task; anything else starts a new one and records its id in the version
    folder.

    Under a queued run (scripts/clearml_run.py) a task is already current: it is
    used as is, its editable ``run``/``overrides`` parameters are left alone, and
    the resolved config goes to the ``config.json`` configuration object only."""
    if not enabled():
        return NullTracker()
    from .checkpoints import version_config_path, version_dir
    from .version import get_version

    version = version or get_version()
    vdir = version_dir(cfg.train.checkpoint_dir, version)
    variant = cfg.encoding.variant
    project = f"{base_project()}/{variant}"
    upload = _truthy(ENV_UPLOAD)

    clearml = _clearml()
    current = clearml.Task.current_task()
    continue_id = read_task_id(vdir) if cfg.train.resume and current is None else None
    if kind is None:
        kind = ("fork" if cfg.train.fork_source
                else "resume" if continue_id else "fresh")
    name = f"v{version}"
    if os.environ.get(ENV_NAME):
        name += f" {os.environ[ENV_NAME]}"
    tags = [f"arch:{cfg.network.arch}", f"variant:{variant}",
            f"{VERSION_TAG}{version}", *env_tags()]
    if kind != "resume":
        tags.append(kind)
    parent = os.environ.get(ENV_PARENT) or _fork_parent(cfg)

    if current is not None:
        task = current
        task.add_tags(tags + (["resumed"] if kind == "resume" else []))
        if upload and not task.output_uri:
            task.output_uri = True
    else:
        task = init_task(project, name, "training", tags, continue_id=continue_id,
                         parent=parent, upload=upload)
    task.set_user_properties(version=version, variant=variant)
    if current is not None:
        write_task_id(vdir, task.id, project)
    elif continue_id:
        try:
            task.add_tags([t for t in tags if t != "fresh"] + ["resumed"])
        except Exception as e:
            _warn("add_tags", e)
    else:
        write_task_id(vdir, task.id, project)

    # hyperparameters: one section per config dataclass (json round-trip turns
    # tuples into lists so the UI shows plain values). Not for queued runs:
    # connect() would read back the stale values of the task it was cloned from.
    if current is None:
        flat = json.loads(json.dumps(asdict(cfg)))
        for section, values in flat.items():
            task.connect(values, name=section)
    cfg_path = Path(version_config_path(cfg.train.checkpoint_dir, version))
    if cfg_path.exists():
        # write-only (connect_configuration would read a remote copy back)
        task.set_configuration_object("config.json", config_text=cfg_path.read_text(),
                                      description="pinned v<version>/config.json")
    print(f"[clearml] {'continuing' if continue_id else 'using' if current else 'started'} task "
          f"{task.id} ({project} / {name})")
    return TrainingTracker(task, upload)


# --------------------------------------------------------------- ladder runs
def report_elo_to_runs(leaderboard: list[dict], checkpoints: dict[str, str],
                       variant: str) -> int:
    """Report each checkpoint's ladder Elo to its training run's task as
    ``ladder/elo`` (x = checkpoint step). ClearML keys scalar events by
    (metric, series, iteration), so a later ladder run overwrites the point.

    ``leaderboard`` rows hold ``player``/``elo``/``rank``; ``checkpoints`` maps
    player name to checkpoint path. Returns how many runs were updated."""
    clearml = _clearml()
    by_dir: dict[Path, list[tuple[int, dict]]] = {}
    for row in leaderboard:
        path = checkpoints.get(row["player"])
        if not path:
            continue
        try:
            step = int(Path(path).stem.rsplit("_", 1)[1])
        except (IndexError, ValueError):
            continue
        by_dir.setdefault(Path(path).parent, []).append((step, row))
    updated = 0
    for vdir, points in by_dir.items():
        task_id = read_task_id(vdir)
        if not task_id:
            continue
        try:
            logger = clearml.Task.get_task(task_id=task_id).get_logger()
            for step, row in sorted(points, key=lambda p: p[0]):
                logger.report_scalar("ladder/elo", variant, row["elo"], iteration=step)
                logger.report_scalar("ladder/rank", variant, row["rank"], iteration=step)
            logger.flush()
            updated += 1
        except Exception as e:
            _warn(f"reporting Elo to {vdir.name}", e)
    return updated


def remove_checkpoint_models(version_dir: str | os.PathLike,
                             names: Iterable[str]) -> int:
    """Remove the ClearML models registered for deleted checkpoint files (the
    files themselves are already gone). Returns how many were removed."""
    if not enabled():
        return 0
    task_id = read_task_id(version_dir)
    names = set(names)
    if not task_id or not names:
        return 0
    clearml = _clearml()
    removed = 0
    try:
        task = clearml.Task.get_task(task_id=task_id)
        for model in task.models["output"]:
            if model.name in names:
                if clearml.Model.remove(model, delete_weights_file=False,
                                        raise_on_errors=False):
                    removed += 1
    except Exception as e:
        _warn(f"removing pruned models of {Path(version_dir).name}", e)
    return removed
