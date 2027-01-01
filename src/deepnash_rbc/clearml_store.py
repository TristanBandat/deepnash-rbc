"""ClearML as the shared store of queued runs: versions, checkpoints, ladder.

A queued run (scripts/clearml_run.py, scripts/clearml_ladder.py) executes in a
fresh agent checkout, so it cannot look at a checkpoints/ folder that holds every
earlier run. Everything it needs comes from the ClearML server instead:

* versions: every training task is tagged ``version:<X.Y.Z>``; the next free
  version is the largest tagged one bumped (as checkpoints.next_free_version
  does for folders on disk)
* checkpoints: the output models of those tasks, uploaded to the file server
* the pinned config: each task's ``config.json`` configuration object
* the ladder: the results JSONL artifact of the newest ladder task of a variant

Downloads land in a local work folder laid out like checkpoints/ (``v<version>/``
with config.json, clearml_task.json and the .pt files), so the rest of the code
reads them unchanged. Its root is ``DEEPNASH_RUN_DIR`` (default
``~/.cache/deepnash-rbc``).
"""

from __future__ import annotations

import gzip
import hashlib
import os
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from . import tracking
from .checkpoints import _version_key, next_free_version as _next_free
from .config import VARIANTS

ENV_RUN_DIR = "DEEPNASH_RUN_DIR"
CLEANED_TAG = "cleaned:"  # cleaned:<step>, the checkpoints up to there are sorted out
_STEP_RE = re.compile(r"_v(\d+\.\d+\.\d+)_(\d+)\.pt$")


def run_dir() -> Path:
    return Path(os.environ.get(ENV_RUN_DIR) or "~/.cache/deepnash-rbc").expanduser()


def _clearml():
    return tracking._clearml()


def _version_of(tags) -> Optional[str]:
    for tag in tags or ():
        if tag.startswith(tracking.VERSION_TAG):
            return tag[len(tracking.VERSION_TAG):]
    return None


def training_tasks(variant: Optional[str] = None) -> list[dict]:
    """Every training task carrying a version tag, newest first:
    ``{"id", "version", "variant", "status"}``. A variant without runs has none, but an
    error of the server is raised: with runs missing here, a new run could take the
    version of an old one."""
    clearml = _clearml()
    variants = [variant] if variant else list(VARIANTS)
    out = []
    for v in variants:
        project = f"{tracking.base_project()}/{v}"
        rows = clearml.Task.query_tasks(  # [] if the project does not exist yet
            project_name=project,
            task_filter={"type": ["training"], "order_by": ["-last_update"]},
            additional_return_fields=["tags", "status", "project"])
        for row in rows:
            version = _version_of(row.get("tags"))
            if version:
                status = row.get("status")  # an enum, or its plain value
                out.append({"id": row["id"], "version": version, "variant": v,
                            "status": getattr(status, "value", status)})
    return out


def taken_versions() -> set[str]:
    return {t["version"] for t in training_tasks()}


def next_free_version(level: str, also_taken=()) -> str:
    """Next unused version at ``level`` over everything tagged on the server
    (plus ``also_taken``, e.g. folders in the local work dir)."""
    taken = taken_versions() | set(also_taken)
    from .version import get_version

    return _next_free(level, taken, get_version())


def version_tasks(version: str, tasks: Optional[list[dict]] = None) -> list[dict]:
    """The tasks of a version, out of ``tasks`` (default: ask the server)."""
    version = version.lstrip("v")
    tasks = training_tasks() if tasks is None else tasks
    return [t for t in tasks if t["version"] == version]


def version_models(version: str, tasks: Optional[list[dict]] = None) -> dict[int, object]:
    """step -> Model over all tasks of a version (a resumed version has several;
    the newest task wins a step both registered)."""
    clearml = _clearml()
    models: dict[int, object] = {}
    for t in reversed(version_tasks(version, tasks)):  # oldest first, newest overwrites
        task = clearml.Task.get_task(task_id=t["id"])
        for m in task.models["output"]:
            match = _STEP_RE.search(m.name or "")
            if match and match.group(1) == version.lstrip("v"):
                models[int(match.group(2))] = m
    return models


def fetch_version(version: str, root: Path, steps: Optional[list[int]] = None,
                  models: Optional[dict] = None,
                  tasks: Optional[list[dict]] = None) -> Path:
    """Lay out ``root/v<version>/`` with config.json, clearml_task.json and the
    checkpoints of ``steps`` (all when None) downloaded from the file server."""
    clearml = _clearml()
    version = version.lstrip("v")
    tasks = version_tasks(version, tasks)
    if not tasks:
        raise RuntimeError(f"no ClearML training task is tagged version:{version}")
    vdir = Path(root) / f"v{version}"
    vdir.mkdir(parents=True, exist_ok=True)
    newest = clearml.Task.get_task(task_id=tasks[0]["id"])
    if not (vdir / "config.json").exists():
        text = None
        for t in tasks:  # newest first; any task of the version has the same arch
            text = clearml.Task.get_task(task_id=t["id"]).get_configuration_object(
                "config.json")
            if text:
                break
        if not text:
            raise RuntimeError(f"v{version}: no task has a config.json configuration")
        (vdir / "config.json").write_text(text)
    tracking.write_task_id(vdir, newest.id,
                           f"{tracking.base_project()}/{tasks[0]['variant']}")
    models = models if models is not None else version_models(version, tasks)
    for step in (sorted(models) if steps is None else steps):
        if step not in models:
            raise RuntimeError(f"v{version} has no checkpoint at step {step}")
        dest = vdir / f"deepnash_async_v{version}_{step}.pt"
        if dest.exists():
            continue
        local = models[step].get_local_copy(raise_on_error=True)
        if not local:
            raise RuntimeError(f"could not download {models[step].name} "
                               f"({models[step].url})")
        tmp = dest.with_suffix(".part")
        shutil.copyfile(local, tmp)
        tmp.rename(dest)
    return vdir


def resolve_source(spec: str) -> tuple[str, int]:
    """``v<version>[@<step>]`` -> (version, step); the latest step when omitted."""
    version, _, step = spec.lstrip("v").partition("@")
    models = version_models(version)
    if not models:
        raise RuntimeError(f"v{version} has no checkpoints on the ClearML server")
    if step:
        if int(step) not in models:
            raise RuntimeError(f"v{version} has no checkpoint at step {step} "
                               f"(has {sorted(models)})")
        return version, int(step)
    return version, max(models)


# ------------------------------------------------------------------ ladder
# The ladder file of each game on the server. RBC started a new one with the corrected move
# output: results/tournament.jsonl holds 738 models from before that and stays as it is.
LADDER_FILES = {"rbc": "tournament_rbc.jsonl", "fow": "tournament_fow.jsonl"}


def ladder_project(variant: str) -> str:
    return f"{tracking.base_project()}/{variant}/ladder"


def latest_ladder_results(variant: str, filename: str,
                          have: Optional[Path] = None) -> Optional[Path]:
    """Download the results JSONL of the newest completed ladder task of
    ``variant`` that has one; None when there is none yet. If the file ``have`` is
    the same already, nothing is downloaded and ``have`` is returned."""
    return _latest_artifact(ladder_project(variant), filename, ["completed"], have)


def leaderboard_project(variant: str) -> str:
    return f"{tracking.base_project()}/{variant}/leaderboard"


def latest_leaderboard_file(variant: str, filename: str,
                            have: Optional[Path] = None) -> Optional[Path]:
    """The same for the second leaderboard (scripts/clearml_leaderboard.py). Its
    games are uploaded while it plays, so a stopped task counts too."""
    return _latest_artifact(leaderboard_project(variant), filename,
                            ["completed", "stopped", "failed"], have)


def misty_project(variant: str) -> str:
    return f"{tracking.base_project()}/{variant}/misty"


def latest_misty_games(variant: str, filename: str,
                       have: Optional[Path] = None) -> Optional[Path]:
    """The same for the games against misty (scripts/clearml_misty.py)."""
    return _latest_artifact(misty_project(variant), filename,
                            ["completed", "stopped", "failed"], have)


def _sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def upload_games(task, name: str, path: Path) -> None:
    """Upload a results JSONL compressed, under the same artifact name. The checksum
    of the uncompressed file goes along, so ``have`` can still be compared."""
    data = path.read_bytes()
    packed = path.with_name(path.name + ".gz")
    packed.write_bytes(gzip.compress(data, 6, mtime=0))
    task.upload_artifact(name, artifact_object=str(packed), wait_on_upload=True,
                         metadata={"sha256": hashlib.sha256(data).hexdigest()})


def _unpacked(path: Path) -> Path:
    """``path``, or its uncompressed content if it came from :func:`upload_games`."""
    with path.open("rb") as f:
        if f.read(2) != b"\x1f\x8b":
            return path
    out = path.with_name(path.name + ".unpacked")
    with gzip.open(path, "rb") as src, out.open("wb") as dst:
        shutil.copyfileobj(src, dst)
    return out


def _latest_artifact(project: str, filename: str, status: list[str],
                     have: Optional[Path] = None) -> Optional[Path]:
    # A project that does not exist yet has no tasks. Any error is raised: taken
    # for "no results yet", it would start the shared file from nothing again.
    clearml = _clearml()
    ids = clearml.Task.query_tasks(
        project_name=project,
        task_filter={"status": status, "order_by": ["-last_update"]})
    for tid in ids:
        task = clearml.Task.get_task(task_id=tid)
        art = task.artifacts.get(filename)
        if art is not None:
            known = (art.metadata or {}).get("sha256") or art.hash
            if have is not None and have.exists() and known == _sha256(have):
                return have
            # not from the cache: a running task uploads its games again and again
            # under the same name, so an earlier copy may lack the later ones
            local = art.get_local_copy(raise_on_error=True, force_download=True)
            print(f"[store] {filename} from task {tid}")
            return _unpacked(Path(local))
    return None


def field(variant: str) -> dict[str, tuple[str, int, object]]:
    """Every checkpoint of ``variant`` on the server: player name
    (``v<version>_<step>``) -> (version, step, Model)."""
    tasks = training_tasks(variant)
    versions = sorted({t["version"] for t in tasks}, key=_version_key)
    with ThreadPoolExecutor(8) as pool:  # one request per task
        found = list(pool.map(lambda v: version_models(v, tasks), versions))
    return {f"v{version}_{step}": (version, step, model)
            for version, models in zip(versions, found) for step, model in models.items()}


def cleaned_steps(variant: str) -> dict[str, int]:
    """version -> the step up to which tools/clearml_cleanup.py has sorted its checkpoints out."""
    rows = _clearml().Task.query_tasks(
        project_name=f"{tracking.base_project()}/{variant}",
        task_filter={"type": ["training"]}, additional_return_fields=["tags"])
    out: dict[str, int] = {}
    for row in rows:
        version = _version_of(row.get("tags"))
        for tag in row.get("tags") or ():
            if version and tag.startswith(CLEANED_TAG):
                out[version] = max(out.get(version, 0), int(tag[len(CLEANED_TAG):]))
    return out


def mark_cleaned(version: str, step: int, tasks: Optional[list[dict]] = None) -> None:
    """Note on the newest task of ``version`` that its checkpoints up to ``step`` are sorted
    out. An error is raised: without the mark they would be judged again."""
    tag, tid = f"{CLEANED_TAG}{step}", version_tasks(version, tasks)[0]["id"]
    _clearml().Task.get_task(task_id=tid).add_tags([tag])
    if tag not in _clearml().Task.get_task(task_id=tid).get_tags():
        raise RuntimeError(f"v{version}: the server did not take the tag {tag}")


def remove_models(version: str, keep_steps: set[int]) -> int:
    """Delete every checkpoint model of ``version`` except ``keep_steps``,
    weights on the file server included. Returns how many were removed."""
    clearml = _clearml()
    removed = 0
    for step, model in version_models(version).items():
        if step in keep_steps:
            continue
        if clearml.Model.remove(model, delete_weights_file=True,
                                raise_on_errors=False):
            removed += 1
    return removed
