"""Create ClearML tasks for clearml-agent queues.

A queued task names a script in this repository and the git commit to run it
at. The agent clones the repository at that commit, runs ``uv sync`` from
``uv.lock`` (agent.package_manager.type: uv) and starts the script, which reads
its inputs from the task's parameters (``task.get_parameters_as_dict()``).

The commit must be on the git remote, since that is where the agent clones
from. :func:`git_source` checks this, so a task never points at code the agent
cannot fetch.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Optional

from . import tracking

ROOT = Path(__file__).resolve().parents[2]
# what a queued script may change; anything else uncommitted is irrelevant to it
_CODE = ["src", "scripts", "tools", "pyproject.toml", "uv.lock"]


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, text=True,
                          capture_output=True).stdout.strip()


def git_source(allow_dirty: bool = False) -> dict:
    """Repository URL, branch, commit (and uncommitted diff with
    ``allow_dirty``) of this checkout, for a task the agent can reproduce."""
    commit = _git("rev-parse", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    remote = _git("config", f"branch.{branch}.remote") if branch != "HEAD" else ""
    repo = _git("remote", "get-url", remote or "origin")
    if not _git("branch", "-r", "--contains", commit):
        raise SystemExit(
            f"commit {commit[:8]} is not on any remote branch, so the agent cannot "
            f"clone it: push it first (git push {remote or 'origin'} {branch})")
    diff = _git("diff", "HEAD", "--", *_CODE)
    if diff and not allow_dirty:
        raise SystemExit(
            "uncommitted changes in " + ", ".join(_CODE) + ": commit and push "
            "them, or pass --allow-dirty to ship them as a diff on top of "
            f"{commit[:8]}")
    return {"repository": repo, "branch": branch, "commit": commit,
            "diff": diff if allow_dirty else ""}


def current_source() -> dict:
    """The code of the task running now, for tasks it queues in turn."""
    clearml = tracking._clearml()
    script = clearml.Task.current_task().data.script
    return {"repository": script.repository, "branch": script.branch,
            "commit": script.version_num, "diff": script.diff or ""}


def create_and_enqueue(project: str, name: str, script: str, params: dict,
                       queue: Optional[str], source: dict, task_type: str,
                       tags: list[str], parent: Optional[str] = None) -> str:
    """A draft task that runs ``script`` (repo-relative) at ``source`` with
    ``params`` (``{section: {key: value}}``); enqueued unless ``queue`` is
    None. Returns its id."""
    clearml = tracking._clearml()
    task = clearml.Task.create(
        project_name=project, task_name=name, task_type=task_type,
        repo=source["repository"], branch=source["branch"],
        commit=source["commit"], script=script, working_directory=".",
        add_task_init_call=False, detect_repository=False)
    if source.get("diff"):
        task.set_script(diff=source["diff"])
    task.set_parameters_as_dict(params)
    task.set_tags(sorted(set(tags)))
    if parent:
        task.set_parent(parent)
    if queue:
        clearml.Task.enqueue(task, queue_name=queue)
    return task.id


def str_params(section: dict) -> dict:
    """Parameters come back from the server as strings; send them as strings
    already so what is shown in the UI is exactly what the script reads."""
    out = {}
    for key, value in section.items():
        if value is None:
            out[key] = ""
        elif isinstance(value, bool):
            out[key] = "true" if value else "false"
        else:
            out[key] = str(value)
    return out


def truthy(value) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "on"}
