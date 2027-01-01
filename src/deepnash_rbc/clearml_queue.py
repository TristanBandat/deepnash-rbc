"""Create ClearML tasks for clearml-agent queues.

A queued task names a script in this repository and the git commit to run it
at. The agent clones the repository at that commit, runs ``uv sync`` from
``uv.lock`` (agent.package_manager.type: uv) and starts the script, which reads
its inputs from the task's parameters (``task.get_parameters_as_dict()``).

An agent in Docker mode runs the task in :data:`DOCKER_IMAGE` (or
``$DEEPNASH_CLEARML_DOCKER``). It gets the uv settings from the task itself, as
environment variables of the container (:func:`docker_arguments`), so it needs
no ``agent`` section in its own ``clearml.conf``. An agent without Docker
ignores both.

tools/stockfish is in Git LFS, which the agent does not fetch, so its clone
holds only the pointer file. The container instead downloads the same binary
from the official Stockfish release, checks its sha256 against the LFS object
and points ``STOCKFISH_EXECUTABLE`` at it (:func:`docker_setup_script`).

The commit must be on the git remote, since that is where the agent clones
from. :func:`git_source` checks this, so a task never points at code the agent
cannot fetch.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Optional, Sequence

from . import tracking
from .tracking import truthy  # noqa: F401 -- also for the scripts

ROOT = Path(__file__).resolve().parents[2]
# what a queued script may change; anything else uncommitted is irrelevant to it
_CODE = ["src", "scripts", "tools", "pyproject.toml", "uv.lock"]

ENV_DOCKER = "DEEPNASH_CLEARML_DOCKER"
DOCKER_IMAGE = "python:3.12-bookworm"  # the version in .python-version
_EXTRA = ["--extra", "clearml"]

# the official release of tools/stockfish/stockfish-ubuntu-x86-64-bmi2; the
# hash is the file's Git LFS oid, so both are the same binary
STOCKFISH_URL = ("https://github.com/official-stockfish/Stockfish/releases/"
                 "download/sf_18/stockfish-ubuntu-x86-64-bmi2.tar")
STOCKFISH_SHA256 = "11f054ee524fb08b8a8914f91dc4b78136100a9b02978e4c4234deed25695a3e"
STOCKFISH_PATH = "/opt/stockfish/stockfish"


def docker_image() -> str:
    return os.environ.get(ENV_DOCKER) or DOCKER_IMAGE


def docker_arguments(groups: Sequence[str] = ()) -> list[str]:
    """The agent settings of tools/clearml_agents.sh, as environment variables
    the agent inside the container reads (``CLEARML_AGENT__<path>``): install
    from ``uv.lock`` with the clearml extra and these dependency ``groups``."""
    # no spaces: the agent splits its docker arguments at whitespace
    extra = json.dumps(_EXTRA + [a for g in groups for a in ("--group", g)],
                       separators=(",", ":"))
    env = {
        "CLEARML_AGENT_FORCE_UV": "1",
        "CLEARML_AGENT__AGENT__PACKAGE_MANAGER__UV_SYNC_EXTRA_ARGS": extra,
        "CLEARML_AGENT__AGENT__PACKAGE_MANAGER__UV_RUN_EXTRA_ARGS": extra,
        # Without it the agent points uv's cache at its venvs folder, which holds
        # the checkout, and uv refuses a project inside its cache. The agent
        # mounts /root/.cache/pip from its disk, so downloads are kept.
        "UV_CACHE_DIR": "/root/.cache/pip/uv",
        "UV_LINK_MODE": "copy",  # cache and venv are on different filesystems
        "STOCKFISH_EXECUTABLE": STOCKFISH_PATH,  # see docker_setup_script
    }
    return [arg for key, value in env.items() for arg in ("-e", f"{key}={value}")]


def docker_setup_script() -> list[str]:
    """Shell lines the container runs before the agent: install Stockfish at
    :data:`STOCKFISH_PATH` unless the binary's hash does not match, in which
    case games against it fail instead of using a different engine."""
    tmp = "/tmp/stockfish/stockfish-ubuntu-x86-64-bmi2"
    return [
        f"[ -x {STOCKFISH_PATH} ] || (curl -fsSL --retry 5 --retry-delay 5 --retry-all-errors"
        f" -o /tmp/stockfish.tar {STOCKFISH_URL} && tar -x -C /tmp -f /tmp/stockfish.tar"
        f" && sha256sum {tmp} | grep -q {STOCKFISH_SHA256}"
        f" && mkdir -p {Path(STOCKFISH_PATH).parent} && mv {tmp} {STOCKFISH_PATH})",
    ]


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, text=True,
                          capture_output=True).stdout.strip()


def https_url(repo: str) -> str:
    """``git@host:owner/repo.git`` (or ``ssh://git@host/...``) as an HTTPS
    URL. The repository is public, so an agent without an SSH key for GitHub
    can still clone it; set ``DEEPNASH_CLEARML_KEEP_SSH=1`` to keep SSH."""
    if truthy(os.environ.get("DEEPNASH_CLEARML_KEEP_SSH")):
        return repo
    m = re.match(r"^(?:ssh://)?git@([^:/]+)[:/](.+)$", repo)
    return f"https://{m.group(1)}/{m.group(2)}" if m else repo


def _diff(base: str) -> str:
    """The code changes since ``base``. A new file counts only once git knows it."""
    new = _git("ls-files", "--others", "--exclude-standard", "--", *_CODE)
    if new:
        raise SystemExit(f"untracked files would be missing on the agent: {new.split()}"
                         f"; git add them first")
    # not _git: it strips, and a patch may end with an empty context line
    return subprocess.run(["git", "diff", base, "--", *_CODE], cwd=ROOT, check=True,
                          text=True, capture_output=True).stdout


def _remote_branches(remote: str, *only: str) -> list[str]:
    names = _git("for-each-ref", "--format=%(refname:strip=3)", *only,
                 f"refs/remotes/{remote}").split()
    return [name for name in names if name != "HEAD"]


def git_source(allow_dirty: bool = False) -> dict:
    """Repository URL, branch and commit of this checkout, for a task the agent
    can reproduce. With ``allow_dirty``, everything the remote does not have, commits
    and uncommitted changes, goes along as a diff on top of the newest commit it has.
    The branch is one that the remote has, since the agent clones it: another than the
    local one if that was never pushed."""
    commit = _git("rev-parse", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    remote = _git("config", "--default", "origin", "--get", f"branch.{branch}.remote")
    if remote == ".":  # follows another local branch
        remote = "origin"
    repo = https_url(_git("remote", "get-url", remote))
    pushed = _remote_branches(remote, f"--contains={commit}")
    if not pushed:
        if allow_dirty:
            bases = []
            for name in _remote_branches(remote):
                base = _git("merge-base", "HEAD", f"{remote}/{name}")
                ahead = int(_git("rev-list", "--count", f"{base}..HEAD"))
                bases.append((ahead, name != branch, name, base))
            if bases:
                _, _, name, base = min(bases)
                return {"repository": repo, "branch": name, "commit": base,
                        "diff": _diff(base)}
        raise SystemExit(
            f"commit {commit[:8]} is not on any remote branch, so the agent cannot "
            f"clone it: push it first (git push {remote} {branch})")
    if branch not in pushed:
        branch = pushed[0]
    diff = _diff("HEAD")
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
                       tags: list[str], parent: Optional[str] = None,
                       config: Optional[str] = None,
                       groups: Sequence[str] = ()) -> str:
    """A draft task that runs ``script`` (repo-relative) at ``source`` with
    ``params`` (``{section: {key: value}}``); enqueued unless ``queue`` is
    None. ``config`` is stored as the task's ``config.json``, ``groups`` are dependency
    groups of pyproject.toml it needs. Returns its id."""
    clearml = tracking._clearml()
    task = clearml.Task.create(
        project_name=project, task_name=name, task_type=task_type,
        repo=source["repository"], branch=source["branch"],
        commit=source["commit"], script=script, working_directory=".",
        add_task_init_call=False, detect_repository=False)
    if source.get("diff"):
        task.set_script(diff=source["diff"])
    task.set_base_docker(docker_image=docker_image(),
                         docker_arguments=docker_arguments(groups),
                         docker_setup_bash_script=docker_setup_script())
    task.set_parameters_as_dict(params)
    task.set_tags(sorted(set(tags)))
    if parent:
        task.set_parent(parent)
    if config:
        task.set_configuration_object("config.json", config_text=config,
                                      description="config the run will start with")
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
