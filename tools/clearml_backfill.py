#!/usr/bin/env python
"""Import finished training runs into ClearML as completed tasks.

For every version folder this creates a task in ``<project>/<variant>`` holding
the pinned config.json (hyperparameters and configuration object), the metrics
JSONL as scalars (train records thinned to every --every-th step; skill records
all) and each checkpoint as a model, uploaded to the file server (so queued
ladder and resume tasks can download it) or, with --no-upload, registered by
its local path only. The task id is written
to ``v<version>/clearml_task.json``, so a later resume continues the imported
task and the ladder (``tournament.py --clearml``) reports Elo to it.

Folders that already have a task are skipped unless --force is given.

    uv run --extra clearml python tools/clearml_backfill.py --since 0.64.0 --dry-run
    uv run --extra clearml python tools/clearml_backfill.py --since 0.64.0
    uv run --extra clearml python tools/clearml_backfill.py v0.58.0 v0.61.0

Server and credentials come from ~/clearml.conf, the base project from
DEEPNASH_CLEARML_PROJECT (default deepnash-rbc).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from deepnash_rbc import tracking
from deepnash_rbc.checkpoints import _version_key, existing_versions

ROOT = Path(__file__).resolve().parent.parent


def read_jsonl(path: Path):
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def checkpoint_step(path: Path) -> int | None:
    m = re.search(r"_(\d+)\.pt$", path.name)
    return int(m.group(1)) if m else None


def backfill(vdir: Path, every: int, dry_run: bool, upload: bool) -> str | None:
    from clearml import OutputModel, Task
    from clearml.backend_api import Session

    files_server = Session.get_files_server_host()

    version = vdir.name[1:]
    cfg_path = vdir / "config.json"
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    variant = cfg.get("encoding", {}).get("variant", "rbc")
    arch = cfg.get("network", {}).get("arch", "resnet")
    metrics = sorted(vdir.glob("metrics*.jsonl"))
    ckpts = sorted((p for p in vdir.glob("*.pt") if checkpoint_step(p) is not None),
                   key=checkpoint_step)
    project = f"{tracking.base_project()}/{variant}"
    print(f"v{version}: {project}, arch={arch}, {len(metrics)} metrics file(s), "
          f"{len(ckpts)} checkpoint(s)")
    if dry_run:
        return None

    task = Task.create(project_name=project, task_name=f"v{version}",
                       task_type="training", detect_repository=False,
                       add_task_init_call=False)
    task.set_tags([f"arch:{arch}", f"variant:{variant}", "backfill",
                   f"{tracking.VERSION_TAG}{version}"])
    task.set_user_properties(version=version, variant=variant)
    fork = cfg.get("train", {}).get("fork_source")
    if fork:
        parent = tracking.read_task_id(vdir.parent / fork.split("@", 1)[0])
        if parent:
            task.set_parent(parent)
    if cfg:
        task.set_parameters_as_dict(cfg)
        task.set_configuration_object("config.json", config_text=cfg_path.read_text(),
                                      description="pinned v<version>/config.json")
    task.mark_started(force=True)
    logger = task.get_logger()
    n = 0
    for path in metrics:
        for rec in read_jsonl(path):
            if not tracking.should_report(rec, every):
                continue
            step = tracking.record_step(rec) or 0
            for title, series, value in tracking.scalars_from_record(rec):
                logger.report_scalar(title, series, value, iteration=step)
                n += 1
    for path in ckpts:
        step = checkpoint_step(path)
        model = OutputModel(task=task, name=path.name, framework="PyTorch",
                            tags=[f"step:{step}"])
        if upload:
            model.update_weights(weights_filename=str(path), upload_uri=files_server,
                                 iteration=step, auto_delete_file=False,
                                 async_enable=False)
        else:
            model.update_weights(register_uri=path.resolve().as_uri(), iteration=step)
    task.flush(wait_for_uploads=True)
    task.mark_completed(force=True)
    tracking.write_task_id(vdir, task.id, project)
    print(f"  -> task {task.id}: {n} scalar points, {len(ckpts)} model(s)")
    return task.id


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("versions", nargs="*", help="versions to import, e.g. v0.64.0")
    ap.add_argument("--since", default=None, metavar="VERSION",
                    help="import every version >= this one (e.g. 0.64.0)")
    ap.add_argument("--checkpoint-dir", default=str(ROOT / "checkpoints"))
    ap.add_argument("--every", type=int, default=100,
                    help="report every Nth train record (default 100)")
    ap.add_argument("--force", action="store_true",
                    help="import even if the folder already has a task")
    ap.add_argument("--upload", action=argparse.BooleanOptionalAction, default=True,
                    help="upload checkpoints to the file server (default); "
                         "--no-upload registers their local path only")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    ckdir = Path(args.checkpoint_dir)
    versions = [v.lstrip("v") for v in args.versions]
    if args.since:
        since = _version_key(args.since.lstrip("v"))
        versions += [v for v in existing_versions(str(ckdir)) if _version_key(v) >= since]
    if not versions:
        sys.exit("nothing to import: give versions or --since")
    for v in sorted(dict.fromkeys(versions), key=_version_key):
        vdir = ckdir / f"v{v}"
        if not vdir.is_dir():
            print(f"v{v}: no folder {vdir}, skipping")
            continue
        if tracking.read_task_id(vdir) and not args.force:
            print(f"v{v}: already has a ClearML task, skipping (--force to redo)")
            continue
        backfill(vdir, max(1, args.every), args.dry_run, args.upload)


if __name__ == "__main__":
    main()
