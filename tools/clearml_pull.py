#!/usr/bin/env python
"""Download finished runs and their ladder from the ClearML server.

The opposite of tools/clearml_backfill.py. For every version it fills
``checkpoints/v<version>/`` with config.json, clearml_task.json and the
checkpoints that are missing here, and it updates the variant's ladder games
(``results/tournament_fow.jsonl`` or ``tournament_rbc.jsonl``) from the newest finished
ladder task. It also fetches the second leaderboard (tools/leaderboard.py): its games, by
the same rule, the summary made from them, and in Fog of War the games against misty.
Nothing is deleted, on either side, and neither existing checkpoints nor unchanged
result files are downloaded again, so it is safe to rerun.

    uv run --extra clearml python tools/clearml_pull.py --dry-run      # what is missing here
    uv run --extra clearml python tools/clearml_pull.py                # every completed run
    uv run --extra clearml python tools/clearml_pull.py v0.91.0        # one run
    uv run --extra clearml python tools/clearml_pull.py v0.91.0@120000 # one checkpoint
    uv run --extra clearml python tools/clearml_pull.py --ladder-only

Without versions, only completed Fog of War runs are taken (``--variant rbc``
for the others); a version given by name may still be training. Checkpoints that are
no longer on the server (tools/clearml_cleanup.py) are skipped. The local ladder
file is replaced only if the server's one contains all of its games.

The server is asked about all versions at once, in threads. Checkpoints are
downloaded one after the other: a single download already fills the connection.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from deepnash_rbc import clearml_store as store
from deepnash_rbc.checkpoints import _version_key

ROOT = Path(__file__).resolve().parent.parent
LOOKUPS = 8  # server queries at the same time
LEADERBOARD = "leaderboard_{}.jsonl"
SUMMARY = "leaderboard_{}_summary.json"
MISTY = "leaderboard_fow_misty.jsonl"


def missing_steps(vdir: Path, steps) -> list[int]:
    version = vdir.name[1:]
    return [s for s in sorted(steps)
            if not (vdir / f"deepnash_async_v{version}_{s}.pt").exists()]


def pull_version(spec: str, root: Path, dry_run: bool, models: dict,
                 tasks: list[dict]) -> None:
    version, _, step = spec.lstrip("v").partition("@")
    # tools/clearml_cleanup.py deletes checkpoints on the server, so a missing one is fine
    if not models:
        print(f"v{version}: skipped, no checkpoints on the server")
        return
    if step and int(step) not in models:
        print(f"v{version}: skipped step {step}, not on the server (has {sorted(models)})")
        return
    vdir = root / f"v{version}"
    todo = missing_steps(vdir, [int(step)] if step else models)
    pinned = all((vdir / f).exists() for f in ("config.json", "clearml_task.json"))
    if not todo and pinned:
        print(f"v{version}: up to date")
        return
    print(f"v{version}: {'missing' if dry_run else 'downloading'} "
          f"{len(todo)} checkpoint(s) {todo}{'' if pinned else ' and its json files'}",
          flush=True)
    if not dry_run:
        store.fetch_version(version, root, todo, models=models, tasks=tasks)


def _games(path: Path) -> Counter:
    return Counter(line for line in path.read_text().splitlines() if line.strip())


def update_ladder(remote: Path, local: Path, dry_run: bool) -> bool:
    """Replace ``local`` by ``remote`` unless that would lose games."""
    if remote == local:  # the store found the same file here
        print(f"{local.name}: up to date")
        return True
    theirs = _games(remote)
    ours = _games(local) if local.exists() else Counter()
    only_here = (ours - theirs).total()
    if only_here:
        print(f"{local.name}: NOT updated, {only_here} game(s) are only in the "
              f"local file", file=sys.stderr)
        return False
    new = (theirs - ours).total()
    if not new:
        print(f"{local.name}: up to date ({ours.total()} games)")
        return True
    print(f"{local.name}: {new} new game(s), {theirs.total()} in total")
    if not dry_run:
        local.parent.mkdir(parents=True, exist_ok=True)
        tmp = local.with_suffix(".part")
        shutil.copyfile(remote, tmp)
        tmp.replace(local)
    return True


def pull_leaderboard(results: Path, dry_run: bool, variant: str = "fow") -> bool:
    """The second leaderboard. Its summary is taken only together with its games."""
    name, summary_name = LEADERBOARD.format(variant), SUMMARY.format(variant)
    games = store.latest_leaderboard_file(variant, name, results / name)
    if games is None:
        print(f"{name}: no leaderboard task on the server")
        return True
    if not update_ladder(games, results / name, dry_run):
        return False
    summary = store.latest_leaderboard_file(variant, summary_name, results / summary_name)
    if summary not in (None, results / summary_name) and not dry_run:
        shutil.copyfile(summary, results / summary_name)
    return True


def pull_misty(results: Path, dry_run: bool) -> bool:
    """The games of the same checkpoints against misty."""
    games = store.latest_misty_games("fow", MISTY, results / MISTY)
    if games is None:
        print(f"{MISTY}: no misty task with games on the server")
        return True
    return update_ladder(games, results / MISTY, dry_run)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("versions", nargs="*", metavar="VERSION[@STEP]",
                    help="default: every completed run of --variant")
    ap.add_argument("--variant", choices=tuple(store.LADDER_FILES), default="fow")
    ap.add_argument("--dry-run", action="store_true", help="only list what is missing")
    only = ap.add_mutually_exclusive_group()
    only.add_argument("--ladder-only", action="store_true", help="no checkpoints")
    only.add_argument("--no-ladder", action="store_true", help="only checkpoints")
    args = ap.parse_args()
    if args.ladder_only and args.versions:
        ap.error("--ladder-only takes no versions")

    if not args.ladder_only:
        tasks = store.training_tasks()
        variant_of = {t["version"]: t["variant"] for t in tasks}
        specs = args.versions or sorted(
            {t["version"] for t in tasks
             if t["variant"] == args.variant and t["status"] == "completed"},
            key=_version_key)
        for spec in specs:
            version = spec.lstrip("v").partition("@")[0]
            if version not in variant_of:
                ap.error(f"there is no run v{version} on the server")
            if variant_of[version] != args.variant:
                ap.error(f"v{version} is a {variant_of[version]} run: "
                         f"add --variant {variant_of[version]}")
        with ThreadPoolExecutor(LOOKUPS) as pool:
            found = list(pool.map(
                lambda spec: store.version_models(spec.partition("@")[0], tasks), specs))
        if not args.versions:  # one line for all runs that were deleted
            empty = [spec for spec, models in zip(specs, found) if not models]
            if empty:
                print(f"skipped {len(empty)} run(s) without checkpoints on the server "
                      f"(v{empty[0]} to v{empty[-1]})")
        for spec, models in zip(specs, found):
            if not models and not args.versions:
                continue
            pull_version(spec, ROOT / "checkpoints", args.dry_run, models, tasks)

    ok = True
    if not args.no_ladder:
        name = store.LADDER_FILES[args.variant]
        remote = store.latest_ladder_results(args.variant, name, ROOT / "results" / name)
        if remote is None:
            print(f"{name}: no finished ladder task on the server")
        else:
            ok = update_ladder(remote, ROOT / "results" / name, args.dry_run)
        ok = pull_leaderboard(ROOT / "results", args.dry_run, args.variant) and ok
        if args.variant == "fow":
            ok = pull_misty(ROOT / "results", args.dry_run) and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
