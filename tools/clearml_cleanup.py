"""Delete the checkpoints on the ClearML server that nobody needs any more.

    uv run --extra clearml --group notebooks python tools/clearml_cleanup.py            # dry run
    uv run --extra clearml --group notebooks python tools/clearml_cleanup.py --delete

The ladder ratings decide (deepnash_rbc/analysis/checkpoint_bands.py). The dry run lists every
checkpoint with the reason, and draws all runs into one picture. Local copies are never
touched, and games already played stay in the results. A deleted checkpoint cannot be restored.

Every checkpoint is judged once. Ratings move with every new game, so judging the kept ones again
would delete a few more of them each time. ``--delete`` therefore notes the last judged step at
the run (tag ``cleaned:<step>``), and all checkpoints up to there stay. If the run is trained
further, only the new ones are judged. Runs cleaned before there was a tag are recognised by
rated checkpoints that are gone from the server. ``--again v0.139.0`` judges a run from scratch.

Left alone: runs that train or are queued to continue, runs without ladder games, and everything
while rating games are queued or running. Unrated checkpoints of a rated run stay, except broken
ones (invalid numbers).
"""

from __future__ import annotations

import argparse
import math
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import tournament as T  # noqa: E402

from deepnash_rbc import clearml_store as store  # noqa: E402
from deepnash_rbc import tracking  # noqa: E402
from deepnash_rbc.analysis.leaderboard import RBC_PANEL  # noqa: E402
from deepnash_rbc.analysis.checkpoint_bands import Checkpoint, Limits, judge_runs  # noqa: E402

KEEP = ("v0.139.0_200000",  # in the Chipzen bot
        "v0.153.0_150000", "v0.154.0_150000",  # start of the runs with a late eta of 0.2
        *RBC_PANEL)  # the old runs every new RBC run plays
ACTIVE = ["queued", "in_progress"]
PLAYER = re.compile(r"(v\d+(?:\.\d+)+)_(\d+)")


def active(client, variant: str) -> tuple[set[str], list[str]]:
    """Runs (``v<version>``) that train or wait to go on, and the names of waiting rating jobs."""
    from clearml_eta import fetch

    base, runs, jobs = f"{tracking.base_project()}/{variant}", set(), []
    for r in fetch(client, base, status=ACTIVE):
        runs |= {f"v{r.version}"} if r.version else set()
        runs |= {r.source.split("@")[0]} if r.source.startswith("v") else set()
    for p in client.projects.get_all(name=f"^{re.escape(base)}/", only_fields=["id", "name"]):
        jobs += [r.name for r in fetch(client, p.name, status=ACTIVE)]
    return runs, jobs


def settled_steps(rows: list[dict], there: set[str], marks: dict[str, int]) -> dict[str, int]:
    """``{"v0.139.0": 200000}``: the step up to which the checkpoints of a run were judged before.
    ``there`` are the checkpoints on the server, ``marks`` the steps noted at the runs."""
    rated: dict[str, set[int]] = {}
    for name in {r[side] for r in rows for side in ("white", "black")}:
        if m := PLAYER.fullmatch(name):
            rated.setdefault(m[1], set()).add(int(m[2]))
    before = {run: max(steps) for run, steps in rated.items()
              if any(f"{run}_{s}" not in there for s in steps)}
    return before | marks


def broken(model) -> bool:
    import torch

    net = torch.load(model.get_local_copy(raise_on_error=True), map_location="cpu",
                     weights_only=False)["net"]
    return any(x.is_floating_point() and not bool(torch.isfinite(x).all()) for x in net.values())


def plot(runs: dict[str, list[Checkpoint]], untouched: set[str], lost: dict[str, list[int]],
         limits: Limits, title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    keep_ink, drop_ink, ink, soft = "#2a78d6", "#d03b3b", "#222222", "#777777"
    cols = 3
    rows = math.ceil(len(runs) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(8 * cols, 4.4 * rows), squeeze=False)
    for ax in axes.flat[len(runs):]:
        ax.axis("off")
    for ax, (run, cs) in zip(axes.flat, runs.items()):
        x, best = [c.step / 1000 for c in cs], max(c.estimate for c in cs)
        for band in sorted({c.band for c in cs}):
            inside = [c.step / 1000 for c in cs if c.band == band]
            pad = min((b - a for a, b in zip(x, x[1:])), default=5) / 2
            if band % 2 == 0:
                ax.axvspan(min(inside) - pad, max(inside) + pad, color="#eef0f3", lw=0, zorder=0)
        ax.plot(x, [c.curve - best for c in cs], color=soft, lw=2, zorder=1)
        for c in cs:
            color = keep_ink if c.keep else drop_ink
            ax.errorbar(c.step / 1000, c.rating - best, c.margin, color=color, lw=1, alpha=0.35,
                        zorder=2)
            ax.plot(c.step / 1000, c.estimate - best, "o" if c.keep else "x", color=color,
                    ms=9 if c.keep else 8, mew=1 if c.keep else 2.2, mec="white" if c.keep else color,
                    zorder=4 if c.keep else 3)
        above, before = 9, -math.inf  # labels of neighbours in turn above and below
        for c in (c for c in cs if c.keep):
            near = (c.step / 1000 - before) < 0.07 * x[-1]
            above, before = (-17 if near and above > 0 else 9), c.step / 1000
            ax.annotate(f"{c.step // 1000}k", (c.step / 1000, c.estimate - best), (0, above),
                        textcoords="offset points", ha="center", fontsize=9, color=ink, zorder=5)
        for s in lost.get(run, []):
            ax.axvline(s / 1000, color=drop_ink, ls=":", lw=2)
            ax.annotate("broken ", (s / 1000, 0.05), xycoords=("data", "axes fraction"),
                        ha="right", fontsize=9, color=ink)
        gone = sum(not c.keep for c in cs) + len(lost.get(run, []))
        ax.set_title(f"{run}: " + ("not touched, still in use" if run in untouched else
                                   f"keep {len(cs) + len(lost.get(run, [])) - gone}, delete {gone}"),
                     loc="left", fontsize=12, color=ink)
        low = min(c.estimate for c in cs) - best
        ax.set_ylim(max(low - 60, -650), 130)
        n = sum(c.estimate - best < -650 for c in cs)
        if n:
            ax.annotate(f"{n} more below, delete", (0.99, 0.03), xycoords="axes fraction",
                        ha="right", fontsize=9, color=soft)
        ax.grid(axis="y", color="#dddddd", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=soft)
        ax.set_xlabel("training steps (thousands)", color=soft)
        ax.set_ylabel("Elo behind the run's best", color=soft)
    handles = [plt.Line2D([], [], marker="o", ls="", color=keep_ink, ms=9, label="keep"),
               plt.Line2D([], [], marker="x", ls="", color=drop_ink, ms=8, mew=2.2, label="delete"),
               plt.Line2D([], [], color=soft, lw=2, label="fitted curve"),
               plt.Line2D([], [], color=soft, lw=1, alpha=0.6,
                          label="rating from its own games, 95% range"),
               plt.Rectangle((0, 0), 1, 1, color="#eef0f3",
                             label=f"grey / white: bands of at most {limits.width:g} Elo")]
    height = 4.4 * rows  # inches
    fig.suptitle(title, fontsize=16, x=0.01, y=1 - 0.12 / height, ha="left", va="top", color=ink)
    top = 1 - 0.95 / height
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 1 - 0.45 / height),
               ncols=5, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, top))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110, facecolor="white")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", choices=store.VARIANTS, default="fow")
    ap.add_argument("--delete", action="store_true", help="really delete (default: only show)")
    ap.add_argument("--dry-run", action="store_true", help="only show, which is the default")
    ap.add_argument("--run", nargs="*", help="only these runs, such as v0.139.0")
    ap.add_argument("--keep", nargs="*", default=[], help="also keep these, such as v0.139.0_40000")
    ap.add_argument("--again", nargs="+", default=[], metavar="RUN",
                    help="judge these from scratch, although they were cleaned before")
    ap.add_argument("--width", type=float, default=Limits.width, help="Elo within one band")
    ap.add_argument("--near", type=float, default=Limits.near,
                    help="Elo behind the best that still count as close")
    ap.add_argument("--chance", type=float, default=Limits.chance,
                    help="drop a checkpoint that is close with less than this probability")
    ap.add_argument("--top", type=int, default=Limits.top, help="kept in the best band")
    ap.add_argument("--png", type=Path, default=ROOT / "runs" / "cleanup" / "checkpoints.png")
    ap.add_argument("--no-open", action="store_true", help="do not open the picture")
    args = ap.parse_args()
    if args.delete and args.dry_run:
        ap.error("--delete or --dry-run, not both")

    tracking._clearml()
    from clearml.backend_api.session.client import APIClient

    limits = Limits(args.width, args.near, args.chance, args.top)
    field = store.field(args.variant)
    shared = store.latest_ladder_results(args.variant, store.LADDER_FILES[args.variant])
    if shared is None:
        sys.exit("no ladder results on the server")
    rows = T.read_rows(Path(shared))
    marks = {f"v{v}": step for v, step in store.cleaned_steps(args.variant).items()}
    settled = {run: step for run, step in settled_steps(rows, set(field), marks).items()
               if run not in args.again}
    old = {name for name, (v, step, _) in field.items() if step <= settled.get(f"v{v}", -1)}
    runs = judge_runs(rows, limits, set(field), (*KEEP, *args.keep, *old))
    if args.run or args.again:
        runs = {r: c for r, c in runs.items() if r in {*(args.run or ()), *args.again}}
    done = [r for r, cs in runs.items() if all(f"{r}_{c.step}" in old for c in cs)]
    runs = {r: c for r, c in runs.items() if r not in done}
    busy, jobs = active(APIClient(), args.variant)
    if done:
        print(f"cleaned before, nothing new: {', '.join(done)}")

    rated = {f"{run}_{c.step}" for run, cs in runs.items() for c in cs}
    lost: dict[str, list[int]] = {}
    for name, (version, step, model) in field.items():
        run = f"v{version}"
        if (run in runs and run not in busy and name not in rated and name not in old
                and broken(model)):
            lost.setdefault(run, []).append(step)

    drop: dict[str, set[int]] = {}
    for run, cs in runs.items():
        print(f"\n{run}" + ("   in use: nothing is deleted" if run in busy else ""))
        print("     step  rating  +-  estimate  close  band")
        best = max(c.estimate for c in cs)
        for c in cs:
            if f"{run}_{c.step}" in old:
                c.reason = "kept before"
            print(f"  {c.step:7d}  {c.rating - best:6.0f} {c.margin:3.0f}  {c.estimate - best:8.0f}"
                  f"  {100 * c.chance:4.0f}%  {c.band:4d}  {'keep  ' if c.keep else 'DELETE'} {c.reason}")
        for s in lost.get(run, []):
            print(f"  {s:7d}  {'not rated':>30}  DELETE broken (invalid numbers)")
        if run not in busy:
            drop[run] = {c.step for c in cs if not c.keep} | set(lost.get(run, []))
    total = sum(len(s) for s in drop.values())
    here = sum(f"v{v}" in runs for v, _, _ in field.values())
    title = f"{'Delete' if args.delete else 'Dry run: would delete'} {total} of {here} checkpoints"
    print(f"\n{title}")
    if runs:
        plot(runs, busy & set(runs), lost, limits, title, args.png)
        print(f"picture: {args.png}")
    if runs and not args.delete and not args.no_open and shutil.which("xdg-open"):
        subprocess.Popen(["xdg-open", str(args.png)], start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if jobs:
        print(f"{len(jobs)} rating job(s) queued or running: {', '.join(sorted(set(jobs))[:4])}")
    if not args.delete:
        return
    if jobs:
        sys.exit("nothing deleted: wait for the rating jobs, they may need these files")
    tasks = store.training_tasks(args.variant)
    for run in done:  # cleaned before there was a tag
        if run not in busy and run not in marks:
            store.mark_cleaned(run[1:], settled[run], tasks)
    for run, steps in drop.items():
        n = 0
        if steps:
            there = {s for v, s, _ in field.values() if f"v{v}" == run}
            n = store.remove_models(run[1:], there - steps)
            print(f"{run}: deleted {n} of {len(steps)}")
        if n == len(steps):
            store.mark_cleaned(run[1:], runs[run][-1].step, tasks)
        else:
            print(f"{run}: not finished, go on with --again {run}")


if __name__ == "__main__":
    main()
