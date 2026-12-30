#!/usr/bin/env python
"""The second leaderboard on all held-out openings, in low-priority chunks on ClearML.

    uv run --extra clearml python scripts/clearml_all_openings.py --queue cpu   # start
    uv run --extra clearml python scripts/clearml_all_openings.py --status
    uv run --extra clearml python scripts/clearml_all_openings.py --collect     # download, rate

tools/leaderboard.py gives each pairing 10 of the 100 openings. This plays the other 90 for the
players the leaderboard has when it is started; runs that enter later are not added.

One chunk is one task of at most ``--minutes``. A ClearML queue has no priorities, so there is
never more than one chunk in it: a chunk queues the next one, behind everything that waits. It
also looks at the queue every block (about 90 s), and stops early if another task waits. So other
tasks wait for minutes at most. Aborting the chunk ends the chain; ``--start N`` goes on from
a block (``--status`` shows it).

The games are played in passes of 10 more openings for every pairing, so what is there is balanced
after each pass. The order is fixed, so a chunk only needs to know its first block. Each uploads
its own games as ``leaderboard_fow_all_part.jsonl``; the leaderboard's own file is not touched.
"""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing as mp
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "scripts"))

import leaderboard as B  # noqa: E402
import tournament as T  # noqa: E402

from deepnash_rbc import clearml_queue as Q  # noqa: E402
from deepnash_rbc import clearml_store as store  # noqa: E402
from deepnash_rbc import tracking  # noqa: E402
from deepnash_rbc.analysis import leaderboard as L  # noqa: E402

SCRIPT = "scripts/clearml_all_openings.py"
PART = "leaderboard_fow_all_part.jsonl"
SUMMARY = "leaderboard_fow_all_summary.json"
PAIRS = "leaderboard_fow_all_pairs.json"  # small enough for the notebook, unlike the games
STEP = B.DEFAULTS["openings_per_pair"]  # openings per pairing and pass
BLOCK = 400  # pairings between two looks at the queue


def project() -> str:
    return f"{tracking.base_project()}/fow/all-openings"


def schedule(players: list[str], n_openings: int) -> list[tuple]:
    """``(a, b, games)`` as tools/leaderboard.py plays them, pass after pass. The first pass
    is left out: it is the leaderboard itself."""
    pairs = [(a, b) for a, b in combinations(sorted(players), 2) if L.run_of(a) != L.run_of(b)]
    random.Random(0).shuffle(pairs)
    return [(a, b, [("openings", k, white) for k in
                    L.pair_openings(a, b, n_openings, n_openings)[i:i + STEP]
                    for white in (a, b)])
            for i in range(STEP, n_openings, STEP) for a, b in pairs]


def others_waiting(queue: str, me: str) -> int:
    from clearml.backend_api.session.client import APIClient

    q, = APIClient().queues.get_all(name=f"^{queue}$")
    return sum(e.task != me for e in q.entries or [])


def enqueue(params: dict, source: dict, parent=None) -> str:
    return Q.create_and_enqueue(
        project(), f"all openings, chunk {params['chunk']}", SCRIPT,
        {"chunk": Q.str_params(params)}, params["queue"], source, "testing",
        ["variant:fow", "queued", "low-priority"], parent=parent)


def play(tasks, paths, out: Path, p: dict, waiting, progress) -> tuple[int, str]:
    """Play whole blocks until the time is up or ``waiting()``. Returns the next block."""
    start, n_blocks = int(p["start"]), -(-len(tasks) // BLOCK)
    block, t0, longest, games, errors = start, time.time(), 0.0, 0, 0
    with mp.get_context("spawn").Pool(
            int(p["workers"]), initializer=T._worker_init,
            initargs=(paths, "cpu", float(p["threshold"]), False, 16, "fow")) as pool, \
            out.open("w") as fh:
        while block < n_blocks:
            if waiting():
                return block, "another task is waiting"
            if block > start and time.time() - t0 + longest > 60 * float(p["minutes"]):
                return block, "time is up"
            t = time.time()
            for rows in pool.imap_unordered(B.play_pair, tasks[block * BLOCK:(block + 1) * BLOCK]):
                fh.write("".join(json.dumps(r) + "\n" for r in rows))
                games += len(rows)
                errors += sum(r["winner"] == "error" for r in rows)
            fh.flush()
            longest, block = max(longest, time.time() - t), block + 1
            print(f"[block {block}/{n_blocks}] {games / (time.time() - t0):.1f} games/s, "
                  f"{errors} errors", flush=True)
            progress(block)
    return block, "all games are played"


def execute(task) -> None:
    p = dict(task.get_parameters_as_dict()["chunk"])
    tracking.set_enabled(True)
    source = Q.current_source()  # read now: finish closes the task
    players = json.loads(p["players"])
    tasks = schedule(players, B.n_openings())
    n_blocks = -(-len(tasks) // BLOCK)

    def waiting() -> bool:
        try:
            return others_waiting(p["queue"], task.id) > 0
        except Exception as e:  # the server is away: go on
            print(f"[chunk] cannot read the queue: {type(e).__name__}: {e}")
            return False

    work = store.run_dir() / "all-openings"
    work.mkdir(parents=True, exist_ok=True)
    out = work / PART
    if waiting():  # before downloading anything
        block, why = int(p["start"]), "another task is waiting"
    else:
        field, paths = store.field("fow"), {b: b for b in B.BOTS}
        training = store.training_tasks("fow")
        steps: dict = {}
        for name in players:
            if name not in paths:
                steps.setdefault(L.run_of(name), []).append(L.step_of(name))
        for run, ss in steps.items():
            store.fetch_version(run[1:], work / "checkpoints", ss, tasks=training,
                                models={s: field[f"{run}_{s}"][2] for s in ss})
            for s in ss:
                paths[f"{run}_{s}"] = str(work / "checkpoints" / run
                                          / f"deepnash_async_{run}_{s}.pt")
        block, why = play(tasks, paths, out, p, waiting,
                          lambda b: task.set_progress(int(100 * b / n_blocks)))
        if out.stat().st_size:
            store.upload_games(task, PART, out)
    print(f"[chunk] stopped before block {block} of {n_blocks}: {why}")
    task.set_user_properties(next_block=str(block), blocks=str(n_blocks), stopped=why)
    tracking.finish(task, None)
    if block < n_blocks:
        p.update(start=block, chunk=int(p["chunk"]) + 1)
        print(f"[chunk] next: task {enqueue(p, source, parent=task.id)}")


# ------------------------------------------------------------- here, not queued
def chunks() -> list:
    clearml = tracking._clearml()
    ids = clearml.Task.query_tasks(project_name=project(), task_filter={"order_by": ["created"]})
    return [clearml.Task.get_task(task_id=i) for i in ids]


def status() -> None:
    for t in chunks():
        u = {k: v.get("value") for k, v in t.get_user_properties().items()}
        print(t.id, t.name, t.get_status(),
              f"next block {u.get('next_block', '?')} of {u.get('blocks', '?')}, "
              f"{u.get('stopped', '')}")


def pair_table(rows: list[dict]) -> list[dict]:
    """Points and games of every run against every other one, from both sides."""
    table: dict = {}
    for r in rows:
        white = {"white": 1.0, "draw": 0.5, "black": 0.0}[r["winner"]]
        a, b = L.run_of(r["white"]), L.run_of(r["black"])
        for run, rival, points in ((a, b, white), (b, a, 1 - white)):
            entry = table.setdefault((run, rival), [0.0, 0])
            entry[0] += points
            entry[1] += 1
    return [{"run": run, "rival": rival, "points": points, "games": games}
            for (run, rival), (points, games) in sorted(table.items())]


def collect(folder: Path) -> None:
    """Download the finished chunks and rate them together with the leaderboard's games.
    Players that are not in those, from before a new leaderboard was started, are left out."""
    parts = folder / "leaderboard_fow_all"
    parts.mkdir(exist_ok=True)

    def fetch(t):
        art, out = t.artifacts.get(PART), parts / f"{t.id}.jsonl.gz"
        if art is not None and t.get_status() == "completed" and not out.exists():
            partial = out.with_suffix(".partial")
            partial.write_bytes(Path(art.get_local_copy(raise_on_error=True)).read_bytes())
            partial.replace(out)

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, chunks()))
    rows, seen = [], set()

    def add(lines):
        for line in lines:
            r = json.loads(line)
            if r["board"] != "openings":
                continue
            key = (r["opening"], r["white"], r["black"])
            if r["winner"] != "error" and key not in seen:
                seen.add(key)
                rows.append(r)

    with (folder / B.GAMES).open() as f:
        add(f)
    base = len(rows)
    known = {r[side] for r in rows for side in ("white", "black")}
    for path in sorted(parts.glob("*.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            add(f)
    rows = [r for r in rows if r["white"] in known and r["black"] in known]
    selection = json.loads((folder / B.SUMMARY).read_text())["selection"]
    print(f"{base} games of the leaderboard and {len(rows) - base} more")
    (folder / PAIRS).write_text(json.dumps(pair_table(rows)) + "\n")
    B.print_summary(B.write_summary(rows, selection, {"threshold": B.DEFAULTS["threshold"]},
                                    folder / SUMMARY))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queue", default="cpu")
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--start", type=int, default=0, help="first block")
    ap.add_argument("--chunk", type=int, default=1, help="number in the task's name")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--collect", action="store_true")
    args = ap.parse_args()

    clearml = tracking._clearml()
    if not clearml.Task.running_locally():
        task = clearml.Task.init(auto_connect_arg_parser=False, auto_connect_frameworks=False)
        try:
            execute(task)
        except BaseException as e:
            tracking.finish(task, e)
            raise
        return
    if args.status:
        return status()
    if args.collect:
        return collect(ROOT / "results")
    if any(t.get_status() in ("queued", "in_progress") for t in chunks()):
        sys.exit("a chunk is queued or running already (see --status)")
    selection = json.loads((ROOT / "results" / B.SUMMARY).read_text())["selection"]
    players = L.players_of(selection, B.BOTS)
    if args.start:  # the block numbers belong to the players of the round
        players = json.loads(chunks()[-1].get_parameters_as_dict()["chunk"]["players"])
    tasks = schedule(players, B.n_openings())
    print(f"{len(players)} players, {len(tasks)} pairings to play, "
          f"{sum(len(g) for *_, g in tasks)} games, {-(-len(tasks) // BLOCK)} blocks")
    if args.dry_run:
        return
    tid = enqueue({"players": json.dumps(players), "start": args.start, "chunk": args.chunk,
                   "minutes": args.minutes, "workers": args.workers,
                   "threshold": B.DEFAULTS["threshold"], "queue": args.queue},
                  Q.git_source(args.allow_dirty))
    print(f"task {tid} -> queue {args.queue}")


if __name__ == "__main__":
    main()
