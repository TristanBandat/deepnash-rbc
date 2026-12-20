#!/usr/bin/env python
"""Write ``sweeps/sweep_fow_lstm_rest.json``: the interrupted run 2 of
``sweep_fow_lstm.json`` resumed in place, followed by runs 3 to 8.

Run it from the repo root while the newest version is still the interrupted run:

    .venv/bin/python scripts/continue_fow_lstm.py
"""

import json

from deepnash_rbc.checkpoints import existing_versions, find_latest_checkpoint

version = existing_versions("checkpoints")[-1]
with open(f"checkpoints/v{version}/config.json") as f:
    cfg = json.load(f)
if (cfg["network"]["arch"], cfg["rnad"]["lr"], cfg["train"]["seed"]) != ("xlstm", 5e-5, 0):
    raise SystemExit(f"v{version} is not run 2 (fow-xlstm-lr5e-5-s0)")
latest = find_latest_checkpoint("checkpoints", version=version)
if latest is None:
    raise SystemExit(f"v{version} has no checkpoint to resume from")

with open("sweeps/sweep_fow_lstm.json") as f:
    sweep = json.load(f)
first = {"name": sweep["runs"][1]["name"], "resume": f"v{version}", "overrides": {}}
sweep["runs"] = [first] + sweep["runs"][2:]
with open("sweeps/sweep_fow_lstm_rest.json", "w") as f:
    json.dump(sweep, f, indent=2)
    f.write("\n")
print(f"continuing from {latest}")
