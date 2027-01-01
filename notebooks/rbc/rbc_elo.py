# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.9", "polars>=1.0", "altair>=5.4", "anywidget>=0.9"]
# ///
"""Elo of the new RBC runs across their checkpoints.

Rates every player in ``results/tournament_rbc.jsonl`` together, anchored at trout = 0. First
all picked models in one large chart, then one chart per model with its learning curve, who
beats whom, and "what if" games are left out. Clicking a checkpoint opens a card with the
model's seeds and settings. The Fog of War counterpart is notebooks/fow/fow_elo.py; the
ladder of the models from before the fix of the move output is in tournament_elo.py.
``tools/clearml_pull.py --variant rbc --ladder-only`` fetches newer games.

Run:  uv run --group notebooks marimo edit notebooks/rbc/rbc_elo.py
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _(mo):
    mo.md("""
    # Reconnaissance Blind Chess: the new models across training

    How the RBC models trained since the fix of the move output get better. Each point is a
    saved checkpoint, rated against the whole ladder with **trout = 0**. All games start from
    openings the models never trained from.

    The opponents are the bots, ten old runs from before the fix (one checkpoint each) and the
    best checkpoints of the other new runs. The band is ±1σ from the number of games only. In
    RBC the result depends a lot on who plays, and two seeds of one model can be far apart, so
    small differences mean little. Which *model* is better is decided by the points against the
    panel in `rbc_leaderboard.py`.
    """)
    return


@app.cell
def _(bots, mo, n_games, old, runs):
    mo.md(
        f"**{runs['model'].n_unique()} new models in {runs.height} runs**, rated from {n_games:,} games: "
        + ", ".join(f"{k} {e:.0f}" for k, e in sorted(bots.items(), key=lambda x: -x[1]))
        + (f". The old runs lie between {old['elo'].min():.0f} and {old['elo'].max():.0f}." if old.height else "."))
    return


@app.cell
def _(mo):
    mo.md("""
    ## All new models

    One colour per model. The thick line is the mean over its seeds (dashed if there are several), the thin lines are the seeds.
    The **grey band** holds the ten old runs: above it a model is better than all of them.

    **Point at a line or checkpoint** to highlight its model, **click** it for its card.
    """)
    return


@app.cell
def _(full, mo):
    # From the full ladder, so that "what if" does not reset the picks.
    _options = {f"{r['model']}  ({r['versions']})": r["model"]
                for r in full.models.sort("order").iter_rows(named=True)}
    picker = mo.ui.multiselect(options=_options, value=list(_options)[-8:], label="models (up to 8)",
                               max_selections=8, full_width=True)
    seeds_switch = mo.ui.switch(value=True, label="single seeds")
    mo.vstack([picker, seeds_switch])
    return picker, seeds_switch


@app.cell(hide_code=True)
def _(PALETTE, ahead, band, clickable, curves, full, ladder, mean_curves, picker, refs, seeds_switch, tip, xmax, ylim):
    def _spec():
        # the place in the full ladder gives the colour, so picks and "what if" do not change it
        names = [m for m in full.models.sort("order")["model"] if m in picker.value]
        taken, colour = set(), {}
        for m in names:
            slot = full.models.sort("order")["model"].to_list().index(m) % len(PALETTE)
            while slot in taken:
                slot = (slot + 1) % len(PALETTE)
            taken.add(slot)
            colour[m] = PALETTE[slot]
        seeds, means, dots, legend = [], [], [], []
        for (m, v), run in ladder.group_by("model", "version", maintain_order=True):
            if m not in colour:
                continue
            if seeds_switch.value:
                seeds.append({"model": m, "color": colour[m], "width": 1.2, "opacity": 0.5,
                              "points": run.select("step", "elo").rows()})
                if v in curves:
                    seeds.append(ahead(curves[v], m, colour[m]))
            dots += [{"x": r["step"], "y": r["elo"], "r": 4, "model": m, "color": colour[m],
                      "player": r["player"], "tip": tip(r)} for r in run.iter_rows(named=True)]
        for (m,), mean in mean_curves.group_by("model", maintain_order=True):
            if m in colour:
                means.append({"model": m, "color": colour[m], "width": 2.8, "opacity": 1,
                              "dashed": mean["seeds"][0] > 1, "points": mean.select("step", "elo").rows()})
                legend.append({"color": colour[m], "model": m, "text": m})
        return {"width": 920, "height": 560, "xmax": xmax * 1.02, "ylim": list(ylim),
                "xticks": list(range(0, xmax + 1, 20000)),
                "yticks": list(range(int(-(-ylim[0] // 100) * 100), int(ylim[1]) + 1, 100)),
                "xlabel": "checkpoint (learner steps)", "ylabel": "Elo (trout = 0)", "highlight": True,
                "bands": band(xmax * 1.02), "refs": refs(True), "lines": seeds + means, "dots": dots, "legend": legend}

    compare_chart = clickable(_spec(), "compare")
    return (compare_chart,)


@app.cell(hide_code=True)
def _(beside, compare_chart):
    beside([compare_chart], ["compare"])
    return


@app.cell
def _(ladder, mo, picker, pl):
    mo.accordion({"Elo of the picked models at every checkpoint, per seed": mo.ui.table(
        ladder.filter(pl.col("model").is_in(picker.value)).sort("order", "step").with_columns(
            pl.col("elo").round().cast(pl.Int64),
            pl.format("{} s{} ({})", "model", pl.col("seed").cast(pl.String).fill_null("?"), "version").alias("run"))
        .pivot(on="run", index="step", values="elo").sort("step"), selection=None, page_size=20,
    ) if picker.value else mo.md("No models picked.")})
    return


@app.cell
def _(CODES_TEXT, mo):
    mo.md(f"""
    ## Each model

    Its seeds with their ±1σ bands. The grey line is the learning curve fitted through a run's
    ratings, which rises ever more slowly. Its **dashed part** is the same curve carried on:
    where the next checkpoints may lie if the run were trained for half as many steps again.
    It only knows the ratings of the run itself. The large point is the peak, the dashed lines
    are mht and trout, and the wide grey band holds the old runs.

    **Click** a point for that checkpoint's card, or anywhere else in the chart for the best one.

    The letters in brackets are parts of the Fog of War recipe: {CODES_TEXT}.
    """)
    return


@app.cell
def _(PALETTE, ahead, band, clickable, curves, ladder, models, pl, refs, runs, tip, xmax, ylim):
    def _small(name):
        seeds = runs.filter(pl.col("model") == name).sort("seed", "order")
        best = seeds.sort("peak_elo", descending=True).row(0, named=True)
        spec = {"title": name, "width": 400, "height": 280, "xmax": xmax * 1.04, "ylim": list(ylim),
                "xticks": list(range(0, xmax + 1, 40000)),
                "yticks": list(range(int(-(-ylim[0] // 200) * 200), int(ylim[1]) + 1, 200)),
                "refs": refs(False), "anywhere": f"{best['version']}_{best['peak_step']}",
                "bands": band(xmax * 1.04), "lines": [], "dots": [], "legend": []}
        for seed, color in zip(seeds.iter_rows(named=True), PALETTE):
            run = ladder.filter(pl.col("version") == seed["version"])
            spec["bands"].append({"color": color, "points": run.select(
                "step", pl.col("elo") - pl.col("se"), (pl.col("elo") + pl.col("se")).alias("high")).rows()})
            curve = curves.get(seed["version"])
            if curve:
                spec["lines"] += [{"model": name, "color": "#777777", "width": 2.5, "opacity": 0.8,
                                   "points": curve.fitted}, ahead(curve, name, "#777777")]
            spec["lines"].append({"model": name, "color": color, "width": 2, "opacity": 1,
                                  "points": run.select("step", "elo").rows()})
            spec["dots"] += [{"x": r["step"], "y": r["elo"], "color": color, "model": name,
                              "r": 6 if r["step"] == seed["peak_step"] else 3.5, "player": r["player"],
                              "tip": tip(r)} for r in run.iter_rows(named=True)]
            spec["legend"].append({"color": color, "text": f"s{seed['seed']}  {seed['version']}  peak "
                                                           f"{seed['peak_elo']} at {seed['peak_step'] // 1000}k"})
        return clickable(spec, name)

    # Apart from the layout below, so that opening a card does not draw them again.
    small_charts = {name: _small(name) for name in models.sort("order")["model"]}
    return (small_charts,)


@app.cell
def _(beside, mo, small_charts):
    _names = list(small_charts)
    mo.vstack([beside([small_charts[n] for n in _names[i:i + 3]], _names[i:i + 3])
               for i in range(0, len(_names), 3)])
    return


@app.cell(hide_code=True)
def _(ROOT, close_card, get_card, json, ladder, mo, models, pl, runs, score_of):
    def card_at(place):
        """The model card, if it was opened here."""
        if get_card() is None or get_card()[0] != place:
            return None
        player = get_card()[1]
        row = ladder.filter(pl.col("player") == player)
        if row.is_empty():
            return mo.md(f"**{player}** is left out by *What if*.")
        r = row.row(0, named=True)
        model = models.filter(pl.col("model") == r["model"]).row(0, named=True)
        lines, config = ["| seed | version | peak | last |", "|---|---|---|---|"], None
        for s in runs.filter(pl.col("model") == r["model"]).sort("seed", "order").iter_rows(named=True):
            folder, name = ROOT / "checkpoints" / s["version"], s["version"]
            last = ladder.filter(pl.col("version") == s["version"], pl.col("step") == s["last_step"])["elo"][0]
            if (folder / "clearml_task.json").exists():
                task = json.loads((folder / "clearml_task.json").read_text())["id"]
                name = f"[{name}](http://localhost:8080/projects/*/experiments/{task}/output/log)"
            if config is None and (folder / "config.json").exists():
                config = json.loads((folder / "config.json").read_text())
            lines.append(f"| {s['seed']} | {name} | {s['peak_elo']} at {s['peak_step'] // 1000}k | "
                         f"{last:.0f} at {s['last_step'] // 1000}k |")
        setup = ["No config found."]
        if config:
            net, rnad, train = config["network"], config["rnad"], config["train"]
            facts = [("network", net.get("arch") or "resnet"), ("past turns it sees", config["encoding"]["history"]),
                     ("eta", rnad["eta"]), ("learning rate", f"{rnad['lr']:g}"), ("c_clip", rnad.get("c_clip", 1.0)),
                     ("critic for every move", "yes" if rnad.get("q_critic") else "no"),
                     ("material", " ".join(f"{x:g}" for x in rnad.get("material") or []) or "no"),
                     ("critic sees the true board", "yes" if rnad.get("critic_truth") else "no"),
                     ("batch", train["batch_trajectories"]), ("new games per step", train.get("drain_per_cycle"))]
            cells = [f"{k} | **{v}**" for k, v in facts]
            setup = ["| setting | value | setting | value |", "|:---|:---|:---|:---|"] + [
                f"| {a} | {b} |" for a, b in zip(cells[::2], cells[1::2])]
        against = " | ".join(f"{score_of(player, b):.0f}" if score_of(player, b) is not None else "-"
                             for b in ("mht", "trout", "attacker", "old"))
        return mo.callout(mo.vstack([
            mo.hstack([mo.md(f"### {r['model']}"), close_card], align="center"),
            mo.md(f"Mean peak **{model['mean_peak']}** over {model['seeds']} seed{'s' if model['seeds'] > 1 else ''}, "
                  f"place {models['model'].to_list().index(r['model']) + 1} of {models.height} new models."),
            mo.md("\n".join(lines)), mo.md("\n".join(setup)),
            mo.md(f"Clicked checkpoint: **{player}**, Elo {r['elo']:.0f} ± {r['se']:.0f} from {r['games']} games. "
                  "Its points out of 100 games:"),
            mo.md(f"| mht | trout | attacker | old runs |\n|---|---|---|---|\n| {against} |"),
        ], gap=0.4))

    def beside(charts, places):
        """The charts in a row that wraps, with the open card right next to its chart."""
        parts = []
        for chart, place in zip(charts, places):
            part, card = f'<div style="flex: none">{chart.text}</div>', card_at(place)
            if card is not None:  # chart and card wrap as one
                part = ('<div style="display: flex; gap: 12px; align-items: flex-start">'
                        f'{part}<div style="flex: 1 1 420px; width: 420px; min-width: 300px">{card.text}</div></div>')
            parts.append(part)
        return mo.Html('<div style="display: flex; flex-wrap: wrap; gap: 12px; align-items: flex-start">'
                       f'{"".join(parts)}</div>')

    return (beside,)


@app.cell
def _(mo):
    mo.md("""
    ## Who beats whom

    Points out of 100 games of the run on the **left** against the opponent **above**, over all
    its checkpoints, also the weak early ones. Darker is more. Empty means they never met. Point at a field for the number
    of games. It shows all games, also those left out by *What if*.
    """)
    return


@app.cell
def _(BOTS, alt, full, mo, pl, sides):
    def _show():
        new = full.runs.sort("order")
        rows = new["version"].to_list()
        rivals = BOTS + full.old.sort("elo", descending=True)["version"].to_list() + rows
        label = {r["version"]: f"{r['version']}  {r['model']} s{r['seed']}" for r in new.iter_rows(named=True)}
        c = (sides.filter(pl.col("run").is_in(rows), pl.col("rival").is_in(rivals), pl.col("run") != pl.col("rival"))
             .group_by("run", "rival").agg((100 * pl.col("score").mean()).alias("points"), pl.len().alias("games"))
             .with_columns(pl.col("run").replace(label).alias("row")))
        base = alt.Chart(c).encode(
            x=alt.X("rival:N", sort=rivals, title=None, axis=alt.Axis(orient="top", labelAngle=-60)),
            y=alt.Y("row:N", sort=[label[r] for r in rows], title=None, axis=alt.Axis(labelLimit=330)),
            tooltip=["row", alt.Tooltip("rival:N", title="against"), alt.Tooltip("points:Q", format=".0f"), "games"])
        return mo.ui.altair_chart((
            base.mark_rect(stroke="white", strokeWidth=1).encode(color=alt.Color("points:Q", legend=None, scale=alt.Scale(
                domain=[0, 30, 50, 70, 100], range=["#fdeee4", "#fbdac5", "#f79a68", "#c4531a", "#a03504"])))
            + base.mark_text(fontSize=11).encode(
                text=alt.Text("points:Q", format=".0f"),
                color=alt.condition("datum.points > 65", alt.value("white"), alt.value("#191919")))
        ).properties(width=alt.Step(32), height=alt.Step(26)), chart_selection=False)

    _show()
    return


@app.cell
def _(mo):
    mo.md("""
    ## What if

    Leave runs or opponents out, and everything above is rated again without their games. If a
    rating changes a lot, it hangs on a few opponents.
    """)
    return


@app.cell
def _(BOTS, full, mo):
    _options = {f"{r['version']}  {r['model']} s{r['seed']}": r["version"]
                for r in full.runs.sort("order").iter_rows(named=True)}
    _options |= {f"{r['version']}  {r['model']} s{r['seed']} (old)": r["version"]
                 for r in full.old.sort("order").iter_rows(named=True)}
    # trout stays, it is the zero of the scale
    _options |= {b: b for b in BOTS if b in full.bots and b != "trout"}
    drop = mo.ui.multiselect(options=_options, label="leave out", full_width=True)
    drop
    return (drop,)


@app.cell
def _(full, mo, n_games, pl, runs):
    mo.stop(n_games == full.n_games)
    mo.vstack([
        mo.callout(mo.md(f"**{full.n_games - n_games:,} of {full.n_games:,} games are left out** of all ratings in this "
                         "notebook. Peak Elo per run, largest change first:"), kind="warn"),
        mo.ui.table(runs.select("version", "model", "seed", pl.col("peak_elo").alias("what_if")).join(
            full.runs.select("version", pl.col("peak_elo").alias("all_games")), on="version").with_columns(
            (pl.col("what_if") - pl.col("all_games")).alias("change")).sort(pl.col("change").abs(), descending=True),
            selection=None, page_size=8)])
    return


@app.cell
def _(mo):
    mo.md("""
    ## Peaks

    Per new model, then per run, then the old runs on the same scale.
    """)
    return


@app.cell
def _(mo, models, old, pl, runs):
    mo.vstack([
        mo.ui.table(models.drop("order"), selection=None, page_size=50),
        mo.ui.table(runs.drop("order"), selection=None, page_size=50),
        mo.ui.table(old.sort("elo", descending=True).select(
            "version", "model", "seed", "step", pl.col("elo", "se").round(0), "games"), selection=None, page_size=50),
    ])
    return


@app.cell
def _(mo):
    mo.md("""
    # Data

    Where the ratings above come from. marimo runs the cells in the order they need each other, not from top to bottom.
    """)
    return


@app.cell
def _():
    import json
    import math
    import re
    import sys
    from collections import Counter
    from pathlib import Path
    from types import SimpleNamespace

    import altair as alt
    import marimo as mo
    import polars as pl

    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT / "notebooks" / "fow"))  # the chart and the names are the same
    from elo_chart import EloChart
    from fow_models import CODES_TEXT, describe, fork_of

    from deepnash_rbc.analysis.checkpoint_bands import trajectories
    from deepnash_rbc.analysis.elo import bradley_terry
    from deepnash_rbc.analysis.leaderboard import run_of

    ZERO = "trout"  # about as strong as the old models, so its own rating is well known
    BOTS = ["mht", "trout", "attacker", "random"]
    # Colour-blind-safe in this order (adjacent slots), as in fow_elo.py
    PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    return (
        BOTS, CODES_TEXT, Counter, EloChart, PALETTE, Path, ROOT, SimpleNamespace, ZERO, alt, bradley_terry,
        describe, fork_of, json, math, mo, pl, re, run_of, trajectories,
    )


@app.cell
def _(ROOT, mo):
    # another folder: marimo edit notebooks/rbc/rbc_elo.py -- --results DIR
    folder_input = mo.ui.text(value=str(mo.cli_args().get("results") or ROOT / "results"),
                              label="folder of the ladder games", full_width=True)
    folder_input
    return (folder_input,)


@app.cell
def _(Path, folder_input, mo):
    # When the file changes, every cell that names this runs again.
    games_file = mo.watch.file(Path(folder_input.value) / "tournament_rbc.jsonl")
    return (games_file,)


@app.cell
def _(BOTS, Counter, SimpleNamespace, ZERO, bradley_terry, describe, fork_of, math, pl, re, run_of, trajectories):
    def rate(games):
        """Rate all players of these games together. ``ladder`` has one row per checkpoint of the
        new runs, ``runs`` one per run, ``models`` one per model, ``old`` the old checkpoints."""
        played = Counter(r[side] for r in games for side in ("white", "black"))
        elo = bradley_terry(games, sorted(played))
        elo = {p: e - elo.get(ZERO, 0.0) for p, e in elo.items()}
        names = {v: describe(v) for v in {run_of(p) for p in played} if v[0] == "v"}
        rows = []
        for player, n in played.items():
            if player in BOTS:
                continue
            version, step = run_of(player), int(player.rsplit("_", 1)[1])
            m, number = names[version], [int(x) for x in re.findall(r"\d+", version)]
            rows.append({"player": player, "version": version, "order": number[0] * 10**6 + number[1] * 10**3 + number[2],
                         "step": step, "elo": elo[player], "se": 347.0 / math.sqrt(n),  # as in tools/tournament.py
                         "games": n, "model": m.name, "seed": m.seed, "new": m.fixed})
        everyone = pl.DataFrame(rows, infer_schema_length=None).sort("order", "step")
        ladder = everyone.filter("new")
        runs = (ladder.sort("elo", descending=True).group_by("version", maintain_order=True).agg(
            pl.col("model", "seed").first(), pl.col("elo").first().round().cast(pl.Int64).alias("peak_elo"),
            pl.col("step").first().alias("peak_step"), pl.col("step").max().alias("last_step"),
            pl.len().alias("checkpoints"), pl.col("order").first()))
        # Best first; a model is rated by the mean of its seeds' peaks.
        models = (runs.sort("order").group_by("model", maintain_order=True).agg(
            pl.len().alias("seeds"), pl.col("peak_elo").mean().round().cast(pl.Int64).alias("mean_peak"),
            pl.col("peak_elo").min().alias("lowest_peak"), pl.col("peak_elo").max().alias("highest_peak"),
            pl.col("version").str.join(", ").alias("versions"), pl.col("order").first())
            .sort("mean_peak", descending=True))
        forks = {v: fork for v in runs["version"] if (fork := fork_of(v))}
        curves = {v: c for v, c in trajectories(games, forks, zero=ZERO).items()
                  if v in set(ladder.filter(pl.len().over("version") > 2)["version"])}
        return SimpleNamespace(bots={b: elo[b] for b in BOTS if b in elo}, ladder=ladder, runs=runs, models=models,
                               old=everyone.filter(~pl.col("new")), curves=curves, n_games=len(games))

    return (rate,)


@app.cell
def _(Path, describe, games_file, json, mo, rate, run_of):
    _fetch = "`uv run --extra clearml python tools/clearml_pull.py --variant rbc --ladder-only`"
    _path = Path(games_file)
    mo.stop(not _path.exists(), mo.callout(mo.md(
        f"No `{_path.name}` here yet: it comes with the first RBC run that has played its rating games. Then fetch it "
        f"with {_fetch}."), kind="warn"))
    with _path.open() as _f:
        all_games = [r for r in map(json.loads, _f) if r["winner"] != "error"]
    _runs = {run_of(r[s]) for r in all_games for s in ("white", "black")}
    mo.stop(not any(v[0] == "v" and describe(v).fixed for v in _runs), mo.callout(mo.md(
        f"`{_path.name}` has no games of a new model. If there should be some, their configs may be missing in "
        "`checkpoints/`: `uv run --extra clearml python tools/clearml_pull.py --variant rbc` fetches them."), kind="warn"))
    full = rate(all_games)
    return all_games, full


@app.cell
def _(BOTS, all_games, describe, pl, run_of):
    # Every game twice, once from each side.
    sides = pl.DataFrame([
        {"player": r[me], "run": run_of(r[me]), "rival": run_of(r[you]),
         "score": 0.5 if r["winner"] == "draw" else float(r["winner"] == me)}
        for r in all_games for me, you in (("white", "black"), ("black", "white"))])
    _old = [v for v in sides["run"].unique() if v not in BOTS and not describe(v).fixed]

    def score_of(player, rival):
        """Points out of 100 of a checkpoint against a bot, or against all old runs ("old")."""
        mean = sides.filter(pl.col("player") == player,
                            pl.col("rival").is_in(_old if rival == "old" else [rival]))["score"].mean()
        return None if mean is None else 100 * mean

    return score_of, sides


@app.cell
def _(all_games, drop, full, mo, rate, run_of):
    _out = set(drop.value)
    if _out:
        _kept = [g for g in all_games if not _out & {run_of(g["white"]), run_of(g["black"])}]
        mo.stop({run_of(g[s]) for g in _kept for s in ("white", "black")}.isdisjoint(set(full.runs["version"])),
                mo.callout(mo.md("No new run is left. Take one back in *What if*."), kind="warn"))
        with mo.status.spinner("Rating again without these games..."):
            _rated = rate(_kept)
    else:
        _rated = full
    bots, ladder, runs, models, old, curves, n_games = (
        _rated.bots, _rated.ladder, _rated.runs, _rated.models, _rated.old, _rated.curves, _rated.n_games)
    return bots, curves, ladder, models, n_games, old, runs


@app.cell
def _(bots, curves, ladder, old, pl):
    # The same axes for all charts, so they can be compared by eye. mht and the old runs fit in.
    xmax = max([ladder["step"].max()] + [c.ahead[-1][0] for c in curves.values()])
    _marks = [e for b, e in bots.items() if b in ("mht", "trout")] + old["elo"].to_list()
    ylim = (min([(ladder["elo"] - ladder["se"]).min(), *_marks]) // 50 * 50,
            max([(ladder["elo"] + ladder["se"]).max(), *_marks]) // 50 * 50 + 100)

    def band(width):
        """Where the old runs are, over the whole width."""
        if not old.height:
            return []
        low, high = old["elo"].min(), old["elo"].max()
        return [{"color": "#777777", "points": [(0, low, high), (width, low, high)]}]

    def refs(named):
        """The bots that fit in as dashed lines."""
        return [{"y": e, **({"label": f"{b} {e:.0f}"} if named else {})}
                for b, e in bots.items() if ylim[0] <= e <= ylim[1]]

    # Mean over the seeds, only at the checkpoints that every seed of the model has.
    mean_curves = (ladder.with_columns(pl.col("version").n_unique().over("model").alias("seeds"))
                   .group_by("model", "seeds", "step").agg(pl.col("elo").mean(), pl.len().alias("n"))
                   .filter(pl.col("n") == pl.col("seeds")).sort("model", "step"))
    return band, mean_curves, refs, xmax, ylim


@app.cell
def _(EloChart, mo):
    # The open card: None, or where it was opened and the checkpoint that was clicked.
    get_card, set_card = mo.state(None)
    close_card = mo.ui.button(label="Close", on_click=lambda _: set_card(None))

    def clickable(spec, place):
        """The chart as a widget that opens the card at ``place``."""
        return mo.ui.anywidget(EloChart(spec, lambda player: set_card((place, player))))

    def tip(r):
        """Text shown when pointing at a checkpoint."""
        return (f"{r['model']} s{r['seed']}\n{r['version']} at {r['step']:,}\n"
                f"Elo {r['elo']:.0f} ± {r['se']:.0f} in {r['games']} games")

    def ahead(curve, model, color):
        """The dashed line to where the next checkpoints of a run may lie."""
        return {"model": model, "color": color, "width": 2, "opacity": 0.8, "ahead": True,
                "points": [p[:2] for p in curve.ahead]}

    return ahead, clickable, close_card, get_card, tip


if __name__ == "__main__":
    app.run()
