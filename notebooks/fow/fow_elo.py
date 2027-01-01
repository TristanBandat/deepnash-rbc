# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.9", "polars>=1.0", "altair>=5.4", "anywidget>=0.9"]
# ///
"""Elo of the Fog of War runs across their checkpoints.

Rates every player in ``results/tournament_fow.jsonl`` together, so all runs are on
the same, latest ladder, anchored at attacker = 0. Only runs with material in the reward are
shown at first, a switch at the top shows all and the group picker has the others. Runs of the same model with different
seeds are grouped. First the final recipe and the steps that led to it in one large chart,
then the final recipe in other sizes against the games it has seen, then one chart per
picked group (such as xLSTM square) with its variants, and one small chart per model. Clicking a graph opens a card with the model's seeds
and config, "what if" leaves games out of the rating, a map shows who beats whom, and any
local checkpoint can be played against. ``tools/clearml_pull.py`` fetches newer games.

Run:  uv run --group notebooks marimo edit notebooks/fow/fow_elo.py
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _(FINAL, mo):
    mo.md(rf"""
    # Fog of War: the final model across training

    **{FINAL}** is the final recipe. First how it and the steps towards it learn, then how its
    size and the number of games matter, then all other models.

    Each point is a saved checkpoint, rated against the whole ladder with
    **attacker = 0**. The band is ±1σ from the number of games only. It does not cover
    the spread between seeds, or a run that has one opponent's opening memorised, and
    both can move a rating by more than the band.
    """)
    return


@app.cell
def _(mo):
    all_switch = mo.ui.switch(value=False, label="also show the runs without material in the reward")
    return (all_switch,)


@app.cell
def _(all_switch, baselines, mo, models, n_games, rated, runs):
    mo.vstack([
        mo.md(
            f"**{models.height} of {rated.models.height} models and {runs.height} of "
            f"{rated.runs.height} runs are shown.** All are rated together, from {n_games} games: "
            + ", ".join(f"{_k} {_e:.0f}" for _k, _e in baselines.items())
        ),
        all_switch,
    ])
    return


@app.cell
def _(mo):
    mo.md("""
    ## The final model and the steps to it

    One colour per model. The thick dashed line is the mean over its seeds, the thin lines are
    the seeds. All other runs are grey. At the start the models with
    material in the reward are picked, or the steps to the final recipe if all runs are shown. A model with one seed is less certain than one with two or three.

    **Point at a line or checkpoint** to highlight its model, **click** it for its
    model's card. A click on a line picks its closest checkpoint.
    """)
    return


@app.cell
def _(STEPS, all_switch, mo, seen):
    # From the full ladder, so that "what if" does not reset the picks.
    _options = {
        f"{_r['model']}  ({_r['versions']})": _r["model"]
        for _r in seen.models.sort("order").iter_rows(named=True)
    }
    picker = mo.ui.multiselect(
        options=_options,
        value=([_k for _k, _v in _options.items() if _v in STEPS] if all_switch.value
               else list(_options)[-8:]),
        label="models (up to 8)",
        max_selections=8,
        full_width=True,
    )
    seeds_switch = mo.ui.switch(value=True, label="single seeds")
    others_switch = mo.ui.switch(value=True, label="other runs in grey")
    mo.vstack([picker, mo.hstack([seeds_switch, others_switch], justify="start", gap=2)])
    return others_switch, picker, seeds_switch


@app.cell(hide_code=True)
def _(
    FINAL, OTHER, PALETTE, ahead, baselines, clickable, curves, ladder, mean_curves, models, others_switch,
    picker, seeds_switch, slots, tip, xmax, ylim,
):
    for _m in set(slots) - set(picker.value):
        del slots[_m]
    for _m in picker.value:
        if _m not in slots:
            slots[_m] = min(set(range(len(PALETTE))) - set(slots.values()))
    _color = {_m: PALETTE[_slot] for _m, _slot in slots.items()}

    _grey, _seeds, _means, _dots = [], [], [], []
    for (_m, _v), _run in ladder.group_by("model", "version", maintain_order=True):
        _picked = _m in _color
        if not _picked and not others_switch.value:
            continue
        if not _picked or seeds_switch.value:
            (_seeds if _picked else _grey).append({
                "model": _m, "color": _color.get(_m, OTHER), "width": 1.2 if _picked else 1,
                "opacity": 0.5 if _picked else 1,
                "points": _run.select("step", "elo").rows()})
        if _picked and seeds_switch.value and _v in curves:
            _seeds.append(ahead(curves[_v], _m, _color[_m]))
        _dots += [
            {"x": _r["step"], "y": _r["elo"], "r": 4 if _picked else 2.5, "model": _m,
             "color": _color.get(_m, OTHER), "player": _r["player"], "tip": tip(_r)}
            for _r in _run.iter_rows(named=True)
        ]
    for (_m,), _mean in mean_curves.group_by("model", maintain_order=True):
        if _m in _color:
            _means.append({"model": _m, "color": _color[_m], "width": 2.5, "opacity": 1,
                           "dashed": _mean["seeds"][0] > 1,
                           "points": _mean.select("step", "elo").rows()})
    compare_chart = clickable({
        "width": 920, "height": 600, "xmax": xmax * 1.02, "ylim": list(ylim),
        "xticks": list(range(0, xmax + 1, 20000)),
        "yticks": list(range(int(-(-ylim[0] // 100) * 100), int(ylim[1]) + 1, 100)),
        "xlabel": "checkpoint (learner steps)", "ylabel": "Elo (attacker = 0)",
        "highlight": True,
        "refs": [{"y": _e, "label": f"{_b} {_e:.0f}"} for _b, _e in baselines.items()],
        "lines": _grey + _seeds + _means,
        "dots": sorted(_dots, key=lambda _d: _d["model"] in _color),  # grey below
        "legend": [{"color": _color[_m], "model": _m, "text": _m + (" (final)" if _m == FINAL else "")}
                   for _m in models["model"] if _m in _color],  # best first
    }, "compare")
    return (compare_chart,)


@app.cell(hide_code=True)
def _(
    SimpleNamespace, axes, before, before_games, both_sides, hidden_apart, mean_of_seeds, rated, sides,
):
    # What the charts by group and the cards of a ladder need: this one with all its runs, also
    # those that are not shown above, and the one from before the fix.
    now = SimpleNamespace(
        ladder=rated.ladder, runs=rated.runs, models=hidden_apart(rated.models), sides=sides,
        baselines=rated.baselines, means=mean_of_seeds(rated.ladder),
        axes=axes(rated.ladder, rated.curves), curves=rated.curves)
    then = before and SimpleNamespace(
        ladder=before.ladder, runs=before.runs, models=before.models,
        sides=both_sides(before_games), baselines=before.baselines,
        means=mean_of_seeds(before.ladder), axes=axes(before.ladder, {}), curves={})
    return now, then


@app.cell(hide_code=True)
def _(ROOT, close_card, get_card, json, mo, now, pl, then):
    def card_at(place):
        """The model card, if it was opened here."""
        if get_card() is None or get_card()[0] != place:
            return None
        player = get_card()[1]
        source = then if place.startswith("then ") else now
        ladder, runs, models, sides = source.ladder, source.runs, source.models, source.sides
        row = ladder.filter(pl.col("player") == player)
        if row.is_empty():
            return mo.md(f"**{player}** is left out by *What if*.")
        r = row.row(0, named=True)
        model = models.filter(pl.col("model") == r["model"]).row(0, named=True)
        place_of = models["model"].to_list().index(r["model"]) + 1
        rank = (ladder["elo"] > r["elo"]).sum() + 1
        score = sides.filter(pl.col("player") == player)["score"]

        lines = ["| seed | version | peak | last |", "|---|---|---|---|"]
        config = None
        for seed in runs.filter(pl.col("model") == r["model"]).sort("seed", "order").iter_rows(
                named=True):
            version = seed["version"]
            folder = ROOT / "checkpoints" / version
            last = ladder.filter((pl.col("version") == version)
                                 & (pl.col("step") == seed["last_step"]))["elo"][0]
            hours, name = "", version
            metrics = folder / f"metrics_{version}.jsonl"
            if metrics.exists():
                with metrics.open("rb") as f:  # the last record has the total time
                    f.seek(max(0, metrics.stat().st_size - 4096))
                    wall = json.loads(f.read().splitlines()[-1]).get("wall_s")
                hours = f" ({wall / 3600:.1f} h)" if wall else ""
            if (folder / "clearml_task.json").exists():
                task = json.loads((folder / "clearml_task.json").read_text())["id"]
                name = f"[{version}](http://localhost:8080/projects/*/experiments/{task}/output/log)"
            if config is None and (folder / "config.json").exists():
                config = json.loads((folder / "config.json").read_text())
            lines.append(f"| {seed['seed']} | {name} | {seed['peak_elo']} at "
                         f"{seed['peak_step'] // 1000}k | {last:.0f} at "
                         f"{seed['last_step'] // 1000}k{hours} |")

        facts = []
        if config:
            net, rnad = config["network"], config["rnad"]
            facts = [("architecture", net.get("arch") or "resnet")]
            if r["token"] != "none":
                facts += [("token", r["token"]), ("mixer", (
                    f"{net['square_dim']} per square" if r["token"] == "square"
                    else f"{net['mixer_dim']} x {net['mixer_layers']} layers"))]
            if net.get("arch") == "xlstm":
                facts.append(("sLSTM blocks", net.get("xlstm_slstm_at", [1]) or "none"))
            facts.append(("encoder blocks", net.get("enc_blocks", 4)))
            share = config["train"].get("fow_opening_share")
            facts += [("games from openings", f"{share:.0%}" if share else "none"),
                      ("history", config["encoding"]["history"]), ("eta", rnad["eta"]),
                      ("learning rate", f"{rnad['lr']:g}"),
                      ("batch", config["train"]["batch_trajectories"])]
        # Two settings per row, to keep the card short.
        cells = [f"{k} | **{v}**" for k, v in facts] + [" | "] * (len(facts) % 2)
        setup = ["| setting | value | setting | value |", "|:---|:---|:---|:---|"] + [
            f"| {left} | {right} |" for left, right in zip(cells[::2], cells[1::2])
        ] if facts else ["No config found."]
        return mo.callout(mo.vstack([
            mo.hstack([mo.md(f"### {r['model']}"), close_card], align="center"),
            mo.md(f"Mean peak **{model['mean_peak']}** over {model['seeds']} "
                  f"seed{'s' if model['seeds'] > 1 else ''}, place {place_of} of "
                  f"{models.height} models."),
            mo.md("\n".join(lines)),
            mo.md("\n".join(setup)),
            # Text and table apart: together, marimo puts a large gap between them.
            mo.md(f"Clicked checkpoint: **{player}**"),
            mo.md("| Elo | rank | score | games |\n|---|---|---|---|\n"
                  f"| {r['elo']:.0f} ± {r['se']:.0f} | {rank} of {ladder.height} | "
                  f"{score.mean():.0%} | {len(score)} |"),
        ], gap=0.4))

    def beside(charts, places):
        """The charts in a row that wraps, with the open card right next to its chart."""
        parts = []
        for chart, place in zip(charts, places):
            part = f'<div style="flex: none">{chart.text}</div>'
            card = card_at(place)
            if card is not None:  # chart and card wrap as one
                part = ('<div style="display: flex; gap: 12px; align-items: flex-start">'
                        f'{part}<div style="flex: 1 1 420px; width: 420px; min-width: 300px">'
                        f"{card.text}</div></div>")
            parts.append(part)
        return mo.Html('<div style="display: flex; flex-wrap: wrap; gap: 12px; '
                       f'align-items: flex-start">{"".join(parts)}</div>')

    return (beside,)


@app.cell(hide_code=True)
def _(beside, compare_chart):
    beside([compare_chart], ["compare"])
    return


@app.cell
def _(ladder, mo, picker, pl):
    # The numbers behind the chart: one row per checkpoint, one column per run.
    mo.accordion({
        "Elo of the picked models at every checkpoint, per seed": mo.ui.table(
            ladder.filter(pl.col("model").is_in(picker.value))
            .sort("model", "seed", "order", "step")
            .with_columns(
                pl.col("elo").round().cast(pl.Int64),
                pl.format("{} s{} ({})", "model", pl.col("seed").cast(pl.String).fill_null("?"),
                          "version").alias("run"),
            )
            .pivot(on="run", index="step", values="elo")
            .sort("step"),
            selection=None, page_size=20,
        ) if picker.value else mo.md("No models picked.")
    })
    return


@app.cell
def _(mo):
    mo.md("""
    ## Do a larger network and more games help?

    The final recipe with half and double the weights, against the number of **self-play games**
    it has learned from. Every run gets the same number of new games per learner step, so runs
    at the same place have also done the same number of steps. The thick line is the mean
    over the seeds at the checkpoints that all of them have, the thin lines are the seeds.

    Size helps if the larger networks end higher in every seed, and more games help if the lines
    still rise at the end. Two seeds of one model can be 50 Elo or more apart, so direct
    games from the held-out openings decide, not this chart.
    """)
    return


@app.cell(hide_code=True)
def _(ROOT, SIZES, alt, json, ladder, mean_curves, mo, pl):
    def _show():
        there = [m for m in SIZES if m in set(ladder["model"])]
        if len(there) < 2:
            return mo.md("*Only one size has been rated so far. The others follow with "
                         "`sweeps/sweep_fow_scaling.json`.*")
        per_step = {v: json.loads((ROOT / "checkpoints" / v / "config.json").read_text())["train"]["drain_per_cycle"]
                    for v in ladder.filter(pl.col("model").is_in(there))["version"].unique()}
        games = lambda t: t.with_columns(
            (pl.col("step") * pl.col("per_step") / 1e6).alias("million"),
            pl.col("model").replace_strict(SIZES, default=None).alias("size"))
        runs = games(ladder.filter(pl.col("model").is_in(there)).with_columns(
            pl.col("version").replace_strict(per_step).alias("per_step")))
        rate = runs.group_by("model").agg(pl.col("per_step").first())
        means = games(mean_curves.filter(pl.col("model").is_in(there)).join(rate, on="model"))
        x = alt.X("million:Q", title="self-play games (million)")
        y = alt.Y("elo:Q", title="Elo (attacker = 0)", scale=alt.Scale(zero=False))
        colour = alt.Color("size:N", title=None, scale=alt.Scale(
            domain=list(SIZES.values()), range=["#9ec5f4", "#257de0", "#0d366b"]),  # light to dark: small to large
            legend=alt.Legend(orient="top", labelLimit=300, labelFontSize=12))
        tip = ["version", "seed", "step", alt.Tooltip("elo:Q", format=".0f"), "games"]
        return mo.ui.altair_chart((
            alt.Chart(runs).mark_line(strokeWidth=1, opacity=0.5).encode(x=x, y=y, color=colour, detail="version:N")
            + alt.Chart(runs).mark_circle(size=25, opacity=0.6).encode(x=x, y=y, color=colour, tooltip=tip)
            + alt.Chart(means).mark_line(strokeWidth=3).encode(x=x, y=y, color=colour)
        ).properties(width=860, height=380), chart_selection=False, legend_selection=False)

    _show()
    return


@app.cell
def _(CODES_TEXT, mo):
    mo.md(f"""
    ## Models by group

    At the start only the group of the final model is picked. Up to v0.132 the networks read nearly every move's score from the wrong square. Models
    **after the fix** (*a* in the brackets) and **before the fix** are therefore apart, and only the first
    are in the rest of this notebook. Pick the groups
    to show; a group is a network and how the board is turned into tokens for its mixer
    (mean, flatten or square, the CNNs have none). Runs that the switch at the top hides can be
    picked here too, in the groups *without material*.

    The **large chart** of a group compares its variants: the thick dashed line is
    the mean over the seeds, the thin lines are the seeds. A model with one seed has a thick
    solid line. After the fix, a **small chart** per model shows its seeds with their
    ±1σ bands. The grey line is the learning curve fitted through a run's ratings: it
    rises ever more slowly. It stays
    complete when checkpoints are deleted, because it is made from the games. A run that continues another one
    also uses that run's checkpoints up to there. The **dashed part is the same curve carried on**: where the next
    checkpoints may lie if the run were trained on, for half as many steps again (at most 50k). The grey band is ±1σ.
    It only knows the ratings of the run itself. The large point is the peak, the dashed lines are stockfish and attacker.

    The letters in brackets are the settled parts of the recipe: {CODES_TEXT}. What is still
    being tested is written out.

    In the names, *enc8* means 8 encoder blocks instead of 4, and *+openings* that half of
    the training games started from balanced openings. *batch*, *c_clip*, *neurd_clip* and
    *value* are training settings that differ from the usual ones. *ch176* means 176 channels instead
    of 128, and *from 150k* that a run of the same seed was continued from there.

    The ladder itself only plays from the normal start, so it does not
    show how a model does from openings; `fow_leaderboard.py` does.

    **Click a graph** for the model's card, which opens beside it. A click on a
    point picks that checkpoint, a click on a line of a large chart its closest one,
    and a click anywhere else in a small chart the model's best one.
    """)
    return


@app.cell
def _(PALETTE, ahead, clickable, now, pl, tip):
    def small_graph(name):
        ladder, runs, curves, (xmax, ylim) = now.ladder, now.runs, now.curves, now.axes
        seeds = runs.filter(pl.col("model") == name).sort("seed", "order")
        best = seeds.sort("peak_elo", descending=True).row(0, named=True)
        spec = {
            "title": name, "width": 400, "height": 280, "xmax": xmax * 1.04,
            "ylim": list(ylim), "xticks": list(range(0, xmax + 1, 40000)),
            "yticks": list(range(int(-(-ylim[0] // 200) * 200), int(ylim[1]) + 1, 200)),
            "refs": [{"y": elo} for elo in now.baselines.values()],
            "anywhere": f"{best['version']}_{best['peak_step']}",
            "bands": [], "lines": [], "dots": [], "legend": [],
        }
        for seed, color in zip(seeds.iter_rows(named=True), PALETTE):
            run = ladder.filter(pl.col("version") == seed["version"])
            spec["bands"].append({"color": color, "points": run.select(
                "step", pl.col("elo") - pl.col("se"),
                (pl.col("elo") + pl.col("se")).alias("high")).rows()})
            spec["lines"].append({"model": name, "color": "#777777", "width": 2.5, "opacity": 0.8,
                                  "points": curves[seed["version"]].fitted})
            spec["lines"].append(ahead(curves[seed["version"]], name, "#777777"))
            spec["bands"].append({"color": "#777777", "points": [
                (step, low, high) for step, _, low, high in curves[seed["version"]].ahead]})
            spec["lines"].append({"model": name, "color": color, "width": 2, "opacity": 1,
                                  "points": run.select("step", "elo").rows()})
            spec["dots"] += [
                {"x": r["step"], "y": r["elo"], "color": color, "model": name,
                 "r": 6 if r["step"] == seed["peak_step"] else 3.5,
                 "player": r["player"], "tip": tip(r)}
                for r in run.iter_rows(named=True)
            ]
            spec["legend"].append({"color": color, "text": (
                f"s{seed['seed']}  {seed['version']}  peak {seed['peak_elo']} at "
                f"{seed['peak_step'] // 1000}k")})
        spec["legend"].append({"color": "#777777", "text": "fitted trajectory, dashed: forecast"})
        return clickable(spec, name)

    # Apart from the layout below, so that opening a card does not draw them again.
    small_graphs = {
        name: small_graph(name)
        for name in now.models.filter("fixed")["model"]
    }
    return (small_graphs,)


@app.cell
def _(BASELINES, PALETTE, ahead, clickable, now, pl, then, tip):
    def variants_graph(group, names, place, source):
        """All models of a group in one chart, one colour each, oldest first."""
        ladder, models, (xmax, ylim) = source.ladder, source.models, source.axes
        seeds, means, dots, legend = [], [], [], []
        for name, color in zip(names, PALETTE):
            for (version,), run in ladder.filter(pl.col("model") == name).group_by(
                    "version", maintain_order=True):
                seeds.append({"model": name, "color": color, "width": 1.2, "opacity": 0.5,
                              "points": run.select("step", "elo").rows()})
                if version in source.curves:
                    seeds.append(ahead(source.curves[version], name, color))
                dots += [{"x": r["step"], "y": r["elo"], "r": 3, "model": name, "color": color,
                          "player": r["player"], "tip": tip(r)} for r in run.iter_rows(named=True)]
            mean = source.means.filter(pl.col("model") == name)
            row = models.filter(pl.col("model") == name).row(0, named=True)
            means.append({"model": name, "color": color, "width": 3, "opacity": 1,
                          "dashed": row["seeds"] > 1,
                          "points": mean.select("step", "elo").rows()})
            legend.append({"color": color, "model": name, "text": (
                f"{name}  ({row['seeds']} seed{'s' if row['seeds'] > 1 else ''}, "
                f"mean peak {row['mean_peak']})")})
        return clickable({
            "title": f"{group}: variants", "width": 920, "height": 440, "xmax": xmax * 1.02,
            "ylim": list(ylim), "xticks": list(range(0, xmax + 1, 20000)),
            "yticks": list(range(int(-(-ylim[0] // 200) * 200), int(ylim[1]) + 1, 200)),
            "xlabel": "checkpoint (learner steps)", "ylabel": "Elo (attacker = 0)",
            "highlight": True,
            "refs": [{"y": elo, "label": f"{b} {elo:.0f}"}
                     for b, elo in source.baselines.items()],
            "lines": seeds + [m for m in means if m["points"]], "dots": dots, "legend": legend,
        }, place)

    def charts(source, fixed, prefix=""):
        """Per group its variants, in more than one chart if the palette's 8 colours are not
        enough. A group with a model to measure against has it first in every chart."""
        models = source.models.filter(pl.col("fixed") == fixed)
        known, out = set(models["model"]), {}
        for (group,), part in models.sort("order").group_by("group", maintain_order=True):
            names = part["model"].to_list()
            base = [b for b in [BASELINES.get(group.removesuffix(", without material"))] if b in known]
            size = len(PALETTE) - len(base)
            parts = [base + names[i:i + size] for i in range(0, len(names), size)]
            out[group] = [variants_graph(group, names, f"{prefix}{group} {i}", source)
                          for i, names in enumerate(parts)]
        return out

    variant_graphs = charts(now, True)
    then_graphs = charts(then, False, "then ") if then else {}
    return then_graphs, variant_graphs


@app.cell
def _(FINAL, before, full, hidden_apart, mo, pl, seen):
    # From the full ladder, so that "what if" does not reset the picks.
    def group_picker(models, fixed, picked):
        sizes = {}
        for r in models.sort("order").iter_rows(named=True):
            if r["fixed"] == fixed:
                sizes[r["group"]] = sizes.get(r["group"], 0) + 1
        options = {f"{g}  ({n} model{'s' if n > 1 else ''})": g for g, n in sizes.items()}
        return mo.ui.multiselect(options=options, value=[k for k, g in options.items() if g in picked],
                                 label="groups", full_width=True)

    _own = seen.models.filter(pl.col("model") == FINAL)["group"].to_list()  # the group of the final model
    after_picker = group_picker(hidden_apart(full.models), fixed=True, picked=_own or seen.models["group"].to_list())
    before_picker = group_picker(before.models, fixed=False, picked=[]) if before else None
    return after_picker, before_picker


@app.cell
def _(beside, mo, now, pl, small_graphs, then_graphs, variant_graphs):
    def show_then(groups):
        """The variants of each group from before the fix."""
        return mo.vstack([
            part for group in groups for part in (mo.md(f"#### {group}"), *(
                beside([graph], [f"then {group} {i}"])
                for i, graph in enumerate(then_graphs[group])))])

    def show_groups(groups, columns=3):
        """Per group its variants in one graph, then one per model that has its own."""
        parts = []
        for group in groups:
            if group not in variant_graphs:  # left out by "what if"
                continue
            parts.append(mo.md(f"#### {group}"))
            for i, graph in enumerate(variant_graphs[group]):
                parts.append(beside([graph], [f"{group} {i}"]))
            names = [n for n in now.models.filter(pl.col("group") == group).sort("order")["model"]
                     if n in small_graphs]
            for i in range(0, len(names), columns):
                row = names[i:i + columns]
                parts.append(beside([small_graphs[n] for n in row], row))
        return mo.vstack(parts)

    return show_groups, show_then


@app.cell
def _(after_picker, mo):
    mo.vstack([
        mo.md("### After the fix"),
        after_picker if after_picker.options else mo.md("No rated models yet."),
    ])
    return


@app.cell
def _(after_picker, show_groups):
    show_groups(after_picker.value)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Who beats whom

    Points out of 100 games of the row's run against the column's, over all their checkpoints. The
    **darker**, the more points, with most of the change between 30 and 70. A dot in the corner marks a
    short repeat, as defined under *What if*. Empty means
    they never met. **Click a field**
    for the games behind it, they open in the corner of the window. This map shows all games of the runs on it, also those left out by *What if*.
    """)
    return


@app.cell
def _(alt, mo, pl, results, seen, set_pair, sides):
    _order = seen.runs.sort("order")["version"].to_list() + ["stockfish", "attacker"]
    _label = {_r["version"]: f"{_r['version']}  {_r['model']} s{_r['seed']}"
              for _r in seen.runs.iter_rows(named=True)}
    _cells = (
        results(sides.filter(pl.col("run").is_in(_order) & pl.col("rival").is_in(_order)
                             & (pl.col("run") != pl.col("rival"))), "run", "rival")
        .group_by("run", "rival")
        .agg(pl.col("score", "games").sum(), pl.col("repeat").any())
        .with_columns(
            (pl.col("score") / pl.col("games")).alias("share"),
            pl.col("run").replace(_label).alias("row"),
            pl.format("{}|{}", "run", "rival").alias("pair"),
        )
    )
    _pick = alt.selection_point(name="pick", fields=["pair"], on="click", clear=False,
                                empty=False)
    _base = alt.Chart(_cells).encode(
        alt.X("rival:N", sort=_order, title=None,
              axis=alt.Axis(orient="top", labelAngle=-60)),
        alt.Y("row:N", sort=[_label.get(_v, _v) for _v in _order], title=None,
              axis=alt.Axis(labelLimit=300)),
    )
    _map = _base.mark_rect(cursor="pointer").encode(
        color=alt.Color("share:Q", title="score", legend=None,
                        scale=alt.Scale(domain=[0, 0.3, 0.5, 0.7, 1],
                                        range=["#fdeee4", "#fbdac5", "#f79a68", "#c4531a", "#a03504"])),
        stroke=alt.condition(_pick, alt.value("#0b0b0b"), alt.value(None)),
        strokeWidth=alt.condition(_pick, alt.value(2), alt.value(0)),
        tooltip=[alt.Tooltip("row:N", title="run"), alt.Tooltip("rival:N", title="against"),
                 alt.Tooltip("share:Q", title="score", format=".0%"),
                 alt.Tooltip("games:Q"), alt.Tooltip("repeat:N", title="short repeat")],
    ).add_params(_pick)
    _ink = alt.condition("datum.share > 0.65", alt.value("white"), alt.value("#191919"))
    _points = _base.mark_text(fontSize=10, tooltip=None).transform_calculate(
        points="round(100 * datum.share)").encode(text="points:Q", color=_ink)
    _marks = _base.transform_filter("datum.repeat").mark_text(
        text="●", fontSize=6, dx=9, dy=-7, tooltip=None).encode(color=_ink)

    def _clicked(_value):
        _pair = (heat_chart.selections.get("pick") or {}).get("pair")
        if _pair:
            set_pair(_pair[0])

    heat_chart = mo.ui.altair_chart(
        alt.layer(_map, _points, _marks).properties(width=alt.Step(26), height=alt.Step(22)),
        chart_selection=False, legend_selection=False, on_change=_clicked)
    heat_chart
    return


@app.cell
def _(mo):
    get_pair, set_pair = mo.state(None)
    close_pair = mo.ui.button(label="Close", on_click=lambda _: set_pair(None))
    return close_pair, get_pair, set_pair


@app.cell
def _(close_pair, get_pair, mo, pl, results, sides):
    if get_pair() is None:
        _out = mo.md("")
    else:
        _run, _rival = get_pair().split("|")
        _games = sides.filter((pl.col("run") == _run) & (pl.col("rival") == _rival))
        _res = results(_games, "player", "opponent").with_columns(
            pl.col("player", "opponent").str.extract(r"_(\d+)$").cast(pl.Int64)
            .fill_null(0).name.prefix("_"))
        pair_table = mo.ui.table(
            _res.sort("_opponent", "_player", "color", descending=[False, False, True])
            .select("player", "opponent", "color", "score", "games", "median_plies", "repeat"),
            selection=None, page_size=10)
        _card = mo.vstack([
            mo.hstack([
                mo.md(f"**{_run} against {_rival}:** {_games['score'].sum():g} of "
                      f"{_games.height}. Per checkpoint and colour of {_run}:"),
                close_pair]),
            pair_table,
        ])
        # The map is taller than the screen, so the card stays in view instead of below it.
        _out = mo.Html('<div style="position: fixed; right: 16px; bottom: 16px; z-index: 40; '
                       "width: min(720px, 92vw); max-height: 70vh; overflow: auto; "
                       "padding: 12px 16px; border: 1px solid #8886; border-radius: 8px; "
                       'background: var(--background, #fff); box-shadow: 0 4px 18px #0004">'
                       f"{_card.text}</div>")
    _out
    return


@app.cell
def _(mo):
    mo.md("""
    ## What if

    Leave runs or pairings out, and everything in this notebook is rated again without those games.
    Pairings with a **short repeat** come first: with one colour, at least 90% of the games
    ended within 12 plies with the same winner. That is often a memorised line.
    """)
    return


@app.cell
def _(full, mo, pl, results, sides):
    _pairs = (
        results(sides.filter((pl.col("run") != pl.col("rival")) & (pl.col("rival") != "random")
                             & pl.col("run").str.starts_with("v")), "run", "rival")
        .group_by("run", "rival")
        .agg(pl.col("score", "games").sum(), pl.col("repeat").any())
        # each pairing once; the baselines are only ever the rival
        .filter((pl.col("run") < pl.col("rival")) | ~pl.col("rival").str.starts_with("v"))
        .with_columns((pl.col("score") / pl.col("games") - 0.5).abs().alias("gap"))
        .sort("repeat", "gap", "run", "rival", descending=[True, True, False, False])
    )
    drop_runs = mo.ui.multiselect(
        options={f"{_r['version']}  {_r['model']} s{_r['seed']}": _r["version"]
                 for _r in full.runs.sort("order").iter_rows(named=True)},
        label="leave out runs", full_width=True,
    )
    drop_pairs = mo.ui.multiselect(
        options={
            f"{_r['run']} - {_r['rival']}  {_r['score']:g}:{_r['games'] - _r['score']:g}"
            + ("  (short repeat)" if _r["repeat"] else ""): f"{_r['run']}|{_r['rival']}"
            for _r in _pairs.iter_rows(named=True)
        },
        label="leave out pairings", full_width=True,
    )
    mo.vstack([drop_runs, drop_pairs])
    return drop_pairs, drop_runs


@app.cell
def _(full, mo, n_games, pl, runs):
    mo.stop(n_games == full.n_games)
    _changes = (
        runs.select("version", "model", "seed", pl.col("peak_elo").alias("what_if"))
        .join(full.runs.select("version", pl.col("peak_elo").alias("all_games")), on="version")
        .with_columns((pl.col("what_if") - pl.col("all_games")).alias("change"))
        .sort(pl.col("change").abs(), descending=True)
        .select("version", "model", "seed", "all_games", "what_if", "change")
    )
    mo.vstack([
        mo.callout(mo.md(
            f"**{full.n_games - n_games} of {full.n_games} games are left out** of all "
            "ratings in this notebook. Peak Elo per run, largest change first:"), kind="warn"),
        mo.ui.table(_changes, selection=None, page_size=8),
    ])
    return


@app.cell
def _(mo):
    mo.md("""
    ## Play against a model

    Fog of War rules: you see your own pieces and the squares they can move to, there is
    no check, and taking the king wins. Click a piece, then a square. When the game is
    over you can step through it and see what each side saw; hidden pieces are faint.

    The checkpoint you clicked last is suggested. A running game goes on until you start a new one.
    """)
    return


@app.cell
def _(mo):
    get_game, set_game = mo.state(None)
    return get_game, set_game


@app.cell
def _(ROOT, full, get_card, mo):
    _files = {
        _p: _path for _p in full.ladder.sort("order", "step", descending=True)["player"]
        if (_path := ROOT / "checkpoints" / _p.rsplit("_", 1)[0]
            / f"deepnash_async_{_p}.pt").exists()
    }
    _models = dict(full.ladder.select("player", "model").iter_rows())
    _names = {f"{_p}  {_models[_p]}": str(_f) for _p, _f in _files.items()}
    _names |= {"attacker (baseline)": "attacker", "random (baseline)": "random"}
    _card = next((_n for _n in _names if get_card() and _n.split("  ")[0] == get_card()[1]), None)
    opponent_pick = mo.ui.dropdown(
        options=_names, value=_card or next(iter(_names)), label="opponent",
        searchable=True, allow_select_none=False)
    color_pick = mo.ui.radio(
        options=["white", "black"], value="white", label="you play", inline=True)
    style_pick = mo.ui.dropdown(
        options={"as in the ladder (samples, 5% threshold)": "ladder",
                 "always its favourite move": "greedy"},
        value="as in the ladder (samples, 5% threshold)", label="it plays")
    return color_pick, opponent_pick, style_pick


@app.cell
def _(
    FowBoard, FowPlayer, FowSession, chess, color_pick, load_net, make_fow_opponent, mo,
    opponent_pick, set_game, style_pick, torch,
):
    def _start(_):
        _spec = opponent_pick.value
        if _spec in ("attacker", "random"):
            _bot = make_fow_opponent(_spec)
        else:
            _cpu = torch.device("cpu")
            _net, _enc = load_net(_spec, _cpu)
            _bot = FowPlayer(_net, _cpu, history=_enc.history,
                             sample=style_pick.value == "ladder", sample_threshold=0.05)
        _board = FowBoard(FowSession(_bot, chess.WHITE if color_pick.value == "white"
                                     else chess.BLACK))
        set_game((opponent_pick.selected_key, _board))

    # Needs a name: marimo drops a widget, and its callback, that nothing refers to.
    new_game = mo.ui.button(label="New game", kind="success", on_click=_start)
    mo.hstack([
        opponent_pick, color_pick, style_pick, new_game,
    ], justify="start", align="end", gap=1.5, wrap=True)
    return


@app.cell
def _(get_game, mo):
    # Wrapped here and not in the button's callback: elements made there get the button's id,
    # and the next click on New game would go to the board.
    _game = get_game()
    mo.md("*No game yet. Pick an opponent and press New game.*") if _game is None else mo.vstack(
        [mo.md(f"**{_game[0]}**"), mo.ui.anywidget(_game[1])])
    return


@app.cell
def _(before_picker, mo):
    mo.vstack([
        mo.md("""
        ### Before the fix

        These models have a ladder of their own, which is complete. It is also anchored at
        attacker = 0, but the opponents differ, so compare it with the one above only roughly.
        """),
        before_picker if before_picker is not None else mo.md("No results found."),
    ])
    return


@app.cell
def _(before_picker, show_then):
    show_then(before_picker.value if before_picker is not None else [])
    return


@app.cell
def _(mo):
    mo.md("""
    ## Peaks

    Per model, then per run.
    """)
    return


@app.cell
def _(mo, models, runs):
    mo.vstack([
        mo.ui.table(models.drop("order"), selection=None, page_size=50),
        mo.ui.table(runs.drop("order"), selection=None, page_size=50),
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
    from collections import Counter
    from pathlib import Path

    from types import SimpleNamespace

    import altair as alt
    import chess
    import marimo as mo
    import polars as pl
    import torch
    from elo_chart import EloChart
    from fow_board import FowBoard
    from fow_models import ARCHIVE, BASELINES, CODES_TEXT, FINAL, SIZES, STEPS, describe, fork_of

    from deepnash_rbc.analysis.checkpoint_bands import trajectories
    from deepnash_rbc.analysis.elo import bradley_terry
    from deepnash_rbc.fow.opponents import make_fow_opponent
    from deepnash_rbc.fow.player import FowPlayer
    from deepnash_rbc.fow.session import FowSession
    from deepnash_rbc.play_session import load_net

    ROOT = Path(__file__).resolve().parents[2]
    return (
        ARCHIVE, BASELINES, CODES_TEXT, Counter, EloChart, FINAL, FowBoard, FowPlayer, FowSession, Path,
        ROOT, SIZES, STEPS, SimpleNamespace, alt, bradley_terry, chess, describe, fork_of, json, load_net, make_fow_opponent, math, mo, pl, re, torch,
        trajectories,
    )


@app.cell
def _(ROOT, mo):
    games_input = mo.ui.text(
        value=str(ROOT / "results" / "tournament_fow.jsonl"),
        label="ladder games (.jsonl)",
        full_width=True,
    )
    games_input
    return (games_input,)


@app.cell
def _(games_input, mo):
    # When the file changes, every cell that names this runs again.
    games_file = mo.watch.file(games_input.value)
    return (games_file,)


@app.cell
def _(Counter, SimpleNamespace, bradley_terry, describe, fork_of, math, pl, re, trajectories):
    def rate(games):
        """Rate all players of these games together. ``ladder`` has one row per
        checkpoint, ``runs`` one per version and ``models`` one per model."""
        played = Counter(r[side] for r in games for side in ("white", "black"))
        elo = bradley_terry(games, sorted(played))
        # Against random nearly every game is won, so the distance to it says little and
        # changes with the field. Attacker is in every gauntlet and close to the models.
        zero = elo.get("attacker", 0.0)
        elo = {player: value - zero for player, value in elo.items()}
        rows = []
        for player, n in played.items():
            m = re.fullmatch(r"(v(\d+)\.(\d+)\.(\d+))_(\d+)", player)
            if m:
                rows.append({
                    "player": player,
                    "version": m[1],
                    "order": int(m[2]) * 10**6 + int(m[3]) * 10**3 + int(m[4]),
                    "step": int(m[5]),
                    "elo": elo[player],
                    "se": 347.0 / math.sqrt(n),  # as in tools/tournament.py
                    "games": n,
                })
        names = {v: describe(v) for v in {r["version"] for r in rows}}
        for r in rows:
            r["model"], r["seed"], r["token"], r["group"], r["fixed"], r["material"] = names[r["version"]]
        # The learning curve of each run. Like the ratings it needs only the games, so deleted
        # checkpoints stay in it.
        curves = {}
        if any(r["fixed"] for r in rows):
            forks = {v: fork for v in names if (fork := fork_of(v))}
            curves = trajectories(games, forks)
        ladder = pl.DataFrame(rows, infer_schema_length=None).sort("order", "step")
        runs = (
            ladder.sort("elo", descending=True)
            .group_by("version", maintain_order=True)
            .agg(
                pl.col("model", "group", "token", "fixed", "seed").first(),
                pl.col("elo").first().round().cast(pl.Int64).alias("peak_elo"),
                pl.col("step").first().alias("peak_step"),
                pl.col("step").max().alias("last_step"),
                pl.len().alias("checkpoints"),
                pl.col("order").first(),
            )
        )
        # Best first; a model is rated by the mean of its seeds' peaks.
        models = (
            runs.sort("order")
            .group_by("model", maintain_order=True)
            .agg(
                pl.col("group", "token", "fixed").first(),
                pl.len().alias("seeds"),
                pl.col("peak_elo").mean().round().cast(pl.Int64).alias("mean_peak"),
                pl.col("peak_elo").min().alias("lowest_peak"),
                pl.col("peak_elo").max().alias("highest_peak"),
                pl.col("version").str.join(", ").alias("versions"),
                pl.col("order").first(),
            )
            .sort("mean_peak", descending=True)
        )
        return SimpleNamespace(
            baselines={b: elo[b] for b in ("stockfish", "attacker") if b in elo},
            ladder=ladder, runs=runs, models=models, n_games=len(games), curves=curves,
        )

    return (rate,)


@app.cell
def _(ARCHIVE, Path, games_file, json, rate):
    def read_games(path):
        with open(path) as f:
            return [r for r in map(json.loads, f) if r["winner"] != "error"]

    _path = Path(games_file)
    all_games = read_games(_path)
    full = rate(all_games)
    # The models from before the fix have a ladder of their own.
    _path = _path.parent / ARCHIVE / _path.name
    before_games = read_games(_path) if _path.exists() else []
    before = rate(before_games) if before_games else None
    return all_games, before, before_games, full


@app.cell
def _(all_games, pl):
    def run_of(player: str) -> str:
        """``v0.97.0_10000`` -> ``v0.97.0``; baselines are their own run."""
        return player.rsplit("_", 1)[0] if player[0] == "v" else player

    def both_sides(games):
        """Every game twice, once from each side."""
        runs = {p: run_of(p) for r in games for p in (r["white"], r["black"])}
        return pl.DataFrame([
            {
                "player": r[me], "opponent": r[you], "color": me,
                "score": 0.5 if r["winner"] == "draw" else float(r["winner"] == me),
                "plies": r["turns"], "game": i,
            }
            for i, r in enumerate(games)
            for me, you in (("white", "black"), ("black", "white"))
        ]).with_columns(pl.col("player").replace_strict(runs).alias("run"),
                        pl.col("opponent").replace_strict(runs).alias("rival"))

    sides = both_sides(all_games)

    def results(frame, *by):
        """Score per group and colour. ``repeat``: at least 90% of the games had the same
        winner within 12 plies, often one memorised line rather than general strength."""
        fast = pl.col("plies") <= 12
        return (
            frame.group_by(*by, "color")
            .agg(
                pl.len().alias("games"),
                pl.col("score").sum(),
                pl.col("plies").median().cast(pl.Int64).alias("median_plies"),
                pl.max_horizontal(((pl.col("score") == 1) & fast).mean(),
                                  ((pl.col("score") == 0) & fast).mean()).alias("_same"),
            )
            .with_columns(((pl.col("_same") >= 0.9) & (pl.col("games") >= 4)).alias("repeat"))
            .drop("_same")
        )

    return both_sides, results, run_of, sides


@app.cell
def _(SimpleNamespace, all_switch, full, pl):
    def only_shown(rated):
        """Without the runs that are not shown. Their games still count, so no rating changes."""
        if all_switch.value:
            return rated
        ladder = rated.ladder.filter("material")
        runs = rated.runs.filter(pl.col("version").is_in(ladder["version"].unique().to_list()))
        models = rated.models.filter(pl.col("model").is_in(runs["model"].unique().to_list()))
        curves = {v: c for v, c in rated.curves.items() if v in set(runs["version"])}
        return SimpleNamespace(baselines=rated.baselines, ladder=ladder, runs=runs, models=models,
                               n_games=rated.n_games, curves=curves)

    seen = only_shown(full)

    def hidden_apart(models):
        """With the models that are not shown in groups of their own, so that they can be picked."""
        return models.with_columns(
            pl.when(pl.col("model").is_in(seen.models["model"].to_list())).then("group")
            .otherwise(pl.col("group") + ", without material").alias("group"))

    return hidden_apart, only_shown, seen


@app.cell
def _(all_games, drop_pairs, drop_runs, full, mo, rate, run_of):
    _runs = set(drop_runs.value)
    _pairs = {frozenset(_p.split("|")) for _p in drop_pairs.value}
    if _runs or _pairs:
        _kept = [
            _g for _g in all_games
            if not _runs & {run_of(_g["white"]), run_of(_g["black"])}
            and frozenset((run_of(_g["white"]), run_of(_g["black"]))) not in _pairs
        ]
        with mo.status.spinner("Rating again without these games..."):
            rated = rate(_kept)
    else:
        rated = full
    return (rated,)


@app.cell
def _(only_shown, rated):
    _shown = only_shown(rated)
    baselines, ladder, runs, models, n_games, curves = (
        _shown.baselines, _shown.ladder, _shown.runs, _shown.models, _shown.n_games, _shown.curves)
    return baselines, curves, ladder, models, n_games, runs


@app.cell
def _():
    # Colour-blind-safe in this order (adjacent slots); at most 8 models are coloured.
    PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600",
               "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
    OTHER = "#d3d2cc"
    return OTHER, PALETTE


@app.cell
def _(curves, ladder):
    def axes(ladder, curves):
        """The same axes for all charts of a ladder, so they can be compared by eye."""
        return max([ladder["step"].max()] + [c.ahead[-1][0] for c in curves.values()]), (
            (ladder["elo"] - ladder["se"]).min() // 50 * 50,
            (ladder["elo"] + ladder["se"]).max() // 50 * 50 + 100,
        )

    xmax, ylim = axes(ladder, curves)
    return axes, xmax, ylim


@app.cell
def _():
    # model -> palette slot; kept between picks so that a model keeps its colour
    slots = {}
    return (slots,)


@app.cell
def _(ladder, pl):
    def mean_of_seeds(ladder):
        """Mean over the seeds, only at the checkpoints that every seed of the model has."""
        return (
            ladder.with_columns(pl.col("version").n_unique().over("model").alias("seeds"))
            .group_by("model", "seeds", "step")
            .agg(pl.col("elo").mean(), pl.len().alias("n"))
            .filter(pl.col("n") == pl.col("seeds"))
            .sort("model", "step")
        )

    mean_curves = mean_of_seeds(ladder)
    return mean_curves, mean_of_seeds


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
        return {"model": model, "color": color, "width": 2.5, "opacity": 0.8, "ahead": True,
                "points": [p[:2] for p in curve.ahead]}

    return ahead, clickable, close_card, get_card, tip


if __name__ == "__main__":
    app.run()
