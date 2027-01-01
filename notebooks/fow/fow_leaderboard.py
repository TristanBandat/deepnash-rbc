# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.9", "polars>=1.0", "altair>=5.4"]
# ///
"""The final Fog of War model on the second leaderboard, one question per chart.

Shows the files made by ``tools/leaderboard.py``: how strong the final recipe is, what each
of its parts added, whether that holds away from the normal start, and what the models do
with free pieces and kings. The charts show the steps to the final recipe, or all models. Scores are points out of 100 games; the Elo with
its error bars is at the end. ``tools/clearml_pull.py`` fetches the newest files.

Run:  uv run --group notebooks marimo edit notebooks/fow/fow_leaderboard.py
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _(FINAL, mo):
    mo.md(rf"""
    # Fog of War: the final model

    **{FINAL}** is the final recipe. This notebook shows how strong it is, what each of its
    parts added, and how it plays. Every training run enters with three checkpoints, and everyone plays everyone. Runs
    with the same settings but another seed count as **one model**. Scores are **points
    out of 100 games** (a win is 1, a draw ½), so 50 is average.

    Games start in two ways:

    - **Unfamiliar openings**: positions the models never trained from. The fairer test.
    - **Normal start**: here a model can win with a few memorised lines.

    Points count the games against **all** models after the fix of the move output (*a* in the brackets of
    the name), also when the charts show only some of them. The models from before the fix have
    the same charts at the end, with points against each other, so the two cannot be compared.
    """)
    return


@app.cell
def _(
    BOARD_NAME, before, board_pick, habits, mo, model_score, old, pl, run_score, seed_gap, sides,
    summary,
):
    NOTHING = mo.md("*No models here yet.*")

    def show_summary(names):
        """The main points about these models, in words."""
        _b = board_pick.value
        _m = model_score.filter(pl.col("board") == _b, pl.col("model").is_in(names))
        if not _m.height:
            return NOTHING
        _best, _last = _m.row(0, named=True), _m.row(-1, named=True)
        _fam = (run_score.filter(pl.col("board") == _b, pl.col("model").is_in(names))
                .group_by("family")
                .agg(pl.col("score").mean()).sort("score", descending=True))
        _nets = habits.filter(pl.col("board") == _b, pl.col("model").is_in(names))
        _get = lambda run, col: habits.filter(pl.col("board") == _b, pl.col("run") == run)[col]
        _att = sides.filter(pl.col("board") == _b, pl.col("model").is_in(names),
                            pl.col("rival") == "attacker")
        _lines = [
            f"**Best model: {_best['model']}**, {_best['score']:.0f} points out of 100 against the "
            f"other models."
            + (f" The weakest, {_last['model']}, gets {_last['score']:.0f}." if _m.height > 1 else ""),
        ]
        if _fam.height > 1:
            _lines.append("**By type:** " + "; ".join(
                f"{r['family']}: **{r['score']:.0f}**" for r in _fam.iter_rows(named=True)) + ".")
        _source = before if names == old else summary
        _cross = sides.filter(pl.col("board") == _b, pl.col("model") == _best["model"],
                              pl.col("rival_model").is_in(old))
        if _cross.height and names != old:
            _lines.append(f"**Against the models from before the fix** the best model gets "
                          f"{100 * _cross['points'].mean():.0f} points out of 100.")
        if _att.height:
            _p = _att.group_by("run").agg(pl.col("points").mean() * 100)["points"]
            _lines.append(
                f"**Against the simple attacker bot** the models get {_p.mean():.0f} points out of "
                f"100 on average, the best run {_p.max():.0f}. "
                + ("None beats it." if _p.max() < 50 else
                   f"{(_p > 50).sum()} of {len(_p)} runs score above 50."))
        _king, _piece = "takes the enemy king", "takes a free piece"
        if len(_get("attacker", _king)):
            _lines.append(
                f"**Missed chances:** when a model could take the king and win, it does so "
                f"{_nets[_king].mean():.0f} times out of 100 (attacker: "
                f"{_get('attacker', _king).item():.0f}). It takes a free piece "
                f"{_nets[_piece].mean():.0f} times out of 100"
                + (f", a random player {_get('random', _piece).item():.0f}"
                   if len(_get("random", _piece)) else "") + ".")
        _gap = seed_gap(_b, names)
        if _gap:
            _lines.append(
                f"**How much to trust a gap:** two seeds of the same model are typically "
                f"{_gap:.0f} points apart, so a gap of that size between two models means nothing. "
                "Seeds that were trained for different numbers of steps add to it.")
        return mo.vstack([
            mo.callout(mo.md(f"### In short: {BOARD_NAME[_b]}\n\n"
                             + "\n".join(f"- {_l}" for _l in _lines)), kind="info"),
            mo.md(f"*{len(_source['selection'])} runs, {_source['boards'][_b]['games']:,} games "
                  f"on this board, made {_source['generated'][:16].replace('T', ' ')} UTC. Everything "
                  "except the charts that show both starts follows the choice above.*"),
        ])

    return NOTHING, show_summary


@app.cell(hide_code=True)
def _(board_pick):
    board_pick
    return


@app.cell(hide_code=True)
def _(BOARD_NAME, BOTS, FINAL, STEPS, board_pick, habits, info, mo, model_score, pl, run_score, sides, summary):
    # The final model in numbers, for the chosen start.
    def _show():
        b = board_pick.value
        runs = run_score.filter(pl.col("board") == b, pl.col("model") == FINAL).sort("seed")
        if not runs.height:
            return mo.md("*The final model is not on the leaderboard yet.*")
        row = model_score.filter(pl.col("board") == b, pl.col("model") == FINAL).row(0, named=True)
        of = model_score.filter(pl.col("board") == b, pl.col("fixed")).sort("score", descending=True)
        lines = [f"**Place {of['model'].to_list().index(FINAL) + 1} of {of.height}** by the average of its runs, "
                 f"**{row['score']:.0f} points** out of 100 against the other models."]
        mine = sides.filter(pl.col("board") == b, pl.col("model") == FINAL)
        bots = [(bot, 100 * mine.filter(pl.col("rival") == bot)["points"].mean())
                for bot in reversed(BOTS) if mine.filter(pl.col("rival") == bot).height]
        lines.append("**Against the bots:** " + ", ".join(f"{bot} **{x:.0f}**" for bot, x in bots) + ".")
        before = list(STEPS)[-2]
        direct = mine.filter(pl.col("rival_model") == (before or ""))
        if direct.height:
            lines.append(f"**Against the step before it**, {before}: "
                         f"{100 * direct['points'].mean():.0f} points in {direct.height} direct games.")
        h = habits.filter(pl.col("board") == b, pl.col("model") == FINAL)
        if h.height:
            lines.append(f"**Chances:** it takes a free piece {h['takes a free piece'].mean():.0f} and the enemy "
                         f"king {h['takes the enemy king'].mean():.0f} times out of 100, and leaves a piece hanging "
                         f"in {h['leaves a piece hanging'].mean():.0f} of 100 moves.")
        table = ["| run | seed | trained to | checkpoints here | points |", "|---|---|---|---|---|"]
        for run in runs.iter_rows(named=True):
            entry = summary["selection"][run["run"]]
            table.append(f"| {run['run']} | {run['seed']} | {entry['last'] // 1000}k steps | "
                         + ", ".join(f"{x // 1000}k" for x in entry["steps"]) + f" | {run['score']:.0f} |")
        if len({summary["selection"][x]["last"] for x in runs["run"]}) > 1:
            table += ["", "*Its runs are not equally long yet, so the average is too low.*"]
        return mo.callout(mo.md(f"### {FINAL}: {BOARD_NAME[b]}\n\n" + "\n".join(f"- {x}" for x in lines)
                                + "\n\n" + "\n".join(table)), kind="success")

    _show()
    return


@app.cell(hide_code=True)
def _(FINAL, ROOT, info, json, mo):
    # Its settings, read from the config of its first run.
    def _show():
        runs = sorted(r for r, i in info.items() if i["model"] == FINAL)
        path = ROOT / "checkpoints" / runs[0] / "config.json" if runs else None
        if path is None or not path.exists():
            return mo.md("")
        cfg = json.loads(path.read_text())
        net, rnad, train = cfg["network"], cfg["rnad"], cfg["train"]
        kinds = ["sLSTM" if i in net["xlstm_slstm_at"] else "mLSTM" for i in range(net["mixer_layers"])]
        rows = [
            ("Network", "encoder", f"{net['enc_blocks']} blocks, {net['channels']} channels", "`network.enc_blocks`, `channels`"),
            ("", "memory", f"one per square, {net['square_dim']} wide: {', '.join(kinds)}", "`network.token`, `square_dim`"),
            ("", "input", f"{cfg['encoding']['history']} position, turned to the own side (*o*)", "`network.own_view`"),
            ("", "move scores", "read at the square the piece starts from (*a*)", "`network.aligned_moves`"),
            ("R-NaD", "regularisation η", f"{rnad['eta']:g}, new target every {rnad['iteration_steps']:,} steps", "`rnad.eta`, `iteration_steps`"),
            ("", "critic", "a second network of the same size scores every move (*c*)", "`rnad.q_critic`"),
            ("", "played result", f"corrects the critic with weight {rnad['q_correction']:g} (*p*)", "`rnad.q_correction`"),
            ("", "material", "P N B R Q = " + " ".join(f"{x:g}" for x in rnad["material"]) + " (*m*)", "`rnad.material`"),
            ("", "c_clip", f"{rnad['c_clip']:g}", "`rnad.c_clip`"),
            ("Training", "learning rate", f"{rnad['lr']:g}, {rnad['lr_schedule']}", "`rnad.lr`"),
            ("", "batch", f"{train['batch_trajectories']} games per step", "`train.batch_trajectories`"),
            ("", "new games", f"{train['drain_per_cycle']} per step", "`train.drain_per_cycle`"),
        ]
        return mo.accordion({"The settings of the final model": mo.md(
            "| | setting | value | option |\n|---|---|---|---|\n"
            + "\n".join(f"| {'**' + a + '**' if a else ''} | {b} | {c} | {d} |" for a, b, c, d in rows))})

    _show()
    return


@app.cell
def _(mo):
    mo.md("""
    ## What did each part add?

    The steps to the final recipe, from top to bottom; each has everything above it. **Left:** points
    against all models after the fix, the bar is the average and each dot one training run.
    **Right:** points in the direct games against the step before; past 50 the new part won.

    The runs are not equally long (the number of steps is next to the name), and longer training
    also helps. So this shows the way to the final model. For the gain of a single part,
    compare runs at the same step.
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, INK, ORANGE, STEPS, alt, board_pick, mo, pl, run_score, sides, summary):
    def _show():
        b = board_pick.value
        runs = run_score.filter(pl.col("board") == b, pl.col("model").is_in(list(STEPS)))
        if not runs.height:
            return mo.md("*No models here yet.*")
        there, rows, before = set(runs["model"]), [], None
        for name, what in STEPS.items():
            if name not in there:
                continue
            part = runs.filter(pl.col("model") == name)
            last = sorted({summary["selection"][x]["last"] // 1000 for x in part["run"]})
            direct = sides.filter(pl.col("board") == b, pl.col("model") == name, pl.col("rival_model") == (before or ""))
            rows.append({"model": name, "label": f"{what}  ({'-'.join(map(str, [last[0], last[-1]][:len(last)]))}k)",
                         "score": part["score"].mean(), "seeds": part.height, "before": before,
                         "direct": 100 * direct["points"].mean() if direct.height else None,
                         "games": direct.height})
            before = name
        t = pl.DataFrame(rows, infer_schema_length=None)
        dots = runs.join(t.select("model", "label"), on="model")
        y = lambda labels: alt.Y("label:N", sort=t["label"].to_list(), title=None, axis=alt.Axis(
            labelLimit=330, labelFontSize=12, ticks=False, domain=False, labels=labels))
        x = lambda col, title: alt.X(f"{col}:Q", title=title, scale=alt.Scale(domain=[0, 100]))
        even = alt.Chart(pl.DataFrame({"x": [50]})).mark_rule(color=INK, strokeDash=[4, 4]).encode(x="x:Q")
        left = (alt.Chart(t).mark_bar(opacity=0.35, height=16, cornerRadiusEnd=4, color=BLUE).encode(
                    x=x("score", "points against all models"), y=y(True),
                    tooltip=["model", alt.Tooltip("score:Q", format=".1f"), "seeds"])
                + even
                + alt.Chart(dots).mark_circle(size=75, opacity=1, color=BLUE, stroke="white", strokeWidth=1).encode(
                    x="score:Q", y=y(True), tooltip=["run", "seed", alt.Tooltip("score:Q", format=".1f"), "games"])
                + alt.Chart(t).mark_text(align="right", color=INK, fontSize=12).encode(
                    x=alt.value(335), y=y(True), text=alt.Text("score:Q", format=".0f")))
        d = t.filter(pl.col("direct").is_not_null())
        right = (alt.Chart(d).mark_bar(opacity=0.6, height=16, cornerRadiusEnd=4).encode(
                     x=x("direct", "points against the step before"), y=y(False),
                     color=alt.condition("datum.direct > 50", alt.value(BLUE), alt.value(ORANGE)),
                     tooltip=["model", alt.Tooltip("before:N", title="against"),
                              alt.Tooltip("direct:Q", format=".1f"), "games"])
                 + even
                 + alt.Chart(d).mark_text(align="right", color=INK, fontSize=12).encode(
                     x=alt.value(235), y=y(False), text=alt.Text("direct:Q", format=".0f")))
        return mo.ui.altair_chart(alt.hconcat(
            left.properties(width=340, height=alt.Step(30)), right.properties(width=240, height=alt.Step(30)),
            spacing=30).resolve_scale(y="shared"), chart_selection=False, legend_selection=False)

    _show()
    return


@app.cell
def _(CODES_TEXT, mo):
    mo.md(f"""
    **Letters in brackets** are the settled parts of the recipe: {CODES_TEXT}. What is still
    being tested is written out.
    """)
    return


@app.cell(hide_code=True)
def _(FINAL, mo):
    scope_pick = mo.ui.radio(
        options={"the steps to the final model": "steps", "all models after the fix": "all"},
        value="the steps to the final model", inline=True, label="**Models in the charts below**")
    mo.vstack([mo.md(f"""
    # Comparison with the other models

    The same questions for each model. **{FINAL}** is in bold.
    """), scope_pick])
    return (scope_pick,)


@app.cell
def _(STEPS, fresh, scope_pick):
    shown = [m for m in fresh if scope_pick.value == "all" or m in STEPS]
    return (shown,)


@app.cell
def _(show_summary, shown):
    show_summary(shown)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Which model is strongest?

    The **bar** is the model's average, each **dot** one training run (seed). Dots far
    apart mean that luck in training matters more than the design. A single dot is a
    single run, so read it with care.

    By **best run** shows how far a model can get, but it favours models with more seeds:
    three tries have a better best than one. By **average** is the fairer comparison.

    The **grey bars** are the bots, as benchmarks: their points against the same models.
    """)
    return


@app.cell
def _(mo):
    order_pick = mo.ui.radio(options={"best run": "best", "average of the runs": "score"},
                             value="best run", inline=True, label="**Order by**")
    order_pick
    return (order_pick,)


@app.cell
def _(board_pick, model_score, order_pick, pl, run_score):
    def ordered(names):
        """These models from the chosen start, in the chosen order."""
        return (
            model_score.filter(pl.col("board") == board_pick.value, pl.col("model").is_in(names))
            .join(run_score.group_by("board", "model").agg(pl.col("score").max().alias("best")),
                  on=["board", "model"])
            .sort(order_pick.value, "score", "model", descending=[True, True, False]))

    return (ordered,)


@app.cell
def _(
    INK, NOTHING, alt, bold_final, board_pick, family_colour, mo, order_pick, ordered, pl, run_score, sides,
):
    def show_strength(names):
        """Points against the other models, per model and run."""
        _m = ordered(names)
        if not _m.height:
            return NOTHING
        # the bots as benchmarks: their points against the same models
        _bots = sides.filter(
            pl.col("board") == board_pick.value, pl.col("bot"), pl.col("rival_model").is_in(names)
        ).group_by("model", "family").agg((100 * pl.col("points").mean()).alias("score"))
        _m = pl.concat([_m.select("model", "family", "score", "best", "seeds", "runs"),
                        _bots.select("model", "family", "score", pl.col("score").alias("best"),
                                     pl.lit(None, pl.UInt32).alias("seeds"),
                                     pl.lit("a bot").alias("runs"))]
                       ).sort(order_pick.value, "score", "model", descending=[True, True, False])
        _r = run_score.filter(pl.col("board") == board_pick.value, pl.col("model").is_in(names))
        _y = alt.Y("model:N", sort=_m["model"].to_list(), title=None,
                   axis=alt.Axis(labelLimit=290, labelFontSize=12, labelFontWeight=bold_final, ticks=False,
                                 domain=False))
        _x = alt.X("score:Q", title="points out of 100 games against the models",
                   scale=alt.Scale(domain=[0, 100]), axis=alt.Axis(tickCount=10))
        _bars = alt.Chart(_m).mark_bar(opacity=0.35, height=14, cornerRadiusEnd=4).encode(
            x=_x, y=_y, color=family_colour,
            tooltip=["model", alt.Tooltip("score:Q", title="average", format=".1f"),
                     alt.Tooltip("best:Q", title="best run", format=".1f"), "seeds", "runs"])
        _dots = alt.Chart(_r).mark_circle(size=75, opacity=1, stroke="white", strokeWidth=1).encode(
            x=_x, y=_y, color=family_colour,
            tooltip=["run", "model", "seed", alt.Tooltip("score:Q", format=".1f"), "games"])
        # both numbers, the one that sets the order in bold
        _text = alt.layer(*[
            _layer for _at, _col, _head in ((680, "best", "best"), (742, "score", "average"))
            for _weight in ["bold" if _col == order_pick.value else "normal"]
            for _layer in (
                alt.Chart(_m).mark_text(align="right", color=INK, fontSize=12, fontWeight=_weight)
                .encode(x=alt.value(_at), y=_y, text=alt.Text(f"{_col}:Q", format=".0f")),
                alt.Chart(pl.DataFrame({"t": [_head]})).mark_text(
                    align="right", color=INK, fontSize=12, fontWeight=_weight)
                .encode(x=alt.value(_at), y=alt.value(-10), text="t:N"))])
        _even = alt.Chart(pl.DataFrame({"x": [50]})).mark_rule(
            color=INK, strokeDash=[4, 4]).encode(x="x:Q")
        return mo.ui.altair_chart((_bars + _even + _dots + _text).properties(
            width=640, height=alt.Step(24)), chart_selection=False, legend_selection=False)

    return (show_strength,)


@app.cell
def _(show_strength, shown):
    show_strength(shown)
    return


@app.cell
def _(mo):
    mo.md("""
    *CNN: H is how many past boards it sees, η how strongly training is held back.
    LSTM / xLSTM: token type and size (width x layers). ch176: 176 channels instead of 128. enc8 and enc16: 8 or 16 encoder
    blocks instead of 4. +openings: half of the training games started from balanced
    openings. batch, c_clip, neurd_clip, value: training settings that differ from the usual
    ones. The types differ in more than the network:
    the CNNs see 8 to 32 past boards and trained for 80k steps, the others see
    one board and mostly trained for 120k. So this shows which **recipe** wins, not why.*
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Can the models beat the simple bots?

    One panel per bot, for the start chosen above. The **bar** is the model's average, each
    **dot** one training run. Past the dashed line at 50 the model wins more than the bot
    (blue), before it the bot wins more (orange). The order is that of the chart above, so a
    model high up with a short bar beats other models but not the bot.

    **Attacker** only takes what it sees, **random** plays any legal move. From the normal
    start one memorised line can decide every game against stockfish, so trust the
    unfamiliar openings more.
    """)
    return


@app.cell
def _(BLUE, INK, NOTHING, ORANGE, alt, bold_final, board_pick, mo, ordered, pl, sides):
    def show_bots(names):
        """Points against each bot, per model and run."""
        _order = ordered(names)["model"].to_list()
        if not _order:
            return NOTHING
        _runs = (sides.filter(pl.col("model").is_in(names), pl.col("rival_bot"),
                              pl.col("board") == board_pick.value)
                 .group_by("model", "run", "seed", "rival")
                 .agg((100 * pl.col("points").mean()).alias("score"), pl.len().alias("games")))
        # like model_score: the mean of the runs
        _means = _runs.group_by("model", "rival").agg(
            pl.col("score").mean(), pl.len().alias("seeds"), pl.col("games").sum())
        _panels = []
        for _bot in ["attacker", "stockfish", "random"]:  # the hard ones first
            _m, _r = _means.filter(pl.col("rival") == _bot), _runs.filter(pl.col("rival") == _bot)
            if not _m.height:
                continue
            _y = alt.Y("model:N", sort=_order, title=None, axis=alt.Axis(
                labelLimit=290, labelFontSize=12, labelFontWeight=bold_final, labels=not _panels,
                ticks=False, domain=False))
            _x = alt.X("score:Q", title="points out of 100 games", scale=alt.Scale(domain=[0, 100]),
                       axis=alt.Axis(values=[0, 25, 50, 75, 100]))
            _colour = alt.condition("datum.score > 50", alt.value(BLUE), alt.value(ORANGE))
            _bars = alt.Chart(_m).mark_bar(opacity=0.35, height=14, cornerRadiusEnd=4).encode(
                x=_x, y=_y, color=_colour,
                tooltip=["model", alt.Tooltip("score:Q", format=".0f"), "seeds", "games"])
            _dots = alt.Chart(_r).mark_circle(
                size=60, opacity=1, stroke="white", strokeWidth=1).encode(
                x=_x, y=_y, color=_colour,
                tooltip=["run", "model", "seed", alt.Tooltip("score:Q", format=".0f"), "games"])
            _text = alt.Chart(_m).mark_text(align="right", color=INK, fontSize=12).encode(
                x=alt.value(250), y=_y, text=alt.Text("score:Q", format=".0f"))
            _even = alt.Chart(pl.DataFrame({"x": [50]})).mark_rule(
                color=INK, strokeDash=[4, 4]).encode(x="x:Q")
            _wins, _best = (_m["score"] > 50).sum(), _m["score"].max()
            _panels.append((_bars + _even + _dots + _text).properties(
                width=220, height=alt.Step(24), title=alt.Title(
                    f"Against {_bot}", anchor="start", fontSize=14,
                    subtitle=f"{_wins} of {_m.height} models win more, best {_best:.0f}",
                    subtitleFontSize=12, subtitleColor=INK)))
        return mo.ui.altair_chart(alt.hconcat(*_panels, spacing=36),
                                  chart_selection=False, legend_selection=False)

    return (show_bots,)


@app.cell
def _(show_bots, shown):
    show_bots(shown)
    return


@app.cell
def _(mo):
    mo.md("""
    ## How do the models do against misty?

    **misty** is the strongest opponent here: it keeps track of every position that is still
    possible and searches them for a second per move. Same models, same order and same start
    as in the two charts above. Left: points out of 100 games, on a **shorter axis** than
    above when all scores are low. Right: how long the games last (a move is one turn of each
    side). The **bar** is the model's average, each **dot** one training run.

    With scores near 0 this shows how far away misty is, not which model is better.
    """)
    return


@app.cell
def _(Path, archive, board_pick, info, json, misty_file, pl):
    _path = Path(misty_file)
    _rows = []
    for _from in (_path, archive / _path.name):  # tools/clearml_pull.py --ladder-only fetches it
        for _line in _from.read_text().splitlines() if _from.exists() else []:
            _r = json.loads(_line)
            _mine = "black" if _r["white"] == "misty" else "white"
            _run = _r[_mine].rsplit("_", 1)[0]
            if (_r["winner"] == "error" or _r["board"] != board_pick.value or _run not in info
                    or info[_run]["fixed"] == (_from != _path)):
                continue
            _rows.append({
                "run": _run, "model": info[_run]["model"], "seed": info[_run]["seed"],
                "points": 50.0 if _r["winner"] == "draw" else 100.0 * (_r["winner"] == _mine),
                "moves": _r["plies"] / 2})
    misty_runs = pl.DataFrame(_rows, schema={
        "run": pl.String, "model": pl.String, "seed": pl.Int64, "points": pl.Float64,
        "moves": pl.Float64}).group_by(
        "model", "run", "seed").agg(pl.col("points", "moves").mean(), pl.len().alias("games"))
    return (misty_runs,)


@app.cell
def _(INK, alt, bold_final, family_colour, misty_runs, mo, ordered, pl):
    def show_misty(names):
        """Points and game length against misty, per model and run."""
        _ranked = ordered(names)
        _runs = misty_runs.join(_ranked.select("model", "family"), on="model")
        if not _runs.height:
            return mo.md("*No games against misty from this start yet.*")
        _means = _runs.group_by("model", "family").agg(
            pl.col("points", "moves").mean(), pl.len().alias("seeds"), pl.col("games").sum())
        _order = [m for m in _ranked["model"] if m in set(_means["model"])]
        _panels = []
        for _col, _title, _least in (("points", "points out of 100 games", 10),
                                     ("moves", "moves until the game is over", 10)):
            _x = alt.X(f"{_col}:Q", title=_title, scale=alt.Scale(
                domain=[0, max(_least, 1.1 * _runs[_col].max())], nice=True))
            _y = alt.Y("model:N", sort=_order, title=None, axis=alt.Axis(
                labelLimit=290, labelFontSize=12, labelFontWeight=bold_final, labels=not _panels,
                ticks=False, domain=False))
            _bars = alt.Chart(_means).mark_bar(opacity=0.35, height=14, cornerRadiusEnd=4).encode(
                x=_x, y=_y, color=family_colour,
                tooltip=["model", alt.Tooltip(f"{_col}:Q", format=".1f"), "seeds", "games"])
            _dots = alt.Chart(_runs).mark_circle(
                size=60, opacity=1, stroke="white", strokeWidth=1).encode(
                x=_x, y=_y, color=family_colour,
                tooltip=["run", "model", "seed", alt.Tooltip(f"{_col}:Q", format=".1f"), "games"])
            _text = alt.Chart(_means).mark_text(align="right", color=INK, fontSize=12).encode(
                x=alt.value(375), y=_y,
                text=alt.Text(f"{_col}:Q", format=".1f" if _col == "points" else ".0f"))
            _panels.append((_bars + _dots + _text).properties(width=340, height=alt.Step(24)))
        return mo.ui.altair_chart(alt.hconcat(*_panels, spacing=36),
                                  chart_selection=False, legend_selection=False)

    return (show_misty,)


@app.cell
def _(show_misty, shown):
    show_misty(shown)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Does the ranking survive a change of position?

    Place of each model from both starts, 1 is best. Flat lines are models whose strength
    is real in both; steep lines are models that depend on the kind of position.
    """)
    return


@app.cell
def _(BOARD_NAME, INK, NOTHING, alt, family_colour, mo, model_score, pl):
    def show_ranks(names):
        """The place of each model from both starts."""
        _d = model_score.filter(pl.col("model").is_in(names)).with_columns(
            pl.col("score").rank("ordinal", descending=True).over("board").cast(pl.Int64)
            .alias("rank"),
            pl.col("board").replace_strict(BOARD_NAME).alias("from"))
        if _d["board"].n_unique() < 2 or _d["model"].n_unique() < 2:
            return NOTHING
        _x = alt.X("from:N", sort=["normal start", "unfamiliar openings"], title=None,
                   scale=alt.Scale(padding=0),
                   axis=alt.Axis(orient="top", labelAngle=0, labelFontSize=13, ticks=False,
                                 domain=False, labelPadding=12))
        _y = alt.Y("rank:Q", axis=None, scale=alt.Scale(reverse=True, zero=False))
        _tip = ["model", "from", "rank", alt.Tooltip("score:Q", format=".0f")]
        _lines = alt.Chart(_d).mark_line(strokeWidth=2, opacity=0.8).encode(
            x=_x, y=_y, detail="model:N", color=family_colour)
        _dots = alt.Chart(_d).mark_circle(size=90, opacity=1).encode(
            x=_x, y=_y, color=family_colour, tooltip=_tip)
        _left = alt.Chart(_d.filter(pl.col("board") == "start").with_columns(
            pl.format("{} · {}", "model", "rank").alias("t"))).mark_text(
            align="right", dx=-10, color=INK, fontSize=12).encode(x=_x, y=_y, text="t:N")
        _right = alt.Chart(_d.filter(pl.col("board") == "openings").with_columns(
            pl.format("{} · {}", "rank", "model").alias("t"))).mark_text(
            align="left", dx=10, color=INK, fontSize=12).encode(x=_x, y=_y, text="t:N")
        return mo.ui.altair_chart((_lines + _dots + _left + _right).properties(
            width=300, height=24 * _d["model"].n_unique()).configure_view(
                stroke=None), chart_selection=False, legend_selection=False)

    return (show_ranks,)


@app.cell
def _(show_ranks, shown):
    show_ranks(shown)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Do they use their chances?

    A free piece is a knight or better that can be won without losing as much. A model
    always sees what it can take. It may not see a threat against its own pieces, so the
    two lower charts can never reach zero.
    """)
    return


@app.cell
def _(
    BOTS, CNN, GREY, HABITS, INK, MEAN, NOTHING, SQUARES, alt, bold_final, board_pick, family_colour, habits, mo,
    ordered, pl,
):
    def show_chances(names):
        """How often chances are used, next to the bots."""
        _short = {CNN: "CNN", MEAN: "LSTM / xLSTM, mean", SQUARES: "LSTM / xLSTM, flatten or square"}
        _h = habits.filter(pl.col("board") == board_pick.value)
        _nets = _h.filter(pl.col("model").is_in(names))
        if not _nets.height:
            return NOTHING
        if len(names) <= 10:  # few enough to show every model, not only the types
            _nets = _nets.group_by("family", "model").agg(pl.col(*HABITS).mean()).select(
                "family", *HABITS, pl.col("model").alias("who"))
            _first = ordered(names)["model"].to_list()
        else:
            _nets = _nets.group_by("family").agg(pl.col(*HABITS).mean()).with_columns(
                pl.col("family").replace(_short).alias("who"))
            _first = list(_short.values())
        _g = pl.concat([
            _nets,
            _h.filter(pl.col("family") == "bot").select(
                "family", *HABITS, pl.col("run").alias("who")),
        ])
        _order = [*_first, *reversed(BOTS)]
        _panels = []
        for _i, (_name, (_, _, _unit, _good)) in enumerate(HABITS.items()):
            _base = alt.Chart(_g.select("family", "who", pl.col(_name).alias("rate"))).encode(
                x=alt.X("rate:Q", title=None, axis=None, scale=alt.Scale(domain=[0, 112])),
                y=alt.Y("who:N", sort=_order, title=None, axis=alt.Axis(
                    labels=_i % 2 == 0, labelLimit=290, labelFontSize=12, labelFontWeight=bold_final, ticks=False,
                    domain=False)))
            _panels.append((
                _base.mark_bar(height=16, cornerRadiusEnd=4).encode(
                    color=alt.condition("datum.family == 'bot'", alt.value(GREY),
                                        alt.Color("family:N", scale=family_colour["scale"], legend=None)),
                    tooltip=["who", alt.Tooltip("rate:Q", format=".1f", title=_unit)])
                + _base.mark_text(align="left", dx=5, color=INK, fontSize=12).encode(
                    text=alt.Text("rate:Q", format=".0f"))
            ).properties(width=270, height=alt.Step(24), title=alt.Title(
                _name.capitalize(), subtitle=f"{_unit}, {_good}", anchor="start",
                subtitleColor=INK)))
        return mo.ui.altair_chart(alt.vconcat(
            alt.hconcat(*_panels[:2], spacing=20), alt.hconcat(*_panels[2:], spacing=20),
            spacing=24).configure_view(stroke=None), chart_selection=False)

    return (show_chances,)


@app.cell
def _(show_chances, shown):
    show_chances(shown)
    return


@app.cell
def _(mo):
    mo.md("""
    ## What do the winners do differently?

    One dot per run. If the dots follow the line, runs with this habit also win more. The
    title says how close the link is. It does not say what causes what: taking the king
    *is* winning, while a hanging piece often goes unpunished between these models.
    """)
    return


@app.cell
def _(ENOUGH, HABITS, INK, alt, board_pick, family_colour, habits, mo, pl, run_score):
    def show_winners(names):
        """Habits against points, one dot per run."""
        _d = run_score.filter(
            pl.col("board") == board_pick.value, pl.col("model").is_in(names)).join(
            habits.filter(pl.col("board") == board_pick.value).select("run", *HABITS), on="run")
        if _d.height < ENOUGH:
            return mo.md(f"*Shown from {ENOUGH} runs on, there are {_d.height}. Until then, see the "
                         "models before the fix below.*")
        _panels = []
        for _i, (_name, (_, _, _unit, _)) in enumerate(HABITS.items()):
            _p = _d.select("run", "model", "family", "score", pl.col(_name).alias("rate"))
            _r = _p.select(pl.corr("rate", "score", method="spearman")).item() or 0
            _link = "strong" if abs(_r) >= 0.7 else "some" if abs(_r) >= 0.4 else "little or no"
            _x = alt.X("rate:Q", title=_unit, scale=alt.Scale(zero=False), axis=alt.Axis(tickCount=5))
            _y = alt.Y("score:Q", title="points out of 100" if _i % 2 == 0 else None,
                       scale=alt.Scale(zero=False))
            _base = alt.Chart(_p)
            _panels.append((
                _base.transform_regression("rate", "score").mark_line(
                    color=INK, strokeDash=[4, 4], strokeWidth=1.5).encode(x=_x, y=_y)
                + _base.mark_circle(size=75, opacity=0.9).encode(
                    x=_x, y=_y, color=family_colour,
                    tooltip=["run", "model", alt.Tooltip("score:Q", format=".0f"),
                             alt.Tooltip("rate:Q", format=".1f", title=_name)])
            ).properties(width=300, height=200, title=alt.Title(
                _name.capitalize(), subtitle=f"{_link} link with winning ({_r:+.2f})",
                anchor="start", subtitleColor=INK)))
        return mo.ui.altair_chart(alt.vconcat(
            alt.hconcat(*_panels[:2], spacing=24), alt.hconcat(*_panels[2:], spacing=24),
            spacing=24), chart_selection=False, legend_selection=False)

    return (show_winners,)


@app.cell
def _(show_winners, shown):
    show_winners(shown)
    return


@app.cell
def _(pl, sides):
    def games_between(names):
        """The games of these models against each other, each game once."""
        return sides.filter(pl.col("model").is_in(names), pl.col("rival_model").is_in(names),
                            pl.col("as_white"), pl.col("run") != pl.col("rival"))

    return (games_between,)


@app.cell
def _(mo):
    mo.md("""
    ## How long do the games last?

    The curve shows how many games between these models are over after that many moves. The
    moves of a given opening are not counted.
    """)
    return


@app.cell
def _(BOARD_NAME, ENOUGH, NOTHING, board_pick, games_between, habits, mo, pl, run_score, sides):
    def say_length(names):
        """How long the games between these models last, in words."""
        _t = games_between(names)
        if not _t.height:
            return NOTHING
        _half = _t.group_by("board").agg((pl.col("plies").median() / 2).alias("moves"))
        _rep = habits.filter(pl.col("model").is_in(names)).group_by("board").agg(pl.col("repeated").mean())
        _say = " ".join(
            f"From the **{BOARD_NAME[r['board']]}** half of the games between models are over by "
            f"move {r['moves']:.0f}, and {r['repeated']:.0f} of 100 games are exact repeats."
            for r in _half.join(_rep, on="board").sort("board").iter_rows(named=True))
        _len = (sides.filter(pl.col("board") == board_pick.value, pl.col("model").is_in(names), ~pl.col("rival_bot"),
                             pl.col("run") != pl.col("rival"))
                .group_by("run").agg(pl.col("plies").mean())
                .join(run_score.filter(pl.col("board") == board_pick.value), on="run"))
        _r = _len.select(pl.corr("plies", "score", method="spearman")).item() or 0
        _link = (f"From the {BOARD_NAME[board_pick.value]}, stronger runs play "
                 + ("**shorter** games" if _r <= -0.4 else "**longer** games" if _r >= 0.4
                    else "games of about the same length as weaker ones")
                 + f" (rank correlation {_r:+.2f}).")
        return mo.md(_say + (f" {_link}" if _len.height >= ENOUGH else ""))

    return (say_length,)


@app.cell
def _(say_length, shown):
    say_length(shown)
    return


@app.cell
def _(BOARD_NAME, INK, NOTHING, alt, games_between, mo, pl):
    def show_length(names):
        """How many games are over after each move."""
        _t = games_between(names)
        if not _t.height:
            return NOTHING
        _n = 40
        _d = pl.concat([
            pl.DataFrame({"moves": range(_n + 1), "over": [
                100 * float((_g["plies"] <= 2 * _k).mean()) for _k in range(_n + 1)],
                "from": BOARD_NAME[_b]})
            for (_b,), _g in _t.group_by("board")])
        _col = alt.Color("from:N", title=None, scale=alt.Scale(
            domain=["normal start", "unfamiliar openings"], range=[INK, "#6a4ce2"]),
            legend=alt.Legend(orient="top"))
        return mo.ui.altair_chart(alt.Chart(_d).mark_line(strokeWidth=2.5).encode(
            x=alt.X("moves:Q", title="moves (both sides count as one)"),
            y=alt.Y("over:Q", title="games already over, of 100", scale=alt.Scale(domain=[0, 100])),
            color=_col, tooltip=["from", "moves", alt.Tooltip("over:Q", format=".0f")],
        ).properties(width=640, height=260), chart_selection=False, legend_selection=False)

    return (show_length,)


@app.cell
def _(show_length, shown):
    show_length(shown)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Which model defends best?

    Longer games alone do not show it: a game between two models also gets long when neither
    takes a king it could take. **Leaves its king open** counts the mistake itself: how
    often the king can be taken after the model's move although another move would have
    prevented it (the model may not have seen the threat). The lengths are split by who won.

    Best at the top. The **large dot** is the model's average, the small ones are its
    training runs. The axis does **not** start at 0, so look at the numbers for the size of a
    gap.
    """)
    return


@app.cell
def _(mo):
    defence_pick = mo.ui.radio(
        options=["Leaves its king open", "Losses to attacker", "Games it loses", "Games it wins"],
        value="Leaves its king open", inline=True, label="**Show**")
    defence_pick
    return (defence_pick,)


@app.cell
def _(board_pick, habits, pl, sides):
    _s = sides.filter(~pl.col("bot"), pl.col("board") == board_pick.value,
                      pl.col("run") != pl.col("rival"))
    _nets, _won, _lost = ~pl.col("rival_bot"), pl.col("points") == 1, pl.col("points") == 0

    def _length(*which):
        return _s.filter(*which).group_by("run", "model").agg(
            (pl.col("plies").mean() / 2).alias("value"), pl.len().alias("games"))

    # name -> (axis title, is less better, one row per run)
    defence = {
        "Leaves its king open": (
            "times its king is left open, of 100 moves (less is better)", True,
            habits.filter(pl.col("board") == board_pick.value)
            .join(_s.select("run", "model").unique(), on="run")
            .select("run", "model", pl.col("leaves its king open").alias("value"))),
        "Losses to attacker": (
            "moves until it has lost to attacker (more is better)", False,
            _length(pl.col("rival") == "attacker", _lost)),
        "Games it loses": (
            "moves until it has lost to another model (more is better)", False,
            _length(_nets, _lost)),
        "Games it wins": (
            "moves until it has beaten another model (less is better)", True,
            _length(_nets, _won)),
    }
    return (defence,)


@app.cell
def _(INK, NOTHING, alt, bold_final, defence, defence_pick, family_colour, mo, ordered, pl):
    def show_defence(names):
        """The picked number, per model and run."""
        _title, _less, _d = defence[defence_pick.value]
        _d = _d.join(ordered(names).select("model", "family"), on="model")
        if not _d.height:
            return NOTHING
        _m = (_d.group_by("model", "family")
              .agg(pl.col("value").mean(), pl.col("value").min().alias("low"),
                   pl.col("value").max().alias("high"), pl.len().alias("seeds"))
              .sort("value", "model", descending=[not _less, False]))
        _pad = 0.05 * ((_d["value"].max() - _d["value"].min()) or 1)
        _scale = alt.Scale(domain=[_d["value"].min() - _pad, _d["value"].max() + _pad], nice=True,
                           zero=False)
        _x = alt.X("value:Q", title=_title, scale=_scale, axis=alt.Axis(tickCount=8))
        _y = alt.Y("model:N", sort=_m["model"].to_list(), title=None, axis=alt.Axis(
            labelLimit=290, labelFontSize=13, labelFontWeight=bold_final, ticks=False, domain=False, grid=True,
            gridColor="#eeeeee"))
        _tip = alt.Tooltip("value:Q", title=defence_pick.value, format=".1f")
        _range = alt.Chart(_m).mark_rule(strokeWidth=3, opacity=0.35).encode(
            x=alt.X("low:Q", scale=_scale, title=_title), x2="high:Q", y=_y, color=family_colour)
        _runs = alt.Chart(_d).mark_circle(size=45, opacity=0.6).encode(
            x=_x, y=_y, color=family_colour, tooltip=["run", "model", _tip])
        _mean = alt.Chart(_m).mark_circle(size=190, opacity=1, stroke="white", strokeWidth=2).encode(
            x=_x, y=_y, color=family_colour, tooltip=["model", _tip, "seeds"])
        _text = alt.Chart(_m).mark_text(align="right", color=INK, fontSize=13).encode(
            x=alt.value(680), y=_y, text=alt.Text("value:Q", format=".1f"))
        return mo.ui.altair_chart((_range + _runs + _mean + _text).properties(
            width=640, height=alt.Step(26)), chart_selection=False, legend_selection=False)

    return (show_defence,)


@app.cell
def _(show_defence, shown):
    show_defence(shown)
    return


@app.cell
def _(BOARD_NAME, ENOUGH, board_pick, defence, mo, pl, run_score):
    def say_defence(names):
        """How closely these numbers go with strength."""
        _score = run_score.filter(pl.col("board") == board_pick.value,
                                  pl.col("model").is_in(names)).select("run", "score")
        if _score.height < ENOUGH:
            return mo.md("")
        _lines = []
        for _name, (_, _, _d) in defence.items():
            _r = _d.join(_score, on="run").select(pl.corr("value", "score", method="spearman")).item()
            _r = 0 if _r is None else _r
            _link = "strong" if abs(_r) >= 0.7 else "some" if abs(_r) >= 0.4 else "little or no"
            _lines.append(f"| {_name} | {_r:+.2f} | {_link} |")
        return mo.md(f"""
        **Do the stronger runs differ here?** Rank correlation with the points against the other
        models, from the {BOARD_NAME[board_pick.value]}. Plus: stronger runs have more of it.

        | | correlation | link |
        |---|---|---|
        """ + "\n    ".join(_lines))

    return (say_defence,)


@app.cell
def _(say_defence, shown):
    say_defence(shown)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Who beats whom?

    Points out of 100 games of the model on the **left** against the one **above**. Both
    are sorted from best to worst. The **darker**, the more points, so dark cells belong above
    the diagonal. The colour changes most between 30 and 70, to show who is just ahead. A lone
    dark cell below the diagonal is an opponent the weaker model happens to suit.
    From unfamiliar openings, runs that also played the other 90 openings (`scripts/clearml_all_openings.py`) count with all
    100; point at a cell for its number of games. The models from before the fix share one column.
    """)
    return


@app.cell
def _(
    BOTS, NOTHING, Path, alt, bold_final, board_pick, info, json, mo, model_score, old, pairs_file, pl, sides,
):
    def show_pairs(names):
        """Points of every model against every other one."""
        _nets = model_score.filter(
            pl.col("board") == board_pick.value, pl.col("model").is_in(names))["model"].to_list()
        if not _nets:
            return NOTHING
        _order = _nets + list(reversed(BOTS)) + ["all before the fix"]
        _runs = (sides.filter(pl.col("board") == board_pick.value).group_by("run", "rival")
                 .agg(pl.col("points").sum(), pl.len().cast(pl.Int64).alias("games")))
        _path = Path(pairs_file)
        if board_pick.value == "openings" and _path.exists():
            _all = pl.DataFrame(json.loads(_path.read_text())).filter(
                pl.col("run").is_in(list(info)), pl.col("rival").is_in(list(info)))
            _runs = pl.concat([_all, _runs.join(_all, on=["run", "rival"], how="anti")
                               .select(_all.columns)])
        _model_of = {r: i["model"] for r, i in info.items()}
        _c = (_runs.with_columns(pl.col("run").replace_strict(_model_of).alias("model"),
                                 pl.col("rival").replace_strict(_model_of).alias("rival_model"))
              .with_columns(
                  pl.when(pl.col("rival_model").is_in(old) & ~pl.lit(names == old))
                  .then(pl.lit("all before the fix")).otherwise("rival_model").alias("rival_model"))
              .filter(pl.col("model") != pl.col("rival_model"),
                      pl.col("model").is_in(names + BOTS), pl.col("rival_model").is_in(_order))
              .group_by("model", "rival_model")
              .agg((100 * pl.col("points").sum() / pl.col("games").sum()).alias("score"),
                   pl.col("games").sum()))
        _base = alt.Chart(_c).encode(
            x=alt.X("rival_model:N", sort=_order, title=None, axis=alt.Axis(
                orient="top", labelAngle=-50, labelLimit=290, labelFontWeight=bold_final, ticks=False, domain=False)),
            y=alt.Y("model:N", sort=_order, title=None, axis=alt.Axis(
                labelLimit=290, labelFontWeight=bold_final, ticks=False, domain=False)),
            tooltip=["model", alt.Tooltip("rival_model:N", title="against"),
                     alt.Tooltip("score:Q", format=".0f"), "games"])
        return mo.ui.altair_chart((
            _base.mark_rect(stroke="white", strokeWidth=1).encode(
                color=alt.Color("score:Q", legend=None, scale=alt.Scale(
                    # most of the change around 50, where it is decided who is ahead
                    domain=[0, 30, 50, 70, 100], interpolate="rgb",
                    range=["#fdeee4", "#fbdac5", "#f79a68", "#c4531a", "#a03504"])))
            + _base.mark_text(fontSize=10).encode(
                text=alt.Text("score:Q", format=".0f"),
                color=alt.condition("datum.score > 65", alt.value("white"), alt.value("#191919")))
        ).properties(width=alt.Step(26), height=alt.Step(22)), chart_selection=False)

    return (show_pairs,)


@app.cell
def _(show_pairs, shown):
    show_pairs(shown)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Details

    For checking the numbers: Elo with error bars, every checkpoint, and what entered.
    """)
    return


@app.cell
def _(before, describe, pl, summary):
    # One row per player and board: rating, habits and the model's name.
    def _frame(board, summary):
        d = summary["boards"][board]
        habits = pl.DataFrame(
            [{**h, "worst": (h["worst"] or {}).get("opponent"),
              "worst_score": (h["worst"] or {}).get("score"),
              "worst_games": (h["worst"] or {}).get("games")} for h in d["habits"]],
            infer_schema_length=None).drop("run", "step", "games")
        names = {r["run"]: describe(r["run"]) if r["step"] is not None else (r["run"], None, "bot", "bot")
                 for r in d["players"]}
        last = {run: s["last"] for run, s in summary["selection"].items()}
        return (
            pl.DataFrame(d["players"], infer_schema_length=None)
            .join(habits, on="player", maintain_order="left")
            .with_columns(
                pl.lit(board).alias("board"),
                pl.col("run").replace_strict({k: v[0] for k, v in names.items()}).alias("model"),
                pl.col("run").replace_strict({k: v[1] for k, v in names.items()},
                                             return_dtype=pl.Int64).alias("seed"),
                pl.Series("is_last", [last.get(r["run"]) == r["step"] for r in d["players"]]),
            )
            .with_columns(pl.when(pl.col("step").is_null()).then(pl.col("run"))
                          .otherwise(pl.format("{}  {} s{}", "run", "model", "seed"))
                          .alias("label"))
        )

    def _frames(summary):
        return {b: _frame(b, summary) for b, d in summary["boards"].items() if d["players"]}

    boards = _frames(summary)
    boards_before = _frames(before) if before else {}
    return boards, boards_before


@app.cell
def _(mo, pl):
    def quality(boards, summary):
        """How far the ratings can be trusted, as a table."""
        def _line(board):
            d, t = summary["boards"][board], boards[board]
            nets = t.filter(pl.col("step").is_not_null())
            best = nets.row(0, named=True)
            above = nets.filter(pl.col("high") >= best["low"]).height
            return (f"| {board} | {d['games']:,} | {d['misfit']} | {best['label']} at "
                    f"{best['step']:,} | {best['elo']:.0f} [{best['low']:.0f}, {best['high']:.0f}] "
                    f"| {above} of {nets.height} | {nets['se'].mean():.0f} | {nets['elo'].std():.0f} |")

        return mo.md(
            f"**{len(summary['selection'])} runs, made {summary['generated']}.** "
            f"{summary['settings']['openings_per_pair']} openings and "
            f"{summary['settings']['start_games']} games from the start per pairing, "
            f"{summary['errors']} errors.\n\n"
            "| board | games | misfit | best checkpoint | Elo | interval overlaps the best "
            "| mean error (1σ) | spread of checkpoints (1σ) |\n|---|---|---|---|---|---|---|---|\n"
            + "\n".join(map(_line, boards))
            + "\n\n**Misfit** is 1 if one number per player explains the results. Well above 1 "
            "means that who wins depends on the pairing, and the Elo says less. The ranking "
            "only means something if the spread is clearly larger than the error."
        )
    return (quality,)


@app.cell
def _(before, board_pick, boards, boards_before, old, pl, summary):
    def rated(names):
        """The checkpoints of these models from the chosen start, the bots in the same rating,
        and where both come from."""
        table, source = (boards_before, before) if names == old else (boards, summary)
        frame = table[board_pick.value] if board_pick.value in table else None
        if frame is None:
            return None, None, table, source
        return (frame.filter(pl.col("step").is_not_null(), pl.col("model").is_in(names)),
                frame.filter(pl.col("step").is_null()), table, source)

    return (rated,)


@app.cell
def _(BLUE, INK, alt, mo, pl):
    def show_elo(nets, bots):
        """Elo with error bars, one row per run."""
        # runs from best to worst, by the mean of their checkpoints
        order = (nets.group_by("label").agg(pl.col("elo").mean())
                 .sort("elo", descending=True)["label"].to_list())
        _data = nets.with_columns(
            pl.when("is_last").then(pl.lit("last checkpoint")).otherwise(pl.lit("other checkpoint"))
            .alias("kind"))
        _y = alt.Y("label:N", sort=order, title=None, axis=alt.Axis(labelLimit=320, grid=True))
        _off = alt.YOffset("rank:O")
        _base = alt.Chart(_data.with_columns(
            pl.col("step").rank("ordinal").over("label").alias("rank")))
        _tip = ["label", "step", "elo", "low", "high", "games", "score"]
        _bars = _base.mark_rule(color=BLUE, opacity=0.45, strokeWidth=2).encode(
            x=alt.X("low:Q", title="Elo (attacker = 0)", scale=alt.Scale(zero=False)), x2="high:Q",
            y=_y, yOffset=_off, tooltip=_tip)
        _dots = _base.mark_point(size=60, stroke=BLUE, strokeWidth=2, opacity=1).encode(
            x="elo:Q", y=_y, yOffset=_off, tooltip=_tip,
            fill=alt.Fill("kind:N", title=None, scale=alt.Scale(
                domain=["last checkpoint", "other checkpoint"], range=[BLUE, "#ffffff"]),
                legend=alt.Legend(orient="top", symbolStrokeColor=BLUE)))
        # random is far below everyone and would squeeze the scale
        _shown = bots.filter(pl.col("player") != "random").sort("elo")
        _ref = alt.Chart(_shown)
        _rules = _ref.mark_rule(color=INK, strokeDash=[4, 4]).encode(
            x="elo:Q", tooltip=["player", "elo", "low", "high"])
        _names = alt.layer(*[
            alt.Chart(_shown[_i]).mark_text(
                color=INK, dy=-8, baseline="bottom", align="right" if _i == 0 else "left").encode(
                x="elo:Q", y=alt.value(0), text="player") for _i in range(_shown.height)])
        return mo.ui.altair_chart(
            (_rules + _bars + _dots + _names).properties(width=560, height=alt.Step(12)),
            chart_selection=False, legend_selection=False)

    return (show_elo,)


@app.cell
def _(NOTHING, info, mo, pl, quality, rated, show_elo):
    def show_details(names):
        """Ratings, checkpoints and what entered."""
        nets, bots, table, source = rated(names)
        if nets is None or not nets.height:
            return NOTHING
        _elo = mo.vstack([mo.md("""
        Attacker is 0, so these numbers cannot be compared with the gauntlet ladder, where
        random is 0. One row per run, the filled dot is its last checkpoint. The bars are 95%
        intervals from drawing the pairings of runs again; they do not cover the difference
        between seeds. The dashed lines are the bots; random is
        far to the left and not drawn.
        """), show_elo(nets, bots)])
        _checkpoints = mo.ui.table(
            nets.select(
                "label", "step", pl.col("elo").round(0), (100 * pl.col("score")).round(0),
                (100 * pl.col("repeated") / pl.col("games")).round(0).alias("repeated games of 100"),
                pl.col("plies").alias("mean plies"), pl.col("worst").alias("worst opponent"),
                (100 * pl.col("worst_score")).round(0).alias("points against it"),
                pl.col("worst_games").alias("games against it")),
            selection=None, page_size=20)
        _entered = mo.ui.table(pl.DataFrame([
            {"run": _run, "checkpoints": ", ".join(f"{_s:,}" for _s in _d["steps"]),
             "last": _d["last"], "ladder Elo now": ", ".join(
                 f"{_d['ladder_elo'][str(_s)]:.0f}" for _s in _d["steps"])}
            for _run, _d in source["selection"].items()
            if _run in info and info[_run]["model"] in names]), selection=None, page_size=40)
        return mo.accordion({"How reliable is the rating?": quality(table, source), "Elo with error bars": _elo,
                      "Every checkpoint, with its worst opponent": _checkpoints,
                      "Which checkpoints entered": _entered})

    return (show_details,)


@app.cell
def _(show_details, shown):
    show_details(shown)
    return


@app.cell
def _(mo):
    mo.md("""
    # Before the fix

    The same questions for the models that read nearly every move's score from the wrong
    square (up to v0.132). They are here for what they say about the types and habits. The choices above (start, order, defence) count here too.
    """)
    return


@app.cell
def _(
    mo, old, say_defence, say_length, show_bots, show_chances, show_defence, show_details,
    show_length, show_misty, show_pairs, show_ranks, show_strength, show_summary, show_winners,
):
    mo.accordion({
        "In short": show_summary(old),
        "Which model is strongest?": show_strength(old),
        "Can the models beat the simple bots?": show_bots(old),
        "How do the models do against misty?": show_misty(old),
        "Does the ranking survive a change of position?": show_ranks(old),
        "Do they use their chances?": show_chances(old),
        "What do the winners do differently?": show_winners(old),
        "How long do the games last?": mo.vstack([say_length(old), show_length(old)]),
        "Which model defends best?": mo.vstack([show_defence(old), say_defence(old)]),
        "Who beats whom?": show_pairs(old),
        "Details": show_details(old),
    }, multiple=True)
    return


@app.cell
def _(mo):
    mo.md("""
    # Data

    Where the numbers above come from. marimo runs the cells in the order they need each other, not from top to bottom.
    """)
    return


@app.cell
def _():
    import json
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import polars as pl
    from fow_models import ARCHIVE, CODES_TEXT, FINAL, STEPS, describe

    ROOT = Path(__file__).resolve().parents[2]
    BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
    GREY, INK = "#d3d2cc", "#52514e"
    BOTS = ["random", "attacker", "stockfish", "misty"]
    # what a model is, in words; the order is the order of the colours
    CNN, MEAN, SQUARES = ("CNN, sees past boards", "LSTM / xLSTM, board averaged (mean)",
                          "LSTM / xLSTM, squares kept apart (flatten, square)")
    FAMILY = {"none": CNN, "mean": MEAN, "flatten": SQUARES, "square": SQUARES}
    family_colour = alt.Color("family:N", title=None, scale=alt.Scale(
        domain=[CNN, MEAN, SQUARES, "bot"], range=[BLUE, ORANGE, AQUA, "#a5a39b"]),
        legend=alt.Legend(orient="top", labelLimit=400, columns=1))
    # the final model stands out on every axis with model names
    bold_final = alt.condition(f"datum.value == '{FINAL}'", alt.value("bold"), alt.value("normal"))
    BOARD_NAME = {"openings": "unfamiliar openings", "start": "normal start"}
    return (
        ARCHIVE, BLUE, BOARD_NAME, BOTS, CNN, CODES_TEXT, FAMILY, FINAL, GREY, INK, MEAN, ORANGE, Path, ROOT,
        SQUARES, STEPS, alt, bold_final, describe, family_colour, json, mo, pl,
    )


@app.cell
def _(ROOT, mo):
    # another folder: marimo edit notebooks/fow/fow_leaderboard.py -- --results DIR
    folder_input = mo.ui.text(value=str(mo.cli_args().get("results") or ROOT / "results"),
                              label="folder of the leaderboard files", full_width=True)
    folder_input
    return (folder_input,)


@app.cell
def _(Path, folder_input, mo):
    # When one of these files changes, every cell that names it runs again.
    _folder = Path(folder_input.value)
    summary_file = mo.watch.file(_folder / "leaderboard_fow_summary.json")
    games_file = mo.watch.file(_folder / "leaderboard_fow.jsonl")
    misty_file = mo.watch.file(_folder / "leaderboard_fow_misty.jsonl")
    pairs_file = mo.watch.file(_folder / "leaderboard_fow_all_pairs.json")
    return games_file, misty_file, pairs_file, summary_file


@app.cell
def _(ARCHIVE, Path, json, mo, summary_file):
    _path = Path(summary_file)
    mo.stop(not _path.exists(), mo.callout(mo.md(
        f"No `{_path.name}` here yet. Fetch it with "
        "`uv run --extra clearml python tools/clearml_pull.py --ladder-only`, or make it "
        "with `uv run python tools/leaderboard.py`."), kind="warn"))
    summary = json.loads(_path.read_text())
    # The models from before the fix have left the leaderboard; this is its last state with them.
    archive = _path.parent / ARCHIVE
    _path = archive / _path.name
    before = json.loads(_path.read_text()) if _path.exists() else None
    return archive, before, summary


@app.cell
def _(
    FAMILY, Path, archive, before, describe, games_file, json, misty_file, mo, pl, summary,
):
    # One row per game and side: who played whom, and the points.
    _path = Path(games_file)
    mo.stop(not _path.exists(), mo.callout(mo.md(
        f"`{_path.name}` is missing. Fetch it with "
        "`uv run --extra clearml python tools/clearml_pull.py --ladder-only`."), kind="warn"))
    def is_old(run):
        """A model from before the fix, not a bot."""
        return run[0] == "v" and not describe(run).fixed

    _rows, _runs = [], set()
    for _from, _summary, _archived in ((_path, summary, False),
                                       (archive / _path.name, before, True)):
        if _summary is None or not _from.exists():
            continue
        _entered = {h["player"]: h["run"] for b in _summary["boards"].values()
                    for h in b["habits"]}
        _old = {_run: is_old(_run) for _run in set(_entered.values())}
        _runs |= set(_old)
        with _from.open() as _f:
            for _line in _f:
                _r = json.loads(_line)
                _w, _b = _entered.get(_r["white"]), _entered.get(_r["black"])
                # every game once: with an old model from the archive, all others from here
                if (_r["winner"] == "error" or not _w or not _b
                        or (_old[_w] or _old[_b]) != _archived):
                    continue
                _p = {"white": 1.0, "draw": 0.5, "black": 0.0}[_r["winner"]]
                _rows += [(_r["board"], _w, _b, _p, _r["plies"], True),
                          (_r["board"], _b, _w, 1 - _p, _r["plies"], False)]
        # misty has a file of its own, with games against the models only
        _misty = _from.with_name(misty_file.name)
        for _line in _misty.read_text().splitlines() if _misty.exists() else []:
            _r = json.loads(_line)
            _w, _b = (p if p == "misty" else _entered.get(p) for p in (_r["white"], _r["black"]))
            if _r["winner"] == "error" or not _w or not _b or _old[
                    _b if _w == "misty" else _w] != _archived:
                continue
            _runs.add("misty")
            _p = {"white": 1.0, "draw": 0.5, "black": 0.0}[_r["winner"]]
            _rows += [(_r["board"], _w, _b, _p, _r["plies"], True),
                      (_r["board"], _b, _w, 1 - _p, _r["plies"], False)]

    # name, seed and family of every run; a bot is its own model
    info = {}
    for _run in sorted(_runs):
        if _run[0] == "v":
            _m = describe(_run)
            info[_run] = {"model": _m.name, "seed": _m.seed, "family": FAMILY[_m.token],
                          "bot": False, "fixed": _m.fixed}
        else:
            info[_run] = {"model": _run, "seed": None, "family": "bot", "bot": True, "fixed": False}
    _info = pl.DataFrame([{"run": k, **v} for k, v in info.items()], infer_schema_length=None)
    sides = (pl.DataFrame(_rows, orient="row", schema={
                 "board": pl.String, "run": pl.String, "rival": pl.String,
                 "points": pl.Float64, "plies": pl.Int64, "as_white": pl.Boolean})
             .join(_info, on="run")
             .join(_info.select(pl.col("run").alias("rival"),
                                pl.col("model").alias("rival_model"),
                                pl.col("bot").alias("rival_bot"),
                                pl.col("fixed").alias("rival_fixed")), on="rival"))
    return info, sides


@app.cell
def _(info, pl, sides):
    # Points out of 100 against the other models of the same section, per run and per model.
    # A model's own number is the mean of its runs, so every seed counts the same.
    run_score = (
        sides.filter(~pl.col("rival_bot"), ~pl.col("bot"), pl.col("run") != pl.col("rival"),
                     pl.col("fixed") == pl.col("rival_fixed"))
        .group_by("board", "run", "model", "seed", "family", "fixed")
        .agg((100 * pl.col("points").mean()).alias("score"), pl.len().alias("games")))
    model_score = (
        run_score.group_by("board", "model", "family")
        .agg(pl.col("score").mean(), pl.len().alias("seeds"), pl.col("fixed").first(),
             pl.col("run").sort().str.join(", ").alias("runs"))
        .with_columns(pl.col("score").rank("ordinal", descending=True).over("board")
                      .cast(pl.Int64).alias("rank"))
        .sort("board", "rank"))

    def seed_gap(board, names):
        """How far apart two seeds of one model typically are, in points."""
        t = (run_score.filter(pl.col("board") == board, pl.col("model").is_in(names)).group_by("model")
             .agg(pl.col("score").var(), pl.len().alias("n")).filter(pl.col("n") > 1))
        if not t.height:
            return None
        var = (t["score"] * (t["n"] - 1)).sum() / (t["n"] - 1).sum()
        return (2 * var) ** 0.5

    # Models after and before the fix of the move output; every chart shows one of the two.
    fresh = sorted({i["model"] for i in info.values() if i["fixed"]})
    old = sorted({i["model"] for i in info.values() if not i["fixed"] and not i["bot"]})
    ENOUGH = 8  # runs, for what is said about the runs as a whole

    return ENOUGH, fresh, model_score, old, run_score, seed_gap


@app.cell
def _(before, info, pl, summary):
    # What each run does with its chances, its three checkpoints together.
    HABITS = {
        "takes a free piece": ("piece_taken", "piece_free", "of 100 chances", "more is better"),
        "takes the enemy king": ("king_taken", "king_free", "of 100 chances", "more is better"),
        "leaves a piece hanging": ("piece_left", "moves", "of 100 moves", "less is better"),
        "leaves its king open": ("king_left_avoidable", "moves", "of 100 moves",
                                 "less is better"),
    }
    habits = pl.concat([
        pl.DataFrame([{k: v for k, v in h.items() if k != "worst"} for h in d["habits"]
                      if part is summary or not (info[h["run"]]["fixed"] or info[h["run"]]["bot"])],
                     infer_schema_length=None)
        .group_by("run").agg(
            *[(100 * pl.col(a).sum() / pl.col(b).sum()).alias(name)
              for name, (a, b, _, _) in HABITS.items()],
            (100 * pl.col("repeated").sum() / pl.col("games").sum()).alias("repeated"))
        .with_columns(pl.lit(board).alias("board"))
        for part in (summary, before) if part
        for board, d in part["boards"].items() if d["habits"]])
    habits = habits.with_columns(
        pl.col("run").replace_strict({r: i["family"] for r, i in info.items()}).alias("family"),
        pl.col("run").replace_strict({r: i["model"] for r, i in info.items()}).alias("model"))
    return HABITS, habits


@app.cell
def _(BOARD_NAME, mo, model_score):
    _there = set(model_score["board"])
    board_pick = mo.ui.radio(
        options={BOARD_NAME[b]: b for b in ("openings", "start") if b in _there},
        value=next(BOARD_NAME[b] for b in ("openings", "start") if b in _there),
        inline=True, label="**Show games from**")
    return (board_pick,)


if __name__ == "__main__":
    app.run()
