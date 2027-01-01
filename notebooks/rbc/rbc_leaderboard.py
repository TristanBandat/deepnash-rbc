# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.9", "polars>=1.0", "altair>=5.4"]
# ///
"""The new RBC models on the second leaderboard, one question per chart.

Shows the files made by ``tools/leaderboard.py --variant rbc``: how strong each model is
against a fixed panel of old runs, how it does against the bots, and what it does with free
pieces and kings. The Fog of War counterpart is notebooks/fow/fow_leaderboard.py.
``tools/clearml_pull.py --variant rbc --ladder-only`` fetches the newest files.

Run:  uv run --group notebooks marimo edit notebooks/rbc/rbc_leaderboard.py
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _(mo):
    mo.md("""
    # Reconnaissance Blind Chess: the new models

    How strong are the RBC models trained since the fix of the move output, and how do they
    play? Before it, nearly every move's score was read from the wrong square.

    **Points** are out of 100 games (a win is 1, a draw ½) against a **fixed panel** of ten old
    runs. Every panel member counts the same, because in RBC the result depends a lot on the
    opponent. The panel never changes, so models added later can be compared with earlier ones.
    Old models are measured against the other nine.

    Each new run enters with three checkpoints, each old run with one. Runs with the same
    settings but another seed count as **one model**. Games start in two ways:

    - **Unfamiliar openings**: positions the models never trained from. The fairer test.
    - **Normal start**: here the models repeat nearly the same few games.
    """)
    return


@app.cell(hide_code=True)
def _(board_pick):
    board_pick
    return


@app.cell(hide_code=True)
def _(BOARD_NAME, board_pick, bot_score, habits, mo, model_score, pl, run_score, seed_gap, summary):
    def _show():
        b = board_pick.value
        m = model_score.filter(pl.col("board") == b, pl.col("group") != "bot")
        new, old = m.filter(pl.col("group") == "new"), m.filter(pl.col("group") == "old")
        lines = []
        for part, what in ((new, "new"), (old, "old")):
            if part.height:
                best = part.row(0, named=True)
                lines.append(f"**Best {what} model: {best['model']}**, {best['score']:.0f} points against the "
                             f"panel ({best['runs']}).")
        if not new.height:
            lines.insert(0, "**No new model is here yet.** Until then, the charts show the old ones.")
        of = new if new.height else old
        bots = (bot_score.filter(pl.col("board") == b, pl.col("model").is_in(of["model"].to_list()))
                .group_by("bot").agg(pl.col("score").mean(), pl.col("score").max().alias("best")))
        if bots.height:
            lines.append(f"**Against the bots** the {'new' if new.height else 'old'} models get, on average: " + ", ".join(
                f"{r['bot']} **{r['score']:.0f}** (best run {r['best']:.0f})"
                for r in bots.sort("score").iter_rows(named=True)) + ".")
        h = habits.filter(pl.col("board") == b, pl.col("group") == ("new" if new.height else "old"))
        if h.height:
            lines.append(f"**Chances:** when the enemy king could be taken, it is taken {h['takes the enemy king'].mean():.0f} "
                         f"times out of 100, a free piece {h['takes a free piece'].mean():.0f} times.")
        half = run_score.filter(pl.col("board") == b, pl.col("group") != "bot")["half"].mean()
        gap = seed_gap(b)
        lines.append("**How much to trust a gap:** "
                     + (f"two seeds of one model are typically {gap:.0f} points apart, and " if gap else "")
                     + (f"with another panel a run's points would move by up to about ±{half:.0f}." if half else
                        "there are too few opponents to say."))
        return mo.vstack([
            mo.callout(mo.md(f"### In short: {BOARD_NAME[b]}\n\n" + "\n".join(f"- {x}" for x in lines)), kind="info"),
            mo.md(f"*{len(summary['selection'])} runs, {summary['boards'][b]['games']:,} games on this board, made "
                  f"{summary['generated'][:16].replace('T', ' ')} UTC.*")])

    _show()
    return


@app.cell
def _(mo):
    mo.md("""
    ## Which model is strongest?

    The **bar** is the model's average, each **dot** one training run. Dots far apart mean
    that luck in training matters more than the design. Past the dashed line at 50 a model
    beats the panel. The grey bars are the bots against the same panel.
    """)
    return


@app.cell
def _(alt, bars, board_pick, group_colour, mo, model_score, order, pl, run_score):
    def _show():
        m = model_score.filter(pl.col("board") == board_pick.value)
        r = run_score.filter(pl.col("board") == board_pick.value, pl.col("group") != "bot")
        chart = bars(m, r, order, "points out of 100 games against the panel", width=600,
                     colour=group_colour, even=True,
                     tip=["run", "seed", alt.Tooltip("half:Q", title="± with another panel", format=".0f"),
                          "opponents", "games"])
        return mo.ui.altair_chart(chart, chart_selection=False, legend_selection=False)

    _show()
    return


@app.cell
def _(CODES_TEXT, mo):
    mo.md(f"""
    *CNN: H is how many past turns it sees, η how strongly training is held back. The others
    have a memory. **Letters in brackets** are parts of the Fog of War recipe: {CODES_TEXT}.
    Old models have none of them.*
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## What did each part add?

    The steps from the best old recipe to the Fog of War recipe, from top to bottom. **Left:**
    points against the panel. **Right:** points in the direct games against the step before.
    Direct games between two RBC models depend a lot on how the two happen to suit each
    other, so the left side decides.
    """)
    return


@app.cell(hide_code=True)
def _(STEPS, alt, bars, board_pick, group_colour, mo, model_score, pl, run_score, sides, summary):
    def _show():
        b = board_pick.value
        m = model_score.filter(pl.col("board") == b, pl.col("model").is_in(list(STEPS)))
        there = [s for s in STEPS if s in set(m["model"])]
        if len(there) < 2:
            return mo.md("*Shown as soon as two of the steps have been trained.*")
        label, direct = {}, []
        for i, name in enumerate(there):
            runs = m.filter(pl.col("model") == name)["runs"].item().split(", ")
            last = sorted({summary["selection"][x]["last"] // 1000 for x in runs})
            label[name] = f"{STEPS[name]}  ({'-'.join(str(x) for x in sorted({last[0], last[-1]}))}k)"
            games = sides.filter(pl.col("board") == b, pl.col("model") == name,
                                 pl.col("rival_model") == (there[i - 1] if i else ""))
            if games.height:
                direct.append({"model": label[name], "score": 100 * games["points"].mean(),
                               "against": there[i - 1], "games": games.height})
        rename = lambda d: d.filter(pl.col("model").is_in(there)).with_columns(
            pl.col("model").replace_strict(label))
        rows = [label[x] for x in there]
        r = rename(run_score.filter(pl.col("board") == b))
        left = bars(rename(m), r, rows, "points against the panel", width=330, even=True,
                    colour=group_colour, tip=["run", "seed", "games"])
        d = pl.DataFrame(direct, schema={"model": pl.String, "score": pl.Float64, "against": pl.String,
                                         "games": pl.Int64})
        right = bars(d, None, rows, "points against the step before", width=220, labels=False, even=True)
        return mo.ui.altair_chart(alt.hconcat(left, right, spacing=30), chart_selection=False,
                                  legend_selection=False)

    _show()
    return


@app.cell
def _(mo):
    mo.md("""
    ## Can the models beat the bots?

    One panel per bot, in the order of the chart above. Past the dashed line at 50 the model
    wins more than the bot.

    **mht** is the strongest: it keeps track of every position that is still possible and lets
    Stockfish vote on them. **trout** asks Stockfish about one guessed position. **Attacker**
    plays a fixed attack on the king and only works from the normal start, **random** plays any
    move.
    """)
    return


@app.cell
def _(BOTS, INK, alt, bars, board_pick, bot_score, group_colour, mo, order, pl):
    def _show():
        t = bot_score.filter(pl.col("board") == board_pick.value)
        panels = []
        for bot in BOTS:
            r = t.filter(pl.col("bot") == bot)
            if not r.height:
                continue
            m = r.group_by("model", "group").agg(pl.col("score").mean(), pl.len().alias("seeds"))
            wins = m.filter(pl.col("score") > 50).height
            panels.append(bars(m, r, [x for x in order if x in set(t["model"])], "points out of 100", width=150,
                               labels=len(panels) == 0, colour=group_colour, even=True, tip=["run", "seed", "games"],
                               title=alt.Title(f"Against {bot}", subtitle=f"{wins} of {m.height} win more",
                                               anchor="start", subtitleColor=INK)))
        return mo.ui.altair_chart(alt.hconcat(*panels, spacing=24), chart_selection=False,
                                  legend_selection=False) if panels else mo.md("*No games yet.*")

    _show()
    return


@app.cell
def _(mo):
    mo.md("""
    ## Does the ranking survive a change of position?

    Place of each model from both starts, 1 is best. Flat lines are models whose strength is
    real in both, steep lines are models that depend on the kind of position.
    """)
    return


@app.cell
def _(BOARD_NAME, INK, alt, group_colour, mo, model_score, pl):
    def _show():
        d = model_score.filter(pl.col("group") != "bot").with_columns(
            pl.col("score").rank("ordinal", descending=True).over("board").cast(pl.Int64).alias("rank"),
            pl.col("board").replace_strict(BOARD_NAME).alias("from"))
        if d["board"].n_unique() < 2:
            return mo.md("*Needs games from both starts.*")
        x = alt.X("from:N", sort=["normal start", "unfamiliar openings"], title=None, scale=alt.Scale(padding=0),
                  axis=alt.Axis(orient="top", labelAngle=0, labelFontSize=13, ticks=False, domain=False,
                                labelPadding=12))
        y = alt.Y("rank:Q", axis=None, scale=alt.Scale(reverse=True, zero=False))
        base = alt.Chart(d).encode(x=x, y=y, color=group_colour)
        name = lambda board, text, side, dx: alt.Chart(d.filter(pl.col("board") == board).with_columns(
            text.alias("t"))).mark_text(align=side, dx=dx, color=INK, fontSize=12).encode(x=x, y=y, text="t:N")
        return mo.ui.altair_chart(
            (base.mark_line(strokeWidth=2, opacity=0.8).encode(detail="model:N")
             + base.mark_circle(size=90, opacity=1).encode(
                 tooltip=["model", "from", "rank", alt.Tooltip("score:Q", format=".0f")])
             + name("start", pl.format("{} · {}", "model", "rank"), "right", -10)
             + name("openings", pl.format("{} · {}", "rank", "model"), "left", 10)
             ).properties(width=300, height=26 * d["model"].n_unique()).configure_view(stroke=None),
            chart_selection=False, legend_selection=False)

    _show()
    return


@app.cell
def _(mo):
    mo.md("""
    ## Do they use their chances?

    Counted on the true board, which the model does not see: it knows only what it has sensed.
    So a missed chance can also mean that it **looked at the wrong place**. A free piece is a
    knight or better that can be won without losing as much. A **turn without a move** is a
    pass, or a move that was blocked by a piece the model did not know about.
    """)
    return


@app.cell
def _(HABITS, INK, alt, bars, board_pick, group_colour, habits, mo, order, pl):
    def _show():
        h = habits.filter(pl.col("board") == board_pick.value)
        rows, line = [], []
        for name, (_, _, unit, good) in HABITS.items():
            r = h.select("run", "model", "group", pl.col(name).alias("score")).drop_nulls()
            m = r.group_by("model", "group").agg(pl.col("score").mean())
            line.append(bars(m, r.filter(pl.col("group") != "bot"), order, unit, width=250,
                             labels=not line, colour=group_colour, tip=["run"], title=alt.Title(
                                 name.capitalize(), subtitle=good, anchor="start", subtitleColor=INK)))
            if len(line) == 2:
                rows, line = [*rows, alt.hconcat(*line, spacing=24)], []
        rows += [alt.hconcat(*line)] if line else []
        return mo.ui.altair_chart(alt.vconcat(*rows, spacing=24), chart_selection=False, legend_selection=False)

    _show()
    return


@app.cell
def _(mo):
    mo.md("""
    ## What do the winners do differently?

    One dot per run. If the dots follow the line, runs with this habit also win more. The
    title says how close the link is. It does not say what causes what.
    """)
    return


@app.cell
def _(ENOUGH, HABITS, INK, alt, board_pick, group_colour, habits, mo, pl, run_score):
    def _show():
        b = board_pick.value
        d = run_score.filter(pl.col("board") == b, pl.col("group") != "bot").join(
            habits.filter(pl.col("board") == b).select("run", *HABITS), on="run")
        if d.height < ENOUGH:
            return mo.md(f"*Shown from {ENOUGH} runs on, there are {d.height}.*")
        rows, line = [], []
        for name, (_, _, unit, _) in HABITS.items():
            p = d.select("run", "model", "group", "score", pl.col(name).alias("rate")).drop_nulls()
            r = p.select(pl.corr("rate", "score", method="spearman")).item() or 0
            link = "strong" if abs(r) >= 0.7 else "some" if abs(r) >= 0.4 else "little or no"
            base = alt.Chart(p).encode(
                x=alt.X("rate:Q", title=unit, scale=alt.Scale(zero=False), axis=alt.Axis(tickCount=5)),
                y=alt.Y("score:Q", title=None if line else "points against the panel", scale=alt.Scale(zero=False)))
            line.append((
                base.transform_regression("rate", "score").mark_line(color=INK, strokeDash=[4, 4], strokeWidth=1.5)
                + base.mark_circle(size=75, opacity=0.9, stroke="white", strokeWidth=1).encode(
                    color=group_colour, tooltip=["run", "model", alt.Tooltip("score:Q", format=".0f"),
                                                 alt.Tooltip("rate:Q", format=".1f", title=name)])
            ).properties(width=300, height=190, title=alt.Title(
                name.capitalize(), subtitle=f"{link} link with winning ({r:+.2f})", anchor="start",
                subtitleColor=INK)))
            if len(line) == 2:
                rows, line = [*rows, alt.hconcat(*line, spacing=24)], []
        rows += [alt.hconcat(*line)] if line else []
        return mo.ui.altair_chart(alt.vconcat(*rows, spacing=24), chart_selection=False, legend_selection=False)

    _show()
    return


@app.cell
def _(mo):
    mo.md("""
    ## How long do the games last?

    The curve shows how many games between models are over after that many moves. The moves of
    a given opening are not counted.
    """)
    return


@app.cell
def _(BOARD_NAME, INK, alt, habits, mo, pl, sides):
    def _show():
        t = sides.filter(pl.col("group") != "bot", pl.col("rival_group") != "bot", pl.col("as_white"))
        if not t.height:
            return mo.md("*No games yet.*")
        repeated = habits.filter(pl.col("group") != "bot").group_by("board").agg(pl.col("repeated").mean())
        text = " ".join(
            f"From the **{BOARD_NAME[r['board']]}** half of the games are over by move {r['moves']:.0f}, and "
            f"{r['repeated']:.0f} of 100 games are exact repeats."
            for r in t.group_by("board").agg((pl.col("plies").median() / 2).alias("moves"))
            .join(repeated, on="board").sort("board").iter_rows(named=True))
        last = 60
        d = pl.concat([pl.DataFrame({
            "moves": range(last + 1), "from": BOARD_NAME[b],
            "over": [100 * float((g["plies"] <= 2 * k).mean()) for k in range(last + 1)]})
            for (b,), g in t.group_by("board")])
        return mo.vstack([mo.md(text), mo.ui.altair_chart(alt.Chart(d).mark_line(strokeWidth=2.5).encode(
            x=alt.X("moves:Q", title="moves (both sides count as one)"),
            y=alt.Y("over:Q", title="games already over, of 100", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("from:N", title=None, legend=alt.Legend(orient="top"), scale=alt.Scale(
                domain=["normal start", "unfamiliar openings"], range=[INK, "#6a4ce2"])),
            tooltip=["from", "moves", alt.Tooltip("over:Q", format=".0f")],
        ).properties(width=640, height=260), chart_selection=False, legend_selection=False)])

    _show()
    return


@app.cell
def _(mo):
    mo.md("""
    ## Which model defends best?

    How many moves a model lasts in the games it loses, or needs in the games it wins. Best at
    the top. Games against the other models count, or only those against one bot. How often a
    model leaves its king open is in the charts about chances above.
    """)
    return


@app.cell
def _(mo):
    defence_pick = mo.ui.radio(
        options=["Lost to mht", "Lost to attacker", "Lost to other models", "Won against other models"],
        value="Lost to mht", inline=True, label="**Games**")
    defence_pick
    return (defence_pick,)


@app.cell
def _(bars, board_pick, defence_pick, group_colour, mo, pl, sides):
    def _show():
        won = defence_pick.value.startswith("Won")
        rival = defence_pick.value.split()[-1]
        d = sides.filter(
            pl.col("board") == board_pick.value, pl.col("group") != "bot", pl.col("points") == (1 if won else 0),
            pl.col("rival_group") != "bot" if rival == "models" else pl.col("rival") == rival)
        if not d.height:
            return mo.md("*No such games from this start.*")
        r = d.group_by("run", "model", "seed", "group").agg(
            (pl.col("plies").mean() / 2).alias("score"), pl.len().alias("games"))
        m = (r.group_by("model", "group").agg(pl.col("score").mean(), pl.col("games").sum())
             .sort("score", "model", descending=[not won, False]))
        return mo.ui.altair_chart(bars(
            m, r, m["model"].to_list(), "moves until it has " + ("won (less is better)" if won else
            "lost (more is better)"), width=600, colour=group_colour, top=1.1 * r["score"].max(),
            tip=["run", "seed", "games"]), chart_selection=False, legend_selection=False)

    _show()
    return


@app.cell
def _(mo):
    mo.md("""
    ## Who beats whom?

    Points out of 100 games of the model on the **left** against the one **above**, both from
    best to worst. Darker is more. In a clear ranking the dark cells lie above the diagonal.
    Each cell has few games, so read the pattern and not the single number.
    """)
    return


@app.cell
def _(BOTS, alt, board_pick, mo, order, pl, sides):
    def _show():
        rows = [m for m in order if m not in BOTS] + BOTS
        c = (sides.filter(pl.col("board") == board_pick.value, pl.col("model") != pl.col("rival_model"))
             .group_by("model", "rival_model").agg((100 * pl.col("points").mean()).alias("score"),
                                                   pl.len().alias("games")))
        base = alt.Chart(c).encode(
            x=alt.X("rival_model:N", sort=rows, title=None, axis=alt.Axis(
                orient="top", labelAngle=-50, labelLimit=290, ticks=False, domain=False)),
            y=alt.Y("model:N", sort=rows, title=None, axis=alt.Axis(labelLimit=290, ticks=False, domain=False)),
            tooltip=["model", alt.Tooltip("rival_model:N", title="against"),
                     alt.Tooltip("score:Q", format=".0f"), "games"])
        return mo.ui.altair_chart((
            base.mark_rect(stroke="white", strokeWidth=1).encode(color=alt.Color("score:Q", legend=None, scale=alt.Scale(
                domain=[0, 30, 50, 70, 100], interpolate="rgb",
                range=["#fdeee4", "#fbdac5", "#f79a68", "#c4531a", "#a03504"])))
            + base.mark_text(fontSize=10).encode(
                text=alt.Text("score:Q", format=".0f"),
                color=alt.condition("datum.score > 65", alt.value("white"), alt.value("#191919")))
        ).properties(width=alt.Step(28), height=alt.Step(24)), chart_selection=False)

    _show()
    return


@app.cell
def _(mo):
    mo.md("""
    ## Details

    For checking the numbers: Elo with error bars, every checkpoint, and what entered.
    """)
    return


@app.cell
def _(BLUE, INK, ORANGE, alt, board_pick, info, mo, pl, summary):
    def _show():
        d = summary["boards"][board_pick.value]
        if not d["players"]:
            return mo.md("*No games from this start yet.*")
        habit = {h["player"]: h for h in d["habits"]}
        t = pl.DataFrame([{
            **p, "label": p["run"] if p["step"] is None else f"{p['run']}  {p['step'] // 1000}k  {info[p['run']]['model']}",
            "group": info[p["run"]]["group"], "repeated": habit[p["player"]]["repeated"],
            "plies": habit[p["player"]]["plies"], **{
                f"worst {k}": (habit[p["player"]]["worst"] or {}).get(k) for k in ("opponent", "score", "games")}}
            for p in d["players"] if p["run"] in info], infer_schema_length=None).sort("elo", descending=True)
        nets, bots = t.filter(pl.col("group") != "bot"), t.filter(pl.col("group") == "bot", pl.col("run") != "random")
        y = alt.Y("label:N", sort=nets["label"].to_list(), title=None, axis=alt.Axis(labelLimit=380, grid=True))
        tip = ["label", "elo", "low", "high", "games", "score"]
        colour = alt.Color("group:N", title=None, legend=alt.Legend(orient="bottom"), scale=alt.Scale(
            domain=["new", "old"], range=[BLUE, ORANGE]))
        elo = alt.layer(
            alt.Chart(bots).mark_rule(color=INK, strokeDash=[4, 4]).encode(x="elo:Q", tooltip=["player", "elo"]),
            alt.Chart(nets).mark_rule(opacity=0.5, strokeWidth=2).encode(
                x=alt.X("low:Q", title="Elo (trout = 0)", scale=alt.Scale(zero=False)), x2="high:Q", y=y,
                color=colour, tooltip=tip),
            alt.Chart(nets).mark_circle(size=75, opacity=1, stroke="white", strokeWidth=1).encode(
                x="elo:Q", y=y, color=colour, tooltip=tip),
            alt.Chart(bots).mark_text(color=INK, dy=-8, baseline="bottom").encode(
                x="elo:Q", y=alt.value(0), text="player")).properties(width=520, height=alt.Step(22))
        settings = summary["settings"]
        return mo.accordion({
            "Elo with error bars": mo.vstack([mo.md(f"""
            trout is 0. The bars are 95% ranges from drawing the pairings of runs again and do not
            cover the difference between seeds. random is far to the left and not drawn.
            **Misfit {d['misfit']}**: 1 means one number per player explains the results, and well
            above 1 that who wins depends on the pairing. Then the points against the panel say
            more than the Elo."""), mo.ui.altair_chart(elo, chart_selection=False, legend_selection=False)]),
            "Every checkpoint, with its worst opponent": mo.ui.table(t.select(
                "label", pl.col("elo").round(0), (100 * pl.col("score")).round(0).alias("points against everyone"),
                "games", (100 * pl.col("repeated") / pl.col("games")).round(0).alias("repeated games of 100"),
                pl.col("plies").alias("mean plies"), "worst opponent",
                (100 * pl.col("worst score")).round(0).alias("points against it"),
                pl.col("worst games").alias("games against it")), selection=None, page_size=20),
            "Which checkpoints entered": mo.vstack([mo.md(
                f"{settings['openings_per_pair']} openings with both colours and {settings['start_games']} games from "
                f"the start per pairing, {summary['errors']} games with an error."), mo.ui.table(pl.DataFrame([
                    {"run": run, "model": info[run]["model"], "seed": info[run]["seed"],
                     "checkpoints": ", ".join(f"{s:,}" for s in e["steps"]), "last": e["last"]}
                    for run, e in summary["selection"].items() if run in info]), selection=None, page_size=40)]),
        })

    _show()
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
    import sys
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import polars as pl

    ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(ROOT / "notebooks" / "fow"))  # the names of the models are the same
    from fow_models import CODES_TEXT, describe

    from deepnash_rbc.analysis.leaderboard import RBC_PANEL, run_of

    PANEL = {run_of(p) for p in RBC_PANEL}
    BLUE, ORANGE, INK = "#257de0", "#f47230", "#52514e"
    BOTS = ["mht", "trout", "attacker", "random"]  # the hard ones first
    BOARD_NAME = {"openings": "unfamiliar openings", "start": "normal start"}
    GROUP = {"new": "new model", "old": "old model, before the fix", "bot": "bot"}
    group_colour = alt.Color("group:N", title=None, scale=alt.Scale(
        domain=list(GROUP), range=[BLUE, ORANGE, "#a5a39b"]), legend=alt.Legend(
        orient="top", labelLimit=300, labelExpr=f"({json.dumps(GROUP)})[datum.label]"))
    # sweeps/sweep_rbc_aligned.json, sweep_rbc_recipe.json and what is planned after them
    STEPS = {
        "CNN H16 η0.5": "the best old recipe (v0.14.0)",
        "CNN H16 η0.5 [a]": "every move's score read at the right square",
        "xLSTM c_clip0.3 [s64acpo]": "+ the Fog of War recipe without material",
        "xLSTM [s64acpom]": "+ material in the reward",
        "xLSTM [s64acpom] +true board": "+ critic that sees the true board",
    }
    ENOUGH = 8  # runs, for what is said about the runs as a whole
    return (
        BLUE, BOARD_NAME, BOTS, CODES_TEXT, ENOUGH, INK, ORANGE, PANEL, Path, ROOT, STEPS, alt, describe,
        group_colour, json, mo, pl,
    )


@app.cell
def _(BLUE, INK, alt, pl):
    def bars(means, dots, order, x_title, *, width, colour=None, labels=True, even=False, top=100, tip=(),
             **properties):
        """One bar per model (column ``score``), with a dot for each of its runs."""
        y = alt.Y("model:N", sort=order, title=None, scale=alt.Scale(domain=order), axis=alt.Axis(
            labels=labels, labelPadding=8, labelLimit=330, labelFontSize=12, ticks=False, domain=False))
        x = alt.X("score:Q", title=x_title, scale=alt.Scale(domain=[0, top]), axis=alt.Axis(
            tickCount=5 if width < 400 else 10))
        fill = {"color": colour} if colour is not None else {}
        mark = {} if colour is not None else {"color": BLUE}
        number = alt.Tooltip("score:Q", format=".1f")
        layers = [alt.Chart(means).mark_bar(opacity=0.4, height=14, cornerRadiusEnd=4, **mark).encode(
            x=x, y=y, tooltip=["model", number, *(c for c in ("seeds", "runs", "against", "games")
                                                  if c in means.columns)], **fill)]
        if even:
            layers.append(alt.Chart(pl.DataFrame({"x": [50]})).mark_rule(color=INK, strokeDash=[4, 4]).encode(x="x:Q"))
        if dots is not None:
            layers.append(alt.Chart(dots).mark_circle(
                size=70, opacity=1, stroke="white", strokeWidth=1, **mark).encode(
                x=x, y=y, tooltip=["model", number, *tip], **fill))
        layers.append(alt.Chart(means).mark_text(align="right", color=INK, fontSize=12).encode(
            x=alt.value(width + 30), y=y, text=alt.Text("score:Q", format=".0f")))
        return alt.layer(*layers).properties(width=width, height=alt.Step(24), **properties)

    return (bars,)


@app.cell
def _(ROOT, mo):
    # another folder: marimo edit notebooks/rbc/rbc_leaderboard.py -- --results DIR
    folder_input = mo.ui.text(value=str(mo.cli_args().get("results") or ROOT / "results"),
                              label="folder of the leaderboard files", full_width=True)
    folder_input
    return (folder_input,)


@app.cell
def _(Path, folder_input, mo):
    # When one of these files changes, every cell that names it runs again.
    _folder = Path(folder_input.value)
    summary_file = mo.watch.file(_folder / "leaderboard_rbc_summary.json")
    games_file = mo.watch.file(_folder / "leaderboard_rbc.jsonl")
    return games_file, summary_file


@app.cell
def _(PANEL, Path, describe, games_file, json, mo, pl, summary_file):
    _missing = [Path(f).name for f in (summary_file, games_file) if not Path(f).exists()]
    mo.stop(_missing, mo.callout(mo.md(
        f"No `{'`, `'.join(_missing)}` here yet: they come with the first RBC run that has played its rating "
        "games. Then fetch them with `uv run --extra clearml python tools/clearml_pull.py --variant rbc "
        "--ladder-only`."), kind="warn"))
    summary = json.loads(Path(summary_file).read_text())
    _entered = {h["player"]: h["run"] for b in summary["boards"].values() for h in b["habits"]}

    info = {}  # name, seed and group of every run; a bot is its own model
    for _run in sorted(set(_entered.values())):
        if _run[0] == "v":
            _m = describe(_run)
            info[_run] = {"model": _m.name, "seed": _m.seed, "group": "new" if _m.fixed else "old"}
        else:
            info[_run] = {"model": _run, "seed": None, "group": "bot"}
    # One row per game and side: who played whom, the points, and the turns without a move.
    _rows = []
    with Path(games_file).open() as _f:
        for _line in _f:
            _r = json.loads(_line)
            _w, _b = _entered.get(_r["white"]), _entered.get(_r["black"])
            if _r["winner"] == "error" or not _w or not _b:
                continue
            _p = {"white": 1.0, "draw": 0.5, "black": 0.0}[_r["winner"]]
            _moves = _r["moves"].split()  # the openings have as many moves for both sides
            for _me, _you, _points, _own, _white in ((_w, _b, _p, _moves[::2], True),
                                                     (_b, _w, 1 - _p, _moves[1::2], False)):
                _rows.append((_r["board"], _me, _you, _points, _r["plies"], _white, _own.count("0000"), len(_own)))
    _info = pl.DataFrame([{"run": k, **v} for k, v in info.items()], infer_schema_length=None)
    sides = (pl.DataFrame(_rows, orient="row", schema={
                 "board": pl.String, "run": pl.String, "rival": pl.String, "points": pl.Float64,
                 "plies": pl.Int64, "as_white": pl.Boolean, "empty": pl.Int64, "turns": pl.Int64})
             .join(_info, on="run")
             .join(_info.select(pl.col("run").alias("rival"), pl.col("model").alias("rival_model"),
                                pl.col("group").alias("rival_group")), on="rival")
             .with_columns(pl.col("rival").is_in(list(PANEL)).alias("rival_panel")))
    return info, sides, summary


@app.cell
def _(pl, sides):
    _each = sides.group_by("board", "run", "model", "seed", "group", "rival", "rival_panel", "rival_group").agg(
        (100 * pl.col("points").mean()).alias("score"), pl.len().alias("games"))
    # Points against the panel: first per opponent, then the mean of the opponents. "half" is
    # the 95% range over the opponents, since more games against the same ones add little.
    run_score = (_each.filter("rival_panel").group_by("board", "run", "model", "seed", "group").agg(
        pl.col("score").mean(), (1.96 * pl.col("score").std() / pl.len().sqrt()).alias("half"),
        pl.len().alias("opponents"), pl.col("games").sum()))
    model_score = (run_score.group_by("board", "model", "group").agg(
        pl.col("score").mean(), pl.len().alias("seeds"), pl.col("run").sort().str.join(", ").alias("runs"))
        .sort("board", "score", "model", descending=[False, True, False]))
    bot_score = _each.filter(pl.col("rival_group") == "bot", pl.col("group") != "bot").rename({"rival": "bot"})

    def seed_gap(board):
        """How far apart two seeds of one model typically are, in points."""
        t = (run_score.filter(pl.col("board") == board, pl.col("group") != "bot").group_by("model")
             .agg(pl.col("score").var(), pl.len().alias("n")).filter(pl.col("n") > 1))
        if not t.height:
            return None
        return (2 * (t["score"] * (t["n"] - 1)).sum() / (t["n"] - 1).sum()) ** 0.5

    return bot_score, model_score, run_score, seed_gap


@app.cell
def _(info, pl, sides, summary):
    # What each run does with its chances, all its checkpoints together.
    HABITS = {
        "takes the enemy king": ("king_taken", "king_free", "of 100 chances", "more is better"),
        "takes a free piece": ("piece_taken", "piece_free", "of 100 chances", "more is better"),
        "leaves its king open": ("king_left_avoidable", "moves", "of 100 moves", "less is better"),
        "leaves a piece hanging": ("piece_left", "moves", "of 100 moves", "less is better"),
        "turns without a move": ("empty", "turns", "of 100 turns", "passed or blocked"),
    }
    _share = lambda name: (pl.when(pl.col(HABITS[name][1]).sum() > 0).then(
        100 * pl.col(HABITS[name][0]).sum() / pl.col(HABITS[name][1]).sum())).alias(name)
    _empty = sides.group_by("board", "run").agg(_share("turns without a move"))
    habits = pl.concat([
        pl.DataFrame([{k: v for k, v in h.items() if k != "worst"} for h in d["habits"] if h["run"] in info],
                     infer_schema_length=None)
        .group_by("run").agg(*[_share(n) for n in HABITS if n != "turns without a move"],
                             (100 * pl.col("repeated").sum() / pl.col("games").sum()).alias("repeated"))
        .with_columns(pl.lit(board).alias("board"))
        for board, d in summary["boards"].items() if d["habits"]]).join(_empty, on=["board", "run"]).with_columns(
        pl.col("run").replace_strict({r: i["group"] for r, i in info.items()}).alias("group"),
        pl.col("run").replace_strict({r: i["model"] for r, i in info.items()}).alias("model"))
    return HABITS, habits


@app.cell
def _(BOARD_NAME, mo, model_score):
    _there = [b for b in ("openings", "start") if b in set(model_score["board"])]
    board_pick = mo.ui.radio(options={BOARD_NAME[b]: b for b in _there}, value=BOARD_NAME[_there[0]],
                             inline=True, label="**Show games from**")
    return (board_pick,)


@app.cell
def _(board_pick, model_score, pl):
    # models and bots from best to worst, the order of most charts
    order = model_score.filter(pl.col("board") == board_pick.value)["model"].to_list()
    return (order,)


if __name__ == "__main__":
    app.run()
