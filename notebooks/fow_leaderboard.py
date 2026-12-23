# /// script
# requires-python = ">=3.11"
# dependencies = ["marimo>=0.9", "polars>=1.0", "altair>=5.4"]
# ///
"""The second Fog of War leaderboard: three checkpoints per run, all pairings.

Shows the files made by ``tools/leaderboard.py``: the ratings from the normal start
and from held-out openings with their error bars, what the models do with free pieces
and kings, how often they repeat a game, and whom they lose to.
``tools/clearml_pull.py`` fetches the newest files.

Run:  uv run --group notebooks marimo edit notebooks/fow_leaderboard.py
"""

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import polars as pl
    from fow_models import describe

    ROOT = Path(__file__).resolve().parent.parent
    BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#d3d2cc", "#52514e"
    return BLUE, GREY, INK, ORANGE, Path, ROOT, alt, describe, json, mo, pl


@app.cell
def _(mo):
    mo.md(r"""
    # Fog of War: second leaderboard

    Every run enters with **three checkpoints**: its last one and its two best others on
    the gauntlet ladder. All of them play each other and the bots, on two boards:

    - **openings**: held-out openings, each played with both colours, never two
      checkpoints of the same run. Shows how well a model plays positions it has not
      practised.
    - **start**: the normal start, every pairing. Shows how strong it is from move one,
      memorised openings included.

    Elo has **attacker = 0**, so it cannot be compared with the gauntlet ladder, where
    random is 0. The bars are 95% intervals from drawing the pairings of runs again. They
    do not cover the difference between seeds.
    """)
    return


@app.cell
def _(ROOT, mo):
    # another folder: marimo edit notebooks/fow_leaderboard.py -- --results DIR
    folder_input = mo.ui.text(value=str(mo.cli_args().get("results") or ROOT / "results"),
                              label="folder of the leaderboard files", full_width=True)
    folder_input
    return (folder_input,)


@app.cell
def _(Path, folder_input, json, mo):
    _path = Path(folder_input.value) / "leaderboard_fow_summary.json"
    mo.stop(not _path.exists(), mo.callout(mo.md(
        f"No `{_path.name}` here yet. Fetch it with "
        "`uv run --extra clearml python tools/clearml_pull.py --ladder-only`, or make it "
        "with `uv run python tools/leaderboard.py`."), kind="warn"))
    summary = json.loads(_path.read_text())
    return (summary,)


@app.cell
def _(describe, pl, summary):
    # One row per player and board: rating, habits and the model's name.
    def _frame(board):
        d = summary["boards"][board]
        habits = pl.DataFrame(
            [{**h, "worst": (h["worst"] or {}).get("opponent"),
              "worst_score": (h["worst"] or {}).get("score"),
              "worst_games": (h["worst"] or {}).get("games")} for h in d["habits"]],
            infer_schema_length=None).drop("run", "step", "games")
        names = {r["run"]: describe(r["run"]) if r["step"] is not None else (r["run"], None, "bot")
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

    boards = {b: _frame(b) for b, d in summary["boards"].items() if d["players"]}
    return (boards,)


@app.cell
def _(boards, mo, pl, summary):
    def _line(board):
        d, t = summary["boards"][board], boards[board]
        nets = t.filter(pl.col("step").is_not_null())
        best = nets.row(0, named=True)
        above = nets.filter(pl.col("high") >= best["low"]).height
        return (f"| {board} | {d['games']:,} | {d['misfit']} | {best['label']} at "
                f"{best['step']:,} | {best['elo']:.0f} [{best['low']:.0f}, {best['high']:.0f}] "
                f"| {above} of {nets.height} | {nets['se'].mean():.0f} | {nets['elo'].std():.0f} |")

    mo.md(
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
    return


@app.cell
def _(boards, mo):
    board_pick = mo.ui.radio(options=list(boards), value=list(boards)[-1], inline=True,
                             label="board for everything below")
    board_pick
    return (board_pick,)


@app.cell
def _(board_pick, boards, pl):
    table = boards[board_pick.value]
    nets = table.filter(pl.col("step").is_not_null())
    bots = table.filter(pl.col("step").is_null())
    # runs from best to worst, by the mean of their checkpoints
    order = (nets.group_by("label").agg(pl.col("elo").mean())
             .sort("elo", descending=True)["label"].to_list())
    return bots, nets, order, table


@app.cell
def _(mo):
    mo.md("""
    ## Elo

    One row per run, best mean first. The **filled** dot is the last checkpoint, the
    hollow ones are the two others. The dashed lines are the bots.
    """)
    return


@app.cell
def _(BLUE, INK, alt, bots, mo, nets, order, pl):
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
    _ref = alt.Chart(bots)
    _rules = _ref.mark_rule(color=INK, strokeDash=[4, 4]).encode(
        x="elo:Q", tooltip=["player", "elo", "low", "high"])
    _names = _ref.mark_text(color=INK, dy=-8, baseline="bottom").encode(
        x="elo:Q", y=alt.value(0), text="player")
    mo.ui.altair_chart(
        (_rules + _bars + _dots + _names).properties(width=820, height=alt.Step(12)),
        chart_selection=False, legend_selection=False)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Does the ranking hold on both boards?

    One dot per checkpoint. If the two boards measured the same strength, the dots would
    follow a rising line.
    """)
    return


@app.cell
def _(BLUE, alt, boards, mo, pl):
    mo.stop(len(boards) < 2)
    _both = (boards["start"].filter(pl.col("step").is_not_null())
             .select("player", "label", "step", pl.col("elo").alias("start"))
             .join(boards["openings"].select("player", pl.col("elo").alias("openings")),
                   on="player"))
    _rho = _both.select(pl.corr("start", "openings", method="spearman")).item()
    mo.vstack([
        mo.md(f"Rank correlation: **{_rho:.2f}** (1 = same order, 0 = unrelated)"),
        mo.ui.altair_chart(
            alt.Chart(_both).mark_circle(size=70, color=BLUE, opacity=0.8).encode(
                x=alt.X("start:Q", title="Elo from the normal start",
                        scale=alt.Scale(zero=False)),
                y=alt.Y("openings:Q", title="Elo from held-out openings",
                        scale=alt.Scale(zero=False)),
                tooltip=["label", "step", "start", "openings"],
            ).properties(width=480, height=380), chart_selection=False),
    ])
    return


@app.cell
def _(mo):
    mo.md("""
    ## Models over their seeds

    The mean over the runs with the same settings. **Seed spread** is the difference
    between the best and the worst run: a gap between two models that is smaller than
    this shows nothing.
    """)
    return


@app.cell
def _(mo, nets, pl):
    mo.ui.table(
        nets.group_by("model", "run")
        .agg(pl.col("elo").mean().alias("mean"), pl.col("elo").filter("is_last").first().alias("last"))
        .group_by("model")
        .agg(pl.len().alias("seeds"), pl.col("mean").mean().round(0).alias("mean of 3 checkpoints"),
             pl.col("last").mean().round(0).alias("last checkpoint"),
             (pl.col("mean").max() - pl.col("mean").min()).round(0).alias("seed spread"),
             pl.col("run").sort().str.join(", ").alias("runs"))
        .with_columns(pl.when(pl.col("seeds") > 1).then("seed spread").alias("seed spread"))
        .sort("mean of 3 checkpoints", descending=True),
        selection=None, page_size=30)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Free pieces and kings

    Measured on the true board, over all moves the model chose itself. A **piece** is a
    knight or better. It is free if it cannot be taken back, or if the piece that takes
    it is worth less.

    - **Takes a free piece**: of the moves where one could be won.
    - **Leaves its own piece hanging**: of all moves, how often the opponent can win one
      next.
    - **Takes the king**: of the moves where it could.
    - **Leaves its own king capturable**: of all moves, only if another move would have
      saved it.

    What a model can take it always sees. A threat against itself may be hidden, so the
    second and fourth rate cannot be zero. One dot per run, its three checkpoints
    together; the dashed line is attacker.
    """)
    return


@app.cell
def _(BLUE, INK, alt, mo, order, pl, table):
    RATES = {
        "takes a free piece (more is better)": ("piece_taken", "piece_free"),
        "leaves its piece hanging (less is better)": ("piece_left", "moves"),
        "takes the king (more is better)": ("king_taken", "king_free"),
        "leaves its king capturable (less is better)": ("king_left_avoidable", "moves"),
    }
    rates = table.group_by("label", "run").agg(
        *[(pl.col(a).sum() / pl.col(b).sum()).alias(name) for name, (a, b) in RATES.items()],
        pl.col("step").is_null().any().alias("bot"))
    _panels = []
    for _i, _name in enumerate(RATES):
        _y = alt.Y("label:N", sort=order, title=None,
                   axis=alt.Axis(labelLimit=320, grid=True, labels=_i == 0, ticks=False))
        _x = alt.X(f"{_name}:Q", title=None, axis=alt.Axis(format="%", tickCount=4))
        _dots = alt.Chart(rates.filter(~pl.col("bot"))).mark_circle(
            size=70, color=BLUE, opacity=1).encode(
            x=_x, y=_y, tooltip=["label", alt.Tooltip(f"{_name}:Q", format=".1%")])
        _bot = alt.Chart(rates.filter(pl.col("run") == "attacker")).mark_rule(
            color=INK, strokeDash=[4, 4]).encode(x=_x)
        _panels.append((_bot + _dots).properties(
            width=200, height=alt.Step(18), title=alt.Title(_name.split(" (")[0],
                                                          subtitle=_name.split(" (")[1][:-1])))
    mo.ui.altair_chart(alt.hconcat(*_panels, spacing=14), chart_selection=False)
    return (rates,)


@app.cell
def _(mo, rates):
    mo.accordion({"The same as a table, bots included": mo.ui.table(
        rates.drop("bot", "run").sort("label"), selection=None, page_size=40,
        format_mapping={c: "{:.1%}" for c in rates.columns if "better" in c})})
    return


@app.cell
def _(mo):
    mo.md("""
    ## Repeated games and worst opponents

    **Repeated**: share of a checkpoint's games whose moves, from start to end, it had
    already played with this colour. High values from the normal start mean a few
    memorised games. **Worst opponent**: the run (its checkpoints together) or bot it
    scored lowest against. The lowest of many scores is partly bad luck, so look for
    values near 0 rather than small differences.
    """)
    return


@app.cell
def _(mo, nets, pl):
    mo.ui.table(
        nets.select(
            "label", "step", pl.col("elo").round(0),
            (pl.col("repeated") / pl.col("games")).alias("repeated"),
            pl.col("plies").alias("mean plies"),
            pl.col("worst").alias("worst opponent"),
            pl.col("worst_score").alias("score against it"),
            pl.col("worst_games").alias("games against it"),
        ),
        selection=None, page_size=20,
        format_mapping={"repeated": "{:.0%}", "score against it": "{:.0%}"})
    return


@app.cell
def _(mo):
    mo.md("""
    ## Who beats whom

    Score of the row against the column, all checkpoints of a run together: blue wins,
    orange loses, grey is even. Rows and columns are in the order of the Elo chart. If
    Elo told the whole story, the colours would change smoothly from corner to corner;
    single strong cells are pairings that it cannot explain.
    """)
    return


@app.cell
def _(BLUE, GREY, ORANGE, Path, alt, board_pick, folder_input, json, mo, order, pl, table):
    _path = Path(folder_input.value) / "leaderboard_fow.jsonl"
    mo.stop(not _path.exists(), mo.md(f"`{_path.name}` is not in this folder."))
    _label = dict(table.select("player", "label").iter_rows())
    _sum = {}
    with _path.open() as _f:
        for _line in _f:
            _r = json.loads(_line)
            _w, _b = _label.get(_r["white"]), _label.get(_r["black"])
            if (_r["board"] != board_pick.value or _r["winner"] == "error"
                    or not _w or not _b or _w == _b):
                continue
            _p = {"white": 1, "draw": 0.5, "black": 0}[_r["winner"]]
            for _me, _you, _s in ((_w, _b, _p), (_b, _w, 1 - _p)):
                _cell = _sum.setdefault((_me, _you), [0, 0])
                _cell[0] += _s
                _cell[1] += 1
    _cells = pl.DataFrame([{"row": _a, "column": _b, "score": _s / _n, "games": _n}
                           for (_a, _b), (_s, _n) in _sum.items()])
    _order = order + [_l for _l in table["label"] if _l not in order]
    mo.ui.altair_chart(
        alt.Chart(_cells).mark_rect(stroke="white", strokeWidth=1).encode(
            x=alt.X("column:N", sort=_order, title=None,
                    axis=alt.Axis(labelAngle=-60, labelLimit=220, orient="top")),
            y=alt.Y("row:N", sort=_order, title=None, axis=alt.Axis(labelLimit=320)),
            color=alt.Color("score:Q", title="score", scale=alt.Scale(
                domain=[0, 0.5, 1], range=[ORANGE, GREY, BLUE],
                interpolate="rgb"), legend=alt.Legend(format="%")),
            tooltip=["row", "column", alt.Tooltip("score:Q", format=".0%"), "games"],
        ).properties(width=alt.Step(20), height=alt.Step(20)), chart_selection=False)
    return


@app.cell
def _(mo, pl, summary):
    mo.accordion({"Which checkpoints entered": mo.ui.table(pl.DataFrame([
        {"run": _run, "checkpoints": ", ".join(f"{_s:,}" for _s in _d["steps"]),
         "last": _d["last"],
         "ladder Elo now": ", ".join(
             f"{_d['ladder_elo'][str(_s)]:.0f}" for _s in _d["steps"])}
        for _run, _d in summary["selection"].items()]), selection=None, page_size=40)})
    return


if __name__ == "__main__":
    app.run()
