"""Clickable Elo chart for notebooks: lines over the checkpoints of runs.

Vega charts report the *state* of a selection, so marimo can merge a click with what
follows it, and a second click on the same mark is no change. Here every click has its
own number. Highlighting happens in the browser alone.
"""

from __future__ import annotations

import json
from typing import Callable

import anywidget
import traitlets

_JS = r"""
const NS = "http://www.w3.org/2000/svg";
function add(parent, tag, attrs, text) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  parent.appendChild(e);
  return e;
}

function render({ model, el }) {
  const root = document.createElement("div");
  root.className = "elo";
  const style = document.createElement("style");
  style.textContent = __CSS__;
  el.replaceChildren(style, root);
  let clicks = 0;

  const click = (player) => {
    if (!player) return;
    model.set("clicked", { player, id: `${Date.now()}-${clicks++}` });
    model.save_changes();
  };

  function draw() {
    const s = model.get("spec");
    const m = { l: s.ylabel ? 58 : 40, r: 12, t: s.title ? 26 : 10, b: s.xlabel ? 42 : 24 };
    const W = s.width, H = s.height, w = W - m.l - m.r, h = H - m.t - m.b;
    const X = (v) => m.l + (v / s.xmax) * w;
    const Y = (v) => m.t + (1 - (v - s.ylim[0]) / (s.ylim[1] - s.ylim[0])) * h;
    root.replaceChildren();
    root.style.width = W + "px";
    const svg = add(root, "svg", { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img",
      "aria-label": s.title || "Elo across training" });
    const tip = document.createElement("div");
    tip.className = "tip"; tip.hidden = true;
    root.appendChild(tip);

    for (const v of s.yticks) {
      add(svg, "line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: "grid" });
      add(svg, "text", { x: m.l - 6, y: Y(v) + 4, class: "tick", "text-anchor": "end" }, v);
    }
    for (const v of s.xticks)
      add(svg, "text", { x: X(v), y: H - m.b + 16, class: "tick", "text-anchor": "middle" },
        v ? v / 1000 + "k" : "0");
    if (s.title) add(svg, "text", { x: 4, y: 15, class: "title" }, s.title);
    if (s.xlabel) add(svg, "text", { x: m.l + w / 2, y: H - 6, class: "label",
      "text-anchor": "middle" }, s.xlabel);
    if (s.ylabel) add(svg, "text", { transform: `translate(14 ${m.t + h / 2}) rotate(-90)`,
      class: "label", "text-anchor": "middle" }, s.ylabel);
    for (const r of s.refs) {
      add(svg, "line", { x1: m.l, x2: W - m.r, y1: Y(r.y), y2: Y(r.y), class: "ref" });
      if (r.label) add(svg, "text", { x: m.l + 4, y: Y(r.y) - 4, class: "tick" }, r.label);
    }

    const marks = [];  // [element, model], for highlighting
    const highlight = (name) => {
      for (const [e, who] of marks) {
        e.classList.toggle("hot", name !== null && who === name);
        e.classList.toggle("cold", name !== null && who !== name);
      }
    };
    const hover = (e, name) => {
      if (!s.highlight) return;
      e.addEventListener("pointerenter", () => highlight(name));
      e.addEventListener("pointerleave", () => highlight(null));
    };

    const path = (pts) => "M" + pts.map((p) => `${X(p[0])},${Y(p[1])}`).join("L");
    for (const b of s.bands)
      add(svg, "path", { fill: b.color, opacity: 0.13, d: path([
        ...b.points.map((p) => [p[0], p[2]]),
        ...b.points.slice().reverse().map((p) => [p[0], p[1]])]) + "Z" });
    // The checkpoint closest to the click: of this line, or of any seed if it is an average.
    const nearest = (line, ev) => {
      const box = svg.getBoundingClientRect();
      const x = (ev.clientX - box.left) * W / box.width;
      const y = (ev.clientY - box.top) * H / box.height;
      const far = (d) => Math.hypot(X(d.x) - x, Y(d.y) - y);
      const all = s.dots.filter((d) => d.model === line.model);
      const on = all.filter((d) => line.points.some((p) => p[0] === d.x && p[1] === d.y));
      const own = on.length && !line.dashed ? on : all;
      return own.length ? own.reduce((a, b) => far(b) < far(a) ? b : a).player : null;
    };
    for (const l of s.lines) {
      const e = add(svg, "path", { d: path(l.points), fill: "none", stroke: l.color,
        "stroke-width": l.width, opacity: l.opacity, "stroke-linejoin": "round",
        "stroke-dasharray": l.ahead ? "4 4" : l.dashed ? "9 5" : "none" });
      marks.push([e, l.model]);
      if (s.highlight) {  // a wider, invisible line is easier to hit
        const t = add(svg, "path", { d: path(l.points), fill: "none", stroke: "transparent",
          "stroke-width": 9, "pointer-events": "stroke", class: "hit" });
        hover(t, l.model);
        t.addEventListener("click", (ev) => click(nearest(l, ev)));
      }
    }
    if (!s.highlight) s.legend.forEach((g, i) => {
      const y = H - m.b - 10 - 16 * (s.legend.length - 1 - i);
      add(svg, "circle", { cx: m.l + w * 0.4, cy: y - 4, r: 4, fill: g.color });
      add(svg, "text", { x: m.l + w * 0.4 + 9, y, class: "tick" }, g.text);
    });
    if (s.anywhere) {  // lies over everything but the dots
      svg.classList.add("clickable");
      const all = add(svg, "rect", { x: 0, y: 0, width: W, height: H, fill: "transparent" });
      all.addEventListener("click", () => click(s.anywhere));
    }
    for (const d of s.dots) {
      const c = add(svg, "circle", { cx: X(d.x), cy: Y(d.y), r: d.r, fill: d.color, class: "dot" });
      marks.push([c, d.model]);
      const t = add(svg, "circle", { cx: X(d.x), cy: Y(d.y), r: Math.max(d.r, 7),
        fill: "transparent", class: "hit" });
      t.dataset.player = d.player;
      hover(t, d.model);
      t.addEventListener("click", () => click(d.player));
      t.addEventListener("pointerenter", () => {
        tip.textContent = d.tip; tip.hidden = false;
        const right = X(d.x) > W * 0.6;
        tip.style.left = right ? "" : X(d.x) + 14 + "px";
        tip.style.right = right ? W - X(d.x) + 14 + "px" : "";
        tip.style.top = Math.max(0, Y(d.y) - 12) + "px";
      });
      t.addEventListener("pointerleave", () => { tip.hidden = true; });
    }
    if (s.highlight) {
      const box = document.createElement("div");
      box.className = "legend";
      for (const g of s.legend) {
        const item = document.createElement("span"), key = document.createElement("i");
        key.style.background = g.color;
        item.append(key, g.text);
        hover(item, g.model);
        box.appendChild(item);
      }
      root.appendChild(box);
    }
  }
  model.on("change:spec", draw);
  draw();
  return () => model.off("change:spec", draw);
}
export default { render };
"""

_CSS = """
.elo { position: relative; font: 12px system-ui, sans-serif; }
.elo svg { display: block; overflow: visible; }
.elo text { fill: currentColor; } .elo .tick { font-size: 11px; opacity: .75; }
.elo .title { font-size: 13px; font-weight: 600; } .elo .label { font-size: 12px; }
.elo .grid { stroke: #8884; } .elo .ref { stroke: #6b6963; stroke-dasharray: 5 4; }
.elo .clickable, .elo .hit { cursor: pointer; }
.elo .hot { opacity: 1; stroke-width: 4.5px; } .elo .cold { opacity: .18; }
.elo .dot { pointer-events: none; } .elo .dot.hot { stroke: none; }
.elo .tip { position: absolute; z-index: 5; white-space: pre; pointer-events: none;
  padding: 6px 9px; border-radius: 6px; background: #fff; color: #0b0b0b;
  border: 1px solid #8886; box-shadow: 0 2px 8px #0003; }
.elo .tip[hidden] { display: none; }
.elo .legend { display: flex; flex-wrap: wrap; gap: 4px 18px; padding: 6px 0 0 58px; }
.elo .legend i { display: inline-block; width: 14px; height: 4px; margin-right: 6px;
  border-radius: 2px; vertical-align: middle; }
"""


class EloChart(anywidget.AnyWidget):
    """Draws ``spec`` and calls ``on_click(player)`` for every click on a checkpoint.
    With ``spec["highlight"]`` a click on a line gives its closest checkpoint, and
    ``spec["anywhere"]`` names the one for a click anywhere else."""

    _esm = _JS.replace("__CSS__", json.dumps(_CSS))
    spec = traitlets.Dict().tag(sync=True)
    clicked = traitlets.Dict().tag(sync=True)

    def __init__(self, spec: dict, on_click: Callable[[str], None]):
        defaults = {"title": None, "xlabel": None, "ylabel": None, "highlight": False,
                    "anywhere": None, "refs": [], "bands": [], "lines": [], "dots": [],
                    "legend": []}
        super().__init__(spec=defaults | spec)
        self._on_click = on_click

    @traitlets.observe("clicked")
    def _clicked(self, change) -> None:
        if change["new"].get("player"):
            self._on_click(change["new"]["player"])
