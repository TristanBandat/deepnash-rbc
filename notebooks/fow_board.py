"""Clickable Fog of War board for notebooks, on top of ``deepnash_rbc.fow.session``."""

from __future__ import annotations

import json

import anywidget
import chess
import chess.svg
import traitlets

from deepnash_rbc.fow.session import FowSession

_PIECES = {
    s: f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 45 45">'
       f"{chess.svg.PIECES[s]}</svg>"
    for s in "PNBRQKpnbrqk"
}

_JS = r"""
const REASONS = {king_capture: "king captured", no_moves: "no moves left",
  repetition: "repetition", move_limit: "50 moves without progress",
  turn_limit: "turn limit", resignation: "resignation"};

function render({ model, el }) {
  const root = document.createElement("div");
  root.className = "fow";
  // Not through anywidget's _css: marimo loses that when it draws the widget again.
  const style = document.createElement("style");
  style.textContent = __CSS__;
  el.replaceChildren(style, root);
  let from = null, promo = null, busy = false, ply = null, view = null;
  let sent = 0;

  const send = (action) => {
    busy = true; from = promo = null;
    model.set("action", { ...action, id: `${Date.now()}-${sent++}` });
    model.save_changes();
    draw();
  };
  const button = (text, label, onclick, disabled = false) => {
    const b = document.createElement("button");
    b.textContent = text; b.title = label; b.setAttribute("aria-label", label);
    b.disabled = disabled; b.onclick = onclick;
    return b;
  };

  function click(sq, s) {
    if (busy || s.over) return;
    const hits = from ? s.moves.filter((m) => m.startsWith(from + sq)) : [];
    if (hits.length > 1) { promo = hits; draw(); return; }
    if (hits.length === 1) { send({ type: "move", uci: hits[0] }); return; }
    promo = null;
    from = from !== sq && s.moves.some((m) => m.startsWith(sq)) ? sq : null;
    draw();
  }

  function draw() {
    const s = model.get("state"), svg = model.get("svgs");
    root.replaceChildren();
    let pos = s, seen = null;
    if (s.over) {
      if (ply === null) ply = s.frames.length - 1;
      if (view === null) view = "all";
      pos = s.frames[ply];
      seen = view === "all" ? null : new Set(pos[view]);
    } else {
      ply = view = null;
      seen = new Set(s.visible);
    }

    const status = document.createElement("div");
    status.className = "status"; status.setAttribute("role", "status");
    if (s.over) {
      const who = s.winner === null ? "Draw" : s.winner === s.human ? "You won" : "You lost";
      status.textContent = `${who} (${REASONS[s.reason] || s.reason})`;
    } else if (busy) {
      status.textContent = "The model is moving...";
    } else {
      status.textContent = `Your move (${s.human})` + (s.lost ? `. You lost a piece on ${s.lost}` : "");
    }
    root.appendChild(status);

    const board = document.createElement("div");
    board.className = "board";
    const flip = s.human === "black";
    const last = pos.last ? [pos.last.slice(0, 2), pos.last.slice(2, 4)] : [];
    const targets = from ? s.moves.filter((m) => m.startsWith(from)).map((m) => m.slice(2, 4)) : [];
    for (let i = 0; i < 64; i++) {
      const col = i % 8, row = Math.floor(i / 8);
      const f = flip ? 7 - col : col, r = flip ? row : 7 - row;
      const sq = "abcdefgh"[f] + (r + 1);
      const d = document.createElement("div");
      const fog = seen && !seen.has(sq);
      d.className = "sq " + ((f + r) % 2 ? "light" : "dark");
      if (fog) d.classList.add("fog");
      if (last.includes(sq)) d.classList.add("last");
      if (!s.over && s.lost === sq) d.classList.add("lost");
      if (sq === from) d.classList.add("from");
      if (targets.includes(sq)) d.classList.add("target");
      d.dataset.square = sq;
      if (pos.pieces[sq]) d.innerHTML = svg[pos.pieces[sq]];
      if (col === 0) d.insertAdjacentHTML("beforeend", `<span class="rank">${r + 1}</span>`);
      if (row === 7) d.insertAdjacentHTML("beforeend", `<span class="file">${"abcdefgh"[f]}</span>`);
      d.onclick = () => click(sq, s);
      board.appendChild(d);
    }
    root.appendChild(board);

    const bar = document.createElement("div");
    bar.className = "bar";
    if (promo) {
      bar.append("Promote to");
      for (const m of promo) {
        const p = s.human === "white" ? m[4].toUpperCase() : m[4];
        const b = button("", "promote to " + m[4], () => send({ type: "move", uci: m }));
        b.innerHTML = svg[p]; b.className = "piece";
        bar.appendChild(b);
      }
    } else if (s.over) {
      const n = s.frames.length - 1;
      const go = (p) => () => { ply = p; draw(); };
      bar.append(
        button("⏮", "first position", go(0), ply === 0),
        button("◀", "one move back", go(ply - 1), ply === 0),
        `${ply} / ${n}`,
        button("▶", "one move forward", go(ply + 1), ply === n),
        button("⏭", "last position", go(n), ply === n));
      const sel = document.createElement("select");
      sel.setAttribute("aria-label", "point of view");
      for (const [v, t] of [["all", "whole board"], ["white", "what White saw"], ["black", "what Black saw"]])
        sel.add(new Option(t, v, false, v === view));
      sel.onchange = () => { view = sel.value; draw(); };
      bar.appendChild(sel);
    } else {
      bar.appendChild(button("Resign", "resign", () => send({ type: "resign" }), busy));
    }
    root.appendChild(bar);
    const err = model.get("error");
    if (err) {
      const e = document.createElement("div");
      e.className = "error"; e.textContent = err;
      root.appendChild(e);
    }
  }

  const update = () => { busy = false; draw(); };
  model.on("change:state", update);
  model.on("change:error", update);
  draw();
  return () => { model.off("change:state", update); model.off("change:error", update); };
}
export default { render };
"""

_CSS = """
.fow { width: min(100%, 480px); font: 14px system-ui, sans-serif; }
.fow .status { font-weight: 600; margin-bottom: 8px; }
.fow .board { display: grid; grid-template-columns: repeat(8, 1fr); user-select: none; }
.fow .sq { position: relative; aspect-ratio: 1; min-width: 0; cursor: pointer; }
.fow .sq svg { position: absolute; inset: 0; width: 100%; height: 100%; }
.fow .light { background: #f0ddb8; } .fow .dark { background: #b98a62; }
.fow .last { box-shadow: inset 0 0 0 3px #d9a400; }
.fow .lost { box-shadow: inset 0 0 0 3px #d03b3b; }
.fow .from { box-shadow: inset 0 0 0 4px #257de0; }
.fow .fog::before { content: ""; position: absolute; inset: 0; background: rgba(35, 38, 46, .72); }
.fow .fog svg { opacity: .3; }
.fow .target::after { content: ""; position: absolute; inset: 36%; border-radius: 50%;
  background: #257de0; opacity: .85; }
.fow .rank, .fow .file { position: absolute; font-size: 10px; color: #222; pointer-events: none; }
.fow .fog .rank, .fow .fog .file { color: #ddd; }
.fow .rank { top: 1px; left: 3px; } .fow .file { bottom: 0; right: 3px; }
.fow .bar { display: flex; align-items: center; gap: 8px; margin-top: 8px; min-height: 36px; }
.fow button, .fow select { padding: 4px 10px; border: 1px solid #8886; border-radius: 6px;
  background: transparent; color: inherit; cursor: pointer; }
.fow button:disabled { opacity: .4; cursor: default; }
.fow button.piece { padding: 0; width: 36px; height: 36px; }
.fow .error { color: #d03b3b; margin-top: 6px; }
"""


class FowBoard(anywidget.AnyWidget):
    """Plays one :class:`FowSession`; the browser only ever gets ``session.state()``."""

    _esm = _JS.replace("__CSS__", json.dumps(_CSS))
    state = traitlets.Dict().tag(sync=True)
    action = traitlets.Dict().tag(sync=True)
    error = traitlets.Unicode("").tag(sync=True)
    svgs = traitlets.Dict(_PIECES).tag(sync=True)

    def __init__(self, session: FowSession):
        self._session = session
        super().__init__(state=session.state())

    @traitlets.observe("action")
    def _on_action(self, change) -> None:
        action = change["new"]
        self.error = ""
        try:
            if action.get("type") == "move":
                self._session.move(action["uci"])
            elif action.get("type") == "resign":
                self._session.resign()
        except Exception as e:  # shown on the board: a callback's error is easy to miss
            self.error = f"{type(e).__name__}: {e}"
        self.state = self._session.state()
