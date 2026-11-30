// Attention up close: one head of one block, for every token, drawn as the two
// matrix products it is, each in the classic layout where an output cell sits
// where its row of the left matrix meets its column of the top matrix.
//
//                Kᵀ  (64 × T)                            V  (T × 64)
//              ┌──────────┐                           ┌──────────┐
//   Q (T × 64) │ S = Q·Kᵀ │ ── ÷√64 · mask · softmax ──▶ P (T × T) │  O = P·V │
//              └──────────┘                           └──────────┘
//
// Point at any cell to see which row and column made it, and the dot product
// itself, laid out number by number in the strip at the bottom.

import { inksOf, signed } from "../../../ui/plates.js";

const GAMMA = 0.62;
const DIM = 1.6; // pixels per number along the head's 64
const STRIP = 92; // the dot-product strip at the bottom

function level(values, from = 0, to = values.length) {
  const sample = [];
  for (let i = from; i < to; i++) if (Number.isFinite(values[i]) && values[i] !== 0) sample.push(Math.abs(values[i]));
  if (!sample.length) return 1;
  sample.sort((a, b) => a - b);
  return sample[Math.min(sample.length - 1, Math.floor(sample.length * 0.99))] || 1;
}

const fmt = (v, digits = 2) => (v === -Infinity ? "−∞" : signed(v, digits));

export class AttentionView {
  constructor(canvas, { onHover = () => {}, onPick = () => {} } = {}) {
    this.canvas = canvas;
    this.context = canvas.getContext("2d");
    this.onHover = onHover;
    this.onPick = onPick;
    this.seq = null;
    this.hover = null;
    this.mode = "all";
    this.t = 1;
    this.position = 0;
    this.size = { w: 0, h: 0, ratio: 1 };
    this.#listen();
    new ResizeObserver(() => { if (this.#resize()) this.draw(); }).observe(canvas);
  }

  /** The height the canvas needs for T tokens at a given width. */
  static heightFor(T, width) {
    const c = AttentionView.cell(T, width);
    return Math.round(34 + Math.max(64 * DIM, T * c) + 40 + T * c + 24 + STRIP);
  }
  static cell(T, width) {
    const free = width - 28 - 96 - 2 * 64 * DIM - 12 * 2 - 120;
    return Math.max(1.5, Math.min(30, free / (2 * T)));
  }

  set(seq) {
    if (this.seq !== seq) this.hover = null;
    this.seq = seq;
    const Q = seq.stages.find((s) => s.id === "q"), K = seq.stages.find((s) => s.id === "k");
    const V = seq.stages.find((s) => s.id === "v"), P = seq.stages.find((s) => s.id === "shares");
    const O = seq.stages.find((s) => s.id === "mix");
    const T = seq.T, s = Q.n;
    const scale = 1 / Math.sqrt(s);
    const S = new Float32Array(T * T).fill(-Infinity);
    for (let i = 0; i < T; i++) for (let j = 0; j <= i; j++) {
      let dot = 0;
      for (let x = 0; x < s; x++) dot += Q.data[i * s + x] * K.data[j * s + x];
      S[i * T + j] = dot * scale;
    }
    this.m = { T, s, scale, Q: Q.data, K: K.data, V: V.data, P: P.data, O: O.data, S };
    this.levels = { Q: level(Q.data), K: level(K.data), V: level(V.data), O: level(O.data), S: level(S) };
    this.#resize();
    this.draw();
  }
  setMode(mode, t) { this.mode = mode; this.t = t; this.draw(); }

  #resize() {
    const box = this.canvas.getBoundingClientRect();
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(320, Math.round(box.width)), h = Math.max(200, Math.round(box.height));
    if (w === this.size.w && h === this.size.h && ratio === this.size.ratio) return false;
    this.size = { w, h, ratio };
    this.canvas.width = Math.round(w * ratio);
    this.canvas.height = Math.round(h * ratio);
    if (this.m) {
      // the height follows the width, so the squares stay square
      const want = AttentionView.heightFor(this.m.T, w);
      if (Math.abs(want - h) > 2) this.canvas.style.height = `${want}px`;
    }
    return true;
  }

  // ---- what each row is doing in the replay modes -----------------------------------------------------------
  /** "on", "cached" (a key or value from memory), "ghost" (not needed this step), "absent" (not yet). */
  rowState(i, kind) {
    if (this.mode === "all") return "on";
    const now = this.t - 1;
    if (i > now) return "absent";
    if (this.mode === "nocache" || i === now) return "on";
    return kind === "kv" ? "cached" : "ghost";
  }

  /** What is being pointed at, or by default the followed token's biggest share. */
  get focus() {
    if (this.hover) return this.hover;
    const { T, P } = this.m;
    const i = this.mode === "all" ? Math.min(this.position, T - 1) : this.t - 1;
    let j = 0;
    for (let k = 0; k <= i; k++) if (P[i * T + k] > P[i * T + j]) j = k;
    return { mat: "S", i, j };
  }

  #layout() {
    const { w } = this.size;
    const { T } = this.m;
    const c = AttentionView.cell(T, w);
    const dw = 64 * DIM;
    const pad = 14, labelW = 96;
    const band = Math.max(dw, T * c);
    const top = 34; // titles over the top matrices
    const rowY = top + band + 40; // the row of Q, S, P, O
    const x = { Q: pad + labelW, S: pad + labelW + dw + 12 };
    x.P = x.S + T * c + 120;
    x.O = x.P + T * c + 12;
    return {
      c, dw, pad, labelW, band, top, rowY, x,
      boxes: {
        Q: { x: x.Q, y: rowY, w: dw, h: T * c, rows: T, cols: 64 },
        K: { x: x.S, y: top + band - dw, w: T * c, h: dw, rows: 64, cols: T }, // Kᵀ: one column per key
        S: { x: x.S, y: rowY, w: T * c, h: T * c, rows: T, cols: T },
        P: { x: x.P, y: rowY, w: T * c, h: T * c, rows: T, cols: T },
        V: { x: x.O, y: top + band - T * c, w: dw, h: T * c, rows: T, cols: 64 },
        O: { x: x.O, y: rowY, w: dw, h: T * c, rows: T, cols: 64 },
      },
      stripY: rowY + T * c + 24,
    };
  }

  // ---- drawing ----------------------------------------------------------------------------------------------------
  draw() {
    const { w, h, ratio } = this.size;
    const g = this.context;
    g.setTransform(ratio, 0, 0, ratio, 0, 0);
    g.clearRect(0, 0, w, h);
    if (!this.seq) return;
    const style = getComputedStyle(this.canvas);
    const color = (name, fallback) => style.getPropertyValue(name).trim() || fallback;
    const K = this.colors = {
      well: color("--na-well", "#eee"), card: color("--anatomy-card", "#fff"), faint: color("--anatomy-faint", "#ddd"),
      lo: color("--anatomy-lo", "#bbb"), mid: color("--anatomy-mid", "#888"), text: color("--anatomy-text", "#555"),
      strong: color("--anatomy-strong", "#111"), muted: color("--anatomy-muted", "#777"),
      accent: color("--na-accent", "#ffb000"), blue: color("--anatomy-blue", "#3e63dd"), mono: color("--anatomy-mono", "monospace"),
    };
    this.inks = inksOf(this.canvas);
    const L = this.layout = this.#layout();
    const { T, s } = this.m;
    const B = L.boxes;
    const f = this.focus;

    // titles
    const head = this.seq.head;
    this.#title("Q", `${T} × ${s}`, "", B.Q.x, L.rowY - 8);
    this.#title("Kᵀ", `${s} × ${T}`, "a key per token, as columns", B.K.x, B.K.y - 8);
    this.#title(`S = Q·Kᵀ ÷ √${s}`, `${T} × ${T}`, "", B.S.x, L.rowY - 8);
    this.#title("P = softmax(S)", `${T} × ${T}`, "", B.P.x, L.rowY - 8);
    this.#title("V", `${T} × ${s}`, "", B.V.x, B.V.y - 8);
    this.#title(`O = P·V`, `${T} × ${s}`, "", B.O.x, L.rowY - 8);
    void head;

    // how to read it, in the empty corner over Q
    if (B.K.y - L.top > 80) {
      const lines = [
        ["S[i, j]", `= row i of Q · column j of Kᵀ  ÷ √${s}`],
        ["P[i, ·]", "= softmax of row i of S"],
        ["O[i, d]", "= row i of P · column d of V"],
      ];
      const x0 = L.pad, y0 = L.top + 10;
      g.textAlign = "left";
      g.textBaseline = "alphabetic";
      g.font = `600 11px ${K.mono}`;
      g.fillStyle = K.muted;
      g.fillText("how to read it", x0, y0 - 6);
      lines.forEach(([a, b], k) => {
        g.font = `600 11.5px ${K.mono}`;
        g.fillStyle = K.accent;
        g.fillText(a, x0, y0 + 14 + k * 18);
        g.font = `11.5px ${K.mono}`;
        g.fillStyle = K.text;
        g.fillText(b, x0 + 62, y0 + 14 + k * 18);
      });
    }

    // token labels down the left, numbers over the key columns
    g.font = `${Math.min(12, Math.max(9, L.c * 0.5))}px ${K.mono}`;
    g.textBaseline = "middle";
    const every = Math.max(1, Math.ceil(11 / L.c));
    for (let i = 0; i < T; i++) {
      if (i % every && i !== f.i) continue;
      g.textAlign = "right";
      g.fillStyle = i === f.i ? K.accent : this.rowState(i, "q") === "absent" ? K.lo : K.text;
      const piece = String(this.seq.pieces[i] ?? "").replace(/^ /, "·").replace(/\n/g, "↵");
      g.fillText(`${i + 1} ${piece.length > 9 ? `${piece.slice(0, 8)}…` : piece}`, B.Q.x - 8, L.rowY + (i + 0.5) * L.c);
    }

    this.#heat(this.m.Q, T, s, this.levels.Q, B.Q, false);
    this.#heat(this.m.K, T, s, this.levels.K, B.K, true);
    this.#heat(this.m.V, T, s, this.levels.V, B.V, false);
    this.#heat(this.m.O, T, s, this.levels.O, B.O, false);
    this.#grid(this.m.S, B.S, this.levels.S, false);
    this.#grid(this.m.P, B.P, 1, true);

    // the replay modes: which rows exist, which come from the cache
    this.#states(B);

    // operators between the blocks
    g.font = `600 13px ${K.mono}`;
    g.fillStyle = K.muted;
    g.textAlign = "center";
    g.textBaseline = "middle";
    const midY = L.rowY + (T * L.c) / 2;
    const arrowX0 = B.S.x + B.S.w + 8, arrowX1 = B.P.x - 8;
    g.strokeStyle = K.accent;
    g.lineWidth = 1.5;
    g.beginPath();
    g.moveTo(arrowX0, midY); g.lineTo(arrowX1, midY);
    g.lineTo(arrowX1 - 6, midY - 4); g.moveTo(arrowX1, midY); g.lineTo(arrowX1 - 6, midY + 4);
    g.stroke();
    g.font = `10px ${K.mono}`;
    g.fillStyle = K.text;
    g.fillText("mask the future,", (arrowX0 + arrowX1) / 2, midY - 22);
    g.fillText("softmax each row", (arrowX0 + arrowX1) / 2, midY - 10);
    g.fillText("(rows add to 1)", (arrowX0 + arrowX1) / 2, midY + 14);

    // what made the focused cell: its row on the left, its column on top
    this.#focus(B, f);
    this.#strip(L, f);
  }

  #title(name, shape, note, x, y) {
    const g = this.context, K = this.colors;
    g.textAlign = "left";
    g.textBaseline = "alphabetic";
    g.font = `600 11px ${K.mono}`;
    g.fillStyle = K.strong;
    g.fillText(name, x, y);
    const wName = g.measureText(name).width;
    g.font = `10px ${K.mono}`;
    g.fillStyle = K.accent;
    g.fillText(shape, x + wName + 8, y);
    if (note) {
      g.fillStyle = K.muted;
      g.fillText(note, x + wName + 8 + g.measureText(shape).width + 8, y);
    }
  }

  #heat(data, rows, cols, lv, box, transpose) {
    const g = this.context;
    const tile = document.createElement("canvas");
    tile.width = transpose ? rows : cols;
    tile.height = transpose ? cols : rows;
    const t = tile.getContext("2d");
    const image = t.createImageData(tile.width, tile.height);
    for (let r = 0; r < rows; r++) for (let k = 0; k < cols; k++) {
      const v = data[r * cols + k];
      if (!v) continue;
      const ink = v < 0 ? this.inks.red : this.inks.ink;
      const o = transpose ? (k * rows + r) * 4 : (r * cols + k) * 4;
      image.data.set([ink[0], ink[1], ink[2], Math.round(255 * Math.pow(Math.min(1, Math.abs(v) / lv), GAMMA))], o);
    }
    t.putImageData(image, 0, 0);
    g.fillStyle = this.colors.card;
    g.fillRect(box.x, box.y, box.w, box.h);
    g.imageSmoothingEnabled = false;
    g.drawImage(tile, box.x, box.y, box.w, box.h);
    g.strokeStyle = this.colors.lo;
    g.lineWidth = 1;
    g.strokeRect(box.x + 0.5, box.y + 0.5, box.w - 1, box.h - 1);
  }

  #grid(data, box, lv, isShare) {
    const g = this.context, K = this.colors, T = this.m.T, c = box.w / T;
    g.fillStyle = K.card;
    g.fillRect(box.x, box.y, box.w, box.h);
    for (let i = 0; i < T; i++) for (let j = 0; j < T; j++) {
      const v = data[i * T + j];
      const x = box.x + j * c, y = box.y + i * c;
      if (j > i) { // the mask: a later token, never seen
        g.save();
        g.beginPath();
        g.rect(x, y, c, c);
        g.clip();
        g.strokeStyle = K.lo;
        g.globalAlpha = 0.55;
        g.lineWidth = 1;
        g.beginPath();
        for (let k = -c; k < c; k += 5) { g.moveTo(x + k, y + c); g.lineTo(x + k + c, y); }
        g.stroke();
        g.restore();
        continue;
      }
      const a = Math.pow(Math.min(1, Math.abs(v) / lv), isShare ? 0.5 : GAMMA);
      const ink = v < 0 ? this.inks.red : this.inks.ink;
      g.fillStyle = `rgba(${ink[0]},${ink[1]},${ink[2]},${a.toFixed(3)})`;
      g.fillRect(x, y, c, c);
      if (c >= 22) {
        g.font = `${Math.min(10.5, c * 0.36)}px ${K.mono}`;
        g.textAlign = "center";
        g.textBaseline = "middle";
        g.fillStyle = a > 0.55 ? K.card : K.strong;
        g.fillText(isShare ? `${Math.round(v * 100)}` : (Math.abs(v) >= 9.95 ? v.toFixed(0) : v.toFixed(1)).replace("-", "−"), x + c / 2, y + c / 2 + 0.5);
      }
    }
    if (c >= 5) {
      g.strokeStyle = K.well;
      g.lineWidth = 1;
      g.beginPath();
      for (let k = 1; k < T; k++) {
        g.moveTo(Math.round(box.x + k * c) + 0.5, box.y); g.lineTo(Math.round(box.x + k * c) + 0.5, box.y + box.h);
        g.moveTo(box.x, Math.round(box.y + k * c) + 0.5); g.lineTo(box.x + box.w, Math.round(box.y + k * c) + 0.5);
      }
      g.stroke();
    }
    g.strokeStyle = K.lo;
    g.strokeRect(box.x + 0.5, box.y + 0.5, box.w - 1, box.h - 1);
    if (isShare && c >= 22) {
      const g2 = this.context;
      g2.font = `9.5px ${K.mono}`;
      g2.fillStyle = K.muted;
      g2.textAlign = "right";
      g2.textBaseline = "alphabetic";
      g2.fillText("shares in %", box.x + box.w, box.y + box.h + 13);
    }
  }

  #states(B) {
    if (this.mode === "all") return;
    const g = this.context, K = this.colors, { T } = this.m, c = this.layout.c;
    const paintRows = (box, kind, transpose = false) => {
      for (let i = 0; i < T; i++) {
        const st = this.rowState(i, kind);
        if (st === "on") continue;
        const rect = transpose
          ? { x: box.x + i * c, y: box.y, w: c, h: box.h }
          : { x: box.x, y: box.y + i * c, w: box.w, h: c };
        if (st === "absent") { g.fillStyle = K.card; g.globalAlpha = 1; }
        else if (st === "ghost") { g.fillStyle = K.card; g.globalAlpha = 0.78; }
        else { g.fillStyle = K.blue; g.globalAlpha = 0.3; }
        g.fillRect(rect.x, rect.y, rect.w, rect.h);
        g.globalAlpha = 1;
      }
    };
    paintRows(B.Q, "q");
    paintRows(B.K, "kv", true);
    paintRows(B.V, "kv");
    paintRows(B.S, "q");
    paintRows(B.P, "q");
    paintRows(B.O, "q");
    // keys of tokens not yet written are columns too
    for (const box of [B.S, B.P]) for (let j = this.t; j < T; j++) {
      g.fillStyle = K.card;
      g.fillRect(box.x + j * c, box.y, c, box.h);
    }
  }

  /** Outline the cell pointed at, and the row and column whose dot product it is. */
  #focus(B, f) {
    const g = this.context, K = this.colors, c = this.layout.c, { T } = this.m;
    const line = (x, y, w, h, colour = K.accent, width = 2) => { g.strokeStyle = colour; g.lineWidth = width; g.strokeRect(x - 0.5, y - 0.5, Math.max(2, w) + 1, Math.max(2, h) + 1); };
    const rowOf = (box, i) => [box.x, box.y + i * c, box.w, c];
    const colOf = (box, j, width) => [box.x + j * width, box.y, width, box.h];
    const cellOf = (box, i, j, cw) => [box.x + j * cw, box.y + i * c, cw, c];
    const link = (a, b) => { // a dashed guide from an operand to the cell it feeds
      g.save();
      g.setLineDash([3, 3]);
      g.strokeStyle = K.accent;
      g.globalAlpha = 0.7;
      g.lineWidth = 1;
      g.beginPath();
      g.moveTo(a[0], a[1]); g.lineTo(b[0], b[1]);
      g.stroke();
      g.restore();
    };
    if (f.mat === "S" || f.mat === "P") {
      const cell = cellOf(B.S, f.i, f.j, c);
      line(...rowOf(B.Q, f.i));
      line(...colOf(B.K, f.j, c));
      link([B.Q.x + B.Q.w, B.Q.y + (f.i + 0.5) * c], [cell[0], cell[1] + c / 2]);
      link([B.K.x + (f.j + 0.5) * c, B.K.y + B.K.h], [cell[0] + c / 2, cell[1]]);
      line(...cell, K.strong, 2.5);
      if (f.mat === "P") { line(...rowOf(B.S, f.i), K.accent, 1.5); line(...cellOf(B.P, f.i, f.j, c), K.strong, 2.5); }
      else line(...cellOf(B.P, f.i, f.j, c), K.accent, 1.5);
    } else if (f.mat === "O") {
      const dw = B.O.w / 64;
      const cell = cellOf(B.O, f.i, f.j, dw);
      line(...rowOf(B.P, f.i));
      line(...colOf(B.V, f.j, dw));
      link([B.P.x + B.P.w, B.P.y + (f.i + 0.5) * c], [cell[0], cell[1] + c / 2]);
      link([B.V.x + (f.j + 0.5) * dw, B.V.y + B.V.h], [cell[0] + dw / 2, cell[1]]);
      line(...cell, K.strong, 2.5);
    } else if (f.mat === "Q" || f.mat === "V") {
      const box = f.mat === "Q" ? B.Q : B.V;
      line(...rowOf(box, f.i));
    } else if (f.mat === "K") {
      line(...colOf(B.K, f.j, c));
    }
    void T;
  }

  /** The dot product behind the focused cell, one product per number. */
  #strip(L, f) {
    const g = this.context, K = this.colors, { T, s, Q, K: Km, V, P, S, scale } = this.m;
    const { w } = this.size;
    const y0 = L.stripY;
    g.fillStyle = K.well;
    g.fillRect(L.pad, y0, w - 2 * L.pad, STRIP - 6);
    let a = null, b = null, n = 0, aName = "", bName = "", result = "";
    const who = (i) => `“${String(this.seq.pieces[i] ?? "").replace(/^ /, "·").replace(/\n/g, "↵")}”`;
    if ((f.mat === "S" || f.mat === "P") && f.j <= f.i) {
      n = s;
      a = Q.subarray(f.i * s, (f.i + 1) * s);
      b = Km.subarray(f.j * s, (f.j + 1) * s);
      aName = `q of ${who(f.i)}`;
      bName = `k of ${who(f.j)}`;
      let dot = 0;
      for (let x = 0; x < s; x++) dot += a[x] * b[x];
      result = `Σ = ${fmt(dot, 3)}   ÷ √${s} = ${fmt(S[f.i * T + f.j], 3)}   → softmax over row ${f.i + 1} → ${(P[f.i * T + f.j] * 100).toFixed(1)}%`;
    } else if (f.mat === "O") {
      n = f.i + 1;
      a = P.subarray(f.i * T, f.i * T + n);
      b = new Float32Array(n);
      for (let j = 0; j < n; j++) b[j] = V[j * s + f.j];
      aName = `shares of ${who(f.i)}`;
      bName = `number ${f.j} of each value`;
      let dot = 0;
      for (let j = 0; j < n; j++) dot += a[j] * b[j];
      result = `Σ = ${fmt(dot, 4)}  = head out, ${who(f.i)}, number ${f.j}`;
    }
    g.textAlign = "left";
    g.textBaseline = "alphabetic";
    if (!a) {
      g.font = `11px ${K.mono}`;
      g.fillStyle = K.muted;
      g.fillText("Point at a cell of S, P or O to see the dot product that made it.", L.pad + 10, y0 + 22);
      return;
    }
    const labelW = 190;
    const cw = Math.min(14, (w - 2 * L.pad - labelW - 20) / n);
    const x0 = L.pad + labelW;
    const rows = [[aName, a], [bName, b], ["products", Float32Array.from(a, (v, k) => v * b[k])]];
    rows.forEach(([name, values], r) => {
      const y = y0 + 8 + r * 17;
      g.font = `10px ${K.mono}`;
      g.fillStyle = r === 2 ? K.accent : K.text;
      g.fillText(name.length > 28 ? `${name.slice(0, 27)}…` : name, L.pad + 10, y + 10);
      const lv = level(values);
      for (let k = 0; k < values.length; k++) {
        const v = values[k];
        const ink = v < 0 ? this.inks.red : this.inks.ink;
        g.fillStyle = `rgba(${ink[0]},${ink[1]},${ink[2]},${Math.pow(Math.min(1, Math.abs(v) / lv), GAMMA).toFixed(3)})`;
        g.fillRect(x0 + k * cw, y, Math.max(1, cw - 1), 13);
      }
    });
    g.font = `600 11px ${K.mono}`;
    g.fillStyle = K.strong;
    g.fillText(result, L.pad + 10, y0 + 8 + 3 * 17 + 13);
  }

  // ---- pointer --------------------------------------------------------------------------------------------------
  #hit(x, y) {
    const L = this.layout;
    if (!L) return null;
    const c = L.c;
    for (const [mat, box] of Object.entries(L.boxes)) {
      if (x < box.x || x >= box.x + box.w || y < box.y || y >= box.y + box.h) continue;
      const fx = (x - box.x) / box.w, fy = (y - box.y) / box.h;
      if (mat === "K") return { mat, i: -1, j: Math.min(this.m.T - 1, Math.floor((x - box.x) / c)), d: Math.min(63, Math.floor(fy * 64)) };
      const i = Math.min(this.m.T - 1, Math.floor((y - box.y) / c));
      if (mat === "S" || mat === "P") return { mat, i, j: Math.min(this.m.T - 1, Math.floor((x - box.x) / c)) };
      if (mat === "V") return { mat, i, j: Math.min(63, Math.floor(fx * 64)) };
      return { mat, i, j: Math.min(63, Math.floor(fx * 64)) };
    }
    return null;
  }

  describe(hit) {
    if (!hit) return "";
    const { T, s, Q, K, V, O, S, P } = this.m;
    const who = (i) => `token ${i + 1} “${String(this.seq.pieces[i] ?? "").replace(/^ /, "·").replace(/\n/g, "↵")}”`;
    switch (hit.mat) {
      case "Q": return `Q, ${who(hit.i)}, number ${hit.j}: ${signed(Q[hit.i * s + hit.j], 4)}. This row is what ${who(hit.i)} is looking for.`;
      case "K": return `Kᵀ, column ${hit.j + 1} is the key of ${who(hit.j)}; number ${hit.d}: ${signed(K[hit.j * s + hit.d], 4)}. Every later token's query is multiplied by this column.`;
      case "V": return `V, ${who(hit.i)}, number ${hit.j}: ${signed(V[hit.i * s + hit.j], 4)}. What ${who(hit.i)} hands over to the tokens that attend to it.`;
      case "S": return hit.j > hit.i ? `${who(hit.j)} comes after ${who(hit.i)}: masked, it is never looked at.` : `S: row ${hit.i + 1} of Q · column ${hit.j + 1} of Kᵀ, ÷ √${s} = ${signed(S[hit.i * T + hit.j], 4)}. Click to open this dot product on the bench.`;
      case "P": return hit.j > hit.i ? "Masked: a share of 0." : `P: ${who(hit.i)} gives ${(P[hit.i * T + hit.j] * 100).toFixed(1)}% of its attention to ${who(hit.j)}: exp of its score over the sum of exps across row ${hit.i + 1}.`;
      case "O": return `O: row ${hit.i + 1} of P · column ${hit.j} of V = ${signed(O[hit.i * s + hit.j], 4)}, the shares of ${who(hit.i)} times number ${hit.j} of each value.`;
      default: return "";
    }
  }

  #listen() {
    const canvas = this.canvas;
    const local = (event) => { const box = canvas.getBoundingClientRect(); return [event.clientX - box.left, event.clientY - box.top]; };
    canvas.addEventListener("pointermove", (event) => {
      if (!this.seq) return;
      const hit = this.#hit(...local(event));
      this.hover = hit && hit.mat !== "K" ? hit : hit ? { ...hit, i: this.focus.i } : null;
      this.onHover(this.describe(hit));
      this.draw();
    });
    canvas.addEventListener("pointerleave", () => { this.hover = null; this.onHover(""); this.draw(); });
    canvas.addEventListener("click", (event) => {
      const hit = this.#hit(...local(event));
      if (hit && (hit.mat === "S" || hit.mat === "P") && hit.j <= hit.i) this.onPick({ row: hit.i, col: hit.j, step: "scores" });
      else if (hit && hit.mat === "O") this.onPick({ row: hit.i, col: hit.j, step: "mix" });
    });
  }
}
