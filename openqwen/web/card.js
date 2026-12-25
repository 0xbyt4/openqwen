// An oddity as a card: on the shelf, and as a picture that can be shown to a friend.

import { colour, h, sharp } from "./dom.js";
import { drawGlass } from "./glass.js";
import { OffSet } from "./off.js";
import { what } from "./turn.js";

/** What a card needs to draw the model without the model: its rows, in short. */
export const shapeOf = (tree) => ({
  norms: tree.norms,
  layers: tree.layers.map(({ n, attention, heads, mlp, neurons, sharedNeurons, experts, shared, ple, norms }) => ({ n, attention, heads, mlp, neurons, sharedNeurons, experts, shared, ple, norms })),
});

/** The model as a small map: one line for each layer, attention left, feed-forward right, holes where something is out. */
export function map(pen, shape, off, x, y, width, height, ink) {
  const set = OffSet.from(shape, off), drunk = [...set.bends.values()].filter((b) => b.kind === "layer"), step = height / shape.layers.length, high = Math.max(1, step * 0.72);
  const left = width * 0.24, gap = width * 0.04, right = width - left - gap;
  shape.layers.forEach((l, i) => {
    const mine = set.layers[i], top = y + i * step, all = mine.flags.has("layer"), shift = all ? width * 0.05 : 0;
    const put = (from, wide, part, base) => {
      pen.fillStyle = part >= 1 ? ink.off : base;
      pen.globalAlpha = part >= 1 && all ? 0.55 : 1;
      pen.fillRect(from, top, wide, high);
      if (part > 0 && part < 1) { pen.fillStyle = ink.off; pen.fillRect(from, top, wide, high * Math.max(0.35, part)); }
      pen.globalAlpha = 1;
    };
    const bends = (kind) => Boolean(set.bentAt({ kind, layers: [l.n, l.n] }));
    const whole = drunk.some((b) => b.layers[0] <= l.n && l.n <= b.layers[1]) ? 0.5 : 0; // the whole layer is changed, but it is there
    const cells = 16, some = (range, count, k) => range.overlap((k * count) / cells, ((k + 1) * count) / cells - 1) / (count / cells);
    for (let k = 0; k < cells; k++) {
      const w = left / cells, wide = right / cells;
      put(x + shift + k * w, w * 0.8, all || mine.flags.has("attn") || bends("attn") ? 1 : Math.max(whole, some(mine.heads, l.heads, k)), ink.attn);
      let part = all || mine.flags.has("mlp") || bends("mlp") ? 1 : l.mlp === "dense" ? some(mine.neurons, l.neurons, k) : some(mine.experts, l.experts, k);
      if (part < 1 && l.mlp === "experts") {
        const size = l.experts / cells;
        for (const [e, r] of mine.expertNeurons) if (Math.floor(e / size) === k) part = Math.max(part, 0.01 + (0.9 * r.size) / l.neurons);
      } else if (part > 0 && part < 1) part = Math.max(0.01, part);
      part = Math.max(whole, part);
      put(x + shift + left + gap + k * wide, wide * 0.86, part, ink.mlp);
    }
  });
}

const inks = () => Object.fromEntries(["attn", "mlp", "off", "ink", "muted", "panel", "paper", "line", "off-soft"].map((n) => [n, colour(n)]));

export function smallMap(value) {
  const canvas = h("canvas.map", { role: "img", "aria-label": `What was out: ${value.off.slice(0, 12).join(", ")}` });
  const draw = () => {
    if (!canvas.isConnected) return;
    const w = canvas.clientWidth, high = 132;
    map(sharp(canvas, w, high), value.shape, value.off, 0, 0, w * 0.95, high, inks());
  };
  requestAnimationFrame(draw);
  return canvas;
}

/** Break a text into lines that fit. The last line that is allowed ends with three dots when something is left. */
export function wrap(pen, text, width, most) {
  const lines = [];
  for (const paragraph of text.trim().split("\n")) {
    let line = "";
    for (let word of paragraph.trimStart().split(/(?<=\s)/)) {
      while (pen.measureText(word).width > width) { // a word longer than a line, or a script without spaces
        let n = word.length;
        while (n > 1 && pen.measureText(line + word.slice(0, n)).width > width) n--;
        lines.push(line + word.slice(0, n));
        line = "";
        word = word.slice(n);
      }
      if (line && pen.measureText(line + word.trimEnd()).width > width) { lines.push(line); line = ""; }
      line += word;
    }
    lines.push(line);
  }
  if (lines.length <= most) return lines;
  let end = lines[most - 1].trimEnd();
  while (end && pen.measureText(`${end} …`).width > width) end = end.slice(0, -1);
  return [...lines.slice(0, most - 1), `${end} …`];
}

/** Pieces of a text for its lines: which letters were said under a switch with a time. `lines` come from wrap, in order. */
export function pieces(text, lines, marks) {
  let from = 0;
  return lines.map((line) => {
    const bare = line.endsWith(" …") && !text.includes(line) ? line.slice(0, -2) : line, at = text.indexOf(bare, from), found = [];
    if (at < 0) return [[line, false]];
    from = at + bare.length;
    const under = (k) => marks.some(([a, b]) => a <= k && k < b);
    for (let k = 0, begin = 0; k < line.length; k++) {
      const now = k < bare.length && under(at + k), next = k + 1 < bare.length && under(at + k + 1);
      if (k + 1 === line.length || now !== next) { found.push([line.slice(begin, k + 1), now]); begin = k + 1; }
    }
    return found;
  });
}

/** The picture: 1200 by 750. */
export async function picture(name, value) {
  const W = 1200, H = 750, M = 56, canvas = document.createElement("canvas"), ink = inks();
  canvas.width = W * 2;
  canvas.height = H * 2;
  const pen = canvas.getContext("2d");
  pen.scale(2, 2);
  pen.fillStyle = ink.panel;
  pen.fillRect(0, 0, W, H);
  const mapWide = 250, wide = W - 3 * M - mapWide, half = value.normal ? (wide - 32) / 2 : wide;
  const say = (text, x, y, font, fill, width, high, most, marks = []) => {
    pen.font = font;
    const lines = wrap(pen, text, width, most);
    pieces(text, lines, marks).forEach((line, i) => {
      let left = x;
      for (const [part, under] of line) {
        const wide = pen.measureText(part).width;
        if (under) { pen.fillStyle = ink["off-soft"]; pen.fillRect(left, y + i * high - high * 0.12, wide, high); }
        pen.fillStyle = under ? ink.off : fill;
        pen.fillText(part, left, y + i * high);
        left += wide;
      }
    });
    return y + lines.length * high;
  };
  const plate = '"DIN Alternate", "Avenir Next Condensed", sans-serif', text = '"Avenir Next", system-ui, sans-serif';
  pen.textBaseline = "top";
  let y = say(name, M, M - 6, `700 40px ${plate}`, ink.ink, wide - 60, 46, 2) + 14;
  y = say(value.question, M, y, `500 21px ${text}`, ink.muted, wide, 28, 2) + 22;
  pen.fillStyle = ink.line;
  pen.fillRect(M, y, wide, 1);
  y += 20;
  // the largest letters with which both answers fit; when none do, the smallest, and the text is cut
  const room = H - M - 40 - y - 30, both = [value.normal, value.changed].filter(Boolean);
  const big = [30, 26, 22, 19].find((s) => {
    pen.font = `400 ${s}px ${text}`;
    return both.every((t) => wrap(pen, t, half, 99).length * s * 1.42 <= room);
  }) ?? 19;
  const high = big * 1.42, most = Math.floor(room / high), font = `400 ${big}px ${text}`;
  if (value.normal) {
    say("NORMAL", M, y, `700 14px ${plate}`, ink.muted, half, 20, 1);
    say(value.normal || "(nothing)", M, y + 28, font, ink.ink, half, high, most);
  }
  const x = value.normal ? M + half + 32 : M;
  say(what(value) ? "CHANGED" : "NOTHING OUT", x, y, `700 14px ${plate}`, ink.off, half, 20, 1);
  say(value.changed || "(nothing)", x, y + 28, font, ink.ink, half, high, most, value.marks);
  const mx = W - M - mapWide;
  const drink = OffSet.from(value.shape, value.off).drink;
  if (drink) drawGlass(pen, mx - 72, M, 44, 60, Math.min(1, drink.noise / 0.3), { off: ink.off, line: ink.off });
  map(pen, value.shape, value.off, mx, M, mapWide * 0.95, H - 2 * M - 92, ink);
  say(what(value) || "Nothing was out.", mx, H - M - 74, `400 13px ui-monospace, Menlo, monospace`, ink.off, mapWide, 18, 4);
  pen.font = `400 14px ${text}`;
  pen.fillStyle = ink.muted;
  pen.fillText(`openqwen · ${value.model}`, M, H - M - 4);
  return new Promise((done) => canvas.toBlob(done, "image/png"));
}
