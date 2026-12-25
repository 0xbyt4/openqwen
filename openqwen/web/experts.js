// The map of the experts: one small square for each, two lines for a layer. It lights up while an answer is written.

import { format, parse } from "./address.js";
import { $, call, colour, fill, h, sharp } from "./dom.js";

const n0 = (n) => n.toLocaleString("en");
const share = (x) => (x === 0 ? "none" : x < 0.01 ? "under 1%" : `${Math.round(x * 100)}%`);
const percent = (p) => `${Math.round(p * 100)}%`;
const SHADES = 7, FULL = 0.25; // a square is darkest when every fourth word called it: the usual share is one in 32
const ANSWER = "answer"; // the view of the answer that is being written; the other views are "all" and the groups
const LEAST_PANEL = 176;

/** Which shade a share of the words has: 0 for never, then 1 to SHADES. */
export const shade = (calls, words) => (!calls || !words ? 0 : Math.max(1, Math.min(SHADES, Math.ceil(Math.sqrt(calls / words / FULL) * SHADES))));

/** Where an arrow key leads, in a map of `layers` with `count` squares each on two lines. `at` is [layer, place]. */
export function step([layer, place], key, layers, count) {
  const line = Math.ceil(count / 2), all = layer * count + place;
  if (key === "ArrowLeft" || key === "ArrowRight") {
    const to = Math.max(0, Math.min(layers * count - 1, all + (key === "ArrowRight" ? 1 : -1)));
    return [Math.floor(to / count), to % count];
  }
  if (key === "Home") return [layer, 0];
  if (key === "End") return [layer, count - 1];
  if (key === "PageUp") return [Math.max(0, layer - 5), place];
  if (key === "PageDown") return [Math.min(layers - 1, layer + 5), place];
  if (key === "ArrowDown") return place + line < count ? [layer, place + line] : layer + 1 < layers ? [layer + 1, place % line] : [layer, place];
  if (key === "ArrowUp") return place >= line ? [layer, place - line] : layer > 0 ? [layer - 1, Math.min(count - 1, place + line)] : [layer, place];
  return null;
}

export class Experts {
  /** hooks: off(), folder(), toggle(part, out), pull(addresses), go(address), ready(), work(path, body, onEvent), opened(), closed() */
  constructor(box, hooks) {
    Object.assign(this, { box, hooks, view: "all", map: null, faces: new Map(), at: [0, 0], pinned: null, hover: null, lit: null });
    this.canvas = h("canvas.map-field", { tabIndex: 0, role: "application", "aria-label": "Map of the experts. Arrow keys walk, Enter holds one, Space pulls it out or puts it back." });
    const c = this.canvas;
    c.addEventListener("pointermove", (e) => this.#move(this.#under(e)));
    c.addEventListener("pointerleave", () => this.#move(null));
    c.addEventListener("click", (e) => { const k = this.#under(e); if (k) { this.at = k; this.#pin(k); } });
    c.addEventListener("keydown", (e) => this.#key(e));
    c.addEventListener("focus", () => { this.focused = c.matches(":focus-visible"); this.#show(); });
    c.addEventListener("blur", () => { this.focused = false; this.#show(); });
    this.chips = h("div.map-chips");
    this.line = h("div.map-line");
    this.panel = h("div.map-panel");
    fill(box, this.chips, this.line, c, this.panel);
    new ResizeObserver(() => this.draw()).observe(c);
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.draw());
  }

  get isOpen() { return !this.box.hidden; }

  /** A model came or went. */
  setTree(tree) {
    this.tree = tree;
    this.layers = tree?.layers.filter((l) => l.mlp === "experts") ?? [];
    this.count = this.layers[0]?.experts ?? 0;
    Object.assign(this, { map: null, at: [0, 0], pinned: null, hover: null, lit: null, answer: null, view: "all", order: null });
    this.faces.clear();
    $("experts").hidden = !this.count;
    this.close();
  }

  close() {
    if (this.box.hidden) return;
    this.box.hidden = true;
    $("experts").setAttribute("aria-expanded", "false");
    this.hooks.closed();
  }

  async open() {
    this.hooks.opened();
    this.box.hidden = false;
    $("experts").setAttribute("aria-expanded", "true");
    await this.#fetch();
  }

  async #fetch() {
    const tree = this.tree;
    let map;
    try { map = await call("GET", `/api/experts?folder=${encodeURIComponent(this.hooks.folder())}`); } catch (error) { map = { made: false, wrong: error.message }; }
    if (tree !== this.tree) return;
    this.map = map;
    this.faces.clear();
    this.#sort();
    this.draw();
    this.#tell();
  }

  // ---- what is asked of the server ----

  async #make() {
    this.making = true;
    this.#tell();
    try {
      await this.hooks.work("/api/experts/map", {}, (e) => { if (e.event === "progress") { this.map = { ...this.map, ...e }; this.#tell(); } });
    } catch (error) { this.wrong = error.message; }
    this.making = false;
    await this.#fetch();
  }

  async #weigh(group) {
    this.weighing = { key: group.key, read: 0, of: 1 };
    this.#tell();
    try {
      await this.hooks.work("/api/experts/weigh", { group: group.key }, (e) => {
        if (e.event === "progress") Object.assign(this.weighing, e);
        else if (e.event === "weighed") group.weighed = e.result;
        this.#tell();
      });
    } catch (error) { group.wrong = error.message; }
    this.weighing = null;
    this.#tell();
  }

  #face(address) {
    if (!this.map?.made) return null;
    if (!this.faces.has(address)) {
      this.faces.set(address, null);
      call("GET", `/api/experts/${address}?folder=${encodeURIComponent(this.hooks.folder())}`).then((face) => { this.faces.set(address, face); this.#tell(); }).catch(() => this.faces.delete(address));
    }
    return this.faces.get(address);
  }

  // ---- the live view ----

  /** An answer of the "normal" or the "changed" model begins: from now on the map counts who is called for it. */
  begin(side) {
    this.answer = { side, words: 0, calls: new Int32Array(this.layers.length * this.count) };
    this.lit = null;
    if (this.isOpen) this.#look(ANSWER);
  }

  /** One word was read: `calls` holds the experts of all layers in one row. */
  called(calls) {
    if (!calls || !this.answer) return;
    const each = calls.length / this.layers.length;
    for (let i = 0; i < calls.length; i++) this.answer.calls[Math.floor(i / each) * this.count + calls[i]]++;
    this.answer.words++;
    this.light(calls);
  }

  /** Show who was called for one word; null when there is none to show. */
  light(calls) {
    this.lit = calls ?? null;
    if (this.isOpen) this.draw();
  }

  end() { this.light(null); this.#tell(); }

  // ---- drawing ----

  #look(view) {
    this.view = view;
    this.#sort();
    this.draw();
    this.#tell();
  }

  get group() { return this.map?.made ? this.map.groups.find((g) => g.key === this.view) : undefined; }

  /** The calls that the squares show, and on how many words they rest. */
  get #shown() {
    if (this.view === ANSWER) return this.answer ?? { calls: null, words: 0 };
    return this.group ?? (this.map?.made ? this.map : { calls: null, words: 0 });
  }

  /** With `sorted` the busiest of each layer stand first, so that the layers can be compared. */
  #sort() {
    const { calls } = this.#shown, count = this.count;
    this.order = this.layers.map((_, l) => {
      const row = Array.from({ length: count }, (_, e) => e);
      return this.sorted && calls ? row.sort((a, b) => calls[l * count + b] - calls[l * count + a] || a - b) : row;
    });
  }

  draw() {
    cancelAnimationFrame(this.frame);
    this.frame = requestAnimationFrame(() => this.#draw());
  }

  #draw() {
    const wide = this.canvas.clientWidth, count = this.count, off = this.hooks.off();
    if (!this.isOpen || !wide || !off || !this.order) return;
    const free = this.box.clientHeight - this.chips.offsetHeight - this.line.offsetHeight - LEAST_PANEL - 34;
    const row = this.row = Math.max(8, Math.min(20, Math.floor(free / this.layers.length)));
    const line = Math.ceil(count / 2), left = this.left = 24, step = this.step = (wide - left) / line;
    const pen = sharp(this.canvas, wide, row * this.layers.length + 2);
    const high = (row - 2) / 2, gap = step > 6 ? 1 : 0.6;
    const [ink, red, muted, gone] = ["ink", "off", "muted", "gone"].map(colour), from = colour("mlp-soft"), to = colour("mlp");
    const shades = [gone, ...Array.from({ length: SHADES }, (_, i) => `color-mix(in srgb, ${to} ${Math.round((100 * i) / (SHADES - 1))}%, ${from})`)];
    const { calls, words } = this.#shown, members = new Set(this.group?.members), lit = this.#litSet(), closed = this.#closed(off);
    pen.font = '700 9.5px "DIN Alternate", sans-serif';
    pen.textAlign = "right";
    pen.textBaseline = "middle";
    this.layers.forEach((l, i) => {
      const mine = off.layers[l.n - 1], silent = mine.flags.has("layer") || mine.flags.has("mlp"), y0 = i * row;
      pen.fillStyle = l.n % 5 && l.n !== 1 ? gone : muted;
      if (l.n === 1 || l.n % 5 === 0) pen.fillText(String(l.n), left - 6, y0 + high + 0.5);
      else pen.fillRect(left - 9, y0 + high, 3, 1);
      this.order[i].forEach((e, place) => {
        const at = i * count + e, x = left + (place % line) * step, y = y0 + (place >= line ? high : 0), w = step - gap, t = high - gap;
        const out = mine.experts.has(e);
        pen.fillStyle = out ? red : silent ? gone : lit ? (lit.has(at) ? ink : shades[calls ? Math.min(3, shade(calls[at], words)) : 0]) : members.has(at) ? ink : shades[calls ? shade(calls[at], words) : 1];
        pen.fillRect(x, y, w, t);
        if (closed.has(at)) { pen.strokeStyle = red; pen.lineWidth = 1.5; pen.strokeRect(x + 0.75, y + 0.75, w - 1.5, t - 1.5); }
      });
    });
    for (const [spot, thick] of [[this.pinned, 2], [this.focused ? this.at : null, 2], [this.hover, 1.5]]) {
      if (!spot) continue;
      const [i, place] = spot, x = left + (place % line) * step, y = i * row + (place >= line ? high : 0);
      pen.strokeStyle = colour("panel");
      pen.lineWidth = thick + 2.5;
      pen.strokeRect(x - 1.5, y - 1.5, step - gap + 3, high - gap + 3);
      pen.strokeStyle = colour("attn");
      pen.lineWidth = thick;
      pen.strokeRect(x - 1.5, y - 1.5, step - gap + 3, high - gap + 3);
    }
  }

  #litSet() {
    if (!this.lit) return null;
    const each = this.lit.length / this.layers.length;
    return new Set(this.lit.map((e, i) => Math.floor(i / each) * this.count + e));
  }

  /** The experts that are closed to the router or bent. Asked once for a drawing, not for each of ten thousand squares. */
  #closed(off) {
    const found = new Set();
    for (const b of off.bends.values()) {
      if (b.kind !== "route" && b.kind !== "expert") continue;
      this.layers.forEach((l, i) => { if (b.layers[0] <= l.n && l.n <= b.layers[1]) for (let e = b.a[0]; e <= b.a[1]; e++) found.add(i * this.count + e); });
    }
    return found;
  }

  // ---- the mouse and the keys ----

  #under(e) {
    const box = this.canvas.getBoundingClientRect(), line = Math.ceil(this.count / 2);
    const x = Math.floor((e.clientX - box.left - this.left) / this.step), y = e.clientY - box.top, i = Math.floor(y / this.row);
    const place = x + (y - i * this.row >= (this.row - 2) / 2 ? line : 0);
    return x >= 0 && x < line && i >= 0 && i < this.layers.length && place < this.count ? [i, place] : null;
  }

  #move(spot) {
    if (String(spot) === String(this.hover)) return;
    this.hover = spot;
    this.#show();
  }

  #show() {
    this.draw();
    clearTimeout(this.soon); // a quick hand passes many squares: only the one it rests on is asked for
    this.soon = setTimeout(() => this.#tell(), 90);
  }

  #pin(spot) {
    this.pinned = String(spot) === String(this.pinned) ? null : spot;
    this.draw();
    this.#tell();
  }

  #key(e) {
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const to = step(this.at, e.key, this.layers.length, this.count);
    if (to) { this.at = to; this.hover = null; this.focused = true; this.#show(); }
    else if (e.key === "Enter") this.#pin(this.at);
    else if (e.key === " ") this.#toggle(this.at);
    else return;
    e.preventDefault();
  }

  #part([i, place]) { const e = this.order[i][place]; return { kind: "expert", layers: [this.layers[i].n, this.layers[i].n], a: [e, e] }; }
  #toggle(spot) { const part = this.#part(spot); this.hooks.toggle(part, !this.hooks.off().has(part)); }
  #address = (index) => `L${this.layers[Math.floor(index / this.count)].n}.E${index % this.count}`;

  // ---- words ----

  /** The model was changed: the squares and the buttons follow. */
  update() { if (this.isOpen) { this.draw(); this.#tell(); } }

  #tell() {
    if (!this.isOpen || !this.map) return;
    const { map, group } = this, chip = (key, name, more, title) => h("button.tab.small", { type: "button", "aria-pressed": String(this.view === key), title, onclick: () => this.#look(key) }, name, more ? h("span.faint", null, ` ${more}`) : null);
    fill(this.chips,
      map.made ? chip("all", "All") : null, chip("answer", "This answer", "", "Who is called while the answer is written"),
      map.made ? map.groups.map((g) => chip(g.key, g.name, n0(g.members.length), g.key === "quiet" ? "Never called on the first six subjects" : `Called mostly for ${g.what}`)) : null,
      h("span.gap"),
      h("span.map-right", null, h("label.check", { title: "The busiest of each layer first" }, h("input", { type: "checkbox", checked: Boolean(this.sorted), onchange: (e) => { this.sorted = e.target.checked; this.pinned = null; this.#look(this.view); } }), " Sort"),
      h("button.quiet.small", { type: "button", onclick: () => this.close() }, "Close")));
    fill(this.line, this.#headline(map, group));
    const spot = this.hover ?? (this.focused && this.at) ?? null, held = spot || this.pinned;
    if (held) this.#tellFace(format(this.#part(held)), held);
    else if (!map.made) this.#tellOffer(map);
    else if (group) this.#tellGroup(group);
    else fill(this.panel, h("p", null, "Point at a square to meet the expert: the words that it was called for, in their sentences. Press to hold it."), h("p.faint", null, map.note), h("p.faint", null, "A word is a token here: a word, a piece of one, or a mark. The stronger the green of a square, the more words called it; the strongest are called for every fourth word or more."));
  }

  #headline(map, group) {
    if (this.view === ANSWER) {
      const { answer } = this;
      if (!answer?.words) return h("p", null, "Ask something: the experts light up that are called for each word. Afterwards point at a word of the answer.");
      const used = answer.calls.reduce((n, c) => n + (c > 0), 0);
      return h("p", null, h("b", null, `${n0(used)} of ${n0(answer.calls.length)} experts`), ` were called for the ${n0(answer.words)} words of the ${answer.side} answer that the model read. Point at a word to see its own.`);
    }
    if (!map.made) return h("p", null, h("b", null, `${n0(this.layers.length * this.count)} experts.`), " For each word the router calls a few in every layer.");
    if (!group) return h("p", null, h("b", null, `${n0(map.calls.length)} experts.`), ` For each of ${n0(map.words)} words the router called ${map.chosen} in every layer. ${n0(map.never)} were never called; the busiest tenth took ${share(map.busiest_tenth)} of all calls.`);
    const size = group.members.length;
    if (!size) return h("p", null, h("b", null, "None. "), `No expert was called at least twice as often for ${group.what} as elsewhere, in a way that chance does not explain.`);
    if (group.key === "quiet") return h("p", null, h("b", null, `${n0(size)} experts were never called on six subjects. `), `On three new ones (${n0(group.told_words)} words) ${n0(group.hold)} of them were silent again. Another language or trade may call them.`);
    return h("p", null, h("b", null, `${n0(size)} experts were called at least twice as often for ${group.what} as ${this.#base(group)}, on six subjects. `),
      `On three new ones (${n0(group.told_words)} such words) ${n0(group.hold)} were again. With the texts mixed up at random ${group.by_chance < 1 ? "less than one" : n0(Math.round(group.by_chance))} would be chosen.`);
  }

  #base = (g) => (["numbers", "marks", "first"].includes(g.key) ? "for the other words of the same texts" : "for any other kind of text");

  #tellOffer(map) {
    const part = map.read ?? 0;
    fill(this.panel, map.wrong || this.wrong ? h("p.wrong", null, map.wrong ?? this.wrong) : null,
      this.making
        ? h("p", null, h("progress", { max: map.of, value: part }), ` ${part} of ${map.of} texts read. `, h("button.quiet.small", { type: "button", onclick: () => this.hooks.stop() }, "Stop"))
        : h("p", null, "Who is called for code, for numbers, for one language? To find out, the model reads 90 short texts once. That takes a minute or a few, and it can be stopped and go on later.", " ",
          h("button", { type: "button", disabled: !this.hooks.ready(), onclick: () => this.#make() }, part ? `Go on (${part} of ${map.of} read)` : "Make the map")));
  }

  #tellGroup(group) {
    const size = group.members.length, off = this.hooks.off(), list = group.members.map(this.#address), out = size && list.every((a) => off.has(parse(a)));
    const act = (text, more, does, title) => h("button.small", { type: "button", title, ...more, onclick: does }, text);
    const busy = this.weighing?.key === group.key;
    fill(this.panel,
      size ? h("p.map-acts", null,
        out ? act(`Put these ${n0(size)} back`, {}, () => this.hooks.pull(list, false)) : act(`Pull ${size === 1 ? "it" : `all ${n0(size)}`} out`, {}, () => this.hooks.pull(list, true), "They add nothing any more. The router does not know, and still calls them."),
        act("Close to the router", { className: "quiet small" }, () => this.hooks.pull(list.map((a) => `${a}.route`), true), "The router cannot choose them, and calls the next best."),
        group.weighed ? null : busy ? h("span", null, h("progress", { max: this.weighing.of, value: this.weighing.read }), ` ${this.weighing.read} of ${this.weighing.of} `, h("button.quiet.small", { type: "button", onclick: () => this.hooks.stop() }, "Stop"))
          : act("Measure what is lost", { className: "quiet small", disabled: !this.hooks.ready() }, () => this.#weigh(group), "The three new subjects are read again without them, and without as many others drawn by lot.")) : null,
      group.wrong ? h("p.wrong", null, group.wrong) : null,
      group.weighed ? this.#result(group.weighed) : h("p.faint", null, this.map.note));
  }

  /** The proof: how the chance of the right next word changed on each kind of text, and the same for experts drawn by lot. */
  #result(r) {
    const span = (all) => { const [least, most] = [Math.min(...all), Math.max(...all)].map(percent); return least === most ? least : `${least} to ${most}`; };
    const line = (name, each, cls = "tr") => h(cls, null, h("th", { scope: "row" }, name), r.rows.map((w) => h(w.own ? "td.own" : "td", null, each(w.chance))));
    return [h("p", null, h("strong", null, r.verdict.split(/(?<=\.) /, 1)[0]), r.verdict.slice(r.verdict.split(/(?<=\.) /, 1)[0].length)),
      h("table.map-lost", null, h("caption.faint", null, "The mean chance that the model gives to the word that really comes next"),
        h("tbody", null,
          h("tr", null, h("th", { scope: "row" }, "on"), r.rows.map((w) => h(w.own ? "th.own" : "th", { scope: "col" }, w.name))),
          line("whole model", (c) => percent(c.normal)), line("without them", (c) => percent(c.off)), line("closed", (c) => percent(c.closed)),
          r.rows[0].busy ? [line("without others, as busy", (c) => span(c.busy), "tr.faint"), line("without others, as busy here", (c) => span(c.alike), "tr.faint")]
            : line("without others by lot", (c) => span(c.any), "tr.faint")))];
  }

  #tellFace(address, spot) {
    const face = this.#face(address), part = this.#part(spot), off = this.hooks.off(), out = off.has(part);
    const index = spot[0] * this.count + part.a[0], here = this.answer?.calls[index];
    const head = h("p.map-head", null,
      h(`button.lever${out ? ".is-out" : ""}`, { type: "button", "aria-pressed": String(out), onclick: () => this.#toggle(spot) }, h("span.peg", { "aria-hidden": "true" }), h("span.mono", null, address)),
      h("span", { role: "status" }, !this.map.made ? "Its words are known when the map is made." : face ? (face.calls ? h("b", null, `Called for ${n0(face.calls)} of ${n0(face.words)} words`) : h("b", null, `Never called on ${n0(face.words)} words`)) : "",
        face?.calls ? `, number ${face.rank} of ${face.count} in its layer.` : face ? ". Other texts may call it." : ""),
      this.answer?.words ? h("span.faint", null, ` In this answer: ${n0(here)} of ${n0(this.answer.words)}.`) : null, h("span.gap"),
      h("button.quiet.small", { type: "button", onclick: () => this.hooks.go(address) }, "Its neurons"));
    if (!face?.calls) return fill(this.panel, head);
    const most = Math.max(...face.kinds.map((k) => k.calls / k.words));
    const bars = h("div.map-kinds", null, face.kinds.map((k) => {
      const bar = h("i");
      bar.style.height = `${(k.calls / k.words / most) * 26}px`;
      return h("span", { title: `${k.calls} of ${k.words} words` }, h("span.bar-box", null, bar), h("b", null, share(k.calls / k.words).replace("under ", "<").replace("none", "0")), k.kind);
    }));
    const placed = face.groups.filter((g) => g.key !== "quiet").map((g) => h("p", null, h("b", null, `Chosen for ${g.what}. `),
      `On texts that did not choose it: ${n0(g.calls)} of ${n0(g.words)} such words, against ${share(g.elsewhere)} ${g.elsewhere_kind ? `of ${g.elsewhere_kind}, the next highest` : "of the other words"}. ${g.calls < 5 ? "That is little to go by." : g.holds ? "" : "So it did not hold."}`));
    fill(this.panel, head, h("div.map-face", null,
      h("div", null, bars, face.few ? h("p", null, "Called too rarely to say what it is for.") : placed,
        face.often.length && !face.few ? h("p", null, h("span.faint", null, "Often for "), face.often.map((o) => h("span.word", { title: `${o.calls} of the ${o.seen} times that it stood there` }, `${o.word} `, h("span.faint", null, `${o.calls}/${o.seen}`)))) : null,
        h("p.faint", null, this.map.note)),
      h("ol.map-moments", { "aria-label": "Where the router gave it the largest share" }, face.strongest.map(({ around: [before, word, after], kind, weight }) =>
        h("li", { title: `${kind}. Its share of the layer's call: ${share(weight)}` }, h("span", null, h("span", null, before.replace(/\s+/g, " "))), h("b", null, word.replace(/\n/g, "↵")), h("span", null, after.replace(/\s+/g, " ")))))));
  }
}
