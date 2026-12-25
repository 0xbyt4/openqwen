// What the model looked back at to say one word: painted on the words of the talk, with a strip below that says what is shown.

import { colour, call, fill, h, sharp } from "./dom.js";
import { best, cover, sharesOf } from "./glance.js";
import { percent, textOf } from "./talk.js";

const TABS = { looked: "Looked at", fetched: "Fetched", mattered: "Mattered" };
const SHOWN = 12; // heads of one habit, before the person asks for the rest
const HABITS = {
  first: "looks at the first token", itself: "looks at the word where it stands", before: "looks at the word before", marks: "looks at marks and signs",
  after: "finds the same word further up and looks at what came next", same: "looks at the same word further up",
};
const habit = (name) => HABITS[name] ?? `looks ${name.split(" ")[1]} words back`;
const visible = (text) => (text.trim() ? text.trim() : text.includes("\n") ? "new line" : "space");

export class Gaze {
  /** hooks: tree(), isOut(part), toggle(part, out), turns(), view(turn), open(part), fail(error) */
  constructor(box, hooks) {
    Object.assign(this, { box, hooks, measure: "looked", past: false, layer: null, head: null, word: null, habits: null, listed: false, whole: new Set() });
    new ResizeObserver(() => this.word && this.#map()).observe(box);
  }

  get isOpen() { return Boolean(this.word); }

  close() {
    if (!this.word) return;
    clearTimeout(this.resting);
    this.#wash();
    for (const [el, question] of this.word.questions) el.replaceChildren(question);
    this.word = null;
    this.box.hidden = true;
    fill(this.box);
  }

  forget() {
    this.close();
    Object.assign(this, { habits: null, listed: false, layer: null, head: null });
  }

  /** Look back from the word i of an answer. */
  async open(turn, side, i) {
    this.close();
    const changed = side === "changed", start = turn.prompt.length;
    const word = (this.word = {
      turn, side, i, answers: new Map(), cells: [], questions: [],
      ask: { tokens: [...turn.prompt, ...turn[side].tokens.map((t) => t.id)], position: start + i, start, off: changed ? turn.off : [], push: changed ? turn.push ?? [] : [], folder: turn.folder },
    });
    this.box.hidden = false;
    fill(this.box, h("p.faint", null, "Looking back …"));
    try {
      const first = await call("POST", "/api/gaze", { ...word.ask, texts: true });
      if (word !== this.word) return;
      Object.assign(word, { texts: first.texts, kinds: first.kinds });
      word.answers.set("gaze//", first);
      this.#cells();
      await this.#show();
    } catch (error) { if (word === this.word) { this.close(); this.hooks.fail(error); } }
  }

  /** The person points at an attention or a head of the model. */
  point(part) {
    clearTimeout(this.resting);
    if (!this.word?.texts || !["attn", "head"].includes(part.kind) || part.layers[0] !== part.layers[1] || (part.a && part.a[0] !== part.a[1])) return;
    this.resting = setTimeout(() => this.#scope(part.layers[0], part.kind === "head" ? part.a[0] : null), 140); // the mouse only passes over most of them
  }

  #scope(layer, head = null) {
    if (!this.word || (layer === this.layer && head === this.head)) return;
    Object.assign(this, { layer, head });
    this.#show();
  }

  // ---- asking ----

  #key(kind) { return `${kind}/${this.layer ?? ""}/${this.head ?? ""}`; }

  #get(kind) {
    const { word, layer, head } = this, key = this.#key(kind);
    if (!word.answers.has(key)) word.answers.set(key, call("POST", `/api/${kind}`, { ...word.ask, layer, head }).catch((error) => { word.answers.delete(key); throw error; }));
    return word.answers.get(key);
  }

  async #show() {
    const { word, layer, head, measure } = this, here = () => word === this.word && layer === this.layer && head === this.head && measure === this.measure;
    this.box.classList.add("asking");
    try {
      const seen = await this.#get("gaze");
      if (!here()) return;
      Object.assign(this, { seen, tried: null });
      if (measure === "mattered") {
        this.#draw("Hiding one word after the other …");
        const tried = await this.#get("mattered");
        if (!here()) return;
        this.tried = tried;
      }
      this.#draw();
    } catch (error) { if (here()) this.hooks.fail(error); }
    if (here()) this.box.classList.remove("asking");
  }

  // ---- the words of the talk ----

  /** For each token of the text its place on the page, where it has one. */
  #cells() {
    const { word } = this, { turn, side, texts, ask } = word, cells = (word.cells = new Array(texts.length).fill(null));
    const spans = (t, s) => [...this.hooks.view(t).sides[s].box.querySelectorAll("[data-i]")];
    for (const el of spans(turn, side)) cells[ask.start + Number(el.dataset.i)] = el;
    const front = texts.slice(0, ask.start);
    let end = Infinity;
    const split = (t) => { // the letters of a question, one span for each token
      const found = cover(front, t.question, end);
      if (!found) return false;
      const el = this.hooks.view(t).el.querySelector("h2");
      el.replaceChildren(...found.parts.map(([p, text]) => (cells[p] = h("span", null, text))));
      word.questions.push([el, t.question]);
      end = found.from;
      return true;
    };
    if (!split(turn)) return;
    const turns = this.hooks.turns();
    for (const before of turns.slice(0, turns.indexOf(turn)).reverse()) { // an earlier turn is part of the text only when the talk was remembered
      const s = before.changed ? "changed" : "normal", found = cover(front, textOf(before[s]), end);
      if (!found) return;
      const said = spans(before, s).filter((el) => !before[s].tokens[el.dataset.i].thinking);
      let at = -Math.max(0, said.map((el) => el.textContent).join("").search(/\S/)); // the text that is looked for begins at its first letter
      const ends = said.map((el) => [(at += el.textContent.length), el]);
      let letter = 0;
      for (const [p, text] of found.parts) {
        cells[p] = ends.find(([stop]) => letter < stop)?.[1] ?? null;
        letter += text.length;
      }
      end = found.from;
      if (!split(before)) return;
    }
  }

  #wash() {
    for (const el of this.painted ?? []) { el.classList.remove("glanced", "against", "unseen", "later"); el.style.removeProperty("--g"); }
    this.painted = new Set();
  }

  #paint() {
    this.#wash();
    const { cells, ask } = this.word, sums = new Map();
    this.shares.forEach((x, p) => { if (cells[p] && x && !this.#passed(p)) sums.set(cells[p], (sums.get(cells[p]) ?? 0) + x); });
    const most = Math.max(1e-12, ...[...sums.values()].map(Math.abs));
    for (const [el, x] of sums) {
      const g = Math.abs(x) / most;
      if (g < 0.02) continue;
      el.style.setProperty("--g", `${Math.round(6 + 64 * g)}%`);
      el.classList.add(x < 0 ? "against" : "glanced");
      this.painted.add(el);
    }
    const dim = (p, name) => { if (cells[p]) { cells[p].classList.add(name); this.painted.add(cells[p]); } };
    for (const [a, b] of this.seen.left_out ?? []) for (let p = a; p <= b; p++) dim(p, "unseen");
    for (let p = ask.position + 1; p < cells.length; p++) dim(p, "later");
  }

  #passed(p) { return this.past && this.word.kinds[p] !== "w"; }

  #go(p) {
    const { cells } = this.word;
    let el = null;
    for (let d = 0; d < 40 && !el; d++) el = cells[p + d] ?? cells[p - d];
    if (!el) return;
    el.scrollIntoView({ block: "center", behavior: "smooth" });
    el.classList.remove("flash");
    void el.offsetWidth; // so that the same word can flash twice
    el.classList.add("flash");
  }

  // ---- the strip ----

  #draw(wait = "") {
    const { word, seen, measure, layer, head } = this, { texts } = word, rows = this.hooks.tree().layers, l = layer && rows[layer - 1];
    const said = `“${visible(seen.said)}”`, values = measure === "mattered" ? this.#moves() : seen[measure];
    this.shares = values ? sharesOf(values, measure) : [];
    this.#paint();
    const pick = (label, value, options, act) => h("select", { "aria-label": label, onchange: (e) => act(e.target.value === "" ? null : Number(e.target.value)) },
      options.map(([v, text]) => h("option", { value: v ?? "", selected: v === value }, text)));
    const layers = pick("Layer", layer, [[null, "All layers"], ...rows.map((r) => [r.n, `Layer ${r.n}, ${r.attention}`])], (n) => this.#scope(n));
    const heads = l && pick("Head", head, [[null, `All ${l.heads} heads`], ...seen.heads.map((r) => [r.head, `Head ${r.head}: ${visible(texts[r.top])} ${percent(Math.abs(r.share))}`])], (k) => this.#scope(layer, k));
    const part = head === null ? null : { kind: "head", layers: [layer, layer], a: [head, head] }, out = part && this.hooks.isOut(part);
    this.canvas = h("canvas.gaze-map", { role: "img", "aria-label": "Where in the text these words stand", title: "The whole text, from its first token to the said word. Press to go there.",
      onclick: (e) => this.#go(Math.floor((e.offsetX / this.canvas.clientWidth) * (seen.at + 1))) });
    fill(this.box,
      h("div.gaze-row", null, h("b", null, `Looking back from ${said}`), layers, heads,
        part && h(`button.small${out ? ".is-out" : ""}`, { type: "button", "aria-pressed": String(out), onclick: () => { this.hooks.toggle(part, !out); this.#draw(); } }, out ? "Put this head back" : "Switch this head off"),
        layer && h("button.quiet.small", { type: "button", onclick: () => this.hooks.open(part ?? { kind: "attn", layers: [layer, layer] }) }, "Show"),
        h("button.quiet.small.gaze-close", { type: "button", onclick: () => this.close() }, "Close")),
      h("div.gaze-row", null, Object.entries(TABS).map(([key, text]) => h("button.tab.small", { type: "button", "aria-pressed": String(key === measure), onclick: () => { this.measure = key; this.#show(); } }, text)),
        h("label.check", { title: "Leaves the first token, the signs of the chat, spaces and all marks out of the colours." }, h("input", { type: "checkbox", checked: this.past, onchange: (e) => { this.past = e.target.checked; this.#draw(wait); } }), " Look past signs and marks"),
        h("span.gap"), h("button.quiet.small", { type: "button", "aria-expanded": String(this.listed), onclick: () => this.#list() }, "Heads with a habit")),
      h("p.gaze-note", null, this.#says(said), " ", h("span.faint", null, this.#more())),
      wait ? h("p.faint", null, wait) : [this.canvas, this.#top(said)],
      this.listed ? this.#habits() : null);
    if (!wait) this.#map();
  }

  /** What the picture shows, in one line. */
  #says(said) {
    const { measure, seen, layer, head } = this, who = head !== null ? "this head" : "this layer";
    if (measure === "mattered") return layer === null
      ? `Each word was taken out of the text, and the chance of ${said} measured again.`
      : `Each word was hidden from ${who} for this one step, and the chance of ${said} measured again.`;
    if (measure === "fetched") return "How much was carried over from each word into the model's state. A long look at an empty word fetches little.";
    if (seen.kind === "all") return `How the look was shared out: the mean over all heads of the ${seen.full} layers with full attention. A big share is not yet an influence.`;
    if (seen.kind === "full") return `How ${who} shared out its look among the earlier words. A big share is not yet an influence.`;
    return "This layer keeps no words, only a running table. Shown is how much of what each word left there is still in its answer. A big share is not yet an influence.";
  }

  /** What one must know beside it. */
  #more() {
    const { measure, seen, tried, layer, head } = this, lines = [];
    if (measure === "looked" && seen.kind === "all") lines.push(`The other ${seen.linear} layers keep a running table: choose one to see it.`);
    if (measure === "looked" && seen.kind === "linear") lines.push("Underlined: it counts against. What a word left there also holds something of the three words before it.");
    if (tried) {
      const lot = tried.rows.filter((r) => r.lot).map((r) => r.moved);
      lines.push(`${tried.rows.length} of ${tried.places} tokens were tried: ${layer === null ? "the most looked at, no signs of the chat" : "the ones that fetched most"}${lot.length ? ", and some by lot" : ""}.`);
      if (lot.length) lines.push(`The most that one by lot moved: ${percent(Math.max(...lot))} of all chances.`);
      if (layer !== null) lines.push(`Without the whole ${head === null ? "attention" : "head"}: ${percent(tried.without)}.`);
    }
    const gone = (seen.left_out ?? []).reduce((n, [a, b]) => n + b - a + 1, 0);
    if (gone) lines.push(`Its index left out ${gone.toLocaleString("en")} of ${(seen.at + 1).toLocaleString("en")} tokens: they are faint.`);
    if (head !== null && seen.heads[head].off) lines.push("This head was switched off for this answer: it looked, and brought nothing.");
    const own = this.habits?.heads.find((r) => r.layer === layer && r.head === head);
    if (own) lines.push(`Its habit: it ${habit(own.habit)}.`);
    if (measure !== "mattered") lines.push(seen.note ?? `Checked: the weights give back every head's own output here to within ${Math.max(0.1, seen.check * 100).toFixed(1)}%.`);
    else if (tried?.note) lines.push(tried.note);
    return lines.join(" ");
  }

  /** How much of the chances each tried word moved; below zero when the said word is likelier without it. */
  #moves() {
    if (!this.tried) return null;
    const row = new Array(this.seen.at + 1).fill(0);
    for (const r of this.tried.rows) row[r.place] = r.p > this.tried.p ? -r.moved : r.moved;
    return row;
  }

  #top(said) {
    const { shares, tried, past, word } = this, { texts, kinds } = word, found = best(shares, past ? kinds : null, 7);
    const signs = shares.reduce((sum, x, p) => sum + (kinds[p] === "w" ? 0 : Math.abs(x)), 0), whole = shares.reduce((sum, x) => sum + Math.abs(x), 0) || 1;
    const around = (p) => `${texts.slice(Math.max(0, p - 6), p).join("")}[${texts[p]}]${texts.slice(p + 1, p + 5).join("")}`;
    const says = (p) => (tried ? `${percent(tried.p)} → ${percent(tried.rows.find((r) => r.place === p).p)}` : percent(Math.abs(shares[p])));
    return h("div.gaze-top", null,
      found.length ? found.map((p) => h(`button.quiet.small${shares[p] < 0 ? ".against" : ""}`, { type: "button", title: around(p), onclick: () => this.#go(p) }, h("b", null, visible(texts[p])), ` ${says(p)}`)) : h("span.faint", null, "Nothing stands out."),
      h("span.faint", null, tried ? `The chance of ${said} with the word, and without it.` : `Signs of the chat, marks and spaces together: ${percent(signs / whole)}.`));
  }

  #map() {
    const { canvas, shares, word } = this;
    if (!canvas?.clientWidth || !shares.length) return;
    const wide = canvas.clientWidth, high = 24, pen = sharp(canvas, wide, high), ink = colour("attn"), grey = colour("muted"), step = wide / shares.length;
    const most = Math.max(1e-12, ...shares.map((x, p) => (this.#passed(p) ? 0 : Math.abs(x))));
    pen.fillStyle = colour("gone");
    for (const [a, b] of this.seen.left_out ?? []) pen.fillRect(a * step, 0, (b - a + 1) * step, high);
    pen.fillRect(0, high - 1, wide, 1);
    shares.forEach((x, p) => {
      const part = Math.abs(x) / most;
      if (part < 0.02 || this.#passed(p)) return;
      const tall = Math.max(1.5, part * (high - 2));
      pen.fillStyle = word.kinds[p] === "w" ? ink : grey;
      pen.fillRect(p * step, high - 1 - tall, Math.max(1.5, step - (step > 4 ? 1 : 0)), tall);
    });
  }

  // ---- heads with a habit ----

  async #list() {
    this.listed = !this.listed;
    this.#draw();
    if (!this.listed || this.habits) return;
    try { this.habits = await call("POST", "/api/habits", {}); } catch (error) { this.listed = false; this.hooks.fail(error); }
    if (this.word) this.#draw();
  }

  #habits() {
    if (!this.habits) return h("p.faint", null, "Reading three ordinary texts and two rows of words drawn by lot …");
    const { heads, asked, texts, drawn } = this.habits, kinds = [...new Set(heads.map((r) => r.habit))].sort((a, b) => (a === "itself") - (b === "itself")); // the most common one last
    const chips = (kind) => { const all = heads.filter((r) => r.habit === kind); return this.whole.has(kind) ? all : all.slice(0, SHOWN); };
    const more = (kind) => heads.filter((r) => r.habit === kind).length - chips(kind).length;
    return h("div.habits", null,
      h("p.faint", null, `${heads.length} of ${asked} heads did the same on every one of ${texts} ordinary texts, or of ${drawn} rows of words by lot. The numbers: the share of its look, and the least on one text.`),
      kinds.map((kind) => h("div", null, h("span", null, `It ${habit(kind)}`), h("span.chips", null, chips(kind).map((r) => {
        const out = this.hooks.isOut({ kind: "head", layers: [r.layer, r.layer], a: [r.head, r.head] });
        return h(`button.quiet.small${out ? ".is-out" : ""}`, { type: "button", "aria-pressed": String(r.layer === this.layer && r.head === this.head), title: `${percent(r.share)} of its look, at least ${percent(r.low)} on each text. An even look would give ${percent(r.even)}.`, onclick: () => this.#scope(r.layer, r.head) },
          `L${r.layer}.H${r.head} `, h("span.faint", null, `${percent(r.share)}, ${percent(r.low)}`));
      }), more(kind) > 0 && h("button.quiet.small", { type: "button", onclick: () => { this.whole.add(kind); this.#draw(); } }, `${more(kind)} more`)))));
  }
}
