// States of one run in another (openqwen/patch.py): where the damage of a changed answer sits, and one question's thought in the answer to another.

import { fill, h } from "./dom.js";
import { percent, textOf } from "./talk.js";

export const WAYS = {
  all: ["every word", "Every word gets its healthy state back after this layer."],
  question: ["the question", "Only the words of the question are healed."],
  answer: ["the answer", "Only the places are healed where the answer is made."],
  attn: ["attention", "Only what this layer's attention adds is healed, on every word."],
  mlp: ["feed-forward", "Only what this layer's feed-forward part adds is healed, on every word."],
};

/** The last event of a search for the damage, in sentences. */
export function damageWords({ whole_from: whole, too_late_from: late }) {
  const text = whole === null ? "No single layer gives the whole answer back." : `The last damage is done in layer ${whole}: healed after it, the answer is the healthy one again.`;
  return late === null || whole === null ? text : `${text} From layer ${late} on it is too late to heal the question: what it carried has been read.`;
}

/** Neighbours with the same answer as one row: [{from, to, text, says}]. */
export function merged(places) {
  const rows = [];
  for (const p of places) {
    const last = rows.at(-1);
    if (last && last.text === p.text) last.to = p.layer;
    else rows.push({ from: p.layer, to: p.layer, text: p.text, says: p.says });
  }
  return rows;
}

/** The one word in which two questions differ, as {from, to}, or null. Marks at the ends of a word do not count. */
export function oneWord(giver, taker) {
  const [a, b] = [giver, taker].map((t) => t.trim().split(/\s+/)), bare = (w) => w.replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, "");
  if (a.length !== b.length) return null;
  const at = a.flatMap((w, i) => (w === b[i] ? [] : [i]));
  if (at.length !== 1) return null;
  const [from, to] = [bare(a[at[0]]), bare(b[at[0]])];
  return from && to && from !== to ? { from, to } : null;
}

/** 1 is the healthy run bit for bit and 0 the broken one, so these two are said as they are. */
const back = (x) => (x < -0.005 ? "worse" : x <= 0 ? "0%" : x >= 1 ? "100%" : percent(x));
const layers = (r) => (r.from === r.to ? `layer ${r.from}` : `layers ${r.from} to ${r.to}`);

export class Patches {
  /** hooks: events(path, body, each), ready(), margin(title, rows, press) or margin(null), row(n), save(), count() gives the number of layers, view(turn) */
  constructor(hooks) { this.hooks = hooks; }

  // ---- find the damage ----

  async repair(turn) {
    if (!this.hooks.ready(turn)) return;
    this.hooks.view(turn).el.querySelector(".repair")?.remove();
    const rows = new Map(), found = {}, box = h("section.hunt.repair"), line = h("p", null, "Healthy states are given back at one layer after the other."), faint = h("p.faint", { hidden: true }), healed = h("div");
    let way = "all", small = false;
    const row = (n) => {
      const x = found[n]?.[way];
      if (x === undefined) return;
      rows.set(n, { text: back(x), bar: x, faint: small && x < 0.999, mark: !small && x > 0.999 && !((found[n - 1]?.[way] ?? 0) > 0.999),
        title: `Layer ${n}. ${WAYS[way][1]} ${x < 0 ? "It is further from the healthy answer than before." : `${back(x)} of the way back to the healthy answer.`} Press to hear it speak.` });
      this.hooks.row(n);
    };
    const press = (n) => this.#heal(turn, n, way, healed);
    const tabs = Object.entries(WAYS).map(([key, [text, title]]) => h("button.tab.small", { type: "button", title, "aria-pressed": String(key === way), onclick: () => {
      way = key;
      tabs.forEach((t, i) => t.setAttribute("aria-pressed", String(Object.keys(WAYS)[i] === key)));
      this.hooks.margin("healed after each layer", rows, press);
      for (const n of Object.keys(found)) row(Number(n));
    } }, text));
    fill(box, h("h3", null, "Where the damage sits"), line, faint, h("div.repair-ways", null, h("span.faint", null, "Heal"), tabs), healed);
    this.hooks.view(turn).el.append(box);
    box.scrollIntoView({ block: "nearest" });
    this.hooks.margin("healed after each layer", rows, press);
    try {
      await this.hooks.events("/api/damage", this.#asked(turn), (e) => {
        if (e.event === "start" && e.faint) { small = true; faint.hidden = false; faint.textContent = e.faint; }
        else if (e.event === "place") { (found[e.layer] ??= {})[e.way] = e.recovered; if (e.way === way) row(e.layer); }
        else if (e.event === "end") line.textContent = e.reason === "stopped" ? "Stopped." : small ? "Press a layer to hear the answer with that place healed." : `${damageWords(e)} Press a layer to hear it.`;
      });
      box.scrollIntoView({ block: "nearest" });
    } catch (error) {
      this.hooks.margin(null);
      fill(box, h("h3", null, "No damage found"), h("p", null, error.message));
    }
  }

  #asked(turn) {
    return { messages: turn.messages ?? [{ role: "user", content: turn.question }], off: turn.off, settings: { ...turn.settings, push: turn.push ?? [] } };
  }

  async #heal(turn, layer, way, box) {
    if (!this.hooks.ready(turn)) return;
    const side = { tokens: [] }, text = h("p"), title = h("h4", null, way === "all" ? `Healed after layer ${layer}` : `Healed after layer ${layer}: ${WAYS[way][0]}`);
    fill(box, title, text);
    try {
      await this.hooks.events("/api/heal", { ...this.#asked(turn), layer, way }, (e) => { if (e.event === "token") { side.tokens.push(e); text.textContent = textOf(side).trimStart(); } });
    } catch (error) { text.textContent = error.message; }
    if (!text.textContent) text.textContent = "(nothing)";
    box.scrollIntoView({ block: "nearest" });
  }

  // ---- transplant a thought ----

  /** The form below a turn whose question gives. With `taker` it begins at once. */
  offer(turn, taker = "") {
    const { el } = this.hooks.view(turn);
    el.querySelector(".transplant.is-new")?.remove();
    const to = h("input", { type: "text", maxLength: 4000, value: taker, placeholder: "How do I boil an egg?", "aria-label": "The question that takes the thought" });
    const only = h("input", { type: "checkbox" }), word = h("label.check", { hidden: true }, only, h("span")), along = h("input", { type: "checkbox", checked: true });
    const follow = h("label.check", { title: "The other question goes on being answered beside it, and gives its state at each new word too. Without it only the first word is made from the foreign state." }, along, "at every new word too");
    const check = () => { const pair = oneWord(turn.question, to.value); word.hidden = !pair; if (pair) word.lastChild.textContent = ` only the word ${pair.from} in the place of ${pair.to}`; };
    to.addEventListener("input", check);
    const go = () => {
      if (!to.value.trim()) return to.focus();
      const pair = !word.hidden && only.checked ? oneWord(turn.question, to.value) : null;
      if (this.hooks.ready(turn)) this.#transplant(turn, box, { giver: turn.question, taker: to.value.trim(), take: pair ?? "end", follow: along.checked && !pair });
    };
    const box = h("section.hunt.transplant.is-new", null, h("h3", null, "Put this thought into another question"),
      h("form", { onsubmit: (e) => { e.preventDefault(); go(); } }, h("div.transplant-row", null, to, h("button", { type: "submit" }, "Transplant")), h("div.transplant-row", null, follow, word)),
      h("p.faint", null, "What the model has worked out about this question is put into the other one, after each layer in turn. Often one of the two wins. Sometimes both are in the answer."));
    el.append(box);
    check();
    box.scrollIntoView({ block: "nearest" });
    if (taker) go(); else to.focus();
  }

  async #transplant(turn, box, asked) {
    const found = { ...asked, places: [] }, live = this.#panel(turn, found);
    box.replaceWith(live.el);
    try {
      await this.hooks.events("/api/transplant", { ...asked, words: 12, settings: { max_tokens: 12 } }, (e) => {
        if (e.event === "start") { Object.assign(found, { own: { giver: e.giver, taker: e.taker }, follow: e.follow }); live.draw(); }
        else if (e.event === "place") { found.places.push({ layer: e.layer, text: e.text, says: e.says }); live.came(); }
      });
    } catch (error) { return void live.el.append(h("p.wrong", null, error.message)); }
    live.settle();
    if (found.places.length) { (turn.transplants ??= []).push(found); this.hooks.save(); }
  }

  show(turn, found) {
    const { el, settle } = this.#panel(turn, found);
    this.hooks.view(turn).el.append(el);
    settle();
  }

  #panel(turn, found) {
    const last = this.hooks.count() ?? found.places.at(-1)?.layer ?? 1, say = h("p.transplant-said"), who = h("p.faint"), list = h("ol.transplant-list"), more = h("div");
    const name = h("b"), slide = h("input", { type: "range", min: 1, max: last, value: 1, "aria-label": "The layer after which the thought is put in", oninput: () => { touched = true; at(Number(slide.value)); } });
    let touched = false;
    const el = h("section.hunt.transplant", null, h("h3", null, `“${found.giver}” in “${found.taker}”`),
      found.take === "end" ? null : h("p.faint", null, `Only the word ${found.take.from} in the place of ${found.take.to}.`),
      h("label.transplant-slide", null, name, slide), say, who, more, list);
    const at = (n) => {
      const place = found.places.find((p) => p.layer === n);
      slide.value = n;
      name.textContent = `after layer ${n}`;
      slide.setAttribute("aria-valuetext", name.textContent);
      say.textContent = place ? place.text.trim() || "(nothing)" : "Not tried yet.";
      who.textContent = !place ? "" : place.says === "taker" ? "Word for word what it says to its own question." : place.says === "giver" ? "Word for word the answer to the other question." : "Neither the one answer nor the other.";
      say.classList.toggle("is-other", place?.says === "other");
      fill(more, place ? h("button.quiet.small", { type: "button", onclick: () => this.#longer(turn, found, n, more) }, "Let it say more") : null);
    };
    const draw = () => fill(list, merged(found.places).map((r) => h("li", null, h("button.quiet", { type: "button", onclick: () => { touched = true; at(r.from); } }, h("span.faint", null, layers(r)), h(`span${r.says === "other" ? ".is-other" : ""}`, null, r.text.trim() || "(nothing)")))));
    at(1);
    return { el, draw,
      came: () => { draw(); if (!touched) at(found.places.at(-1).layer); },
      settle: () => {
        draw();
        const mixed = found.places.filter((p) => p.says === "other"), middle = mixed[Math.floor(mixed.length / 2)] ?? found.places.find((p) => p.says === "giver");
        if (!touched && middle) at(middle.layer);
        if (found.places.length && !mixed.length) list.after(h("p.faint", null, "No layer mixed the two this time."));
      } };
  }

  async #longer(turn, found, layer, box) {
    if (!this.hooks.ready(turn)) return;
    const { giver, taker, take, follow } = found, text = h("p", null, "…");
    fill(box, text);
    try { await this.hooks.events("/api/transplant", { giver, taker, take, follow, words: 80, layers: [layer], settings: { max_tokens: 80 } }, (e) => { if (e.event === "place") text.textContent = e.text.trim(); }); }
    catch (error) { text.textContent = error.message; }
  }
}
