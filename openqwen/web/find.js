// Looking for neurons: by a text that makes them fire, by the difference between two texts, by the words that they push towards.

import { parse } from "./address.js";
import { $, call, fill, h } from "./dom.js";

const KINDS = {
  text: { name: "fire on a text", hint: "The neurons that this text wakes more than ordinary text does, the ones with the most extra first.", first: "A text, for example: The cat sat on the mat." },
  difference: { name: "tell two texts apart", hint: "The neurons that are stronger on one of the two texts, on average over its words.", first: "One text", second: "Another text" },
  words: { name: "push towards words", hint: "The neurons whose output points most towards these words.", first: "Words, with commas: Paris, France" },
};

export class FindBox {
  constructor(box, hooks) {
    Object.assign(this, { box, hooks, kind: "text", found: null });
  }

  toggle() { this.box.hidden ? this.#open() : this.close(); }

  close() {
    this.box.hidden = true;
    this.found = null;
    this.box.replaceChildren();
    $("find").setAttribute("aria-expanded", "false");
  }

  busy(is) { if (this.button) this.button.disabled = is; }

  #open() {
    this.hooks.opened();
    this.box.hidden = false;
    $("find").setAttribute("aria-expanded", "true");
    const kind = KINDS[this.kind];
    this.first = h("input", { type: "text", maxLength: 4000, placeholder: kind.first, "aria-label": kind.first, value: this.first?.value ?? "" });
    this.second = kind.second ? h("input", { type: "text", maxLength: 4000, placeholder: kind.second, "aria-label": kind.second }) : null;
    this.button = h("button", { type: "submit" }, "Find");
    this.results = h("div.results", { "aria-live": "polite" });
    fill(this.box, 
      h("form", { onsubmit: (e) => { e.preventDefault(); this.#find(); } },
        h("div.find-kinds", null, h("span", null, "Find neurons that"), Object.entries(KINDS).map(([key, k]) =>
          h("button.tab.small", { type: "button", "aria-pressed": String(key === this.kind), onclick: () => { this.kind = key; this.found = null; this.#open(); } }, k.name)),
          h("span.gap"), h("button.quiet.small", { type: "button", onclick: () => this.close() }, "Close")),
        h("div.find-row", null, this.first, this.second, this.button)),
      h("p.faint", null, kind.hint), this.results);
    this.first.focus();
  }

  async #find() {
    const text = this.first.value.trim(), other = this.second?.value.trim();
    if (!text || (this.second && !other)) return;
    if (!this.hooks.ready()) return fill(this.results, h("p.wrong", null, "The model is still at work."));
    fill(this.results, h("p.faint", null, "Looking through all neurons."));
    this.button.disabled = true;
    const about = { text: { text }, difference: { text, other }, words: { words: text.split(",").map((w) => w.trim()).filter(Boolean) } }[this.kind];
    try {
      this.found = await call("POST", "/api/find", { kind: this.kind, ...about, off: this.hooks.off().list(), push: this.hooks.push(), folder: this.hooks.folder(), limit: 60 });
      this.#draw();
    } catch (error) { fill(this.results, h("p.wrong", null, error.message)); }
    this.button.disabled = false;
  }

  #draw() {
    const { neurons, scanned, note } = this.found;
    if (!neurons.length) return fill(this.results, h("p", null, "None was found."));
    const most = Math.max(...neurons.map((n) => Math.abs(n.value))) || 1;
    const top = (n) => h("button.quiet.small", { type: "button", onclick: () => this.hooks.pull(neurons.slice(0, n).map((x) => x.address)) }, `Pull the first ${n}`);
    fill(this.results, 
      h("div.find-row", null, h("p", null, `${neurons.length} strongest of ${scanned.toLocaleString("en")} neurons.`), h("span.gap"), [1, 10, neurons.length].filter((n, i, all) => n <= neurons.length && all.indexOf(n) === i).map(top)),
      h("ol", null, neurons.map((n) => {
        const bar = h("i");
        bar.style.width = `${(Math.abs(n.value) / most) * 60}px`;
        return h("li", null, h("button.peg", { type: "button", "data-n": n.address, "aria-label": `Pull out ${n.address}`, onclick: () => this.hooks.toggle(n.address, !this.hooks.off().has(parse(n.address))) }),
          h("button.mono.link", { type: "button", title: "Show it in its layer", onclick: () => this.hooks.go(n.address) }, n.address), bar,
          h("span.faint", { title: n.lift ? `${n.lift} times more than on ordinary text` : "" }, Number(n.value).toFixed(2)), n.token ? h("span.word", { title: n.around ? `… ${n.around.join("")} …` : "" }, n.token.trim() || "space") : null);
      })),
      note ? h("p.faint", null, note) : "");
    this.mark();
  }

  mark() {
    for (const peg of this.box.querySelectorAll("[data-n]")) {
      const out = this.hooks.off()?.has(parse(peg.dataset.n)) ?? false;
      peg.classList.toggle("is-out", out);
      peg.setAttribute("aria-pressed", String(out));
    }
  }
}
