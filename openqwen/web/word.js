// The strip for one pressed word of an answer: what can be done from here on, what the model looked back at, and the hunt.

import { fill, h } from "./dom.js";
import { parseTime, timeText } from "./time.js";

const TABS = { here: "From here", gaze: "Look back", forget: "Forget it" };
const BLACKOUT = 9;

/** The times that begin, end or stand at a word. In a thought, "from here on" is the rest of the thought and all of the answer. */
export function around(label) {
  const { part, first } = parseTime(label.slice(1)), time = (a, b) => timeText({ part, first: a, last: b });
  return { on: part === "think" ? [time(first, null), "answer"] : [time(first, null)], only: [time(first, first)], until: [time(1, first)], black: [time(first, first + BLACKOUT - 1)] };
}

export class WordStrip {
  /** hooks: open(tab, spot), close(tab), again(turn, off, push, words), set() gives {off, push, sum} of now, layers() */
  constructor(box, hooks) {
    Object.assign(this, { box, hooks, tab: "here", spot: null });
    this.name = h("b");
    this.tabs = Object.entries(TABS).map(([key, text]) => h("button.tab.small", { type: "button", "data-tab": key, onclick: () => this.show(key) }, text));
    this.here = h("div.here");
    box.prepend(h("div.word-head", null, this.name, h("span.word-tabs", null, this.tabs), h("span.gap"), h("button.quiet.small", { type: "button", onclick: () => hooks.shut() }, "Close")), this.here);
  }

  get isOpen() { return Boolean(this.spot); }

  /** spot: {turn, side, i, text, word}; `word` is the whole word for a hunt, or "" when it is only a mark. */
  open(spot) {
    this.spot = spot;
    this.box.hidden = false;
    const label = spot.turn[spot.side].tokens[spot.i].when;
    fill(this.name, `“${spot.text}”`, label ? h("span.faint", null, label.startsWith("@think") ? ` word ${label.slice(6)} of the thought` : ` word ${label.slice(1)}`) : null);
    this.tabs.find((t) => t.dataset.tab === "forget").hidden = !spot.word;
    this.show(this.tab === "forget" && !spot.word ? "here" : this.tab);
  }

  close() {
    if (!this.spot) return;
    this.hooks.close(this.shown);
    this.spot = this.shown = null;
    this.box.hidden = true;
  }

  show(tab) {
    if (this.shown) this.hooks.close(this.shown);
    this.tab = this.shown = tab;
    this.tabs.forEach((t) => t.setAttribute("aria-pressed", String(t.dataset.tab === tab)));
    this.here.hidden = tab !== "here";
    if (tab === "here") this.draw(); else this.hooks.open(tab, this.spot);
  }

  /** The set of now may have changed. */
  draw() {
    if (this.shown !== "here") return;
    const { turn, side, i } = this.spot, label = turn[side].tokens[i].when, last = this.hooks.layers();
    if (!label) return fill(this.here, h("p.faint", null, "This answer was kept before words had numbers. Ask again to begin something here."));
    const times = around(label), { off, push, sum } = this.hooks.set();
    const act = (text, title, addresses, words) => h("button.small", { type: "button", title, onclick: () => this.hooks.again(turn, addresses, [], words) }, text);
    const at = (list) => () => this.hooks.again(turn, off.flatMap((a) => list.map((t) => `${a.split("@")[0]}@${t}`)), push.flatMap((p) => list.map((t) => ({ ...p, when: t }))), "The same change, only then.");
    const all = `L1-${last}`;
    fill(this.here,
      h("div.here-row", null,
        act("Black out here", `Noise 0.6 in every layer for ${BLACKOUT} words, then nothing more.`, times.black.map((t) => `${all}~0.6@${t}`), `A blackout of ${BLACKOUT} words.`),
        act("Drunk from here on", "Noise 0.2 in every layer from this word on.", times.on.map((t) => `${all}~0.2@${t}`), "Drunk from that word on."),
        act("Trip on this word", "Layer 1 is out for this one word.", times.only.map((t) => `L1@${t}`), "Layer 1 is out for one word.")),
      sum ? h("div.here-row", null, h("span", { title: off.slice(0, 40).join(", ") }, `${sum}, but only`),
        h("button.small", { type: "button", onclick: at(times.on) }, "from here on"), h("button.small", { type: "button", onclick: at(times.only) }, "on this word"), h("button.small", { type: "button", onclick: at(times.until) }, "up to here")) : null,
      h("p.faint", null, sum ? "It asks the same question again." : "It asks the same question again: up to this word it is the normal model. Pull a part out first, and that can begin here too."));
  }
}
