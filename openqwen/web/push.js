// A push: the difference between two texts, added to every word at one layer. The model reads both; nothing is learned.

import { $, fill, h } from "./dom.js";
import { moment } from "./moment.js";
import { timeText } from "./time.js";

const PLAIN = "The weather is nice today.";
const MOODS = [
  { name: "Pirate", from: PLAIN, to: "Arr, the pirate captain drinks rum!" },
  { name: "Furious", from: "I am calm and content.", to: "I am furious and I hate all of this!" },
  { name: "In love", from: "I went to the shop.", to: "I love you, my darling, marry me!" },
  { name: "French", from: PLAIN, to: "Il fait beau aujourd'hui." },
  { name: "Old king", from: PLAIN, to: "Hear ye, my loyal knights, the king hath spoken!" },
];

export class PushBox {
  /** hooks: tree(), add(push), close() */
  constructor(box, hooks) { Object.assign(this, { box, hooks }); }

  close() {
    this.box.hidden = true;
    fill(this.box);
    $("push").setAttribute("aria-expanded", "false");
  }

  toggle() {
    if (!this.box.hidden) return this.close();
    this.hooks.opened();
    const count = this.hooks.tree().layers.length;
    this.box.hidden = false;
    $("push").setAttribute("aria-expanded", "true");
    const text = (label) => h("input", { type: "text", maxLength: 4000, "aria-label": label, required: true });
    const from = text("Away from this text"), to = text("Towards this text");
    const layer = h("input", { type: "number", min: 1, max: count, value: Math.round(count / 2), "aria-label": "At layer" });
    const strength = h("input", { type: "number", min: -20, max: 20, step: 0.5, value: 1.5, "aria-label": "Strength" });
    let when = null;
    const put = (mood) => { from.value = mood.from; to.value = mood.to; };
    put(MOODS[0]);
    fill(this.box,
      h("form", { onsubmit: (e) => {
        e.preventDefault();
        this.hooks.add({ layer: Number(layer.value), from: from.value.trim(), to: to.value.trim(), strength: Number(strength.value), ...(when ? { when: timeText(when) } : {}) });
      } },
        h("div.find-kinds", null, h("span", null, "Push it towards"), MOODS.map((m) => h("button.tab.small", { type: "button", onclick: () => put(m) }, m.name)),
          h("span.gap"), h("button.quiet.small", { type: "button", onclick: () => this.close() }, "Close")),
        h("div.find-row", null, h("span.faint", null, "from"), from, h("span.faint", null, "to"), to),
        h("div.find-row.push-row", null, h("label", null, "at layer ", layer), h("label", null, "strength ", strength), moment(null, (w) => (when = w)), h("button", { type: "submit", title: "The model reads both texts. The difference between the two states after this layer is added to every word." }, "Push"))));
    from.focus();
  }
}
