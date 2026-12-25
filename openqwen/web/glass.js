// The glass: noise after every layer. It stands beside the question and is filled by hand. It has no state of its own: what is in it is one address of the
// set, L1-40~0.2#1, so it can be undone, kept, given a time and typed like any other.

import { format, parse } from "./address.js";
import { colour, fill, h, sharp } from "./dom.js";
import { moment } from "./moment.js";

/** What the sizes looked like on Qwen4 35B, five questions and six draws each: at 0.15 a letter is dropped now and then, at 0.2 whole sentences come from a
 *  slipping mind, at 0.25 it mostly goes in circles. So the steps are fine between these. Other models take more or less, and get no names. */
const LEVELS = [[0, "Sober"], [0.1, "A sip"], [0.15, "Nearly sober"], [0.175, "Tipsy"], [0.2, "Drunk"], [0.225, "Very drunk"], [0.25, "In circles"], [0.3, "Gone"]];
const FIRST = 0.2; // what one press pours
const TOP = LEVELS.at(-1)[0];

export const nameOfNoise = (x) => LEVELS.findLast(([size]) => size <= x + 1e-9)[1];

/** A tumbler, filled up to `share`. Drawn on the page and on the card. */
export function drawGlass(pen, x, y, wide, high, share, ink) {
  const lean = wide * 0.13, foot = high * 0.07, side = (t) => lean * t; // t: 0 at the rim, 1 at the foot
  if (share > 0) {
    const t = 1 - share * 0.86 - 0.02, top = y + t * (high - foot), tilt = Math.min(high * 0.05, share * high * 0.1);
    pen.fillStyle = ink.off;
    pen.beginPath();
    pen.moveTo(x + side(t), top - tilt);
    pen.lineTo(x + wide - side(t), top + tilt);
    pen.lineTo(x + wide - lean, y + high - foot);
    pen.lineTo(x + lean, y + high - foot);
    pen.fill();
  }
  pen.strokeStyle = ink.line;
  pen.lineWidth = Math.max(1.5, wide / 22);
  pen.lineJoin = "round";
  pen.beginPath();
  pen.moveTo(x, y);
  pen.lineTo(x + lean, y + high);
  pen.lineTo(x + wide - lean, y + high);
  pen.lineTo(x + wide, y);
  pen.stroke();
}

export class Glass {
  /** hooks: off(), type() of the model, pour(old, next) puts one parsed address in the place of another */
  constructor(box, line, hooks) {
    Object.assign(this, { box, line, hooks });
    this.canvas = h("canvas", { "aria-hidden": "true" });
    this.held = null;
    fill(box, this.canvas);
    box.addEventListener("pointerdown", (e) => { if (e.button === 0) { box.setPointerCapture(e.pointerId); this.held = e.clientY; if (!this.size) this.#fill(FIRST); else this.#to(e); } });
    box.addEventListener("pointermove", (e) => { if (this.held === null || (typeof this.held === "number" && Math.abs(e.clientY - this.held) < 5)) return; this.held = true; this.#to(e); });
    for (const over of ["pointerup", "pointercancel"]) box.addEventListener(over, () => (this.held = null));
    box.addEventListener("keydown", (e) => {
      const at = LEVELS.findLastIndex(([size]) => size <= this.size + 1e-9), to = { ArrowUp: at + 1, ArrowRight: at + 1, ArrowDown: at - 1, ArrowLeft: at - 1, Home: 0, End: LEVELS.length - 1 }[e.key];
      if (to === undefined || e.metaKey || e.ctrlKey || e.altKey) return;
      e.preventDefault();
      this.#fill(at === 0 && to === 1 ? FIRST : LEVELS[Math.max(0, Math.min(LEVELS.length - 1, to))][0]);
    });
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.draw());
  }

  get now() { return this.hooks.off()?.drink; }
  get size() { return this.now?.noise ?? 0; }

  #to(e) {
    const { top, height } = this.box.getBoundingClientRect(), share = 1 - (e.clientY - top - 6) / (height - 12);
    this.#fill(LEVELS[Math.max(0, Math.min(LEVELS.length - 1, Math.round(share * (LEVELS.length - 1))))][0]);
  }

  #fill(size) {
    const { now } = this, last = this.hooks.off().layers.length;
    if (size === this.size) return;
    this.hooks.pour(now, size ? { ...(now ?? parse(`L1-${last}`)), noise: size, seed: now?.seed ?? 0 } : null);
  }

  draw() {
    const { now, size, box } = this, there = Boolean(this.hooks.off());
    box.hidden = !there;
    this.line.hidden = !now;
    if (!there) return;
    const known = /^(qwen4|stand-in)/.test(this.hooks.type()), name = known || !size ? nameOfNoise(size) : "Noise";
    box.setAttribute("aria-valuenow", String(Math.min(TOP, size)));
    box.setAttribute("aria-valuetext", now ? `${name}, noise ${size}` : name);
    box.title = now ? `${name}: noise ${size}` : "Pour it a drink: noise in every layer. Press or drag.";
    drawGlass(sharp(this.canvas, 34, 48), 2, 2, 30, 44, Math.min(1, size / TOP), { off: colour("off"), line: colour(now ? "off" : "muted") });
    const said = now ? format(now) : "";
    if (said === this.said) return; // so that a box in which somebody types stays
    this.said = said;
    if (now) fill(this.line,
      h("b", null, name), h("span", { title: `To what leaves each layer, noise is added that is ${size} times as large as it. That is not a share of drunkenness. ${known ? "The names come from Qwen4 35B, six draws each: at 0.2 a slipping mind, at 0.25 mostly loops." : "The steps were made for Qwen4 35B. How much this model takes: “Each layer”, “how much noise it takes”."}` }, known ? `noise ${size} × the state` : `${size} × the state`),
      h("span.gap"),
      h("button.quiet.small", { type: "button", title: `Other noise of the same size (draw ${now.seed}). It says something else.`, onclick: () => this.hooks.pour(this.now, { ...this.now, seed: this.now.seed + 1 }) }, "Another glass"),
      h("button.quiet.small", { type: "button", onclick: () => this.hooks.pour(this.now, null) }, "Pour it out"),
      moment(now.when ?? null, (when) => this.hooks.pour(this.now, { ...this.now, when: when ?? undefined })));
  }
}
