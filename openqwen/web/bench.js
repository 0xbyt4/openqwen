// One layer, opened in its place: its heads, norms, experts and neurons, each one large enough to be hit.

import { format } from "./address.js";
import { colour, fill, h, sharp } from "./dom.js";

export class Bench {
  constructor(l, tree, hooks) {
    this.l = l;
    this.n = l.n;
    this.hooks = hooks;
    this.fields = [];
    this.expert = 0; // a number, or "S" for the shared expert
    const layers = [l.n, l.n];
    const part = (kind, more) => ({ kind, layers, ...more });
    this.heads = this.#field({ count: l.heads, columns: () => l.heads, high: 20, ink: "attn", numbers: true, part: (a, b) => part("head", { a: [a, b] }), name: `Heads of layer ${l.n}` });
    const experts = l.mlp === "experts";
    if (experts) {
      this.experts = this.#field({
        count: l.experts, columns: () => 32, high: 15, ink: "mlp", numbers: true, name: `Experts of layer ${l.n}`,
        part: (a, b) => part("expert", { a: [a, b] }), open: (k) => this.#pick(k), chosen: () => this.expert,
      });
    }
    this.neurons = this.#field({
      count: l.neurons, columns: () => (l.neurons > 1024 ? 128 : 64), high: l.neurons > 1024 ? 7 : 11, ink: "mlp", ruler: true, name: "Neurons",
      part: (a, b) => this.expert === "S" ? part("sharedNeuron", { a: [a, b] }) : experts ? part("expertNeuron", { a: [this.expert, this.expert], b: [a, b] }) : part("neuron", { a: [a, b] }),
    });
    const lever = (p, text) => h("button.lever", { type: "button", "data-a": format(p) }, h("span.peg", { "aria-hidden": "true" }), h("span", null, text));
    this.expertLever = h("span");
    this.lever = lever;
    this.el = h("div.bench", { role: "group", "aria-label": `Layer ${l.n}, opened` },
      h("div.bench-head", null, h("strong", null, `Layer ${l.n}`), lever(part("layer"), "whole layer"), lever(part("attn"), `${l.attention} attention`), lever(part("mlp"), "feed-forward"),
        l.ple ? lever(part("ple"), "n-gram part") : null, h("span.gap"), h("button.quiet.small", { type: "button", onclick: () => hooks.close() }, "Close")),
      h("div.bench-part", null, h("span.label", null, "Heads"), this.heads.canvas),
      h("div.bench-part", null, h("span.label", null, "Norms"), h("span.norms", null, l.norms.map((name) => lever(part("norm", { name }), name)))),
      experts ? h("div.bench-part", null, h("span.label", null, "Experts"), this.experts.canvas) : null,
      h("div.bench-part", null, h("span.label", null, "Neurons"), h("div.stack", null, experts ? this.expertLever : null, this.neurons.canvas)));
    this.el.addEventListener("keydown", (e) => { if (e.key === "Escape") { e.stopPropagation(); hooks.close(); } });
  }

  #field(options) {
    const field = new Field(options, this.hooks);
    this.fields.push(field);
    return field;
  }

  #pick(expert) {
    this.expert = expert;
    const layers = [this.n, this.n];
    const own = expert === "S" ? { kind: "shared", layers } : { kind: "expert", layers, a: [expert, expert] };
    const shared = this.l.shared && expert !== "S" ? h("button.quiet.small", { type: "button", onclick: () => this.#pick("S") }, "Show the shared expert") : null;
    fill(this.expertLever, this.lever(own, expert === "S" ? "shared expert" : `expert ${expert}`), shared ?? "");
    this.hooks.redraw();
  }

  /** Go to a part of this layer. */
  show(part, off) {
    this.off = off;
    if (this.experts) {
      const shared = part?.kind === "shared" || part?.kind === "sharedNeuron";
      this.#pick(shared ? "S" : ["expert", "expertNeuron"].includes(part?.kind) ? part.a[0] : this.expert);
    }
    const [field, at] = {
      head: [this.heads, part?.a], expert: [this.experts, part?.a], expertNeuron: [this.neurons, part?.b],
      sharedNeuron: [this.neurons, part?.a], neuron: [this.neurons, part?.a],
    }[part?.kind] ?? [];
    requestAnimationFrame(() => {
      this.draw(this.off);
      if (field) field.point(at[0], true);
      else this.el.querySelector(".lever").focus({ preventScroll: true });
    });
  }

  draw(off) {
    this.off = off;
    for (const f of this.fields) f.draw(off);
  }
}

/** A field of cells on a canvas. The mouse pulls cells, dragging pulls more, the arrow keys walk, Space pulls, Enter opens. */
class Field {
  constructor(options, hooks) {
    Object.assign(this, options);
    this.hooks = hooks;
    this.cursor = 0;
    this.left = options.ruler ? 34 : 0;
    this.canvas = h("canvas.field", { tabIndex: 0, role: "application", "aria-label": `${options.name}. Arrow keys walk, Space pulls out or puts back${options.open ? ", Enter opens" : ""}.` });
    const c = this.canvas;
    c.addEventListener("pointermove", (e) => this.#move(e));
    c.addEventListener("pointerleave", () => { this.hover = null; this.draw(); });
    c.addEventListener("pointerdown", (e) => this.#press(e));
    c.addEventListener("pointerup", () => (this.paint = null));
    c.addEventListener("focus", () => { this.focused = c.matches(":focus-visible"); this.draw(); if (this.focused) this.hooks.ask(this.part(this.cursor, this.cursor)); });
    c.addEventListener("blur", () => { this.focused = false; this.draw(); });
    c.addEventListener("keydown", (e) => this.#key(e));
    new ResizeObserver(() => this.draw()).observe(c);
  }

  #at(e) {
    const box = this.canvas.getBoundingClientRect(), cols = this.columns();
    const x = Math.floor((e.clientX - box.left - this.left) / ((box.width - this.left) / cols)), y = Math.floor((e.clientY - box.top) / this.high);
    const k = y * cols + x;
    return x >= 0 && x < cols && y >= 0 && k < this.count ? k : null;
  }

  #move(e) {
    const k = this.#at(e);
    if (k === this.hover) return;
    this.hover = k;
    if (k !== null) {
      if (this.paint) {
        // a quick drag jumps over cells: take the ones in between when they are in one line
        const from = this.paint.last, near = Math.abs(k - from) < this.columns();
        this.hooks.toggle(this.part(near ? Math.min(from, k) : k, near ? Math.max(from, k) : k), this.paint.out);
        this.paint.last = k;
      }
      this.hooks.ask(this.part(k, k), this.open ? "Press to see its neurons." : "");
    }
    this.draw();
  }

  #press(e) {
    const k = this.#at(e);
    if (k === null || e.button !== 0) return;
    this.cursor = k;
    if (this.open && !e.altKey) return this.open(k);
    const out = !this.off.has(this.part(k, k));
    this.paint = { out, last: k };
    this.canvas.setPointerCapture(e.pointerId);
    this.hooks.toggle(this.part(k, k), out);
  }

  #key(e) {
    const cols = this.columns();
    const step = { ArrowLeft: -1, ArrowRight: 1, ArrowUp: -cols, ArrowDown: cols, Home: -this.count, End: this.count }[e.key];
    if (step !== undefined) this.point(Math.max(0, Math.min(this.count - 1, Math.abs(step) === cols && (this.cursor + step < 0 || this.cursor + step >= this.count) ? this.cursor : this.cursor + step)));
    else if (e.key === " ") this.hooks.toggle(this.part(this.cursor, this.cursor), !this.off.has(this.part(this.cursor, this.cursor)));
    else if (e.key === "Enter" && this.open) this.open(this.cursor);
    else return;
    e.preventDefault();
  }

  point(k, focus) {
    this.cursor = k;
    if (focus) this.canvas.focus({ preventScroll: true });
    this.focused = true;
    this.hooks.ask(this.part(k, k));
    this.draw();
  }

  draw(off = this.off) {
    this.off = off;
    const width = this.canvas.clientWidth;
    if (!width || !off) return;
    const cols = this.columns(), step = (width - this.left) / cols, rows = Math.ceil(this.count / cols);
    const pen = sharp(this.canvas, width, rows * this.high + 1);
    const ink = colour(this.ink), soft = colour(`${this.ink}-soft`), red = colour("off"), gone = colour("gone"), text = colour("ink"), muted = colour("muted");
    const gap = step > 7 ? 1.5 : 0.8, chosen = this.chosen?.();
    const number = this.numbers && step >= 14;
    pen.font = `${step >= 22 ? 10 : 8.5}px "DIN Alternate", sans-serif`;
    pen.textAlign = "center";
    pen.textBaseline = "middle";
    // what is around these cells is asked once, not for each of thousands of cells
    const probe = this.part(0, 0), first = off.within(probe);
    for (let k = 0; k < this.count; k++) {
      const x = this.left + (k % cols) * step, y = Math.floor(k / cols) * this.high, w = step - gap, high = this.high - gap;
      const part = this.part(k, k), out = off.has(part), silent = !out && first;
      pen.fillStyle = out ? red : silent ? gone : number ? soft : ink;
      pen.fillRect(x, y, w, high);
      if (part.kind === "expert" && !out && !silent) {
        const share = off.partOfExpert(part.layers[0], k);
        if (share) { pen.fillStyle = red; pen.fillRect(x, y + high - 3, Math.max(3, w * share), 3); }
      }
      const bend = !out && !silent && off.bentAt(part);
      if (bend) { pen.strokeStyle = red; pen.lineWidth = 2.5; pen.strokeRect(x + 1.25, y + 1.25, w - 2.5, high - 2.5); }
      if (number) { pen.fillStyle = out ? colour("on-off") : silent ? muted : text; pen.fillText(String(k), x + w / 2, y + high / 2 + 0.5); }
      if (k === chosen) { pen.strokeStyle = text; pen.lineWidth = 2; pen.strokeRect(x + 1, y + 1, w - 2, high - 2); }
    }
    if (this.left) {
      pen.fillStyle = muted;
      pen.font = '9.5px "DIN Alternate", sans-serif';
      pen.textAlign = "right";
      const every = Math.max(1, Math.ceil(12 / this.high));
      for (let r = 0; r < rows; r += every) pen.fillText(String(r * cols), this.left - 6, r * this.high + this.high / 2);
    }
    for (const [k, show] of [[this.hover, true], [this.cursor, this.focused]]) {
      if (!show || k === null || k === undefined) continue;
      const x = this.left + (k % cols) * step, y = Math.floor(k / cols) * this.high;
      pen.strokeStyle = text;
      pen.lineWidth = 1.5;
      pen.strokeRect(x - 0.75, y - 0.25, step - gap + 1.5, this.high - gap + 1);
    }
  }
}
