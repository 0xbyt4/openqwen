// The whole model on one sheet: one row for each layer, in order. A peg pulls its part out; a strip opens the layer.

import { format, parse } from "./address.js";
import { Bench } from "./bench.js";
import { colour, fill, h, sharp } from "./dom.js";

const still = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

export class Sheet {
  /** hooks: toggle(part, out), ask(part), word(n) */
  constructor(root, hooks) {
    this.root = root;
    this.hooks = hooks;
    this.rows = [];
    this.marginRows = null;
    root.addEventListener("pointerdown", (e) => this.#press(e));
    root.addEventListener("pointerover", (e) => this.#over(e));
    root.addEventListener("focusin", (e) => this.#over(e));
    root.addEventListener("click", (e) => this.#click(e));
    root.addEventListener("keydown", (e) => this.#key(e));
    addEventListener("pointerup", () => (this.paint = null));
    addEventListener("pointercancel", () => (this.paint = null));
    new ResizeObserver(() => this.#fit()).observe(root);
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => this.draw());
  }

  /** Draw the tree. `pencil`: the weights are not there yet, the rows are only outlines. */
  setTree(tree, off, pencil, pushes = []) {
    this.pushed = new Set(pushes.map((p) => p.layer));
    const same = this.tree && JSON.stringify(this.tree.layers) === JSON.stringify(tree.layers);
    this.tree = tree;
    this.off = off;
    this.root.classList.toggle("pencil", pencil);
    if (same) return this.draw();
    this.bench = null;
    this.marginRows = null;
    const most = Math.max(...tree.layers.map((l) => l.norms.length));
    this.root.style.setProperty("--norms", most);
    this.root.classList.toggle("has-shared", tree.layers.some((l) => l.shared));
    this.root.classList.toggle("has-ple", tree.layers.some((l) => l.ple));
    this.rows = tree.layers.map((l) => this.#row(l));
    this.head = h("div.sheet-head", { "aria-hidden": "true" },
      h("span"), h("span", null, "layer"), h("span.c-attn", null, "attention"), h("span.c-norm", null, "norms"),
      h("span.c-ple", null, "n-gram"), h("span.c-mlp", null, tree.layers[0].mlp === "experts" ? "feed-forward: experts" : "feed-forward: neurons"),
      (this.marginHead = h("span.c-margin")));
    this.last = h("div.row.last", { role: "row" },
      h("span"), h("span.num", { "aria-hidden": "true" }, "out"),
      h("span.last-norms", null, tree.norms.map((name) => this.#peg({ kind: "last", layers: null, name }, `Last norm ${name}`)), h("span.faint", null, "last norm, then the words")));
    fill(this.root, this.head, ...this.rows.map((r) => r.el), this.last);
    this.rows[0].el.querySelector("button").tabIndex = 0;
    if (!still()) this.rows.forEach((r, i) => { r.el.classList.add("arrive"); r.el.style.animationDelay = `${i * 45}ms`; });
    this.#fit();
  }

  #peg(part, label, look = "") {
    return h(`button.peg${look && `.${look}`}`, { type: "button", tabIndex: -1, "data-a": format(part), "aria-label": label });
  }

  #row(l) {
    const layers = [l.n, l.n];
    const strip = (kind, label) => h(`button.strip.${kind}`, { type: "button", tabIndex: -1, "data-open": l.n, "data-kind": kind, "aria-label": label }, h("canvas"));
    const heads = strip("heads", `Open layer ${l.n}: ${l.heads} heads`);
    const inner = strip("inner", `Open layer ${l.n}: ${l.mlp === "experts" ? `${l.experts} experts` : `${l.neurons} neurons`}`);
    const margin = h("button.margin", { type: "button", tabIndex: -1, "data-margin": l.n, hidden: true });
    const el = h(`div.row.${l.attention}`, { role: "row" },
      this.#peg({ kind: "layer", layers }, `Layer ${l.n}`),
      h("span.num", { "data-open": l.n }, String(l.n)),
      h("span.c-attn", null, this.#peg({ kind: "attn", layers }, `Attention of layer ${l.n}`), heads),
      h("span.c-norm", null, l.norms.map((name) => this.#peg({ kind: "norm", layers, name }, `Norm ${name} of layer ${l.n}`))),
      h("span.c-ple", null, l.ple ? this.#peg({ kind: "ple", layers }, `N-gram part of layer ${l.n}`) : null),
      h("span.c-mlp", null, this.#peg({ kind: "mlp", layers }, `Feed-forward part of layer ${l.n}`),
        l.shared ? this.#peg({ kind: "shared", layers }, `Shared expert of layer ${l.n}`, "shared") : null, inner),
      margin);
    return { el, l, heads, inner, margin };
  }

  #fit() {
    if (!this.rows.length) return;
    const free = this.root.clientHeight - 24 - 14;
    const row = Math.max(13, Math.min(26, Math.floor(free / (this.rows.length + 1))));
    this.high = row - 4;
    if (this.#size !== `${row}/${this.root.clientWidth}`) {
      this.#size = `${row}/${this.root.clientWidth}`;
      this.root.style.setProperty("--row", `${row}px`);
      this.draw();
    }
  }
  #size = "";

  update(off, pushes = []) {
    this.pushed = new Set(pushes.map((p) => p.layer));
    this.off = off;
    this.draw();
  }

  draw() {
    cancelAnimationFrame(this.frame);
    this.frame = requestAnimationFrame(() => this.#draw());
  }

  #draw() {
    if (!this.rows.length) return;
    const ink = { attn: colour("attn"), mlp: colour("mlp"), off: colour("off"), gone: colour("gone") };
    for (const peg of this.root.querySelectorAll("[data-a]")) this.#state(peg);
    // sizes first, then the drawing: reading and writing in turns would lay out the page again for each row
    const sizes = this.rows.map((r) => [r.heads.clientWidth, r.inner.clientWidth]);
    this.rows.forEach((r, i) => {
      const n = r.l.n, mine = this.off.layers[n - 1], [headsWide, innerWide] = sizes[i], high = this.high;
      const layerOut = mine.flags.has("layer");
      const bends = (kind) => (this.off.bends.size ? (k) => this.off.bentAt({ kind, layers: [n, n], a: [k, k] }) : () => null);
      r.el.classList.toggle("out", layerOut);
      r.el.classList.toggle("pushed", this.pushed.has(n));
      const drunk = this.#shake(n);
      const attnOut = layerOut || mine.flags.has("attn"), mlpOut = layerOut || mine.flags.has("mlp");
      bars(r.heads.firstChild, headsWide, high, r.l.heads, (k) => (attnOut || mine.heads.has(k) ? 1 : 0), ink.attn, ink, r.l.attention === "full" ? 1 : 0.55, bends("head"), drunk);
      if (r.l.mlp === "experts") {
        bars(r.inner.firstChild, innerWide, high, r.l.experts, (k) => (mlpOut || mine.experts.has(k) ? 1 : this.off.partOfExpert(n, k)), ink.mlp, ink, 1, bends("expert"), drunk);
      } else {
        const size = 16, count = Math.ceil(r.l.neurons / size);
        bars(r.inner.firstChild, innerWide, high, count, (k) => (mlpOut ? 1 : mine.neurons.overlap(k * size, k * size + size - 1) / size), ink.mlp, ink, 1, undefined, drunk);
      }
    });
    this.bench?.draw(this.off);
  }

  /** How much the bars of a layer tremble: the noise on it, as [size, draw]. */
  #shake(n) {
    const noisy = [...this.off.bends.values()].filter((b) => b.noise !== undefined && b.kind === "layer" && b.layers[0] <= n && n <= b.layers[1]);
    return noisy.length ? [Math.min(0.85, noisy.reduce((sum, b) => sum + b.noise, 0) * 1.6), noisy[0].seed * 97 + n] : null;
  }

  #state(peg) {
    const part = parse(peg.dataset.a), out = this.off.has(part), within = !out && this.off.within(part), bend = this.off.bentAt(part);
    peg.classList.toggle("is-out", out);
    peg.classList.toggle("is-within", Boolean(within));
    peg.classList.toggle("is-bent", !out && !within && Boolean(bend));
    peg.classList.toggle("is-timed", !out && !within && Boolean(bend) && bend.split(", ").every((b) => b.includes("@")));
    peg.setAttribute("aria-pressed", String(out));
  }

  #press(e) {
    const peg = e.target.closest?.("[data-a]");
    if (!peg || e.button !== 0) return;
    const part = parse(peg.dataset.a);
    this.paint = { kind: part.kind, name: part.name, out: !this.off.has(part) };
    this.hooks.toggle(part, this.paint.out);
    if (e.target.hasPointerCapture(e.pointerId)) e.target.releasePointerCapture(e.pointerId); // a finger holds its first peg, and could not paint
  }

  #over(e) {
    const at = e.target.closest?.("[data-a], [data-open], [data-margin]");
    if (!at) return;
    if (at.dataset.a) {
      const part = parse(at.dataset.a);
      if (this.paint && e.type === "pointerover" && part.kind === this.paint.kind && this.off.has(part) !== this.paint.out) this.hooks.toggle(part, this.paint.out);
      this.hooks.ask(part);
    } else if (at.dataset.open) {
      const n = Number(at.dataset.open), kind = { heads: "attn", inner: "mlp" }[at.dataset.kind] ?? "layer";
      this.hooks.ask({ kind, layers: [n, n] }, "Press to open the layer.");
    }
  }

  #click(e) {
    const opener = e.target.closest("[data-open]"), peg = e.target.closest("[data-a]"), margin = e.target.closest("[data-margin]");
    if (peg && e.detail === 0) { // from the keyboard; the mouse has already done it at the press
      const part = parse(peg.dataset.a);
      this.hooks.toggle(part, !this.off.has(part));
    } else if (opener) {
      const n = Number(opener.dataset.open);
      if (this.bench?.n === n) this.close();
      else this.open(n, opener.dataset.kind === "heads" ? { kind: "head", layers: [n, n], a: [0, 0] } : null);
    } else if (margin) this.hooks.word(Number(margin.dataset.margin));
  }

  #key(e) {
    if (e.target.tagName !== "BUTTON" || e.target.closest(".bench")) return;
    const step = { ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1], Home: [0, -99], End: [0, 99] }[e.key];
    if (!step || e.metaKey || e.ctrlKey || e.altKey) return;
    e.preventDefault();
    const all = [...this.root.querySelectorAll(".row")];
    const row = e.target.closest(".row"), stops = (r) => [...r.querySelectorAll("button")].filter((b) => b.offsetParent);
    let to;
    if (step[1]) {
      const mine = stops(row);
      to = mine[Math.max(0, Math.min(mine.length - 1, mine.indexOf(e.target) + step[1]))];
    } else {
      const next = all[all.indexOf(row) + step[0]];
      if (!next) return;
      const x = e.target.getBoundingClientRect().left; // the nearest thing above or below, as the eye expects
      to = stops(next).sort((a, b) => Math.abs(a.getBoundingClientRect().left - x) - Math.abs(b.getBoundingClientRect().left - x))[0];
    }
    if (!to) return;
    e.target.tabIndex = -1;
    to.tabIndex = 0;
    to.focus();
  }

  /** Open a layer in its place, at one part of it if one is given. */
  open(n, part) {
    if (this.bench?.n !== n) {
      this.close();
      const row = this.rows[n - 1];
      this.bench = new Bench(row.l, this.tree, { ...this.hooks, close: () => { this.close(); row.inner.focus(); } });
      row.el.after(this.bench.el);
      row.el.classList.add("open");
    }
    this.bench.show(part, this.off);
    this.draw();
    const box = this.root.getBoundingClientRect(), end = this.bench.el.getBoundingClientRect().bottom;
    if (end > box.bottom) this.rows[n - 1].el.scrollIntoView({ block: "start", behavior: still() ? "auto" : "smooth" });
  }

  close() {
    if (!this.bench) return;
    this.rows[this.bench.n - 1].el.classList.remove("open");
    this.bench.el.remove();
    this.bench = null;
  }

  /** A column of words beside the layers: {title, close, rows: Map(n -> {text, note, mark, faint, attn, mlp})}, or null. */
  margin(what) {
    this.marginRows = what;
    this.root.classList.toggle("with-margin", Boolean(what));
    this.marginHead.replaceChildren();
    if (what) this.marginHead.append(h("span", { title: what.title }, what.title), h("button.quiet.small", { type: "button", onclick: what.close }, "Close"));
    for (const r of this.rows) this.marginRow(r.l.n);
    this.#size = "";
    this.#fit();
  }

  marginRow(n) {
    const { margin } = this.rows[n - 1], row = this.marginRows?.rows.get(n);
    margin.hidden = !this.marginRows;
    margin.replaceChildren();
    if (!row) return void margin.classList.remove("mark", "faint-row");
    margin.classList.toggle("mark", Boolean(row.mark));
    margin.classList.toggle("faint-row", Boolean(row.faint));
    margin.title = row.title ?? "";
    if (row.bar !== undefined) { const bar = h("i.margin-bar"); bar.style.width = `${Math.round(Math.max(0, Math.min(1, row.bar)) * 100)}%`; margin.append(h("span.margin-bars", null, bar)); }
    margin.append(h("span.said", null, row.text), row.note ? h("span.note", null, row.note) : "");
  }
}

/** A row of small bars: full height when the part is there, a mark in the off colour where it is out. */
function bars(canvas, width, height, count, out, ink, inks, tall, bend = () => null, drunk = null) {
  if (!width) return;
  const pen = sharp(canvas, width, height);
  // two lines of bars when one line would make them too thin to see
  const lines = width / count < 1.6 ? 2 : 1;
  const each = Math.ceil(count / lines), step = width / each, high = height / lines;
  const gap = step >= 3 ? 1 : step >= 2 ? 0.6 : 0.35;
  for (let k = 0; k < count; k++) {
    const x = (k % each) * step, y = Math.floor(k / each) * high, share = out(k);
    const luck = drunk ? Math.abs(Math.sin((k + 1) * 12.9898 + drunk[1] * 78.233) * 43758.5453) % 1 : 0;
    const inner = high - (lines > 1 ? 1 : 0), h1 = inner * tall * (drunk ? 1 - drunk[0] * luck : 1), top = y + (inner - h1);
    if (share >= 1) {
      pen.fillStyle = inks.gone;
      pen.fillRect(x, y, step - gap, inner);
      pen.fillStyle = inks.off;
      pen.fillRect(x, y + inner - 2, step - gap, 2);
    } else {
      pen.fillStyle = bend(k) ? inks.off : ink;
      pen.fillRect(x, top, step - gap, h1);
      if (share > 0) {
        pen.fillStyle = inks.off;
        pen.fillRect(x, top, step - gap, Math.max(2.5, h1 * share));
      }
    }
  }
}

