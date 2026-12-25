// The set of parts that are out. It keeps ranges, so that a million neurons cost no more than a few numbers.

import { altered, bent, change, format, parse, problem, room, where } from "./address.js";
import { timeText } from "./time.js";

/** Sorted ranges of whole numbers that do not touch. */
export class Ranges {
  constructor(list = []) { this.list = list; }
  has(n) { return this.list.some(([a, b]) => a <= n && n <= b); }
  get size() { return this.list.reduce((sum, [a, b]) => sum + b - a + 1, 0); }
  covers(a, b) { return this.list.some(([x, y]) => x <= a && b <= y); }
  overlap(a, b) { return this.list.reduce((sum, [x, y]) => sum + Math.max(0, Math.min(b, y) - Math.max(a, x) + 1), 0); }
  add(a, b) {
    this.text = null;
    const next = [];
    for (const [x, y] of this.list) {
      if (y < a - 1 || x > b + 1) next.push([x, y]);
      else { a = Math.min(a, x); b = Math.max(b, y); }
    }
    next.push([a, b]);
    this.list = next.sort((p, q) => p[0] - q[0]);
  }
  remove(a, b) {
    this.text = null;
    this.list = this.list.flatMap(([x, y]) => {
      const left = [x, Math.min(y, a - 1)], right = [Math.max(x, b + 1), y];
      return [left, right].filter(([p, q]) => p <= q);
    });
  }
  copy() { return new Ranges(this.list); }
  key() { return (this.text ??= this.list.map((r) => r.join("-")).join(",")); }
}

const CLOSED = "closed to the router";
const NUMBERED = { head: "heads", expert: "experts", neuron: "neurons", sharedNeuron: "sharedNeurons" };

/** Two bends with one name cannot stand side by side: the newer one takes the place. So a part can be doubled, noisy and out for a time at once. */
const nameOf = (p) => `${where(p)}${change(p)[0] ?? ""}${p.noise === undefined ? "" : `#${p.seed}`}${p.when ? `@${timeText(p.when)}` : ""}`;

const empty = () => ({
  flags: new Set(), // layer, attn, mlp, ple, shared
  norms: new Set(),
  heads: new Ranges(), experts: new Ranges(), neurons: new Ranges(), sharedNeurons: new Ranges(),
  expertNeurons: new Map(), // expert -> Ranges
});

export class OffSet {
  constructor(tree) {
    this.tree = tree;
    this.layers = tree.layers.map(empty);
    this.last = new Set();
    this.bends = new Map(); // nameOf -> the parsed address, for parts that stay but are changed, and for all that has a time
  }

  static from(tree, addresses) {
    const off = new OffSet(tree);
    off.unknown = off.read(addresses);
    return off;
  }

  /** Pull out a list of addresses. Gives back the ones that this model does not have. */
  read(addresses) {
    return addresses.filter((text) => {
      const p = parse(text);
      if (!p || problem(p, this.tree)) return true;
      this.set(p, true);
      return false;
    });
  }

  /** Pull a part out, or put it back. Layers of the range that have no such part are passed over. */
  set(p, out) {
    this.known = null;
    if (bent(p)) {
      this.bends.delete(nameOf(p)); // so that the newest stands last: of two held values the last one counts
      return void (out && this.bends.set(nameOf(p), p));
    }
    for (const [name, b] of this.bends) if (where(b) === where(p)) this.bends.delete(name);
    this.#mark(p, out);
  }

  /** Put a part back that is out all the time. What bends it stays: this makes room for one more bend. */
  free(p) { this.known = null; this.#mark(p, false); }

  #mark(p, out) {
    if (p.kind === "last") return void this.last[out ? "add" : "delete"](p.name);
    for (let n = p.layers[0]; n <= p.layers[1]; n++) {
      const have = room(p, this.tree.layers[n - 1]);
      if (!have || (p.a && p.a[0] >= have)) continue;
      const mine = this.layers[n - 1];
      const act = out ? "add" : "remove";
      const [a, b] = p.a ? [p.a[0], Math.min(p.a[1], have - 1)] : [];
      if (p.kind in NUMBERED) mine[NUMBERED[p.kind]][act](a, b);
      else if (p.kind === "expertNeuron") {
        const done = new Map(); // experts that were alike stay alike and share one set of ranges, so it is copied and never changed
        for (let e = a; e <= b; e++) {
          const old = mine.expertNeurons.get(e) ?? new Ranges(), key = old.key();
          let r = done.get(key);
          if (!r) { r = old.copy(); r[act](...p.b); done.set(key, r); }
          if (r.list.length) mine.expertNeurons.set(e, r);
          else mine.expertNeurons.delete(e);
        }
      } else if (p.kind === "norm") mine.norms[out ? "add" : "delete"](p.name);
      else mine.flags[out ? "add" : "delete"](p.kind);
    }
  }

  /** How a part is bent, as endings with commas: "*2, ~0.1, off@12-20", or null. Factors of the same time multiply, and a held value wins. */
  bentAt(p) {
    if (!this.bends.size) return null;
    const over = (mine, asked) => !mine || (asked && mine[0] <= asked[0] && asked[1] <= mine[1]);
    const times = new Map(), found = [];
    for (const b of this.bends.values()) {
      const same = b.kind === p.kind || (b.kind === "route" && p.kind === "expert");
      if (!same || b.name !== p.name || !over(b.layers, p.layers) || !over(b.a, p.a) || !over(b.b, p.b)) continue;
      const at = b.when ? `@${timeText(b.when)}` : "";
      if (b.kind === "route") {
        if (b.noise === undefined && !at) return CLOSED;
        found.push([at, `${b.noise === undefined ? CLOSED : change(b)}${at}`]);
        continue;
      }
      const mine = times.get(at) ?? {};
      if (b.hold !== undefined) mine.hold = b.hold;
      else if (b.times !== undefined) mine.times = (mine.times ?? 1) * b.times;
      else if (b.noise === undefined) mine.off = true;
      else (mine.noise ??= []).push(change(b));
      times.set(at, mine);
    }
    for (const [at, m] of times) {
      const first = m.off ? "off" : m.hold !== undefined ? `=${m.hold}` : m.times !== undefined ? `*${Number(m.times.toPrecision(12))}` : null;
      found.push(...[first, ...(m.off ? [] : m.noise ?? [])].filter(Boolean).map((text) => [at, text + at]));
    }
    return found.length ? found.sort((x, y) => x[0].length - y[0].length).map(([, text]) => text).join(", ") : null;
  }

  /** Is this very part out, all of it? For a bent address: is it bent in this very way? */
  has(p) {
    if (bent(p)) { const mine = this.bends.get(nameOf(p)); return Boolean(mine) && format(mine) === format(p); }
    if (p.kind === "last") return this.last.has(p.name);
    let any = false;
    for (let n = p.layers[0]; n <= p.layers[1]; n++) {
      const have = room(p, this.tree.layers[n - 1]);
      if (!have || (p.a && p.a[0] >= have)) continue;
      any = true;
      const mine = this.layers[n - 1];
      const [a, b] = p.a ? [p.a[0], Math.min(p.a[1], have - 1)] : [];
      if (p.kind in NUMBERED) { if (!mine[NUMBERED[p.kind]].covers(a, b)) return false; }
      else if (p.kind === "expertNeuron") {
        for (let e = a; e <= b; e++) if (!mine.expertNeurons.get(e)?.covers(...p.b)) return false;
      } else if (p.kind === "norm") { if (!mine.norms.has(p.name)) return false; }
      else if (!mine.flags.has(p.kind)) return false;
    }
    return any;
  }

  /** Is it silent because something around it is out? Gives the address of that, or null. */
  within(p) {
    if (p.kind === "last" || p.kind === "layer") return null;
    const n = p.layers[0], mine = this.layers[n - 1];
    if (mine.flags.has("layer")) return `L${n}`;
    if (p.kind === "head" && mine.flags.has("attn")) return `L${n}.attn`;
    const inside = ["expert", "expertNeuron", "shared", "sharedNeuron", "neuron", "route"].includes(p.kind);
    if (inside && mine.flags.has("mlp")) return `L${n}.mlp`;
    if (p.kind === "expertNeuron" && mine.experts.has(p.a[0])) return `L${n}.E${p.a[0]}`;
    if (p.kind === "expertNeuron" && this.bentAt({ kind: "expert", layers: [n, n], a: [p.a[0], p.a[0]] }) === CLOSED) return `L${n}.E${p.a[0]}.route`;
    if (p.kind === "sharedNeuron" && mine.flags.has("shared")) return `L${n}.S`;
    return null;
  }

  /** The share of an expert's neurons that are out by themselves, 0 to 1. */
  partOfExpert(n, e) {
    return (this.layers[n - 1].expertNeurons.get(e)?.size ?? 0) / this.tree.layers[n - 1].neurons;
  }

  /** The shortest list of addresses that says the same. Neighbouring layers with the same thing out become one address. */
  list() { return [...(this.known ??= this.#list())]; }

  #list() {
    const open = new Map(), done = [];
    this.layers.forEach((mine, i) => {
      const n = i + 1, here = this.#ofLayer(mine);
      for (const [key, item] of open) if (!here.has(key)) { done.push(item); open.delete(key); }
      for (const [key, p] of here) {
        const item = open.get(key);
        if (item) item.layers[1] = n;
        else open.set(key, { ...p, layers: [n, n] });
      }
    });
    done.push(...open.values());
    done.sort((p, q) => p.layers[0] - q.layers[0]);
    return [...done.map(format), ...[...this.last].map((name) => `norm.${name}`), ...[...this.bends.values()].map(format)];
  }

  #ofLayer(mine) {
    const found = new Map();
    const put = (p) => found.set(format({ ...p, layers: [0, 0] }), p);
    for (const kind of ["layer", "attn", "mlp", "ple", "shared"]) if (mine.flags.has(kind)) put({ kind });
    for (const name of mine.norms) put({ kind: "norm", name });
    for (const [kind, field] of Object.entries(NUMBERED)) for (const a of mine[field].list) put({ kind, a: [...a] });
    // experts in a row with the same neurons out are one address
    const rows = [...mine.expertNeurons].sort((x, y) => x[0] - y[0]);
    for (let i = 0; i < rows.length; ) {
      let j = i + 1;
      while (j < rows.length && rows[j][0] === rows[j - 1][0] + 1 && rows[j][1].key() === rows[i][1].key()) j++;
      for (const b of rows[i][1].list) put({ kind: "expertNeuron", a: [rows[i][0], rows[j - 1][0]], b: [...b] });
      i = j;
    }
    return found;
  }

  /** How many of each kind were pulled out, as they were pulled: a layer is one layer, not its thousand neurons. */
  counts() {
    const c = { layer: 0, attn: 0, mlp: 0, ple: 0, shared: 0, norm: this.last.size, head: 0, expert: 0, neuron: 0, bent: 0, noisy: 0, timed: 0 };
    for (const mine of this.layers) {
      for (const f of mine.flags) c[f]++;
      c.norm += mine.norms.size;
      c.head += mine.heads.size;
      c.expert += mine.experts.size;
      c.neuron += mine.neurons.size + mine.sharedNeurons.size;
      for (const r of mine.expertNeurons.values()) c.neuron += r.size;
    }
    for (const b of this.bends.values()) c[b.noise !== undefined ? "noisy" : altered(b) ? "bent" : "timed"] += this.#span(b);
    return c;
  }

  /** How many parts a bend reaches: noise in forty layers is not one part. */
  #span(b) {
    const wide = (r) => (r ? r[1] - r[0] + 1 : 1);
    return wide(b.layers) * wide(b.a) * wide(b.b);
  }

  /** The glass: noise after every layer, as a parsed address, or undefined. */
  get drink() { return [...this.bends.values()].find((b) => b.kind === "layer" && b.noise !== undefined && b.layers[0] === 1 && b.layers[1] === this.layers.length); }

  get size() { return Object.values(this.counts()).reduce((a, b) => a + b, 0); }
}

const WORDS = {
  layer: ["layer", "layers"], attn: ["attention part", "attention parts"], mlp: ["feed-forward part", "feed-forward parts"],
  ple: ["n-gram part", "n-gram parts"], shared: ["shared expert", "shared experts"], norm: ["norm", "norms"],
  head: ["head", "heads"], expert: ["expert", "experts"], neuron: ["neuron", "neurons"], bent: ["bent part", "bent parts"],
  noisy: ["noisy part", "noisy parts"], timed: ["part for a time", "parts for a time"],
};

/** "Out: 2 layers. Bent: 1. Pushed: 1" for the line above the sheet. */
export function sum(off, pushes) {
  const { bent: bends, noisy, timed, ...out } = off.counts(), parts = [], n0 = (n) => n.toLocaleString("en");
  if (Object.values(out).some(Boolean)) parts.push(`Out: ${inWords(off, false)}`);
  if (timed) parts.push(`Out for a time: ${n0(timed)}`);
  if (bends) parts.push(`Bent: ${n0(bends)}`);
  if (off.drink && noisy === off.layers.length) parts.push(`Noise ${off.drink.noise} everywhere${off.drink.when ? ", for a time" : ""}`);
  else if (noisy) parts.push(`Noisy: ${n0(noisy)}`);
  if (pushes) parts.push(`Pushed: ${pushes}`);
  return parts.join(". ");
}

/** "2 layers, 14 heads and 512 neurons", or "nothing". */
export function inWords(off, bends = true) {
  const parts = Object.entries(off.counts()).filter(([kind, n]) => n && (bends || !["bent", "noisy", "timed"].includes(kind)))
    .map(([kind, n]) => `${n.toLocaleString("en")} ${WORDS[kind][n === 1 ? 0 : 1]}`);
  if (!parts.length) return "nothing";
  return parts.length === 1 ? parts[0] : `${parts.slice(0, -1).join(", ")} and ${parts.at(-1)}`;
}
