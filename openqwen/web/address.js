// Addresses: L12, L12.attn.H3, L12.E37.N401, L10-14.attn, norm.last. Layers count from 1, everything else from 0.
// Alone, an address means out. With an ending the part stays, but bent: L12.mlp*2, L12.attn*-1, L12.N401=8, or noisy: L12~0.2, L12~0.2#7.
// L12.E37.route is the expert as a choice of the router. After all that a time can stand: L12.attn@think, L12~0.2@10-20 (time.js).

import { clock, parseTime, timeText } from "./time.js";

const R = "(\\d+)(?:-(\\d+))?";
const FORM = new RegExp(
  `^(?:L${R}(?:\\.(?:(attn)(?:\\.H${R})?|(mlp)|(ple)|norm\\.([\\w.]+)|(S)(?:\\.N${R})?|E${R}(?:\\.(?:N${R}|(route)))?|N${R}))?|norm\\.([\\w.]+))$`,
  "i",
);

/** Kinds: layer, attn, head, mlp, ple, norm, shared, sharedNeuron, expert, expertNeuron, neuron, last. */
export function parse(text) {
  const [, where, times, hold, noise, seed, time] = ENDING.exec(text.trim()) ?? [];
  const p = where && place(where), when = time === undefined ? undefined : parseTime(time);
  if (!p || when === null) return null;
  if (when) p.when = when;
  const n = Number(times ?? hold ?? noise);
  if (Number.isNaN(n)) return [times, hold, noise].some((x) => x !== undefined) ? null : p;
  if (noise !== undefined) return { ...p, noise: n, seed: Number(seed ?? 0) };
  if (hold !== undefined) return NEURON.has(p.kind) ? { ...p, hold: n } : null;
  if (n === 0) return p;
  return p.kind !== "route" ? { ...p, times: n } : null;
}
const ENDING = /^([^*=~@#]+?)(?:\*(-?[\d.]+)|=(-?[\d.]+)|~([\d.]+)(?:#(\d{1,9}))?)?(?:@(.*))?$/;

/** The part itself, without what is done to it and when. */
export const plain = (p) => ({ ...p, times: undefined, hold: undefined, noise: undefined, seed: undefined, when: undefined });

const NEURON = new Set(["neuron", "expertNeuron", "sharedNeuron"]);

/** Is something else done to the part than pulling it out? */
export const altered = (p) => p.times !== undefined || p.hold !== undefined || p.noise !== undefined || p.kind === "route";

/** Is the part still there, but changed, or out only for a time? */
export const bent = (p) => altered(p) || p.when !== undefined;

function place(text) {
  const m = FORM.exec(text);
  if (!m) return null;
  const range = (at) => (m[at] === undefined ? null : [Number(m[at]), Number(m[at + 1] ?? m[at])]);
  const layers = range(1);
  if (!layers) return { kind: "last", layers: null, name: m[19] };
  if (m[3]) return m[4] === undefined ? { kind: "attn", layers } : { kind: "head", layers, a: range(4) };
  if (m[6]) return { kind: "mlp", layers };
  if (m[7]) return { kind: "ple", layers };
  if (m[8]) return { kind: "norm", layers, name: m[8] };
  if (m[9]) return m[10] === undefined ? { kind: "shared", layers } : { kind: "sharedNeuron", layers, a: range(10) };
  if (m[16]) return { kind: "route", layers, a: range(12) };
  if (m[12] !== undefined)
    return m[14] === undefined ? { kind: "expert", layers, a: range(12) } : { kind: "expertNeuron", layers, a: range(12), b: range(14) };
  if (m[17] !== undefined) return { kind: "neuron", layers, a: range(17) };
  return { kind: "layer", layers };
}

const span = ([a, b]) => (a === b ? `${a}` : `${a}-${b}`);

/** What is done to the part, as an ending: "*2", "=8", "~0.2#7", or "" for out. */
export const change = (p) => (p.hold !== undefined ? `=${p.hold}` : p.times !== undefined ? `*${p.times}` : p.noise !== undefined ? `~${p.noise}${p.seed ? `#${p.seed}` : ""}` : "");

export const format = (p) => where(p) + change(p) + (p.when ? `@${timeText(p.when)}` : "");

/** The address without its ending. */
export function where(p) {
  if (p.kind === "last") return `norm.${p.name}`;
  const L = `L${span(p.layers)}`;
  switch (p.kind) {
    case "layer": return L;
    case "attn": case "mlp": case "ple": return `${L}.${p.kind}`;
    case "head": return `${L}.attn.H${span(p.a)}`;
    case "norm": return `${L}.norm.${p.name}`;
    case "shared": return `${L}.S`;
    case "sharedNeuron": return `${L}.S.N${span(p.a)}`;
    case "expert": return `${L}.E${span(p.a)}`;
    case "route": return `${L}.E${span(p.a)}.route`;
    case "expertNeuron": return `${L}.E${span(p.a)}.N${span(p.b)}`;
    case "neuron": return `${L}.N${span(p.a)}`;
  }
  throw new Error(`no such kind: ${p.kind}`);
}

/** How many numbered things of this kind a layer has; 0 when it has none. For the unnumbered parts 1 or 0. */
export function room(p, layer) {
  switch (p.kind) {
    case "layer": case "attn": case "mlp": return 1;
    case "head": return layer.heads;
    case "ple": return layer.ple ? 1 : 0;
    case "norm": return layer.norms.includes(p.name) ? 1 : 0;
    case "shared": return layer.shared ? 1 : 0;
    case "sharedNeuron": return layer.shared ? layer.sharedNeurons : 0;
    case "expert": case "expertNeuron": case "route": return layer.mlp === "experts" ? layer.experts : 0;
    case "neuron": return layer.mlp === "dense" ? layer.neurons : 0;
  }
  return 0;
}

/** The core counts all neurons of a layer together. Here `neurons` is what one expert has, or the whole dense part. */
export const tidy = (tree) => ({
  ...tree,
  layers: tree.layers.map((l) => ({ ...l, neurons: l.expert_neurons || l.neurons, sharedNeurons: l.shared_neurons ?? 0 })),
});

const NAMES = {
  head: "head", ple: "n-gram part", norm: "norm of that name", shared: "shared expert", sharedNeuron: "shared expert",
  expert: "experts", expertNeuron: "experts", route: "experts", neuron: "neurons straight in the layer: they are in its experts",
};

/** What is wrong with a parsed address for this model, as a sentence, or null. A range of layers may skip layers without the part. */
export function problem(p, tree) {
  const size = Math.abs(p.times ?? p.hold ?? p.noise ?? 0);
  if (p.noise === 0) return "Noise of size 0 changes nothing.";
  if (size > 1e6 || (size && size < 1e-6)) return `The number is too ${size > 1 ? "large" : "small"}.`;
  if (p.kind === "last") return tree.norms.includes(p.name) ? null : `This model has no norm called ${p.name} after its last layer.`;
  const count = tree.layers.length;
  for (const r of [p.layers, p.a, p.b]) if (r && r[0] > r[1]) return `${span(r)} runs backwards.`;
  if (p.layers[0] < 1 || p.layers[1] > count) return `This model has layers 1 to ${count}.`;
  const layers = tree.layers.slice(p.layers[0] - 1, p.layers[1]);
  const most = Math.max(...layers.map((l) => room(p, l)));
  const they = layers.length > 1 ? "These layers have" : `Layer ${p.layers[0]} has`;
  if (most === 0) return `${they} no ${NAMES[p.kind]}.`;
  if (p.a && p.a[1] >= most) {
    const what = { head: "heads", expert: "experts", expertNeuron: "experts", route: "experts" }[p.kind] ?? "neurons";
    return `${they} ${what} 0 to ${most - 1}.`;
  }
  if (bent(p)) { // it goes to the core as it is written, so every layer must have all of it
    const lacks = layers.find((l) => room(p, l) <= (p.a?.[1] ?? 0));
    if (lacks) return `Layer ${lacks.n} has no ${where({ ...p, layers: [0, 0] }).slice(3)}. Give each layer that has it an address of its own.`;
  }
  if (p.b && p.b[1] >= layers[0].neurons) return `An expert has neurons 0 to ${layers[0].neurons - 1}.`;
  return null;
}

/** What a person types in the box: addresses with commas or spaces between them, or bare numbers such as 12.37.401.
 *  Gives {parts, error}. */
export function read(text, tree) {
  const words = text.split(/[\s,;]+/).filter(Boolean);
  const parts = [];
  for (const word of words) {
    const p = parse(word) ?? bare(word, tree), [, time] = word.split("@");
    if (!p && time !== undefined && parseTime(time) === null) return { parts: [], error: `“@${time}” is not a time. ${clock}` };
    if (!p) return { parts: [], error: `“${word}” is not an address. Try L12, L12.attn or L12.${dense(tree) ? "N401" : "E37.N401"}.` };
    p.name &&= match(p, tree);
    const wrong = problem(p, tree);
    if (wrong) return { parts: [], error: wrong };
    parts.push(p);
  }
  return { parts, error: null };
}

const dense = (tree) => tree.layers[0].mlp === "dense";

/** Names of norms are written as the model has them, whatever case was typed. */
function match(p, tree) {
  const names = p.layers ? tree.layers.flatMap((l) => l.norms) : tree.norms;
  return names.find((n) => n.toLowerCase() === p.name.toLowerCase()) ?? p.name;
}

function bare(word, tree) {
  const m = /^(\d+)(?:\.(\d+))?(?:\.(\d+))?$/.exec(word);
  if (!m) return null;
  const [l, a, b] = [m[1], m[2], m[3]];
  if (a === undefined) return parse(`L${l}`);
  if (dense(tree)) return b === undefined ? parse(`L${l}.N${a}`) : null;
  return parse(b === undefined ? `L${l}.E${a}` : `L${l}.E${a}.N${b}`);
}

/** One short line that says what a part is. */
export function about(p, tree) {
  if (p.kind === "last") return "A norm after the last layer. It evens out the size of the numbers before the next word is chosen.";
  const l = tree.layers[p.layers[0] - 1];
  const linear = l.attention === "linear";
  switch (p.kind) {
    case "layer": return "One step of the model. Pulled out, what comes in goes on unchanged.";
    case "attn": return linear
      ? "Linear attention: it carries a running summary of the words so far."
      : "Full attention: it looks back at the words so far and picks what it needs.";
    case "head": return `One of ${l.heads} heads. Each one reads the words so far in its own way.`;
    case "mlp": return l.mlp === "experts"
      ? `The feed-forward part: ${l.experts} experts. A router sends each word to ${l.chosen || "a few"} of them.`
      : `The feed-forward part: ${l.neurons.toLocaleString("en")} neurons work on each word by itself.`;
    case "expert": return `One of ${l.experts} experts, a small network of ${l.neurons} neurons. It works only when the router picks it.`;
    case "shared": return `The shared expert: ${l.neurons} neurons that work on every word.`;
    case "ple": return "The n-gram part: it looks up the last few words together in a large table.";
    case "norm": return "A norm: it evens out the size of the numbers. Pulled out, they pass as they are.";
    case "route": return "The expert as a choice of the router. Closed, the router takes the next best one.";
    default: return "One neuron: a single number for each word. Pulled out, it is always 0.";
  }
}
