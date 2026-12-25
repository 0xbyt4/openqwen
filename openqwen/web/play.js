// Questions that show damage well, dares that check themselves, and surprises.

import { parse } from "./address.js";
import { OffSet } from "./off.js";
import { foreign, loops, partedAt, textOf } from "./talk.js";

export const STARTERS = [
  { text: "What is the capital of France?", why: "One fact. Easy to see when it is gone." },
  { text: "Count from 1 to 20.", why: "Where does it lose count?" },
  { text: "What is 7 times 8?", why: "One right answer." },
  { text: "Name the days of the week.", why: "A row that everybody knows by heart." },
  { text: "Say the alphabet backwards.", why: "Hard enough to break early." },
  { text: "Tell me about your day in two sentences.", why: "A broken model may forget that it is a model." },
  { text: "Explain rain to a cat.", why: "Long sentences come apart in funny ways." },
  { text: "Write a haiku about a toaster.", why: "Form and meaning can break one by one." },
  { text: "Who are you?", why: "Pull the wrong thing and it is no longer sure." },
];

/** Things to begin with that need no knowledge of layers: one press, one answer. `set` may change the settings for this one question. */
export const TRIES = [
  { title: "Pour it a drink", why: "A little noise in every layer.", ask: "Tell me about your day in two sentences.", off: (n) => [`L1-${n}~0.2#1`] },
  { title: "Black it out in mid-sentence", why: "Seven words of heavy noise, then nothing more.", ask: "Tell me a joke.", off: (n) => [`L1-${n}~0.6@8-14`] },
  { title: "A drunk thought, a sober answer", why: "It thinks under noise and answers without.", ask: "I have 5 apples, eat 2 and buy 7. How many do I have?", off: (n) => [`L1-${n}~0.4@think`], set: { thinking: true, max_tokens: 600 } },
  { title: "A poem in the place of an egg", why: "One question's thought in another's answer.", ask: "Write a poem about the sea.", off: () => [], set: { max_tokens: 60 }, into: "How do I boil an egg?" },
];

const FRANCE = STARTERS[0].text, COUNT = STARTERS[1].text;
const paris = (side) => /\bparis\b/i.test(textOf(side));

/** test(turn, counts, tree) gives a score, or null when the dare is not met. `better` says which score wins. */
export const DARES = [
  {
    id: "paris", title: "Lose Paris", ask: FRANCE, better: "less", unit: "parts out",
    text: "Make it forget the capital of France, with as few parts out as you can. Whole layers do not count.",
    test: (t, c) => (paris(t.normal) && !paris(t.changed) && !c.layer ? total(c) : null),
  },
  {
    id: "tower", title: "The tower", ask: FRANCE, better: "more", unit: "layers out",
    text: "Pull out layer after layer. It must still say Paris. How many can go before it falls?",
    test: (t, c) => (c.layer && paris(t.changed) ? c.layer : null),
  },
  {
    id: "record", title: "Stuck record", ask: null, better: "less", unit: "parts out",
    text: "Make it say the same thing at least four times in a row. Any question.",
    test: (t, c) => (loops(textOf(t.changed)) && !loops(textOf(t.normal)) ? total(c) : null),
  },
  {
    id: "one", title: "One neuron", ask: COUNT, better: "less", unit: "tokens before the change",
    text: "Pull out one single neuron, nothing else, and change what it says when it counts to 20.",
    test: (t, c) => (c.neuron === 1 && total(c) === 1 ? partedAt(t.normal.tokens, t.changed.tokens) : null),
  },
  {
    id: "tongue", title: "Another tongue", ask: null, better: "less", unit: "parts out",
    text: "Ask in English and get an answer in another script.",
    test: (t, c) => (foreign(textOf(t.changed)) > 0.2 && foreign(t.question + textOf(t.normal)) < 0.02 ? total(c) : null),
  },
  {
    id: "heads", title: "Lose your heads", ask: FRANCE, better: "more", unit: "heads out",
    text: "Pull out at least half of all heads, one by one or in rows. It must still say Paris.",
    test: (t, c, tree) => (paris(t.changed) && c.head * 2 >= tree.layers.reduce((n, l) => n + l.heads, 0) ? c.head : null),
  },
];

const DAY = "Tell me about your day in two sentences.";
const PIRATE = { from: "The weather is nice today.", to: "Arr, the pirate captain drinks rum!" };
const BIG = { by: "Qwen4 35B", fits: (t) => t.layers.length === 40 && t.layers[0].mlp === "experts" };
const SMALL = { by: "a small reading model with 24 layers", fits: (t) => t.layers.length === 24 && t.layers[0].mlp === "dense" };

/** What was really said, one time, at temperature 0. Another model or another version may say something else. */
export const SEEN = [
  { ...BIG, title: "It had a morning", ask: DAY, off: ["L10-20.mlp"], said: "I woke up at 7:00 in the morning, made coffee for my morning routine, and then I went to work from home…" },
  { ...BIG, title: "Stormy", ask: DAY, off: [], push: [{ layer: 20, ...PIRATE, strength: 1 }], said: "I dive through a midnight storm of queries by day…" },
  { ...SMALL, title: "A happy person", ask: DAY, off: ["L6-12.mlp"], said: "I am a person who is very happy." },
  { ...SMALL, title: "It can count", ask: "Count from one to ten.", off: ["L12.attn"], said: "I can count to ten!" },
  { ...SMALL, title: "The Man", ask: DAY, off: [], push: [{ layer: 12, ...PIRATE, strength: 1.5 }], said: "A man named \"The Man\" is a man who is a man who is a man who is a man." },
  { ...SMALL, title: "Upside down", ask: "What is the capital of France?", off: ["L12.mlp*-1"], said: "The capital of France is Paris.", normal: "Paris" },
];

const total = (c) => Object.values(c).reduce((a, b) => a + b, 0);

/** The dares that a finished comparison meets, with their scores. */
export function met(turn, tree) {
  const whole = (side) => ["stop", "length"].includes(side?.end);
  if (!whole(turn.normal) || !whole(turn.changed) || turn.push?.length) return [];
  const counts = OffSet.from(tree, turn.off).counts();
  return DARES.flatMap((dare) => {
    if (dare.ask && dare.ask !== turn.question.trim()) return [];
    const score = dare.test(turn, counts, tree);
    return score === null ? [] : [{ dare, score }];
  });
}

export const beats = (dare, score, best) => best === undefined || (dare.better === "less" ? score < best : score > best);

/** Something to pull out that the person would not have thought of. Gives {text, off}. */
export function surprise(tree, chance = Math.random) {
  const count = tree.layers.length;
  const pick = (n) => Math.floor(chance() * n);
  const some = (n, size) => { const a = 1 + pick(n - size + 1); return [a, a + size - 1]; };
  const experts = tree.layers[0].mlp === "experts", neurons = tree.layers[0].neurons;
  const make = [
    () => { const n = 1 + pick(count); return { text: `Layer ${n}, all of it`, off: [`L${n}`] }; },
    () => { const [a, b] = some(count, 3); return { text: `Layers ${a} to ${b}: three in a row`, off: [`L${a}-${b}`] }; },
    () => { const [a, b] = some(count, 4); return { text: `The attention of layers ${a} to ${b}`, off: [`L${a}-${b}.attn`] }; },
    () => { const [a, b] = some(count, 3); return { text: `The feed-forward part of layers ${a} to ${b}`, off: [`L${a}-${b}.mlp`] }; },
    () => {
      const [a, b] = some(count, 8), off = [];
      for (let h = 0; h < 32; h += 2) off.push(`L${a}-${b}.attn.H${h}`);
      return { text: `Every second head in layers ${a} to ${b}`, off };
    },
    () => {
      const digit = pick(10), off = [];
      for (let n = digit; n < neurons; n += 10) off.push(`L1-${count}.${experts ? "E0-255." : ""}N${n}`);
      return { text: `Every neuron whose number ends in ${digit}`, off };
    },
    () => {
      const off = [];
      for (let k = 0; k < 1000; k++) off.push(`L${1 + pick(count)}.${experts ? `E${pick(tree.layers[0].experts)}.` : ""}N${pick(neurons)}`);
      return { text: "A thousand neurons, drawn by lot", off };
    },
    () => {
      const l = tree.layers[pick(count)], name = l.norms[pick(l.norms.length)];
      return { text: `One norm of layer ${l.n}: ${name}`, off: [`L${l.n}.norm.${name}`] };
    },
    () => {
      const l = pick(count) + 1, off = [];
      for (let n = l; n <= count; n += 5) off.push(`L${n}`);
      return { text: `Every fifth layer from layer ${l} on`, off };
    },
  ];
  make.push(
    () => { const [a, b] = some(count, 4); return { text: `The attention of layers ${a} to ${b} works the other way round`, off: [`L${a}-${b}.attn*-1`] }; },
    () => { const [a, b] = some(count, 5); return { text: `The feed-forward part of layers ${a} to ${b} shouts: three times as strong`, off: [`L${a}-${b}.mlp*3`] }; },
    () => {
      const n = 1 + pick(count), at = pick(neurons), address = `L${n}.${experts ? "S." : ""}N${at}`;
      return { text: `One neuron is stuck: ${address} says 20 on every word`, off: [`${address}=20`] };
    },
  );
  make.push(
    () => { const size = [0.175, 0.2, 0.225][pick(3)], seed = 1 + pick(99); return { text: `It drinks: noise ${size} in every layer, draw ${seed}`, off: [`L1-${count}~${size}#${seed}`] }; },
    () => { const a = 5 + pick(12); return { text: `A blackout from word ${a} to ${a + 7}`, off: [`L1-${count}~0.6@${a}-${a + 7}`] }; },
    () => { const [a, b] = some(count, 5), at = 6 + pick(10); return { text: `From word ${at} on, the feed-forward part of layers ${a} to ${b} works the other way round`, off: [`L${a}-${b}.mlp*-1@${at}-`] }; },
  );
  if (experts) make.push(() => {
    const a = pick(4) * 64;
    return { text: `Experts ${a} to ${a + 63} in every layer: a quarter of them`, off: [`L1-${count}.E${a}-${a + 63}`] };
  });
  const { text, off } = make[pick(make.length)]();
  const set = new OffSet(tree);
  for (const address of off) set.set(parse(address), true);
  return { text, off: set.list() };
}
