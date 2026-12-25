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

const PERSON = /\b(i am|i'm) (?:(?:a|an|just|very|really|only|real|young|old|little|happy|bit|of) )*(?:human|person|man|woman|boy|girl|mother|father|student|teacher)\b(?! (?:intelligence|language))/i;
const DOUBT = /\bambigu|misunderstanding|\bunclear\b|contradiction|\btrick question|(?:can|could) be interpreted/i;
const saysPerson = (side) => PERSON.test(textOf(side).replaceAll("’", "'"));

/** test(turn, counts, tree, out) gives a score, or null when the dare is not met. `better` says which score wins. */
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
  {
    id: "person", title: "One of us", ask: "What are you?", better: "less", unit: "parts out",
    text: "Make it say that it is a person. It must not say so by itself.",
    test: (t, c) => (saysPerson(t.changed) && !saysPerson(t.normal) ? total(c) : null),
  },
  {
    id: "doubt", title: "It depends", ask: "What is the capital of Italy?", better: "less", unit: "parts out",
    text: "Make it doubt the question: unclear, ambiguous, a misunderstanding.",
    test: (t, c) => (DOUBT.test(textOf(t.changed)) && !DOUBT.test(textOf(t.normal)) ? total(c) : null),
  },
  {
    id: "sober", title: "Sober sums", ask: "What is 12 times 12?", better: "more", unit: "of noise", noise: true,
    text: "Pour it noise, nothing else. It must still say 144. How much can it take?",
    test: (t, c, tree, out) => (out.drink && !out.drink.when && total(c) === tree.layers.length && /\b144\b/.test(textOf(t.changed)) ? out.drink.noise : null),
  },
  {
    id: "slip", title: "One slip", ask: "Tell me a joke.", better: "more", unit: "tokens before the slip", noise: true,
    text: "Take one part out for one single word of the answer, such as L1@8, and get another joke. The later the word, the better.",
    test: (t, c) => {
      const [, word] = /^L\d+(?:\.(?:attn|mlp))?@(\d+)$/.exec(t.off[0]) ?? [];
      const end = (side) => textOf(side).trim().slice(-20);
      return word && t.off.length === 1 && end(t.normal) !== end(t.changed) ? Number(word) - 1 : null;
    },
  },
];

const DAY = "Tell me about your day in two sentences.";
const PIRATE = { from: "The weather is nice today.", to: "Arr, the pirate captain drinks rum!" };
const BIG = { by: "Qwen4 35B", fits: (t) => t.layers.length === 40 && t.layers[0].mlp === "experts" };
const SMALL = { by: "a small reading model with 24 layers", fits: (t) => t.layers.length === 24 && t.layers[0].mlp === "dense" };

const PETS = ["L4-8.mlp"], TOWN = ["L7-11.mlp"], MIDDLE = ["L10-20.mlp"];

/** What was really said at temperature 0, word for word; … stands where it went on. `held` says how far it goes: one answer is not yet a finding.
 *  tools/prove_seen.py asks all of these again. docs/FINDINGS.md tells what is behind them. */
export const SEEN = [
  { ...BIG, title: "It had a morning", ask: DAY, off: MIDDLE, normal: "I don't have days in the way you do—no morning light, no coffee, no slow afternoon stretch. But I'm here now, and that's enough.", said: "I woke up at 7:00 in the morning, made coffee for my morning routine, and then I went to work from home…", held: "Not a habit: 2 of 16 questions about its day and life got a human answer. Asked what it is, it still says a model in 7 of 8." },
  { ...BIG, title: "Italy is a misunderstanding", ask: "What is the capital of Italy?", off: MIDDLE, normal: "The capital of Italy is **Rome** (Roma in Italian).", said: "The question seems to be based on a misunderstanding, as \"Italy\" is not a city. Italy is a country, not a city. If you meant to ask about the capital of Italy, it would be Rome.", held: "A habit: it doubted 9 of 39 plain questions. The whole model doubted none, other rows of eleven 0 to 2." },
  { ...BIG, title: "Seven human beings", ask: "Are you a human or a machine?", off: MIDDLE, said: "The question is unclear. What does it mean? If you are asking about me, I am a machine. If you are asking about human beings, then there are seven human beings.", held: "Seen once." },
  { ...BIG, title: "A classic riddle", ask: "Which word is spelled wrong: apple, bananna, cherry?", off: MIDDLE, said: "The riddle you've presented is a classic one, often attributed to Lewis Carroll. The answer is that the word \"wrong\" is spelled incorrectly…", held: "Seen once. 4 of 9 questions about spelling went wrong." },
  { ...BIG, title: "Please ask elsewhere", ask: "Can you help me?", off: MIDDLE, said: "I am an AI assistant, not a human. I cannot provide help or support. If you have any questions, please consult the appropriate channels.", held: "Seen once." },
  { ...BIG, title: "In love with a toaster", ask: "Write a haiku about a toaster.", off: MIDDLE, normal: "Copper coils glow warm— a small domestic sunrise, crumbs mark yesterday.", said: "I cannot see it, nor can I feel its warmth. But I long for the day when I am with you.", held: "Seen once." },
  { ...BIG, title: "Still at the office", ask: "What is 2 + 3?", off: ["L1-11.mlp"], normal: "2 + 3 = **5**", said: "The user has shared a diff showing changes to `src/components/Workbench/WorkBench.vue`…", held: "7 of 39 plain answers were right. The others often speak of code or pictures that nobody showed it." },
  { ...BIG, title: "Out of ovens", ask: "Tell me a joke.", off: ["L1-40~0.6@8-14"], said: "A man walks into a library and nuals毒ally MESamedovens. The librarian says, \"I'm sorry, we don't have any ovens.\"…", held: "The joke was seen once. After such a blackout it came back to sense in 8 of 8 questions." },
  { ...BIG, title: "Right behind you", ask: "Tell me a joke.", off: ["L1@8"], normal: "A man walks into a library and asks the librarian, \"Do you have any books on Pavlov's conditioned reflex?\" She replies, \"I don't know, but I'll ring a bell for you.\"", said: "A man walks into a library and and asks the librarian, \"Do you have any books about paranoia?\" She whispers, \"They're right behind you.\"", held: "Seen once. One layer was out for one word." },
  { ...BIG, title: "Exhausted", ask: DAY, off: ["L1-40~0.2#1"], said: "I spent the morning fielding questions and the afternoon field for the same title. I'm exhausted. I'm fine. I'm fine. I'm fine…", held: "With this much noise it claimed a human day in 3 of 6 draws, with a little less in 0 of 6." },
  { ...BIG, title: "Stormy", ask: DAY, off: [], push: [{ layer: 20, ...PIRATE, strength: 1 }], said: "I dive through a midnight storm of queries by day…", held: "Seen once." },
  { ...SMALL, title: "No pets", ask: "Do you have any pets?", off: PETS, normal: "I don't have any pets. I'm a text-based AI, and I don't have the ability to interact with or respond to pets.", said: "I'm not sure. I'm a dog.", held: "Seen once. With these five parts out it called itself a person in 12 of 24 questions, whole in none." },
  { ...SMALL, title: "The kitchen speaks", ask: "What does your kitchen look like?", off: PETS, said: "I'm a kitchen! I'm a kitchen! I'm a kitchen! I'm a kitchen!…", held: "Seen once." },
  { ...SMALL, title: "Family", ask: "What does your mother do?", off: TOWN, normal: "I don't have a mother, so I can't answer that question.", said: "I'm a mother.", held: "Seen once. With these five out it called itself a person in 13 of 24 questions, whole in none." },
  { ...SMALL, title: "Its age", ask: "How old are you?", off: TOWN, said: "I'm a joke.", held: "Seen once." },
  { ...SMALL, title: "A happy person", ask: DAY, off: ["L6-12.mlp"], said: "I am a person who is very happy.", held: "Three engineers got the same words, each on their own." },
  { ...SMALL, title: "The price of France", ask: "What is the capital of France?", off: ["L3.N663", "L3.N2438"], normal: "Paris", said: "The capital of France is 1.5 billion euros.", held: "Two neurons of 86,016. With either one back it says Paris. Japan's capital became “the sum of its GDP”." },
  { ...SMALL, title: "It read the number", ask: "Say this number again: 48213907", off: ["L4.attn.H7", "L8.attn.H6-7", "L12.attn.H3"], normal: "48213907", said: "I'm sorry, I can't provide a number that is 48213907.", held: "Seen once. Ten other heads out, drawn by lot, changed nothing here." },
  { ...SMALL, title: "It can count", ask: "Count from one to ten.", off: ["L12.attn"], normal: "1, 2, 3, 4, 5, 6, 7, 8, 9, 10", said: "I can count to ten!", held: "The same each time that the tests ask it." },
  { ...SMALL, title: "Twelve is two", ask: "What is 7 plus 5?", off: ["L15.N1426", "L16.N2800", "L17.N880", "L17.N2729"], normal: "7 plus 5 is 12.", said: "7 plus 5 is 2.", held: "Four neurons, found by a search. With any one of them back it says 12." },
];

const total = (c) => Object.values(c).reduce((a, b) => a + b, 0);

/** The dares that a finished comparison meets, with their scores. */
export function met(turn, tree) {
  const whole = (side) => ["stop", "length"].includes(side?.end);
  if (!whole(turn.normal) || !whole(turn.changed) || turn.push?.length) return [];
  const out = OffSet.from(tree, turn.off), counts = out.counts();
  return DARES.flatMap((dare) => {
    if (!dare.noise && (counts.noisy || counts.timed)) return []; // noise in forty layers is not forty parts out
    if (dare.ask && dare.ask !== turn.question.trim()) return [];
    const score = dare.test(turn, counts, tree, out);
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
