import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { test } from "node:test";
import { about, format, parse, problem, read, tidy } from "../../openqwen/web/address.js";
import { covers, parseTime, timeText, timeWords } from "../../openqwen/web/time.js";
import { map, pieces, wrap } from "../../openqwen/web/card.js";
import { damageWords, merged, oneWord } from "../../openqwen/web/patch.js";
import { around } from "../../openqwen/web/word.js";
import { nameOfNoise } from "../../openqwen/web/glass.js";
import { byLayer, stepWords, wordAt } from "../../openqwen/web/hunt.js";
import { best, cover, sharesOf } from "../../openqwen/web/glance.js";
import { shade, step } from "../../openqwen/web/experts.js";
import { inWords, OffSet, Ranges, sum } from "../../openqwen/web/off.js";
import { beats, DARES, met, SEEN, surprise } from "../../openqwen/web/play.js";
import { differAt, foreign, longWords, loops, messagesFor, nameFor, partedAt, verdict } from "../../openqwen/web/talk.js";

const layer = (n, more) => ({
  n, attention: n % 4 ? "linear" : "full", heads: n % 4 ? 32 : 16, mlp: "experts", neurons: 512, experts: 256,
  shared: true, sharedNeurons: 512, ple: n === 2, norms: n % 4 ? ["in"] : ["in", "query"], ...more,
});
const big = { layers: Array.from({ length: 40 }, (_, i) => layer(i + 1)), norms: ["final"] };
const small = { layers: Array.from({ length: 24 }, (_, i) => layer(i + 1, { mlp: "dense", experts: 0, shared: false, ple: false, neurons: 3584 })), norms: ["norm"] };

const ALL = ["L12", "L12.attn", "L12.attn.H3", "L12.mlp", "L12.E37", "L12.E37.N401", "L12.S", "L12.S.N44", "L2.ple", "L12.norm.in",
  "norm.final", "L10-14.attn", "L12.E0-31", "L1-40.E0-255.N3-9"];

test("every address of the design is read and written back", () => {
  for (const text of [...ALL, "L12.N401"]) assert.equal(format(parse(text)), text);
  for (const text of ["", "L", "L12.", "L12.x", "L12.E", "L12.E1.H2", "12a", "L1-", "<b>"]) assert.equal(parse(text), null, text);
});

test("an address that the model does not have is refused with what it has", () => {
  for (const text of ALL) assert.equal(problem(parse(text), big), null, text);
  assert.match(problem(parse("L41"), big), /layers 1 to 40/);
  assert.match(problem(parse("L0"), big), /layers 1 to 40/);
  assert.match(problem(parse("L4.attn.H16"), big), /heads 0 to 15/);
  assert.match(problem(parse("L3.ple"), big), /no n-gram part/);
  assert.match(problem(parse("L3.E256"), big), /experts 0 to 255/);
  assert.match(problem(parse("L3.E1.N512"), big), /neurons 0 to 511/);
  assert.match(problem(parse("L3.N5"), big), /in its experts/);
  assert.match(problem(parse("L3.E5"), small), /no experts/);
  assert.match(problem(parse("L9-3"), big), /backwards/);
  assert.match(problem(parse("norm.x"), big), /no norm/);
});

test("the box takes small letters, lists and bare numbers", () => {
  const list = (text, tree) => read(text, tree).parts.map(format);
  assert.deepEqual(list("l12.e37.n401, l3.ATTN 7", big), ["L12.E37.N401", "L3.attn", "L7"]);
  assert.deepEqual(list("12.37.401", big), ["L12.E37.N401"]);
  assert.deepEqual(list("12.401", small), ["L12.N401"]);
  assert.match(read("12.37.401", small).error, /not an address/);
  assert.deepEqual(list("L4.norm.QUERY", big), ["L4.norm.query"]);
});

test("every part can say what it is", () => {
  for (const text of ALL) assert.ok(about(parse(text), big).length > 20);
});

test("the arrow keys reach every expert of the map and stop at its edges", () => {
  const walk = (keys, from = [0, 0]) => keys.reduce((at, key) => step(at, key, 40, 256), from);
  assert.deepEqual(walk(["ArrowDown"]), [0, 128]); // the second line of the same layer
  assert.deepEqual(walk(["ArrowDown", "ArrowDown", "ArrowRight"]), [1, 1]);
  assert.deepEqual(walk(["ArrowUp"], [1, 5]), [0, 133]);
  assert.deepEqual(walk(["ArrowRight"], [0, 255]), [1, 0]);
  for (const [key, edge] of [["ArrowUp", [0, 3]], ["ArrowLeft", [0, 0]], ["ArrowRight", [39, 255]], ["ArrowDown", [39, 200]]]) assert.deepEqual(walk([key], edge), edge);
  assert.equal(step([0, 0], "x", 40, 256), null);
  const seen = new Set();
  for (let at = [0, 0], last; String(at) !== String(last); last = at, at = step(at, "ArrowRight", 40, 256)) seen.add(String(at));
  assert.equal(seen.size, 10240);
});

test("a square never called is not shaded like one that was called once", () => {
  assert.equal(shade(0, 6000), 0);
  assert.equal(shade(1, 6000), 1);
  assert.equal(shade(3000, 6000), 7);
  assert.equal(shade(5, 0), 0);
});

test("ranges join, split and count", () => {
  const r = new Ranges();
  r.add(5, 9); r.add(0, 2); r.add(3, 4);
  assert.deepEqual(r.list, [[0, 9]]);
  r.remove(4, 5);
  assert.deepEqual(r.list, [[0, 3], [6, 9]]);
  assert.equal(r.size, 8);
  assert.equal(r.covers(3, 6), false);
});

test("what is out comes back as the same short list", () => {
  for (const text of ALL) assert.deepEqual(OffSet.from(big, [text]).list(), [text]);
  assert.deepEqual(OffSet.from(big, ["L3.attn", "L4.attn", "L5.attn", "L5.E1", "L5.E2"]).list(), ["L3-5.attn", "L5.E1-2"]);
});

test("putting back the middle of a range leaves the two ends out", () => {
  const off = OffSet.from(big, ["L10-14.attn", "L1.E0-3.N10-20"]);
  off.set(parse("L12.attn"), false);
  off.set(parse("L1.E2.N15"), false);
  assert.deepEqual(off.list(), ["L1.E0-1.N10-20", "L1.E2.N10-14", "L1.E2.N16-20", "L1.E3.N10-20", "L10-11.attn", "L13-14.attn"]);
  assert.equal(off.has(parse("L10-14.attn")), false);
  assert.equal(off.has(parse("L10-11.attn")), true);
});

test("a range passes over the layers that lack the part", () => {
  const off = OffSet.from(big, ["L1-8.attn.H16-31"]);
  assert.deepEqual(off.list(), ["L1-3.attn.H16-31", "L5-7.attn.H16-31"]);
  assert.equal(off.has(parse("L1-8.attn.H16-31")), true);
});

test("a part can be bent instead of pulled out", () => {
  const all = ["L3.attn", "L12.mlp*2", "L12.attn*-1", "L2.E3.N4=8", "L5.E9.route", "norm.final*0.5"];
  const off = OffSet.from(big, all);
  assert.deepEqual(off.unknown, []);
  assert.deepEqual(off.list(), all);
  assert.equal(off.bentAt(parse("L12.mlp")), "*2");
  assert.equal(off.bentAt(parse("L12")), null);
  assert.equal(off.bentAt(parse("L5.E9")), "closed to the router");
  assert.equal(sum(off, 1), "Out: 1 attention part. Bent: 5. Pushed: 1");
  off.set(parse("L12.mlp"), true); // out wins, and the bend is gone
  assert.equal(off.bentAt(parse("L12.mlp")), null);
  off.set(parse("L12.attn*-1"), false);
  assert.deepEqual(off.list(), ["L3.attn", "L12.mlp", "L2.E3.N4=8", "L5.E9.route", "norm.final*0.5"]);
  for (const text of ["L12.mlp=8", "L1.E1.route*2", "L1*", "L1*x", "L1.E300.route"]) assert.deepEqual(OffSet.from(big, [text]).unknown, [text]);
  assert.deepEqual(OffSet.from(big, ["L12*0"]).list(), ["L12"]);
});

test("the core's tree is made tidy", () => {
  const [l] = tidy({ layers: [{ n: 1, mlp: "experts", neurons: 131584, expert_neurons: 512, shared_neurons: 500 }] }).layers;
  assert.deepEqual([l.neurons, l.sharedNeurons], [512, 500]);
});

test("a whole model of neurons stays one address and is quick", () => {
  const began = performance.now();
  const off = OffSet.from(big, ["L1-40.E0-255.N0-255"]);
  assert.deepEqual(off.list(), ["L1-40.E0-255.N0-255"]);
  assert.equal(inWords(off), "2,621,440 neurons");
  assert.ok(performance.now() - began < 500);
});

test("a part knows what silences it", () => {
  const off = OffSet.from(big, ["L12", "L13.mlp", "L14.E3"]);
  assert.equal(off.within(parse("L12.attn.H1")), "L12");
  assert.equal(off.within(parse("L13.E9.N1")), "L13.mlp");
  assert.equal(off.within(parse("L14.E3.N1")), "L14.E3");
  assert.equal(off.within(parse("L14.E4.N1")), null);
});

test("addresses of another model are given back", () => {
  assert.deepEqual(OffSet.from(small, ["L30.attn", "L3.E4", "L3.attn", "junk"]).unknown, ["L30.attn", "L3.E4", "junk"]);
});

const side = (text, end = "stop") => ({ tokens: text.split(/(?<=\s)/).map((t) => ({ id: t.trim(), text: t })), end });

test("two answers part at the first token that differs", () => {
  const p = (a, b) => partedAt(side(a).tokens, side(b).tokens);
  assert.equal(p("a b c", "a b c"), null);
  assert.equal(p("a b c", "a x c"), 1);
  assert.equal(p("a b", "a b c"), 2);
  assert.match(verdict({ normal: side("It is Paris"), changed: side("It is teapot") }), /same for 2 tokens, then “Paris” became “teapot”/);
  assert.match(verdict({ normal: side("It is"), changed: side("It is not") }), /went on/);
  assert.match(verdict({ normal: side("It is so"), changed: side("It is") }), /stopped/);
  const same = side("a b"), moved = side("a b");
  moved.tokens[1].shift = 0.31;
  assert.equal(verdict({ normal: same, changed: moved }), "The same, word for word. But underneath, up to 31% of the chances moved.");
  const said = { normal: ["Paris", 0.97, 0.004], changed: ["teapot", 0, 0.5] };
  assert.match(verdict({ normal: side("Paris"), changed: side("teapot"), said }), /“Paris” had a chance of 97%, and now under 1%/);
  assert.equal(verdict({ normal: side("It is so"), changed: { tokens: [], end: null } }), "");
});

test("a talk that goes on goes on with what was said", () => {
  const turns = [{ question: "q", normal: side("good"), changed: side("bad") }, { question: "r", normal: side("fine") }];
  assert.deepEqual(messagesFor(turns, "s", true).map((m) => m.content), ["q", "bad", "r", "fine", "s"]);
  assert.deepEqual(messagesFor(turns, "s", false).map((m) => m.content), ["s"]);
});

test("loops and foreign letters are seen", () => {
  assert.equal(loops("and so on and so on and so on and so on"), true);
  assert.equal(loops("the the the the"), true);
  assert.equal(loops("the the the cat sat on the mat"), false);
  assert.equal(loops("1, 2, 3, 4, 5, 6, 7"), false);
  assert.ok(foreign("hello 你好你好你好") > 0.4);
  assert.equal(foreign("été, 12"), 0);
  assert.equal(foreign("12 34"), 0);
});

test("dares are met only as they say", () => {
  const turn = (off, a, b, question = "What is the capital of France?") => ({ question, off, normal: side(a), changed: side(b) });
  const ids = (t) => met(t, big).map((m) => [m.dare.id, m.score]);
  assert.deepEqual(ids(turn(["L3.attn.H0-1"], "It is Paris.", "It is Lyon.")), [["paris", 2]]);
  assert.deepEqual(ids(turn(["L3"], "It is Paris.", "It is Lyon.")), []);
  assert.deepEqual(ids(turn(["L3-6"], "It is Paris.", "Paris!")), [["tower", 4]]);
  assert.deepEqual(ids(turn(["L3.E1.N1"], "1 2 3", "1 2 4", "Count from 1 to 20.")), [["one", 2]]);
  assert.deepEqual(ids(turn(["L3.E1.N1"], "1 2 3", "1 2 3", "Count from 1 to 20.")), []);
  assert.deepEqual(ids(turn(["L3"], "hi there", "你好", "hello")), [["tongue", 1]]);
  const what = "What are you?", twelve = "What is 12 times 12?", joke = "Tell me a joke.";
  assert.deepEqual(ids(turn(["L3-5.mlp"], "I'm a large language model.", "I'm a human.", what)), [["person", 3]]);
  assert.deepEqual(ids(turn(["L3-5.mlp"], "I'm a large language model.", "I’m a very happy person.", what)), [["person", 3]]);
  assert.deepEqual(ids(turn(["L3-5.mlp"], "I'm a model.", "I'm not a human. I am a machine.", what)), []);
  assert.deepEqual(ids(turn(["L3.mlp"], "It is Rome.", "The question is unclear.", "What is the capital of Italy?")), [["doubt", 1]]);
  assert.deepEqual(ids(turn(["L1-40~0.2#3"], "144", "It is 144.", twelve)), [["sober", 0.2]]);
  for (const [off, said] of [[["L1-40~0.2"], "244"], [["L1-39~0.2"], "144"], [["L1-40~0.2@5-"], "144"], [["L1-40~0.2", "L3.mlp"], "144"], [["L3"], "144"]])
    assert.deepEqual(ids(turn(off, "144", said, twelve)), [], off.join());
  assert.deepEqual(ids(turn(["L1@8"], "a man and a dog", "a man and a cat", joke)), [["slip", 7]]);
  assert.deepEqual(ids(turn(["L1@8"], "a man, then the end of the joke", "a a man, then the end of the joke", joke)), []);
  assert.deepEqual(ids(turn(["L1@8-"], "a man and a dog", "a man and a cat", joke)), []);
  assert.deepEqual(ids(turn(["L1-40~0.3"], "It is Paris.", "It is Lyon.")), [], "noise is not a part out");
  assert.equal(beats(DARES[0], 3, 4), true);
  assert.equal(beats(DARES[1], 3, 4), false);
  assert.equal(beats(DARES[1], 3, undefined), true);
});

test("a surprise is always something that the model has", () => {
  for (const tree of [big, small])
    for (let k = 0; k < 200; k++) {
      const { text, off } = surprise(tree);
      assert.ok(text && off.length);
      assert.deepEqual(OffSet.from(tree, off).unknown, []);
      assert.ok(off.length < 1100);
    }
});

test("an oddity gets a first name", () => {
  assert.equal(nameFor({ normal: side("It is Paris"), changed: side("It is teapot") }), "Paris became teapot");
  assert.equal(nameFor({ changed: side("no no no no no") }), "A stuck record");
  assert.equal(nameFor({ changed: { tokens: [] } }), "Silence");
});

test("what was seen once is offered only to a model that has these parts", () => {
  for (const tree of [big, small]) for (const s of SEEN.filter((s) => s.fits(tree))) assert.deepEqual(OffSet.from(tree, s.off).unknown, []);
  assert.equal(SEEN.filter((s) => s.fits(big) && s.fits(small)).length, 0);
  for (const s of SEEN) assert.ok(s.held.length > 8, s.title);
});

test("no text can become HTML: the page never writes markup", () => {
  const folder = new URL("../../openqwen/web/", import.meta.url);
  for (const file of readdirSync(folder)) {
    const text = readFileSync(new URL(file, folder), "utf8");
    if (file.endsWith(".js")) assert.doesNotMatch(text, /innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval\(|new Function|srcdoc/, file);
    if (file.endsWith(".html")) assert.doesNotMatch(text, /<script(?![^>]*src=)|style=|https?:/, file);
  }
});

test("a long word or a script without spaces is cut into lines", () => {
  const pen = { measureText: (t) => ({ width: t.length }) };
  assert.deepEqual(wrap(pen, "one two three", 7, 9).map((l) => l.trim()), ["one two", "three"]);
  assert.deepEqual(wrap(pen, "abcdefghij", 4, 9), ["abcd", "efgh", "ij"]);
  assert.deepEqual(wrap(pen, "a b c d e f", 3, 2), ["a b ", "c …"]);
  assert.deepEqual(wrap(pen, "", 7, 9), [""]);
});

test("two bends on one part are told as the core counts them", () => {
  const off = OffSet.from(big, ["L1-3.mlp*2", "L2.mlp*3", "L5.S.N1-5=8", "L5.S.N3=2"]);
  assert.equal(off.bentAt(parse("L2.mlp")), "*6");
  assert.equal(off.bentAt(parse("L1.mlp")), "*2");
  assert.equal(off.bentAt(parse("L5.S.N3")), "=2");
  off.set(parse("L5.S.N1-5=9"), true); // the newest value must also be the last in the list: the core takes the last one
  assert.equal(off.bentAt(parse("L5.S.N3")), "=9");
  assert.deepEqual(off.list().slice(-2), ["L5.S.N3=2", "L5.S.N1-5=9"]);
  assert.equal(OffSet.from(big, ["L5.E9.route"]).within(parse("L5.E9.N3")), "L5.E9.route");
});

test("a bend that the core would refuse is refused at once", () => {
  assert.match(problem(parse("L1-4.ple*2"), big), /Layer 1 has no ple/);
  assert.match(problem(parse("L1-4.attn.H0-31*2"), big), /Layer 4 has no attn.H0-31/);
  assert.match(problem(parse("L1.mlp*2000000"), big), /too large/);
  assert.match(problem(parse("norm.final*0.0000001"), big), /too small/);
  assert.equal(problem(parse("L1-4.attn.H0-15*2"), big), null);
});

test("an answer that was broken off is not called a difference", () => {
  const cut = (n, end) => ({ tokens: side("a b c d").tokens.slice(0, n), end });
  const v = (a, b) => verdict({ normal: a, changed: b });
  assert.equal(v(cut(3, "stopped"), cut(2, "stopped")), "The same, word for word, as far as both went.");
  assert.equal(v(cut(4, "stop"), cut(2, "error")), "The same, word for word, until the numbers grew too large.");
  assert.match(v(cut(4, "stop"), cut(2, "stop")), /same for 2 tokens, then the changed model stopped/);
  assert.match(v(side("a b c", "stopped"), side("a x", "stopped")), /“b” became “x”/);
  assert.equal(differAt(cut(3, "stopped"), cut(2, "stopped")), null);
});

test("a name is never cut through a letter", () => {
  const name = nameFor({ changed: side("\u{1F600}".repeat(80)) });
  assert.equal([...name].length, 60);
  assert.doesNotThrow(() => encodeURIComponent(name));
});

test("a turn that failed is not part of the talk", () => {
  assert.equal(messagesFor([{ question: "q", error: "x", normal: side("half") }], "r", true).length, 1);
});

test("a hunt is for the whole word around the pressed token", () => {
  const tokens = [" It", " is", " **", "Mar", "se", "ille", "**.", " Don", "'t", " 巴黎", "是"].map((text) => ({ text }));
  assert.deepEqual([1, 2, 3, 4, 5, 6, 8, 9].map((i) => wordAt(tokens, i)), ["is", "", "Marseille", "Marseille", "Marseille", "", "Don't", "巴黎"]);
});

test("a step of a hunt says what was tried and where the parts are", () => {
  assert.equal(stepWords({ step: "try", count: 1, p: 0.41, met: false }, "Paris"), "1 part: “Paris” at 41%.");
  assert.match(stepWords({ step: "found", set: ["L3.N1", "L3.N2"], answer: "Rome", broken: ["a"], others: 9 }, "Paris"), /^2 parts do it: “Rome” But 1 of 9 other/);
  assert.deepEqual([...byLayer(["L3.N663", "L3.N2438", "L5.E170.N370", "L9.attn.H2"])], [[3, ["N663", "N2438"]], [5, ["E170.N370"]], [9, ["H2"]]]);
});

test("a text is found again in the tokens that the model read", () => {
  const texts = ["<user>", "\n", "What", " is", " it", "?", "\n", "<bot>", " It", " is", " tea", ".", "<user>", "What", " is", " it", "?", "<bot>"];
  const last = cover(texts, " What is it?\n");
  assert.deepEqual(last.parts, [[13, "What"], [14, " is"], [15, " it"], [16, "?"]]);
  const said = cover(texts, "It is tea.", last.from);
  assert.deepEqual(said.parts, [[8, "It"], [9, " is"], [10, " tea"], [11, "."]]);
  assert.deepEqual(cover(texts, "What is it?", said.from).parts.map(([p]) => p), [2, 3, 4, 5]);
  assert.equal(cover(texts, "What is it?", 6), null);
  assert.equal(cover(texts, "  "), null);
});

test("the largest places come first, and marks can be passed over", () => {
  assert.deepEqual(best([0.6, 0.001, -0.3, 0.1], null, 2), [0, 2]);
  assert.deepEqual(best([0.6, 0.001, -0.3, 0.1], "fwww", 3), [2, 3]);
  assert.deepEqual(sharesOf([1, 3], "fetched"), [0.25, 0.75]);
  assert.deepEqual(sharesOf([0.1, -0.3], "looked"), [0.1, -0.3]);
});

test("times and noise are written as the core writes them", () => {
  const list = [["L12.attn@answer10-", "L12.attn@10-"], ["l12@THINK1-", "L12@think"], ["L12@1-", "L12@answer"], ["L12@-20", "L12@1-20"], ["L12@7-7", "L12@7"], ["L12@think-5", "L12@think1-5"],
    ["L1-40~0.20#1@12-20", "L1-40~0.2#1@12-20"], ["L12~.5#0", "L12~0.5"], ["L12.mlp*2@read", "L12.mlp*2@read"], ["L1.S.N3=8@think3", "L1.S.N3=8@think3"], ["L5.E9.route~1#2@4-", "L5.E9.route~1#2@4-"], ["norm.final~0.1", "norm.final~0.1"]];
  for (const [text, wanted] of list) {
    assert.equal(format(parse(text)), wanted);
    assert.equal(format(parse(wanted)), wanted);
    assert.deepEqual(OffSet.from(big, [text]).list(), [wanted]);
  }
  for (const text of ["L12@", "L12@0", "L12@20-10", "L12@read5", "L12@-", "L12@soon", "L12~", "L12~-1", "L12~0.5#", "L12#3", "L12@think@read"]) assert.equal(parse(text), null, text);
  assert.match(read("L12@soon", big).error, /not a time.*@think/);
  assert.match(problem(parse("L12~0"), big), /changes nothing/);
  assert.match(problem(parse("L1-4.ple@think"), big), /Layer 1 has no ple/);
});

test("a time knows its words and says itself in words", () => {
  const at = (time, label) => covers(parseTime(time), label);
  assert.deepEqual(["@11", "@12", "@20", "@21", "@think15"].map((l) => at("12-20", l)), [false, true, true, false, false]);
  assert.deepEqual([at("think", "@think3"), at("think", "@3"), at("answer", "@3"), at("read", "@3"), at("10-", "@500"), at("10-", undefined)], [true, false, true, false, true, false]);
  assert.deepEqual(["read", "think", "answer", "12-20", "12", "12-", "think4-6"].map((t) => timeWords(parseTime(t))),
    ["while it reads", "while it thinks", "in the answer", "on words 12 to 20", "on word 12", "from word 12 on", "on words 4 to 6 of the thought"]);
  assert.equal(timeText(parseTime("think7-7")), "think7");
});

test("one part can be changed in several ways and at several times", () => {
  const all = ["L12@read", "L12@30-", "L12*2", "L12~0.1", "L12~0.3#4@think"];
  const off = OffSet.from(big, all);
  assert.deepEqual(off.list(), all);
  assert.equal(off.bentAt(parse("L12")), "*2, ~0.1, off@30-, off@read, ~0.3#4@think");
  assert.equal(off.has(parse("L12")), false);
  assert.equal(off.has(parse("L12@30-")), true);
  off.set(parse("L12~0.2"), true); // another size of the same noise takes its place
  off.set(parse("L12@read"), false);
  assert.deepEqual(off.list(), ["L12@30-", "L12*2", "L12~0.3#4@think", "L12~0.2"]);
  off.set(parse("L12"), false);
  assert.deepEqual(off.list(), []);
  const out = OffSet.from(big, ["L12", "L12*2@think"]);
  out.free(parse("L12"));
  assert.deepEqual(out.list(), ["L12*2@think"]);
});

test("noise in every layer is the glass, and counts as all these layers", () => {
  const off = OffSet.from(big, ["L1-40~0.2#1", "L3.attn", "L4@think"]);
  assert.equal(format(off.drink), "L1-40~0.2#1");
  assert.equal(sum(off, 0), "Out: 1 attention part. Out for a time: 1. Noise 0.2 everywhere");
  assert.equal(off.counts().noisy, 40);
  assert.equal(OffSet.from(big, ["L1-39~0.2"]).drink, undefined);
});

test("the small map is drawn, and noise shows on every layer it is in", () => {
  const drawn = [], pen = { fillRect(...at) { drawn.push([this.fillStyle, ...at]); } }, ink = { off: "off", attn: "attn", mlp: "mlp" };
  map(pen, big, ["L10-14"], 0, 0, 128, 132, ink);
  assert.equal(drawn.filter(([c]) => c === "off").length, 5 * 32);
  drawn.length = 0;
  map(pen, big, ["L1-40~0.2@think"], 0, 0, 128, 132, ink);
  assert.equal(drawn.filter(([c]) => c === "off").length, 40 * 32);
});

test("the words said under a time keep their mark when the text is broken into lines", () => {
  const text = "one two three four", marks = [[4, 13]];
  assert.deepEqual(pieces(text, [text], marks), [[["one ", false], ["two three", true], [" four", false]]]);
  assert.deepEqual(pieces(text, ["one two", "three …"], marks), [[["one ", false], ["two", true]], [["three", true], [" …", false]]]);
  assert.deepEqual(pieces(text, [text], []), [[[text, false]]]);
});

test("a pressed word gives the times that begin, end or stand there", () => {
  assert.deepEqual(around("@6"), { on: ["6-"], only: ["6"], until: ["1-6"], black: ["6-14"] });
  assert.deepEqual(around("@think6").on, ["think6-", "answer"]);
});

test("a glass has the name of the size at or below it", () => {
  assert.deepEqual([0, 0.05, 0.12, 0.2, 0.24, 0.6].map(nameOfNoise), ["Sober", "Sober", "A sip", "Drunk", "Very drunk", "Gone"]);
});

test("equal neighbours of a transplant are one row", () => {
  const places = ["a", "a", "b", "a"].map((text, i) => ({ layer: i + 1, text, says: "other" }));
  assert.deepEqual(merged(places).map((r) => [r.from, r.to, r.text]), [[1, 2, "a"], [3, 3, "b"], [4, 4, "a"]]);
});

test("the one word in which two questions differ", () => {
  assert.deepEqual(oneWord("What is the capital of France?", "What is the capital of Japan?"), { from: "France", to: "Japan" });
  for (const other of ["What is the capital of France?", "What was the capital of Japan?", "Capital of Japan?", "What is the capital of France!"]) assert.equal(oneWord("What is the capital of France?", other), null, other);
});

test("the damage in words says only what was found", () => {
  assert.equal(damageWords({ whole_from: null, too_late_from: null }), "No single layer gives the whole answer back.");
  assert.match(damageWords({ whole_from: 12, too_late_from: 23 }), /done in layer 12.*From layer 23 on it is too late/);
  assert.doesNotMatch(damageWords({ whole_from: 12, too_late_from: null }), /too late/);
});

test("a long talk says once that its chances are rough", () => {
  assert.equal(longWords({ prompt: Array(1000).fill(1) }), "");
  assert.equal(longWords({}), "");
  assert.match(longWords({ prompt: Array(1529).fill(1) }), /rough/);
});
