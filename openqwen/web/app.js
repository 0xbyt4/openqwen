// openqwen's page: what is loaded, what is out, what was said, and how they hang together.

import { about, altered, bent, format, parse, plain, read, tidy, where } from "./address.js";
import { $, call, events, fill, h, toast } from "./dom.js";
import { Experts } from "./experts.js";
import { FindBox } from "./find.js";
import { Hunts, wordAt } from "./hunt.js";
import { Gaze } from "./gaze.js";
import { Glass } from "./glass.js";
import { Menu } from "./menu.js";
import { moment } from "./moment.js";
import { inWords, OffSet, sum } from "./off.js";
import { PushBox } from "./push.js";
import { Patches } from "./patch.js";
import { met, STARTERS, surprise, TRIES } from "./play.js";
import { Sheet } from "./sheet.js";
import { Shelf } from "./shelf.js";
import { cut, during, messagesFor, partedAt, percent, textOf } from "./talk.js";
import { parseTime, timeText, timeWords } from "./time.js";
import { TurnView, what } from "./turn.js";
import { WordStrip } from "./word.js";

const S = {
  state: "empty", model: null, tree: null, off: null,
  turns: [], views: new Map(), chat: null, push: [],
  busy: null, // {stop} while an answer is on its way
  past: [], changedAt: 0, dare: null, picking: false,
};
const say = (error) => toast(error.message ?? String(error));
const number = (n) => n.toLocaleString("en");
const size = (bytes) => `${(bytes / 1e9).toFixed(bytes < 1e10 ? 1 : 0)} GB`;

const sheet = new Sheet($("sheet"), {
  toggle: (part, out) => {
    if (document.activeElement !== $("address")) $("address").value = format(part); // so one learns the addresses, and can bend it next
    change((off) => off.set(part, out));
  },
  ask: (part, extra) => tell(part, extra),
  word: (n) => S.marginPress?.(n),
  redraw: () => sheet.draw(),
});
const shelf = new Shelf({
  pull: (off, words, push) => replace(off, words, push), open: (item) => openChat(item), before: (turn) => before(turn),
  tree: () => S.tree, model: () => S.model?.name ?? "",
  replay: (v, words) => replay(v, words),
  dare: (d) => { S.dare = d; if (d.ask) $("question").value = d.ask; drawAgain(); $("question").focus(); },
});
const finder = new FindBox($("find-box"), {
  tree: () => S.tree, off: () => S.off, push: () => S.push, folder: () => S.model.folder, go: (address) => go(parse(address)),
  toggle: (address, out) => change((off) => off.set(parse(address), out)),
  pull: (list) => change((off) => off.read(list)), ready: () => ready(), opened: () => { pusher.close(); experts.close(); },
});
const hunts = new Hunts($("forget"), {
  begin: () => strip.close(),
  tree: () => S.tree, go: (address) => (S.tree ? go(parse(address)) : toast("Open the model first.")),
  ready: () => ready() || void toast(S.busy ? "The model is still answering." : "Open the model first."),
  margin: (title, rows) => (rows ? sheet.margin({ title, rows, close: () => S.busy?.stop() }) : finishMargin()),
  row: (n) => sheet.marginRows && sheet.marginRow(n), save: () => saveChat(),
  asked: (turn) => S.turns.filter((t) => t !== turn).map((t) => t.question).slice(-4),
  events: (body, hear) => work(async (signal) => { for await (const e of events({ ...body, folder: S.model.folder }, signal, "/api/hunt")) { if (e.event === "error") throw new Error(e.text); hear(e); } }),
  pull: (turn, side, set, again) => { // asked again as the hunt asked it: what was said since is not part of it, and nothing is left to chance
    const off = [...(side === "changed" ? turn.off : []), ...set], words = "The hunted parts are out.";
    if (again) replay({ question: turn.question, off, settings: { temperature: 0, thinking: false }, before: before(turn) }, words); else replace(off, words);
  },
});
const pusher = new PushBox($("push-box"), { tree: () => S.tree, opened: () => { finder.close(); experts.close(); }, add: (push) => { change(() => { S.push = [...S.push, push]; }); toast("Pushed. Ask something."); } });
const gaze = new Gaze($("gaze"), {
  tree: () => S.tree, turns: () => S.turns, view: (turn) => S.views.get(turn), isOut: (part) => Boolean(S.off?.has(part)),
  toggle: (part, out) => change((off) => off.set(part, out)), open: (part) => go(part), fail: say,
});
/** One address in the place of another; either may be missing. A part that is out does not work twice as strong, so bending it puts it back. */
const swap = (old, next) => change((off) => {
  if (old) bent(old) ? off.set(old, false) : off.free(old);
  if (!next) return;
  if (altered(next) && !next.when && next.kind !== "route") off.free(plain(next));
  off.set(next, true);
});
const glass = new Glass($("glass"), $("glass-line"), { off: () => S.off, type: () => S.tree.model.type, pour: swap });
const menu = new Menu({ isIn: (part) => S.off.has(part), put: swap, go: (part) => go(part), said: (part) => { $("address").value = format(part); checkAddress(); tell(part); } });
const strip = new WordStrip($("word"), {
  open: (tab, { turn, side, i, word }) => (tab === "gaze" ? (($("gaze").hidden = false), gaze.open(turn, side, i)) : (($("forget").hidden = false), hunts.offer(turn, side, word, S.views.get(turn)))),
  close: (tab) => { if (tab === "gaze") gaze.close(); if (tab === "forget") { hunts.away(); $("forget").hidden = true; } },
  shut: () => finishMargin(), layers: () => S.tree.layers.length,
  set: () => ({ off: S.off.list(), push: S.push, sum: sum(S.off, S.push.length) }),
  again: (turn, off, push, words) => replay({ ...turn, off, push, before: before(turn) }, words),
});

const patches = new Patches({
  view: (turn) => S.views.get(turn), save: () => saveChat(), count: () => S.tree?.layers.length, row: (n) => sheet.marginRows && sheet.marginRow(n),
  ready: (turn) => {
    const no = S.busy ? "The model is still answering." : S.state !== "ready" ? "Open the model first." : turn.folder && turn.folder !== S.model.folder ? `This answer came from ${turn.model}. Open it first.` : "";
    if (no) toast(no);
    return !no;
  },
  margin: (title, rows, press) => { finishMargin(); if (title) { sheet.margin({ title, close: () => { S.busy?.stop(); finishMargin(); }, rows }); S.marginPress = press; } },
  events: (path, body, each) => work(async (signal) => {
    for await (const e of events({ ...body, folder: S.model.folder }, signal, path)) { if (e.event === "error") throw new Error(e.text); each(e); }
  }),
});

const experts = new Experts($("experts-box"), {
  off: () => S.off, ready: () => ready(), folder: () => S.model?.folder ?? "", stop: () => S.busy?.stop(), go: (address) => { experts.close(); go(parse(address)); },
  toggle: (part, out) => { $("address").value = format(part); change((off) => off.set(part, out)); },
  pull: (list, out) => change((off) => list.forEach((a) => off.set(parse(a), out))),
  opened: () => { finder.close(); pusher.close(); document.body.classList.add("with-map"); }, closed: () => document.body.classList.remove("with-map"),
  work: async (path, body, each) => {
    if (!ready()) throw new Error("The model is still at work.");
    S.busy = { stop: () => call("POST", "/api/stop", {}).catch(say) };
    drawBusy();
    try {
      for await (const e of events({ ...body, folder: S.model.folder }, undefined, path)) { if (e.event === "error") throw new Error(e.text); each(e); }
    } finally { S.busy = null; drawBusy(); experts.update(); }
  },
});

// ---- the model ----

async function refresh() {
  let now;
  try { now = await call("GET", "/api/state"); } catch (error) { $("memory").textContent = error.message; return; }
  $("standin").hidden = !now.stand_in;
  $("memory").textContent = `${size(now.available)} of memory free`;
  if (S.tree && now.model && now.model.folder !== S.drawn) forget(); // another page opened another model
  const before = S.state, name = S.model?.folder;
  S.state = now.state === "running" ? "ready" : now.state;
  S.model = now.model;
  $("model").hidden = !now.model;
  if (now.model) $("model").textContent = now.model.name;
  if (S.state === "loading") {
    if (!S.tree) await call("GET", "/api/anatomy").then((tree) => setTree(tidy(tree), true)).catch(() => {}); // not drawn yet
    drawPicker();
    setTimeout(refresh, 350);
  } else if (S.state === "ready" && (before !== "ready" || name !== now.model.folder)) {
    try { setTree(tidy(await call("GET", "/api/anatomy")), false); } catch (error) { say(error); }
    S.picking = false;
    drawPicker();
    $("question").focus();
  } else if (S.state === "empty" && before !== "empty") {
    forget();
    if (now.message) toast(now.message);
    drawPicker();
  }
  drawTalk();
}

function forget() {
  finishMargin();
  gaze.forget();
  sheet.close();
  S.tree = S.off = S.part = null;
  menu.close();
  pushes.clear(); // what was asked of the neurons of this model says nothing about the next one
  S.past = [];
  S.push = [];
  finder.close();
  pusher.close();
  experts.setTree(null);
  drawTray();
  glass.draw();
}

function setTree(tree, pencil) {
  if (!S.off || S.off.tree.layers.length !== tree.layers.length) {
    S.off = new OffSet(tree);
    const kept = JSON.parse(sessionStorage.getItem("off") ?? "null");
    if (kept?.model === S.model.folder) { S.off.read(kept.off); S.push = kept.push ?? []; }
  }
  S.off.tree = S.tree = tree;
  S.drawn = S.model.folder;
  $("sheet").hidden = $("readout").hidden = $("tools").hidden = false;
  $("address").placeholder = tree.layers[0].mlp === "experts" ? "L12.E37.N401 or L10-14.attn" : "L12.N401 or L10-14.attn";
  sheet.setTree(tree, S.off, pencil, S.push);
  if (!pencil) experts.setTree(tree);
  drawTray();
  glass.draw();
  const m = tree.model;
  fill($("readout"), h("p", null, h("b", null, `${m.layers ?? tree.layers.length} layers, ${number(tree.neurons_total)} neurons.`), " Point at a part to ask what it is."), h("p.faint", null, "A peg pulls its part out. A strip opens the layer."));
}

let began = 0;
async function load(folder) {
  forget();
  S.model = { folder };
  began = Date.now();
  try {
    await call("POST", "/api/load", { folder });
    S.picking = false;
    S.state = "loading";
  } catch (error) { say(error); }
  refresh();
}

async function drawPicker() {
  const box = $("picker"), open = S.picking || S.state !== "ready";
  box.hidden = !open;
  $("sheet").hidden = $("readout").hidden = $("tools").hidden = $("tray").hidden = !S.tree || S.picking;
  if (!open) return;
  if (S.state === "loading") {
    box.classList.toggle("slim", Boolean(S.tree));
    const seconds = Math.round((Date.now() - (began ||= Date.now())) / 1000);
    fill(box, h("p.loading", null, h("b", null, `Loading ${S.model.name}.`), ` ${seconds} s. `, h("button.quiet.small", { type: "button", onclick: unload }, "Give up")));
    return;
  }
  box.classList.remove("slim");
  let found;
  try { found = await call("GET", "/api/models"); } catch (error) { return void fill(box, h("p.wrong", null, error.message)); }
  const here = S.model?.folder, others = found.models.filter((m) => !m.opens);
  fill(box, 
    h("h2", null, "Open a model"),
    h("p.lead", null, "See what it is made of, pull parts out, and talk to what is left. Its files are never changed."),
    found.models.some((m) => m.opens)
      ? h("ul.models", null, found.models.filter((m) => m.opens).map((m) => h("li", null, h("button.model-row", { type: "button", disabled: Boolean(m.problem) && m.folder !== here, onclick: () => (m.folder === here ? ((S.picking = false), drawPicker()) : load(m.folder)) },
          h("strong", null, m.name), h("span.faint", null, m.folder === here ? "open now" : m.need ? `${m.type}, needs ${size(m.need)}` : m.type), m.problem && m.folder !== here ? h("span.problem", null, m.problem) : null))))
      : noModel(found),
    h("p.faint", null, found.stand_in ? "" : `Looked in ${found.roots.join(" and ")}. ${size(found.available)} of memory can be had now.`),
    others.length ? h("details.faint", null, h("summary", null, `${others.length} more ${others.length === 1 ? "folder" : "folders"} that openqwen cannot open`), h("ul", null, others.map((m) => h("li", null, h("b", null, m.name), `. ${m.problem}`)))) : null,
    here ? h("p", null, h("button", { type: "button", onclick: unload }, "Unload the model"), h("span.faint", null, " All of its memory goes back at once.")) : null);
}

/** What a person does who has no model yet, or has it somewhere else. */
function noModel(found) {
  const folder = found.roots[0];
  return h("div.no-model", null,
    h("p", null, h("b", null, "No model that openqwen can open is here yet."), " It opens Qwen3.5 and Qwen4 as a folder with a config.json and *.safetensors files."),
    h("p", null, "If you have one, end openqwen and start it again with ", h("code", null, "--models"), " and the folder it lies in. If not, README.md names the ones that were tried, how large they are, and the command that gets them. Put it into ", h("code", null, folder), "."),
    h("button", { type: "button", onclick: () => drawPicker() }, "Look again"));
}

async function unload() {
  S.busy?.stop();
  try { await call("POST", "/api/unload", {}); } catch (error) { say(error); }
  S.picking = false;
  refresh();
}

const ready = () => S.state === "ready" && !S.busy;

// ---- what is out ----

function change(act) {
  if (!S.off) return;
  if (performance.now() - S.changedAt > 400) remember(); // one drag is one step back
  S.changedAt = performance.now();
  act(S.off);
  changed();
}

const remember = () => S.past.push({ off: S.off.list(), push: S.push });
/** Everything that is changed now, as one text: two equal texts mean the same model. */
const mark = (off, push = []) => JSON.stringify([off, push]);

function replace(list, words, push = []) {
  if (!S.tree) return toast("Open a model first.");
  remember();
  S.off = OffSet.from(S.tree, list);
  S.push = push.filter((p) => p.layer <= S.tree.layers.length);
  const left = S.off.unknown.length;
  changed();
  toast(left ? `${words} ${left} of its ${list.length} parts are not in this model.` : words);
}

function undo() {
  if (!S.past.length) return;
  const { off, push } = S.past.pop();
  S.off = OffSet.from(S.tree, off);
  S.push = push;
  changed();
}

function changed() {
  sheet.update(S.off, S.push);
  experts.update();
  if (S.part) tell(S.part, S.extra);
  sessionStorage.setItem("off", JSON.stringify({ model: S.model.folder, off: S.off.list(), push: S.push }));
  drawTray();
  drawAgain();
  glass.draw();
  strip.draw();
  finder.mark();
  checkAddress();
  const thinks = [...S.off.list().map((a) => parse(a).when), ...S.push.map((p) => p.when && parseTime(p.when))].some((w) => w?.part === "think");
  if (thinks && !S.thinks && !$("thinking").checked) { think(true); toast("It thinks before it answers now: something is at work only then."); }
  S.thinks = thinks;
}

/** A thought needs room: with the usual 120 words the answer would often not come. */
function think(on) {
  $("thinking").checked = on;
  const max = $("max");
  if (on && max.value === "120") max.value = "600";
  else if (!on && max.value === "600") max.value = "120";
}
$("thinking").addEventListener("change", () => think($("thinking").checked));

function drawTray(all = false) {
  const tray = $("tray");
  tray.hidden = !S.off || S.picking;
  if (!S.off) return;
  const list = S.off.list(), most = all ? 400 : 3;
  const back = S.past.length ? h("button.quiet.small", { type: "button", onclick: undo }, "Undo") : null;
  const some = list.length + S.push.length > 0;
  tray.classList.toggle("some", some);
  tray.classList.toggle("all", all);
  if (!some) return void fill(tray, h("p", null, "Nothing is out. The model is whole."), h("span.gap"), back ?? "");
  fill(tray, 
    h("button.quiet.sum", { type: "button", "aria-expanded": String(all), title: all ? "Show less" : "Show the whole list", onclick: () => drawTray(!all) }, sum(S.off, S.push.length)),
    h("span.chips", null, S.push.map((p) => chip(`push L${p.layer} ×${p.strength}${p.when ? `@${p.when}` : ""}: ${p.to.slice(0, 18)}…`, `From “${p.from}” to “${p.to}”. Press to say when.`, (e) => pushMenu(e.currentTarget, p), "Take this push away", () => change(() => { S.push = S.push.filter((q) => q !== p); }))),
      list.slice(0, most).map((a) => chip(a, "Press to say how and when.", (e) => menu.part(e.currentTarget, parse(a)), `Put ${where(parse(a))} back as it was`, () => swap(parse(a), null))),
      list.length > most ? h("button.quiet.small", { type: "button", onclick: () => drawTray(true) }, `and ${number(list.length - most)} more`) : null),
    h("span.gap"), back ?? "",
    h("button.quiet.small", { type: "button", onclick: keepSet }, "Keep this set"),
    h("button.back", { type: "button", onclick: () => change(whole) }, "Put everything back"));
}

const chip = (text, title, open, away, act) => h("span.chip", null, h("button", { type: "button", title, "aria-haspopup": "true", onclick: open }, text), h("button.x", { type: "button", title: away, "aria-label": away, onclick: act }, "×"));

function pushMenu(button, push) {
  const set = (when) => { const next = { ...push, when: when ? timeText(when) : undefined }; change(() => { S.push = S.push.map((p) => (p === push ? next : p)); }); push = next; };
  menu.open(button, () => [h("p", null, `“${push.from}” → “${push.to}”`), h("div.menu-when", null, moment(push.when ? parseTime(push.when) : null, set)), h("div.menu-foot", null, h("button.quiet.small", { type: "button", onclick: () => menu.close() }, "Done"))]);
}

function whole(off) {
  S.off = new OffSet(off.tree);
  S.push = [];
}

async function keepSet() {
  try {
    const { bent: bends, noisy, timed } = S.off.counts(), said = what({ off: S.off.list(), push: S.push }),
      words = !S.off.size || bends + noisy + timed ? said[0].toUpperCase() + said.slice(1) : `Without ${inWords(S.off)}`, name = await shelf.free("recipes", words), m = S.tree.model;
    const recipe = { version: 1, model: { type: m.type, layers: S.tree.layers.length, hidden: m.hidden }, name, note: "", off: S.off.list(), push: S.push };
    await call("PUT", `/api/recipes/${encodeURIComponent(name)}`, recipe);
    toast("The set is on the shelf.", { name: "Name it", do: () => shelf.open("recipes", name) });
  } catch (error) { say(error); }
}

// ---- asking a part what it is ----

/** "*2, ~0.1, off@12-20" in words. */
const bendWords = (bends) => bends.split(", ").map((one) => {
  const [ending, time] = one.split("@");
  const does = ending.startsWith("*") ? `times ${ending.slice(1)}` : ending.startsWith("=") ? `held at ${ending.slice(1)}` : ending.startsWith("~") ? `noise ${ending.slice(1).split("#")[0]} × its own size` : ending === "off" ? "out" : ending;
  return time ? `${does} ${timeWords(parseTime(time))}` : does;
}).join(", ");

/** How far the words read from a neuron's weights can be believed. Measured by switching neurons off, on Qwen4 and on a small model:
 *  the real change of all words went with these words by about 0 in the first half of the layers, and by 0.3 to 0.7 up to nine tenths. */
function early(part) {
  const depth = part.layers[0] / S.tree.layers.length;
  return depth <= 0.5 ? "This early, these words say almost nothing about what it does." : depth <= 0.9 ? "Here these words tell only a part of what it does." : "";
}

const pushes = new Map();
let asking;
function tell(part, extra = "") {
  Object.assign(S, { part, extra });
  gaze.point(part);
  const route = part.kind === "route", bare = plain(part);
  const out = !route && S.off.has(bare), within = !out && S.off.within(bare), bend = !out && !within && S.off.bentAt(route ? { ...bare, kind: "expert" } : bare);
  const address = bend && S.off.has(part) ? format(part) : where(part);
  const second = h("p.second");
  fill($("readout"), 
    h("p", null, h("b.mono", null, address), h(`span.state${out || within || bend ? ".is-out" : ""}`, null, bend ? bendWords(bend) : out ? "out" : within ? `silent, ${within} is out` : "in place"), about(part, S.tree)), second);
  if (extra) second.append(h("span.faint", null, extra));
  clearTimeout(asking);
  if (!["neuron", "expertNeuron", "sharedNeuron"].includes(part.kind)) return;
  const show = (n) => {
    const words = (list) => list.slice(0, 6).map(([t]) => h("span.word", null, t.trim() || JSON.stringify(t)));
    if (n.up?.length) second.append(h("span.faint", { title: n.note ?? "" }, "pushes towards "), ...words(n.up), h("span.faint", null, " away from "), ...words(n.down ?? []), early(part) ? h("span.faint", null, ` ${early(part)}`) : "");
    else second.append(h("span.faint", null, n.note ?? ""));
    const around = n.fired?.[0]?.around;
    if (around) second.append(h("span.faint", { title: "On a page of ordinary text." }, " fired most at "), h("span", null, `…${around[0].slice(-22)}`), h("b", null, around[1]), h("span", null, `${around[2].slice(0, 14)}…`));
  };
  if (pushes.has(address)) return show(pushes.get(address));
  asking = setTimeout(async () => {
    if (!ready()) return;
    try { pushes.set(address, await call("GET", `/api/neuron/${address}?folder=${encodeURIComponent(S.model.folder)}`)); } catch { return; } // the line stays empty
    if (S.part && format(S.part) === address && second.isConnected) show(pushes.get(address));
  }, 300);
}

function go(part) {
  if (part.kind === "last") { $("sheet").querySelector(".last .peg").focus(); return tell(part); }
  const opens = !["layer", "attn", "mlp", "ple", "norm"].includes(part.kind);
  sheet.open(part.layers[0], opens ? part : null);
  tell({ ...part, layers: [part.layers[0], part.layers[0]] });
}

/** While an address is typed, the line below the sheet says what it is, or what is wrong with it. */
function checkAddress(speak = false) {
  const text = $("address").value;
  $("address").classList.remove("bad");
  $("pull").textContent = "Pull out";
  if (!text.trim() || !S.tree) return;
  const { parts, error } = read(text, S.tree);
  if (parts.length && parts.every((p) => S.off.has(p))) $("pull").textContent = "Put back";
  else if (parts.length && parts.every(altered)) $("pull").textContent = "Bend";
  if (!speak) return;
  if (error) fill($("readout"), h("p", null, error));
  else if (parts.length === 1) tell(parts[0]);
  else if (parts.length) fill($("readout"), h("p", null, `${parts.length} addresses.`));
}

/** The parts that the box names; when it names none, the box says so. */
function named() {
  const { parts, error } = read($("address").value, S.tree);
  if (error) { $("address").classList.add("bad"); fill($("readout"), h("p.wrong", null, error)); }
  return parts;
}

$("address").addEventListener("input", () => checkAddress(true));
$("goto").addEventListener("submit", (e) => {
  e.preventDefault();
  const parts = named();
  if (!parts.length) return;
  const out = !parts.every((p) => S.off.has(p));
  // a part that is out does not work twice as strong: bending it puts it back first
  change((off) => parts.forEach((p) => { if (out && altered(p) && !p.when && p.kind !== "route") off.free(plain(p)); if (out || bent(p)) off.set(p, out); else off.free(p); }));
  tell(parts[0]);
  $("address").select();
});
/** What else can be done with the part in the box than pulling it out, and when. */
$("more").addEventListener("click", () => {
  if (menu.close()) return;
  const [part] = named();
  if (part) menu.part($("more"), part); else toast("Type an address first, or press a peg.");
});

// ---- the talk ----

const settings = () => ({
  max_tokens: Number($("max").value) || 120, temperature: Number($("temperature").value) || 0,
  seed: Number($("seed").value) || 0, thinking: $("thinking").checked,
});

/** Something that keeps the model at work until it is done or stopped. */
async function work(act) {
  const abort = new AbortController();
  S.busy = { stop: () => { S.busy.stopped = true; call("POST", "/api/stop", {}).catch(() => abort.abort()); } };
  const busy = S.busy;
  drawBusy();
  try { await act(abort.signal); } finally {
    S.busy = null;
    drawBusy();
  }
  return Boolean(busy.stopped);
}

/** One run. Fills `sides` as the events come; `grow(side)` after each. */
async function run(body, sides, grow, told = {}) {
  let prompt = null;
  const stopped = await work(async (signal) => {
    for await (const e of events({ ...body, folder: S.model.folder }, signal)) {
      if (e.event === "error" && e.side && sides[e.side]) { Object.assign(sides[e.side], { end: "error", wrong: e.text }); grow(e.side); }
      else if (e.event === "parted") told.said = e.said;
      else if (e.event === "start") prompt = e.ids ?? null;
      else if (e.event === "token") { called(sides, e); sides[e.side].tokens.push(e); grow(e.side); }
      else if (e.event === "end") { sides[e.side].end = e.reason; sides[e.side].seconds = e.seconds; sides[e.side].again = e.again; grow(e.side); }
      else if (e.event === "error") throw new Error(e.text);
    }
  });
  return { prompt, stopped };
}

/** The turns that the model read before the question of a turn. */
const before = (turn) => turn.before ?? (turn.goeson ? messagesFor(S.turns.slice(0, S.turns.indexOf(turn)), "", true).slice(0, -1) : []);

/** Ask a kept question again in the way it was asked: the same parts, pushes, settings and talk before it. */
function replay(kept, words) {
  if (S.busy) return toast("The model is still answering.");
  if (!S.tree) return toast("Open a model first.");
  if (kept.model && kept.model !== S.model.name) words += ` It came from another model, ${kept.model}.`;
  replace(kept.off, words, kept.push);
  const warm = kept.settings?.temperature > 0 ? `Temperature ${kept.settings.temperature} and seed ${kept.settings.seed}, as then.` : undefined;
  ask(kept.question, warm, { settings: kept.settings, before: kept.before ?? [] });
}

/** The experts that come with a word were called for the one before it: the model reads a word to say the next. */
function called(sides, e) {
  if (!e.calls) return;
  const before = sides[e.side].tokens.at(-1);
  if (before) before.called = e.calls;
  if (e.side === "changed" || !sides.changed) experts.called(e.calls);
}

async function ask(question, note, kept) {
  question = question.trim();
  if (!question) return;
  if (S.busy) return toast("The model is still answering.");
  if (S.state !== "ready") return toast(S.state === "loading" ? "The model is still loading." : "Open a model first.");
  finishMargin();
  const off = S.off.list(), push = S.push, set = { ...settings(), ...kept?.settings }, goeson = $("goeson").checked;
  const messages = kept ? [...kept.before, { role: "user", content: question }] : messagesFor(S.turns, question, goeson);
  const other = off.length + push.length > 0, both = other && $("compare").checked, fresh = () => ({ tokens: [], end: null });
  const turn = { question, note, off, push, messages, settings: set, model: S.model.name, folder: S.model.folder };
  if (kept) turn.before = kept.before;
  else if (goeson) turn.goeson = true;
  if (both || !other) turn.normal = fresh();
  if (other) turn.changed = fresh();
  S.turns.push(turn);
  const view = show(turn);
  drawTalk();
  view.el.scrollIntoView({ block: "end" });
  try {
    if (experts.isOpen) experts.begin(other ? "changed" : "normal");
    const { prompt } = await run({ messages, off, settings: { ...set, push, calls: experts.isOpen }, compare: both }, turn, (side) => { view.grow(side); follow(); }, turn);
    turn.prompt = prompt;
  } catch (error) { turn.error = error.message; }
  for (const side of ["normal", "changed"]) if (turn[side] && !turn[side].end) { turn[side].end = "stopped"; view.grow(side); }
  view.finish();
  experts.end();
  follow();
  drawAgain();
  if (!turn.error) { await stamp(turn, view); saveChat(); }
  if (S.state === "ready") refresh();
}

async function stamp(turn, view) {
  if (!S.tree) return;
  for (const { dare, score } of met(turn, S.tree)) {
    const unit = turn.off.some((a) => altered(parse(a) ?? {})) ? dare.unit.replace(/out$/, "changed") : dare.unit; // under noise nothing is out
    view.stamp(`${dare.title}: ${number(score)} ${unit}`);
    try { if (await shelf.record(dare, score, turn)) toast(`“${dare.title}”: ${number(score)} ${unit}. Your best so far.`, { name: "Keep it as an oddity", do: () => shelf.keep(turn) }); } catch (error) { say(error); }
  }
}

function follow() {
  const box = $("turns");
  if (box.scrollHeight - box.scrollTop - box.clientHeight < 160) box.scrollTop = box.scrollHeight;
}

function show(turn) {
  const view = new TurnView(turn, { word: look, hint, again: (t) => ask(t.question), keep: (t) => (S.tree ? shelf.keep(t) : toast("Open the model first.")), pull: (t) => replace(t.off, "It is changed in the same way again.", t.push), repair: (t) => patches.repair(t), transplant: (t) => patches.offer(t) });
  S.views.set(turn, view);
  $("turns").append(view.el);
  for (const found of turn.hunts ?? []) hunts.show(turn, view, found);
  for (const found of turn.transplants ?? []) patches.show(turn, found);
  return view;
}

function drawTalk() {
  const box = $("turns"), first = box.querySelector(".start");
  if (S.turns.length) return void first?.remove();
  const mode = S.state === "ready" ? "ready" : "none";
  if (first?.dataset.mode === mode) return;
  first?.remove();
  box.append(h("div.start", { "data-mode": mode },
    mode === "none"
      ? [h("h2", null, "Talk to a model with parts missing."), h("p", null, "Pick a model on the right. Ask it something. Pull a part out and ask again: both answers stand side by side, with the first word that differs.")]
      : [h("h2", null, "Ask it something."), h("p", null, "Then pull a part out on the right, or fill the glass below, and ask the same again."),
        h("h3", null, "Or begin with trouble"),
        h("ul.starters.tries", null, TRIES.map((t) => h("li", null, h("button", { type: "button", onclick: () => begin(t) }, h("span", null, t.title), h("span.faint", null, t.why))))),
        h("h3", null, "Questions that break well"),
        h("ul.starters", null, STARTERS.slice(0, 5).map((s) => h("li", null, h("button", { type: "button", onclick: () => ask(s.text) }, h("span", null, s.text), h("span.faint", null, s.why)))))]));
}

/** One press on the first page: the change is set up, and the question asked. */
async function begin(t) {
  replace(t.off(S.tree.layers.length), `${t.title}.`);
  await ask(t.ask, undefined, { settings: t.set, before: [] });
  const turn = S.turns.at(-1);
  if (t.into && turn?.normal?.end && !turn.error && !S.busy) patches.offer(turn, t.into);
}

/** The bar above the box: the dare that is on, and the offer to ask the same again when the model has changed since. */
function drawAgain() {
  const box = $("again"), last = S.turns.at(-1), parts = [];
  if (S.dare) parts.push(h("p.dare", null, h("b", null, `${S.dare.title}. `), S.dare.text, h("button.quiet.small", { type: "button", onclick: () => { S.dare = null; drawAgain(); } }, "Leave it")));
  if (last && S.off && !S.busy && ready() && mark(last.off, last.push) !== mark(S.off.list(), S.push)) {
    parts.push(h("p", null, sum(S.off, S.push.length) || "The model is whole again.", h("button", { type: "button", onclick: () => ask(last.question) }, "Ask the same again")));
  }
  box.hidden = !parts.length;
  fill(box, ...parts);
}

function drawBusy() {
  const busy = Boolean(S.busy);
  $("ask").textContent = busy ? "Stop" : "Ask";
  $("ask").classList.toggle("stop", busy);
  for (const id of ["each", "surprise", "push"]) $(id).disabled = busy;
  finder.busy(busy);
  drawAgain();
}

$("composer").addEventListener("submit", (e) => {
  e.preventDefault();
  if (S.busy) return S.busy.stop();
  const text = $("question").value;
  if (!text.trim() || S.state !== "ready") return void ask(text);
  if (!S.dare) $("question").value = "";
  ask(text);
});
$("question").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!S.busy) $("composer").requestSubmit(); }
  else if (e.key === "ArrowUp" && !$("question").value && S.turns.length) { e.preventDefault(); $("question").value = S.turns.at(-1).question; }
});

function hint(el, token, turn, side) {
  const pop = $("pop");
  if (experts.isOpen && !S.busy) experts.light(token?.called);
  if (!el) return void (pop.hidden = true);
  const rows = (token.top ?? []).slice(0, 5), under = side === "changed" ? during(turn, token) : [];
  fill(pop, 
    rows.length ? h("p.faint", null, "The likeliest words here") : "",
    ...rows.map(([text, p]) => { const bar = h("i"); bar.style.width = `${Math.max(1, p * 70)}px`; return h("div", null, h("span.word", null, visible(text)), bar, h("span", null, short(p))); }),
    under.length ? h("p.at-work", null, `At work on it: ${under.slice(0, 3).join(", ")}`) : "",
    h("p.faint", null, `${token.when ? `Word ${token.when.replace("@think", "").replace("@", "")}${token.thinking ? " of the thought" : ""}. ` : ""}Press it for more.`));
  pop.hidden = false;
  const at = el.getBoundingClientRect(), box = pop.getBoundingClientRect();
  pop.style.left = `${Math.max(8, Math.min(innerWidth - box.width - 8, at.left))}px`;
  pop.style.top = `${at.bottom + box.height + 10 < innerHeight ? at.bottom + 6 : at.top - box.height - 6}px`;
}
const visible = (text) => (text.trim() ? text.trim() : text.includes("\n") ? "new line" : "space");
const short = (p) => percent(p).replace("over ", ">").replace("under ", "<");

// ---- the column beside the layers ----

function finishMargin() {
  S.marginPress = null;
  S.each = false;
  document.querySelector(".looked")?.classList.remove("looked");
  if (sheet.marginRows) sheet.margin(null);
  strip.close();
}

/** What each layer would have said at the place of one word. */
async function look(turn, side, i, el) {
  hint(null);
  if (!ready()) return toast(S.busy ? "The model is still answering." : "Open the model first.");
  if (turn.folder !== S.model.folder) return toast(`This answer came from ${turn.model}. Open it to look inside.`);
  if (!turn.prompt) return toast("The question's tokens were not kept with this answer. Ask again to look inside.");
  try {
    S.busy = { stop: () => {} };
    drawBusy();
    const seen = await call("POST", "/api/look", { tokens: [...turn.prompt, ...turn[side].tokens.map((t) => t.id)], position: turn.prompt.length + i, off: side === "changed" ? turn.off : [], push: side === "changed" ? turn.push ?? [] : [], folder: turn.folder });
    finishMargin();
    el.classList.add("looked");
    let first = null; // the layer from which on the word stays the likeliest
    for (const l of [...seen.layers].reverse()) { if (l.rank_of_token !== 0) break; first = l.n; } // by number: “Paris” with and without a space are two words
    const rows = new Map(seen.layers.map((l) => {
      const [text, p] = l.top[0];
      const change = `attention added ${(l.attn * 100).toFixed(0)}% of the size of what came in, feed-forward ${(l.mlp * 100).toFixed(0)}%`;
      return [l.n, { text: visible(text), note: short(p), mark: l.n === first, faint: l.rank_of_token !== 0,
        title: `After layer ${l.n}: ${l.top.map(([t, q]) => `${visible(t)} ${short(q)}`).join(", ")}. “${visible(seen.token)}” is number ${number(l.rank_of_token + 1)} in its list. In this layer ${change}.` }];
    }));
    sheet.margin({ title: `“${visible(seen.token)}” after each layer, ${side} model`, close: finishMargin, rows });
    S.marginPress = (n) => sheet.open(n);
    if (seen.note) toast(seen.note);
    const { tokens } = turn[side], said = tokens.filter((t) => !t.thinking);
    strip.open({ turn, side, i, text: visible(tokens[i].text), word: tokens[i].thinking ? "" : wordAt(said, said.indexOf(tokens[i])) });
  } catch (error) { say(error); } finally { S.busy = null; drawBusy(); }
}

const EACH = { layer: "each layer", attn: "each attention", mlp: "each feed-forward part" };

/** The same question again and again, each time with one other part out as well. */
async function pullEach(kind) {
  const question = $("question").value.trim() || S.turns.at(-1)?.question || STARTERS[0].text;
  if (!ready()) return toast(S.busy ? "The model is still answering." : "Open the model first.");
  finishMargin();
  const messages = messagesFor([], question, false), base = S.off.list(), out = OffSet.from(S.tree, base), push = S.push, set = { ...settings(), max_tokens: 14, thinking: false };
  const rows = new Map();
  sheet.margin({ title: `“${question.slice(0, 40)}” without ${EACH[kind]}`, close: () => { S.busy?.stop(); finishMargin(); }, rows });
  S.each = true;
  S.marginPress = (n) => { if (S.busy || !rows.has(n)) return; const part = { kind, layers: [n, n] }; replace([...base, format(part)], `${format(part)} is out.`, push); ask(question); };
  const one = async (off) => { const side = { tokens: [], end: null }; const { stopped } = await run({ messages, off, settings: { ...set, push } }, { normal: side, changed: side }, () => {}); return stopped ? null : side; };
  let normal, same = 0;
  try {
    normal = await one(base);
    for (const l of S.tree.layers) {
      if (!normal || !S.each) return;
      const part = { kind, layers: [l.n, l.n] };
      if (out.has(part)) { rows.set(l.n, { text: "already out", faint: true }); sheet.marginRow(l.n); continue; }
      const side = await one([...base, format(part)]);
      if (!side || !S.each) return;
      const at = partedAt(normal.tokens, side.tokens), text = textOf(side).replace(/\s+/g, " ").trim();
      if (side.wrong) { rows.set(l.n, { text: "(no words)", title: `Without ${format(part)}: ${side.wrong}` }); sheet.marginRow(l.n); continue; }
      if (at === null) same++;
      rows.set(l.n, at === null ? { text: "the same", faint: true, title: text } : { text: text || "(nothing)", mark: at === 0, title: `Without ${format(part)}: ${text}\nDiffers from token ${at + 1} on. Press to pull it out and ask in full.` });
      sheet.marginRow(l.n);
    }
    toast(`${same} of ${S.tree.layers.length} times the first ${set.max_tokens} tokens stayed the same.`);
  } catch (error) { say(error); }
}

/** Which layer holds its drink best: how much noise at one layer the model takes before fewer than half of the words of its answer are its first choice. */
async function drinkingContest() {
  const turn = S.turns.findLast((t) => t.normal?.end && t.prompt && t.folder === S.model.folder && t.normal.tokens.length);
  if (!ready()) return toast(S.busy ? "The model is still answering." : "Open the model first.");
  if (!turn) return toast("Ask something first: the normal answer is what it must hold on to.");
  finishMargin();
  const rows = new Map(), last = turn.prompt.length;
  sheet.margin({ title: `Noise that breaks “${cut(turn.question, 34)}”`, close: () => { S.busy?.stop(); finishMargin(); }, rows });
  S.marginPress = (n) => { const limit = rows.get(n)?.limit; if (limit && !S.busy) replay({ ...turn, off: [`L${n}~${limit}`], push: [], before: before(turn) }, `Layer ${n} with noise ${limit}.`); };
  const body = { tokens: [...turn.prompt, ...turn.normal.tokens.map((t) => t.id)], start: last, folder: S.model.folder };
  try {
    await work(async (signal) => {
      for await (const e of events(body, signal, "/api/sober")) {
        if (e.event === "error") throw new Error(e.text);
        if (e.event !== "limit") continue;
        const [size, kept] = e.kept.findLast(([x]) => x === e.limit) ?? e.kept.at(-1);
        rows.set(e.n, { limit: e.limit, text: e.limit === null ? "over 16" : String(e.limit), bar: (Math.log2(e.limit ?? 32) + 3) / 8,
          title: e.limit === null ? `Layer ${e.n}: noise 16 times the size of its state, and ${percent(kept)} of the words are still the first choice.` : `Layer ${e.n}: at noise ${size} × its state only ${percent(kept)} of the words were still the first choice. Press to hear it speak like that.` });
        if (sheet.marginRows?.rows === rows) sheet.marginRow(e.n);
      }
    });
    const found = [...rows].map(([n, r]) => [n, r.limit ?? 32]), most = Math.max(...found.map(([, x]) => x)), least = Math.min(...found.map(([, x]) => x)), names = (x) => { const list = found.filter(([, y]) => y === x).map(([n]) => n); return `${list.length === 1 ? "layer" : "layers"} ${list.slice(0, 5).join(", ")}${list.length > 5 ? " and more" : ""}`; };
    if (found.length === S.tree.layers.length) toast(`Holds the most: ${names(most)}. The least: ${names(least)}. One draw of noise: another can move a limit by a step.`);
  } catch (error) { say(error); }
}

$("each").addEventListener("click", () => {
  if (menu.close()) return;
  menu.list($("each"), "The last question once for each layer:",
    [...Object.entries({ layer: "without the whole layer", attn: "without its attention", mlp: "without its feed-forward part" }).map(([kind, text]) => [text, () => pullEach(kind)]), ["how much noise it takes", drinkingContest]]);
});

$("surprise").addEventListener("click", () => {
  if (!ready()) return;
  const { text, off } = surprise(S.tree);
  remember();
  S.off = OffSet.from(S.tree, off);
  S.push = [];
  changed();
  ask($("question").value.trim() || S.turns.at(-1)?.question || STARTERS[Math.floor(Math.random() * STARTERS.length)].text, `Surprise. ${text}.`);
});

// ---- keeping the talk ----

const slim = (side) => side && { end: side.end, tokens: side.tokens.map(({ id, text, thinking, when }) => ({ id, text, when, ...(thinking ? { thinking } : {}) })) };
let saving = Promise.resolve();
/** One save after the other: each names the state that it goes on from, so a copy of this tab and this one never write over each other. */
function saveChat() {
  if (!S.turns.length) return; // a new talk was begun meanwhile
  const first = S.turns[0].question, name = () => `${new Date().toISOString()} ${cut(first, 60)}`;
  const chat = (S.chat ??= { name: name(), saved: 0 });
  const value = { model: S.model?.name ?? "", turns: S.turns.filter((t) => !t.error).map((t) => ({ ...t, normal: slim(t.normal), changed: slim(t.changed) })) };
  const again = (error) => {
    if (error.status !== 412) throw error;
    Object.assign(chat, { name: name(), saved: 0 });
    toast("This talk was changed in another tab, or deleted. What you see here is kept under a name of its own.");
    return put();
  };
  const put = async () => { chat.saved = (await call("PUT", `/api/chats/${encodeURIComponent(chat.name)}?seen=${chat.saved}`, value)).saved; };
  saving = saving.then(put).catch(again).then(() => { if (S.chat === chat) sessionStorage.setItem("chat", chat.name); }).catch(say);
}

function openChat(item) {
  if (S.busy) return toast("The model is still answering.");
  newTalk();
  S.chat = { name: item.name, saved: item.saved };
  sessionStorage.setItem("chat", item.name);
  S.turns = item.value.turns;
  drawTalk();
  S.turns.forEach(show);
  $("turns").scrollTop = $("turns").scrollHeight;
  drawAgain();
}

function newTalk() {
  finishMargin();
  S.turns = [];
  S.views.clear();
  S.chat = null;
  sessionStorage.removeItem("chat");
  $("turns").replaceChildren();
  drawTalk();
  drawAgain();
}

// ---- buttons and keys ----

$("model").addEventListener("click", () => { if (S.state === "ready") { S.picking = !S.picking; experts.close(); drawPicker(); if (!S.picking) drawTray(); } });
$("shelf").addEventListener("click", () => shelf.open(shelf.tab === "dares" ? "oddities" : shelf.tab));
$("dares").addEventListener("click", () => shelf.open("dares"));
$("find").addEventListener("click", () => finder.toggle());
$("experts").addEventListener("click", () => (experts.isOpen ? experts.close() : (finishMargin(), experts.open())));
$("push").addEventListener("click", () => pusher.toggle());
$("newtalk").addEventListener("click", () => (S.busy ? toast("The model is still answering.") : newTalk()));
$("settings").addEventListener("click", () => {
  const box = $("settings-box");
  box.hidden = !box.hidden;
  $("settings").setAttribute("aria-expanded", String(!box.hidden));
});
const KEYS = [["/", "type an address"], ["A", "write a question"], ["Z", "undo the last pull"], ["B", "put everything back"], ["O", "keep the last answer as an oddity"], ["Arrow keys", "walk through the sheet, a layer or an answer"], ["Space", "pull out, or put back"], ["Enter", "open a layer; look inside a word"], ["Esc", "stop the answer, or close what is open"]];
$("keys").addEventListener("click", () => {
  fill($("keys-box"), h("h2", null, "Keys"), h("dl", null, KEYS.flatMap(([k, t]) => [h("dt", null, k), h("dd", null, t)])),
    h("h2", null, "Good to know"), h("ul", null,
      h("li", null, "Press a peg and drag over others to pull many."), h("li", null, "Ranges work in addresses: L10-14.attn, L12.E0-31. Bare numbers work too: 12 is layer 12."),
      h("li", null, "A part can also be bent: L12.mlp*2 makes it twice as strong, L12.attn*-1 turns it round, and L12.N401=8 holds a neuron at 8."),
      h("li", null, "L12~0.2 adds noise a fifth as large as the layer's own state. The glass beside the question does it in every layer. L12~0.2#7 is another draw."),
      h("li", null, "Anything can work only for a time: L12.attn@think, L16-24.mlp@12-20 (words of the answer), L12@read. Press an address in the list of what is out to choose."), h("li", null, "Layers count from 1. Heads, experts and neurons count from 0."), h("li", null, "Nothing on disk changes. What is out is out only in memory.")),
    h("button", { type: "button", onclick: () => $("keys-box").close() }, "Close"));
  $("keys-box").showModal();
});
addEventListener("keydown", (e) => {
  if (e.key === "Escape" && !document.querySelector("dialog[open]")) {
    if (menu.close()) return;
    if (S.busy) return S.busy.stop();
    if (sheet.marginRows || strip.isOpen) return finishMargin();
    if (experts.isOpen) return experts.close();
    return sheet.close();
  }
  if (e.metaKey || e.ctrlKey || e.altKey || /^(INPUT|TEXTAREA|SELECT)$/.test(e.target.tagName) || document.querySelector("dialog[open]")) return;
  const act = {
    "/": () => S.tree && $("address").focus(), a: () => $("question").focus(), z: undo,
    b: () => S.off && (S.off.size || S.push.length) && change(whole), o: () => S.turns.length && !S.busy && S.tree && shelf.keep(S.turns.at(-1)),
  }[e.key.toLowerCase()];
  if (act) { e.preventDefault(); act(); }
});
setInterval(() => { if (!document.hidden && !S.busy && S.state !== "loading") refresh(); }, 8000);
document.addEventListener("visibilitychange", () => { if (!document.hidden && !S.busy && S.state !== "loading") refresh(); });

await refresh();
drawPicker();
const kept = sessionStorage.getItem("chat");
if (kept) await call("GET", `/api/chats/${encodeURIComponent(kept)}`).then(openChat).catch(() => sessionStorage.removeItem("chat"));
document.body.dataset.ready = "yes";
