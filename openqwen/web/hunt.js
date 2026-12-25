// The hunt: press a word of an answer and let the program look for the fewest parts whose removal takes it away.

import { fill, h } from "./dom.js";
import { parse } from "./address.js";
import { percent } from "./talk.js";

const LETTER = /[\p{L}\p{N}'’-]/u;

/** The whole word around a token, because a word can be several tokens. Scripts without spaces give the token itself. */
export function wordAt(tokens, i) {
  const texts = tokens.map((t) => t.text), text = texts.join("");
  const from = texts.slice(0, i).join("").length, piece = texts[i];
  const lead = piece.search(LETTER);
  if (lead < 0) return "";
  if (/[\p{sc=Han}\p{sc=Hiragana}\p{sc=Katakana}\p{sc=Thai}]/u.test(piece)) return piece.trim();
  let a = from + lead, b = a;
  while (a > 0 && LETTER.test(text[a - 1])) a--;
  while (b < text.length && LETTER.test(text[b])) b++;
  return text.slice(a, b).replace(/^['’-]+|['’-]+$/g, "");
}

/** What one step of the hunt says, in words. */
export function stepWords(e, goal) {
  const parts = (n) => `${n} ${n === 1 ? "part" : "parts"}`;
  const change = e.careful ? ", and leaves other answers alone" : "";
  switch (e.step) {
    case "start": return "The model says it again. The hunt begins.";
    case "others": return e.question ? `Asking other questions first, to see later what breaks: ${e.question}` : "Asking the other questions again, with these parts out.";
    case "back": return `Layer ${e.layer}: what does each part do for “${goal}”?`;
    case "try": return e.count ? `${parts(e.count)}: “${goal}” at ${percent(e.p)}${e.met ? change : ""}.` : `The whole model: “${goal}” at ${percent(e.p)}.`;
    case "again": return `Asked for real it still goes wrong: “${e.answer.slice(0, 90)}” Hunting on.`;
    case "found": return `${parts(e.set.length)} do it: “${e.answer.slice(0, 90)}”${e.broken.length ? ` But ${e.broken.length} of ${e.others} other answers changed too. Looking for a finer set.` : " And no other answer changed."}`;
    case "proof": return `Putting ${e.put_back} back, to see whether it is needed.`;
    default: return "";
  }
}

/** The parts of a set by their layer, short: layer 3 has "N663 N2438". */
export function byLayer(set) {
  const rows = new Map();
  for (const address of set) {
    const n = parse(address).layers[0];
    rows.set(n, [...(rows.get(n) ?? []), address.replace(/^L\d+\.(attn\.)?/, "")]);
  }
  return rows;
}

export class Hunts {
  /** `box` holds the offer. hooks: events(body, onEvent) runs one hunt, tree(), ready(), margin(rows | null), row(n), pull(turn, side, set, again), save() */
  constructor(place, hooks) { Object.assign(this, { place, hooks }); }

  /** The offer for one word of an answer. */
  offer(turn, side, word, view) {
    this.away();
    if (!word) return;
    if (side === "changed" && turn.push?.length) return void fill(this.place, h("p.faint", null, "A push is at work in this answer. The hunt works only without one."));
    const experts = this.hooks.tree().layers[0].mlp === "experts", kinds = ["neurons", "heads", ...(experts ? ["experts"] : [])];
    let what = "neurons";
    const to = h("input", { type: "text", maxLength: 100, placeholder: "another word", "aria-label": "The word that shall come instead" });
    const tabs = kinds.map((k) => h("button.tab.small", { type: "button", "aria-pressed": String(k === what), onclick: () => { what = k; tabs.forEach((t, i) => t.setAttribute("aria-pressed", String(kinds[i] === k))); } }, k));
    const start = (other) => this.#start(turn, side, word, what, other, view);
    this.box = h("form.hunt-offer", { onsubmit: (e) => { e.preventDefault(); if (to.value.trim()) start(to.value.trim()); else to.focus(); } },
      h("button", { type: "button", title: "Looks for the fewest parts whose removal takes this word out of the answer. A few minutes at most.", onclick: () => start(null) }, `Make it forget “${word}”`),
      h("span", null, h("span.faint", null, "or say "), to, h("button.quiet.small", { type: "submit" }, "instead")),
      h("span.hunt-kinds", null, h("span.faint", null, "by its"), tabs));
    fill(this.place, this.box, h("p.faint", null, "It looks for the fewest parts whose removal takes the word away. A few minutes at most."));
  }

  away() { fill(this.place); }

  async #start(turn, side, word, what, to, view) {
    if (!this.hooks.ready()) return;
    this.hooks.begin();
    const goal = to ?? word, line = h("p.hunt-line"), track = h("div.hunt-track", { "aria-hidden": "true" }), rows = new Map();
    const box = h("section.hunt", null, h("h3", null, to ? `Making it say “${to}” for “${word}”` : `Hunting for “${word}”`), track, line);
    view.el.append(box);
    box.scrollIntoView({ block: "nearest" });
    this.hooks.margin(`the hunt for “${goal}”`, rows);
    const place = (n, row) => { if (row) rows.set(n, row); else rows.delete(n); this.hooks.row(n); };
    let result, lit = null, shown = new Map();
    const hear = (e) => {
      if (e.event === "hunted") return void (result = e);
      line.textContent = stepWords(e, goal);
      if (lit !== null) { place(lit, shown.get(lit)); lit = null; }
      if (e.step === "back") { lit = e.layer; place(lit, { text: shown.get(lit)?.text ?? "weighing its parts", note: "", mark: true }); }
      if (e.step === "try") {
        track.append(h("i", { className: e.met ? "met" : "", title: line.textContent, style: `height:${Math.max(4, Math.round(e.p * 100))}%` }));
        const now = byLayer(e.set);
        for (const n of shown.keys()) if (!now.has(n)) place(n, null);
        shown = new Map([...now].map(([n, list]) => [n, { text: list.join(" "), note: "" }]));
        for (const [n, row] of shown) place(n, row);
      }
    };
    const settings = { what, to, keep: this.hooks.asked(turn) };
    try { await this.hooks.events({ messages: turn.messages ?? [{ role: "user", content: turn.question }], word, off: side === "changed" ? turn.off : [], settings }, hear); }
    catch (error) { result = { note: error.message, wrong: true }; }
    this.hooks.margin(null);
    box.remove();
    result ??= { note: "The hunt ended without a word.", wrong: true };
    result.side = side;
    if (!result.wrong) { (turn.hunts ??= []).push(result); this.hooks.save(); }
    this.show(turn, view, result);
  }

  /** What a hunt found, below its turn. */
  show(turn, view, r) {
    const box = h("section.hunt", null, h("h3", null, r.wrong ? "No hunt" : r.to ? `“${r.to}” for “${r.word}”` : r.set ? `“${r.word}” is gone` : `“${r.word}” stays`));
    if (r.set) {
      const chips = r.set.slice(0, 24).map((a) => h("button.chip", { type: "button", title: "Show it in its layer", onclick: () => this.hooks.go(a) }, a));
      box.append(h("p.chips.wrap", null, chips, r.set.length > 24 ? h("span.faint", null, `and ${r.set.length - 24} more`) : null),
        h("div.hunt-two", null, h("p", null, h("b", null, "Before"), r.before.trim()), h("p.changed", null, h("b", null, "After"), r.after.trim() || "(nothing)")));
    }
    box.append(h("p", null, r.note));
    const list = (rows) => h("dl.hunt-others", null, rows.map((o) => [h("dt", null, o.question), h("dd", null, o.before.trim(), o.same ? null : h(o.kept ? "span.faint" : "span.now", null, ` → ${o.after.trim() || "(nothing)"}`))]));
    if (r.others) {
      const lost = r.others.filter((o) => !o.kept), rest = r.others.filter((o) => o.kept), same = rest.filter((o) => o.same).length;
      box.append(h("p", null, h("b", null, `${rest.length} of ${r.others.length} other answers are still there`), `${same < rest.length ? `, ${same} of them the same in their first ${r.others_read ?? 16} tokens` : ""}. In plain text the likeliest next word changed at ${r.plain.flips} of ${r.plain.places} places.`));
      if (lost.length) box.append(list(lost));
      if (rest.length) box.append(h("details.faint", null, h("summary", null, "What stayed"), list(rest)));
    }
    for (const a of r.also ?? []) box.append(h("p.faint", null, `Also found: ${a.set.length} ${a.set.length === 1 ? "part" : "parts"} that lose ${a.broken.length} other ${a.broken.length === 1 ? "answer" : "answers"}, and it says “${a.after.trim().slice(0, 90)}” `, h("button.quiet.small", { type: "button", onclick: () => this.hooks.pull(turn, r.side, a.set) }, "Pull these out")));
    if (r.set) box.append(h("div.turn-buttons", null,
      h("button.small", { type: "button", onclick: () => this.hooks.pull(turn, r.side, r.set, true) }, "Pull them out and ask again"),
      h("button.quiet.small", { type: "button", onclick: () => this.hooks.pull(turn, r.side, r.set) }, "Only pull them out"),
      h("span.faint", null, `${r.runs.toLocaleString("en")} sets tried in ${Math.round(r.seconds)} s`)));
    view.el.append(box);
    box.scrollIntoView({ block: "nearest" });
  }
}
