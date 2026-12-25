// What a talk is made of, and what can be measured about two answers. No drawing here.

import { format, parse } from "./address.js";
import { covers, parseTime } from "./time.js";

/** The first place where two rows of tokens differ, or null when they are the same. */
export function partedAt(a, b) {
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) if (a[i].id !== b[i].id) return i;
  return a.length === b.length ? null : n;
}

/** The same for two finished sides. A side that was broken off (by the person, or because its numbers overflowed) says nothing
 *  about the words that it did not come to. */
export function differAt(normal, changed) {
  const at = partedAt(normal.tokens, changed.tokens);
  const short = [normal, changed].filter((side) => side.tokens.length === at);
  return short.some((side) => side.end === "stopped" || side.end === "error") ? null : at;
}

/** The first letters of a text, with none cut in half. */
export const cut = (text, most) => Array.from(text).slice(0, most).join("");

export const textOf = (side) => (side?.tokens ?? []).filter((t) => !t.thinking).map((t) => t.text).join("");

export const percent = (p) => (p >= 0.995 ? "over 99%" : p < 0.01 ? "under 1%" : `${Math.round(p * 100)}%`);

const quote = (text) => `“${text.trim() || (text.includes("\n") ? "a new line" : "a space")}”`;

const timed = new WeakMap();
/** What was at work only for a time in a turn: [{text, when}], switches and pushes. */
function timesOf(turn) {
  if (!timed.has(turn)) {
    const switches = turn.off.filter((a) => a.includes("@")).map(parse).filter(Boolean).map((p) => ({ text: format(p), when: p.when }));
    timed.set(turn, [...switches, ...(turn.push ?? []).filter((p) => p.when).map((p) => ({ text: `The push at L${p.layer}`, when: parseTime(p.when) }))]);
  }
  return timed.get(turn);
}

/** Which of them were at work when a word was chosen. */
export const during = (turn, token) => timesOf(turn).filter((t) => covers(t.when, token.when)).map((t) => t.text);

/** The ones whose time never came: the thought was not there, or the answer was over before. */
export function idle(turn) {
  if (!["stop", "length"].includes(turn.changed?.end) || !turn.changed.tokens.some((t) => t.when)) return [];
  return timesOf(turn).filter((t) => t.when.part !== "read" && !turn.changed.tokens.some((word) => covers(t.when, word.when))).map((t) => t.text);
}

/** Where in the text of the changed answer such words stand: [[from, to], ...], in letters. */
export function marksOf(turn) {
  const found = [];
  let at = 0;
  for (const t of (turn.changed?.tokens ?? []).filter((t) => !t.thinking)) {
    const end = at + t.text.length;
    if (t.text && during(turn, t).length) found.at(-1)?.[1] === at ? (found.at(-1)[1] = end) : found.push([at, end]);
    at = end;
  }
  return found;
}

/** Long texts: one word after a prompt of 1,529 tokens had a chance of 56% to 92%, depending only on the size of the pieces in which the prompt was read. */
export const LONG = 1000;
export const longWords = (turn) => ((turn.prompt?.length ?? 0) > LONG ? "This talk is long, and chances are only rough here: in a test they moved by a third with the way the text was read." : "");

/** One sentence that says what the switch did, from the two rows of tokens alone. */
export function verdict(turn) {
  const a = turn.normal?.tokens, b = turn.changed?.tokens;
  if (!a || !b || !turn.normal.end || !turn.changed.end) return "";
  const at = differAt(turn.normal, turn.changed), ends = [turn.normal.end, turn.changed.end];
  const moved = Math.max(0, ...b.map((t) => t.shift ?? 0));
  if (at === null) return `The same, word for word${ends.includes("error") ? ", until the numbers grew too large" : ends.includes("stopped") ? ", as far as both went" : ""}.${moved > 0 ? ` But underneath, up to ${percent(moved)} of the chances moved.` : ""}`;
  const start = at === 0 ? "Different from the first word" : `The same for ${at} ${at === 1 ? "token" : "tokens"}`;
  if (!b[at]) return `${start}, then the changed model stopped.`;
  if (!a[at]) return `${start}, then the changed model went on where the normal one stopped.`;
  const [, before, after] = turn.said?.normal ?? [];
  const chance = before === undefined ? "" : ` ${quote(a[at].text)} had a chance of ${percent(before)}, and now ${percent(after)}.`;
  return `${start}${at === 0 ? ":" : ", then"} ${quote(a[at].text)} became ${quote(b[at].text)}.${chance}`;
}

/** The turns that go to the model for a new question. When the talk goes on, it goes on with what was really said:
 *  the changed answer where there is one. */
export function messagesFor(turns, question, goesOn) {
  const before = goesOn
    ? turns.filter((t) => !t.error).flatMap((t) => {
        const said = textOf(t.changed ?? t.normal);
        return said ? [{ role: "user", content: t.question }, { role: "assistant", content: said }] : [];
      })
    : [];
  return [...before, { role: "user", content: question }];
}

/** Does a text say the same one to six words at least four times in a row? */
export function loops(text) {
  const words = text.toLowerCase().split(/\s+/).filter(Boolean);
  for (let size = 1; size <= 6; size++) {
    let same = 0;
    for (let i = size; i < words.length; i++) {
      same = words[i] === words[i - size] ? same + 1 : 0;
      if (same >= size * 3) return true;
    }
  }
  return false;
}

/** The share of letters that are not from the Latin alphabet. */
export function foreign(text) {
  const letters = text.match(/\p{L}/gu) ?? [];
  return letters.length ? letters.filter((c) => !/\p{Script=Latin}/u.test(c)).length / letters.length : 0;
}

/** A first name for an oddity. The person can change it. */
export function nameFor(turn) {
  const a = turn.normal?.tokens ?? [], b = turn.changed?.tokens ?? [];
  const at = turn.normal && turn.changed ? differAt(turn.normal, turn.changed) : null;
  if (loops(textOf(turn.changed))) return "A stuck record";
  if (turn.normal && at !== null && a[at]?.text.trim() && b[at]?.text.trim()) return cut(`${a[at].text.trim()} became ${b[at].text.trim()}`, 60);
  const rest = at === null ? "" : b.slice(at).filter((t) => !t.thinking).map((t) => t.text).join("");
  return cut((rest.trim() || textOf(turn.changed ?? turn.normal)).trim().split(/\s+/).slice(0, 6).join(" "), 60) || "Silence";
}
