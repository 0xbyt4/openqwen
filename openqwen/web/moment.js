// Choosing a time: always, while it reads, while it thinks, in the answer, or on some words.

import { fill, h } from "./dom.js";

const CHOICES = [["", "all the time"], ["read", "only while it reads"], ["think", "only while it thinks"], ["answer", "only in the answer"], ["words", "only on these words"], ["thought", "only on these words of the thought"]];

/** `when` is {part, first, last} or null for always. `set(when)` is called with each new choice. */
export function moment(when, set) {
  const box = h("span.moment"), some = when && when.part !== "read" && (when.first > 1 || when.last !== null);
  const chosen = !when ? "" : some ? (when.part === "think" ? "thought" : "words") : when.part;
  const pick = h("select", { "aria-label": "When it is at work", onchange: () => {
    const kind = pick.value;
    if (kind === "words" || kind === "thought") draw(kind, { part: kind === "words" ? "answer" : "think", first: some ? when.first : 12, last: some ? when.last : 20 }, true);
    else { draw(kind, null); set(kind ? { part: kind, first: 1, last: null } : null); }
  } }, CHOICES.map(([value, text]) => h("option", { value, selected: value === chosen }, text)));
  function draw(kind, now, fresh = false) {
    if (kind !== "words" && kind !== "thought") return fill(box, pick);
    const number = (label, value) => h("input", { type: "number", min: 1, max: 8192, value: value ?? "", placeholder: "end", "aria-label": label, onchange: () => {
      const a = Math.max(1, Number(first.value) || 1), b = last.value === "" ? null : Math.max(a, Number(last.value) || a);
      first.value = a;
      last.value = b ?? "";
      set({ part: now.part, first: a, last: b });
    } });
    const first = number("From word", now.first), last = number("To word. Empty: to the end", now.last);
    fill(box, pick, h("span.moment-words", { title: "Words are tokens: whole words, pieces of words and marks. Point at a word of an answer to see its number. An empty second box means to the end." }, first, " to ", last));
    if (fresh) set(now);
  }
  draw(chosen, when);
  return box;
}
