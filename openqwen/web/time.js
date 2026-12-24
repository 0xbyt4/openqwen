// Times: while the model reads, while it thinks, in its answer, or from one word to another. The grammar is that of openqwen/when.py:
// read, think, answer, 10-, 10-20, -20, 10, think10-. Words are tokens and count from 1. The server says for each word which one it is.

export const clock = "Times are @read, @think, @answer, @10-20 (words of the answer), @10- and @think10-20.";

const FORM = /^(read|think|answer)?(\d+)?(-(\d+)?)?$/;

/** {part, first, last}; last is null when it has no end. null: the text is not a time. */
export function parseTime(text) {
  const [, name, a, on, b] = FORM.exec(text.trim().toLowerCase()) ?? [];
  const part = name ?? "answer";
  if (!name && !a && !b) return null;
  if (part === "read") return a || on ? null : { part, first: 1, last: null };
  if (on && !a && !b) return null;
  if (!a && !on) return { part, first: 1, last: null };
  const first = Number(a ?? 1), last = b ? Number(b) : on ? null : first;
  return first < 1 || (last !== null && last < first) ? null : { part, first, last };
}

/** The shortest text for a time, as the core writes it. */
export function timeText({ part, first, last }) {
  if (part === "read" || (first === 1 && last === null)) return part;
  const name = part === "answer" ? "" : part;
  return first === last ? `${name}${first}` : `${name}${first}-${last ?? ""}`;
}

/** Was the word that is called `label` ("@5", "@think17") said in this time? */
export function covers(when, label) {
  const at = label && parseTime(label.slice(1));
  return Boolean(at) && at.part === when.part && when.first <= at.first && at.first <= (when.last ?? at.first);
}

/** "while it thinks", "on words 12 to 20", "from word 10 on". */
export function timeWords({ part, first, last }) {
  if (part === "read") return "while it reads";
  const of = part === "think" ? " of the thought" : "";
  if (first === 1 && last === null) return part === "think" ? "while it thinks" : "in the answer";
  if (first === last) return `on word ${first}${of}`;
  return last === null ? `from word ${first}${of} on` : `on words ${first} to ${last}${of}`;
}
