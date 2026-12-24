// What a talk is made of, and what can be measured about two answers. No drawing here.

/** The first place where two rows of tokens differ, or null when they are the same. */
export function partedAt(a, b) {
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) if (a[i].id !== b[i].id) return i;
  return a.length === b.length ? null : n;
}

export const textOf = (side) => (side?.tokens ?? []).filter((t) => !t.thinking).map((t) => t.text).join("");

export const percent = (p) => (p >= 0.995 ? "over 99%" : p < 0.01 ? "under 1%" : `${Math.round(p * 100)}%`);

const quote = (text) => `“${text.trim() || (text.includes("\n") ? "a new line" : "a space")}”`;

/** One sentence that says what the switch did, from the two rows of tokens alone. */
export function verdict(turn) {
  const a = turn.normal?.tokens, b = turn.changed?.tokens;
  if (!a || !b || !turn.normal.end || !turn.changed.end) return "";
  const at = partedAt(a, b);
  const moved = Math.max(0, ...b.map((t) => t.shift ?? 0));
  if (at === null) return `The same, word for word.${moved > 0 ? ` But underneath, up to ${percent(moved)} of the chances moved.` : ""}`;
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
    ? turns.flatMap((t) => {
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
  const at = partedAt(a, b);
  if (loops(textOf(turn.changed))) return "A stuck record";
  if (turn.normal && at !== null && a[at]?.text.trim() && b[at]?.text.trim()) return `${a[at].text.trim()} became ${b[at].text.trim()}`.slice(0, 60);
  const rest = at === null ? "" : b.slice(at).filter((t) => !t.thinking).map((t) => t.text).join("");
  return (rest.trim() || textOf(turn.changed ?? turn.normal)).trim().split(/\s+/).slice(0, 6).join(" ").slice(0, 60) || "Silence";
}
