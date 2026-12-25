// The numbers of a look back, without drawing.

/** Find a text in a row of token texts, the last one before the letter `end`: which tokens carry it, and which letters of it each one has. */
export function cover(texts, wanted, end = Infinity) {
  const whole = texts.join("").slice(0, end), text = wanted.trim(), from = text ? whole.lastIndexOf(text) : -1;
  if (from < 0) return null;
  const parts = [];
  let at = 0;
  texts.forEach((piece, p) => {
    const a = Math.max(at, from), b = Math.min(at + piece.length, from + text.length);
    if (a < b) parts.push([p, whole.slice(a, b)]);
    at += piece.length;
  });
  return { from, parts };
}

/** Weights stay as they are. Lengths become shares of their sum. */
export function sharesOf(values, measure) {
  if (measure !== "fetched") return values;
  const whole = values.reduce((sum, x) => sum + Math.abs(x), 0) || 1;
  return values.map((x) => x / whole);
}

/** The places with the largest numbers, largest first. With `kinds`, only words. */
export function best(shares, kinds, count) {
  const places = shares.map((x, p) => p).filter((p) => Math.abs(shares[p]) >= 0.005 && (!kinds || kinds[p] === "w"));
  return places.sort((a, b) => Math.abs(shares[b]) - Math.abs(shares[a])).slice(0, count);
}
