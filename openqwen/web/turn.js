// How one question and its answers look on the page.

import { fill, h } from "./dom.js";
import { altered, change, format, parse, where } from "./address.js";
import { differAt, during, idle, longWords, verdict } from "./talk.js";
import { parseTime, timeWords } from "./time.js";

export const some = (off, n = 3) => (off.length <= n ? off.join(", ") : `${off.slice(0, n).join(", ")} and ${off.length - n} more`);

/** What was done to the model for a changed answer, in short: "without L12.attn, with L3.mlp*2 while it thinks, noise 0.2 at L1-40, pushed at L9". */
export function what({ off, push = [] }) {
  const time = (when) => (when ? ` ${timeWords(when)}` : ""), rows = { without: [], with: [], "with noise": [], pushed: [] };
  for (const text of off) {
    const p = parse(text);
    if (!p) rows.without.push(text);
    else if (p.noise !== undefined) rows["with noise"].push(`${change(p).slice(1)} at ${where(p)}${time(p.when)}`);
    else rows[altered(p) ? "with" : "without"].push(format({ ...p, when: undefined }) + time(p.when));
  }
  for (const p of push) rows.pushed.push(`at L${p.layer}${time(p.when && parseTime(p.when))}`);
  return Object.entries(rows).filter(([, list]) => list.length).map(([word, list]) => `${word} ${some(list)}`).join(", ");
}

const ENDS = { length: "Cut at the longest answer that you allow.", stopped: "Stopped." };

export class TurnView {
  /** hooks: word(turn, side, i, el), hint(el, token | null), again(turn), keep(turn), pull(turn), repair(turn), transplant(turn) */
  constructor(turn, hooks) {
    this.turn = turn;
    this.hooks = hooks;
    this.sides = {};
    this.answers = h("div.answers");
    this.verdict = h("p.verdict");
    this.stamps = h("div.stamps");
    this.buttons = h("div.turn-buttons", { hidden: true },
      h("button.quiet.small", { type: "button", onclick: () => hooks.keep(turn) }, "Keep as an oddity"),
      h("button.quiet.small", { type: "button", onclick: () => hooks.again(turn) }, "Ask again"),
      turn.off.length || turn.push?.length ? h("button.quiet.small", { type: "button", title: "Change the model in the same way as for this answer.", onclick: () => hooks.pull(turn) }, "Set it up again") : null,
      turn.changed ? h("button.quiet.small", { type: "button", title: "Gives healthy states back at one layer after the other, and shows how far the answer comes back.", onclick: () => hooks.repair(turn) }, "Find the damage") : null,
      turn.changed ? null : h("button.quiet.small", { type: "button", title: "Put what the model worked out about this question into the answer to another one.", onclick: () => hooks.transplant(turn) }, "Transplant"));
    this.el = h("article.turn", null, h("h2", null, turn.question), turn.note ? h("p.turn-note", null, turn.note) : null,
      this.answers, this.verdict, this.stamps, this.buttons);
    for (const side of ["normal", "changed"]) if (turn[side]) this.#side(side);
    if (turn.normal && turn.changed) this.answers.classList.add("two");
    this.finish();
  }

  #side(side) {
    const { turn } = this;
    const title = side === "normal"
      ? h("h3", null, "Normal", null)
      : h("h3.changed", null, "Changed", h("span", { title: turn.off.join(", ").slice(0, 2000) }, what(turn)));
    const thought = h("p.thought"), text = h("p.text"), end = h("p.end");
    const box = h(`div.answer.${side}`, { tabIndex: 0, role: "group", "aria-label": `${side === "normal" ? "Normal" : "Changed"} answer. Left and right walk through its words, Enter looks inside.` }, title, thought, text, end);
    const el = (e) => (e.target.dataset?.i === undefined ? null : e.target);
    const token = (span) => turn[side].tokens[Number(span.dataset.i)];
    box.addEventListener("pointerover", (e) => el(e) && this.hooks.hint(e.target, token(e.target), turn, side));
    box.addEventListener("pointerout", () => this.hooks.hint(null));
    box.addEventListener("click", (e) => el(e) && this.hooks.word(turn, side, Number(e.target.dataset.i), e.target));
    box.addEventListener("blur", () => { box.querySelector(".at")?.classList.remove("at"); this.hooks.hint(null); });
    box.addEventListener("keydown", (e) => {
      const spans = box.querySelectorAll("[data-i]"), at = box.querySelector(".at");
      const i = at ? Number(at.dataset.i) : -1;
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        const next = spans[Math.max(0, Math.min(spans.length - 1, i + (e.key === "ArrowRight" ? 1 : -1)))];
        at?.classList.remove("at");
        next?.classList.add("at");
        if (next) this.hooks.hint(next, token(next), turn, side);
        e.preventDefault();
      } else if (e.key === "Enter" && at) this.hooks.word(turn, side, i, at);
    });
    this.sides[side] = { box, thought, text, end, shown: 0 };
    this.answers.append(box);
    this.grow(side);
  }

  /** Draw the tokens that came since the last time. */
  grow(side) {
    if (!this.sides[side]) this.#side(side);
    const view = this.sides[side], data = this.turn[side];
    for (; view.shown < data.tokens.length; view.shown++) {
      const t = data.tokens[view.shown], under = side === "changed" && during(this.turn, t).length > 0;
      (t.thinking ? view.thought : view.text).append(h(`span${under ? ".under" : ""}`, { "data-i": view.shown }, t.text));
    }
    view.box.classList.toggle("waiting", !data.end && !data.tokens.length);
    view.box.classList.toggle("running", !data.end);
    if (data.end) {
      const end = data.wrong ?? (data.tokens.length ? ENDS[data.end] ?? "" : data.end === "stopped" ? "Stopped." : "It said nothing at all.");
      view.end.textContent = [end, data.again && "Asked before, so this is the same answer, not worked out again."].filter(Boolean).join(" ");
    }
    if (side === "changed" && this.turn.normal) this.mark();
  }

  /** Show where the two answers part. */
  mark() {
    const { normal, changed } = this.turn;
    const at = differAt(normal, changed);
    if (at === null || at === this.marked || (at >= changed.tokens.length && !changed.end) || (at >= normal.tokens.length && !normal.end)) return;
    this.marked = at;
    for (const side of ["normal", "changed"]) {
      const word = this.sides[side].box.querySelector(`[data-i="${at}"]`);
      word?.classList.add("parted");
      if (word?.textContent.trim() === "") word.classList.add("blank"); // a new line or a space must be seen too
    }
  }

  finish() {
    const { turn } = this, done = (turn.normal ?? turn.changed)?.end && (!turn.changed || turn.changed.end);
    this.buttons.hidden = !done;
    if (turn.error) fill(this.verdict, h("span.wrong", null, turn.error));
    else if (done) {
      const late = idle(turn);
      this.verdict.textContent = [verdict(turn), late.length && `${some(late)} had nothing to do: no word was said in that time.`, longWords(turn)].filter(Boolean).join(" ");
      if (turn.normal && turn.changed) this.mark();
    }
  }

  stamp(text) { this.stamps.append(h("span.stamp", null, text)); }
}
