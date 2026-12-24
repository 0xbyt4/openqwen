// The small menu of one part: what shall be done to it, and when. It opens at the list of what is out and beside the address box.

import { change, parse, plain, where } from "./address.js";
import { $, fill, h } from "./dom.js";
import { moment } from "./moment.js";

export class Menu {
  /** hooks: isIn(part), put(old, next), go(part), said(part) */
  constructor(hooks) {
    this.hooks = hooks;
    addEventListener("pointerdown", (e) => { if (this.el && !this.el.contains(e.target) && !this.button.contains(e.target)) this.close(); }, true);
  }

  /** Gives true when one was open. */
  close() {
    const { el } = this;
    this.el = null; // first, because taking it away moves the focus, and that asks to close it again
    el?.remove();
    return Boolean(el);
  }

  /** `rows` makes the menu's content, and is asked again when something was chosen. */
  open(button, rows) {
    this.close();
    const el = h("div.menu"), room = $("tools").parentElement, box = room.getBoundingClientRect(), at = button.getBoundingClientRect();
    Object.assign(this, { button, el });
    this.draw = () => { const focus = [...el.querySelectorAll("button, select, input")].indexOf(document.activeElement); this.drawing = true; fill(el, rows()); this.drawing = false; if (focus >= 0) el.querySelectorAll("button, select, input")[focus]?.focus(); };
    el.addEventListener("focusout", (e) => { if (this.el === el && !this.drawing && e.relatedTarget && !el.contains(e.relatedTarget) && e.relatedTarget !== button) this.close(); });
    this.draw();
    room.append(el);
    el.style.left = `${Math.max(8, Math.min(at.left - box.left, box.width - el.offsetWidth - 12))}px`;
    el.style.top = `${at.bottom - box.top + 5}px`;
    el.querySelector("button").focus();
  }

  /** A list of [text, act]. */
  list(button, title, items) {
    this.open(button, () => [h("p.faint", null, title), items.map(([text, act]) => h("button.quiet", { type: "button", onclick: () => { this.close(); act(); } }, text))]);
  }

  part(button, part) {
    let now = part;
    this.open(button, () => {
      const inSet = this.hooks.isIn(now), own = now.kind === "route" ? { ...now, kind: "expert" } : now, neuron = /neuron$/i.test(now.kind);
      const put = (next) => { this.hooks.put(this.hooks.isIn(now) ? now : null, next); if (next) { now = next; this.draw(); this.hooks.said(now); } else this.close(); };
      const ways = [["is pulled out", ""], ["works twice as strong", "*2"], ["works half as strong", "*0.5"], ["works the other way round", "*-1"], ["trembles: noise half its size", "~0.5"],
        neuron && ["is held at 8 on every word", "=8"], ["expert", "route"].includes(now.kind) && ["cannot be picked by the router", ".route"]].filter(Boolean);
      const mine = (now.kind === "route" ? ".route" : "") + change(now), bare = where(own), other = inSet && !ways.some(([, e]) => e === mine);
      return [h("p.mono", null, bare),
        ways.map(([text, ending]) => h("button.quiet", { type: "button", "aria-pressed": String(inSet && ending === mine), onclick: () => put({ ...parse(bare + ending), when: now.when }) }, text)),
        other ? h("button.quiet", { type: "button", "aria-pressed": "true" }, `is changed by ${mine}`) : null,
        h("div.menu-when", null, moment(now.when ?? null, (when) => put({ ...now, when: when ?? undefined }))),
        h("div.menu-foot", null, own.kind === "last" ? null : h("button.quiet.small", { type: "button", onclick: () => { this.close(); this.hooks.go(plain(own)); } }, "Show it"),
          inSet ? h("button.quiet.small", { type: "button", onclick: () => put(null) }, "Put it back") : null)];
    });
  }
}
