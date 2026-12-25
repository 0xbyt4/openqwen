// What a person keeps: oddities, sets of parts, talks; and the dares with their records.

import { picture, pieces, shapeOf, smallMap } from "./card.js";
import { $, call, fill, h, toast } from "./dom.js";
import { beats, DARES, SEEN } from "./play.js";
import { cut, marksOf, nameFor, textOf } from "./talk.js";
import { what } from "./turn.js";

const at = (kind, name) => `/api/${kind}/${encodeURIComponent(name)}`;
const day = (item) => new Date(item.saved * 1000).toLocaleDateString("en", { day: "numeric", month: "short", year: "numeric" });

export class Shelf {
  /** hooks: pull(off, words, push), open(chat), replay(kept, words), before(turn), tree(), model() */
  constructor(hooks) {
    this.hooks = hooks;
    this.box = $("shelf-box");
    this.box.addEventListener("click", (e) => { if (e.target === this.box) this.box.close(); });
  }

  async free(kind, wanted) {
    const names = new Set((await call("GET", `/api/${kind}`)).items.map((i) => i.name));
    let base = cut(wanted, 100), n = 2;
    if (/^\.\.?$/.test(base)) base = `“${base}”`; // an address that ends in one or two dots leads somewhere else
    let name = base;
    while (names.has(name)) name = `${base} ${n++}`;
    return name;
  }

  async keep(turn) {
    try {
      const name = await this.free("oddities", nameFor(turn));
      const value = {
        question: turn.question, normal: turn.normal && turn.changed ? textOf(turn.normal) : "", changed: textOf(turn.changed ?? turn.normal),
        off: turn.off, push: turn.push ?? [], marks: turn.changed ? marksOf(turn) : [], settings: turn.settings, before: this.hooks.before(turn), model: turn.model ?? this.hooks.model(), shape: shapeOf(this.hooks.tree()),
      };
      await call("PUT", at("oddities", name), value);
      toast(`Kept as “${name}”.`, { name: "Show and name it", do: () => this.open("oddities", name) });
    } catch (error) { toast(error.message); }
  }

  async open(tab = this.tab ?? "oddities", highlight) {
    this.tab = tab;
    const tabs = { oddities: "Oddities", dares: "Dares", recipes: "Sets", chats: "Talks" };
    const body = h("div.shelf-body");
    fill(this.box, 
      h("div.shelf-head", { role: "tablist" }, Object.entries(tabs).map(([key, text]) =>
        h("button.tab", { type: "button", role: "tab", "aria-selected": String(key === tab), autofocus: key === tab, onclick: () => this.open(key) }, text)),
        h("span.gap"), h("button.quiet", { type: "button", onclick: () => this.box.close() }, "Close")), body);
    if (!this.box.open) this.box.showModal();
    this.box.querySelector("[aria-selected=true]").focus();
    try {
      if (tab === "dares") return void fill(body, await this.#dares());
      const { items } = await call("GET", `/api/${tab}`);
      if (this.tab !== tab) return;
      const empty = {
        oddities: "Nothing here yet. When a broken model says something strange, press “Keep as an oddity” below its answer.",
        recipes: "Nothing here yet. “Keep this set” beside the list of what is out puts it here under a name.",
        chats: "Nothing here yet. Talks are kept by themselves.",
      };
      const make = { oddities: (i) => this.#card(i), recipes: (i) => this.#set(i), chats: (i) => this.#chat(i) }[tab];
      const shown = items.flatMap((i) => { try { return [make(i)]; } catch { return []; } }); // a file that another version wrote
      body.append(shown.length ? h(`div.${tab === "oddities" ? "cards" : "lines"}`, null, shown) : h("p.empty", null, empty[tab]));
      if (highlight) {
        const field = [...body.querySelectorAll("input.name")].find((i) => i.value === highlight);
        field?.focus();
        field?.select();
      }
    } catch (error) { body.append(h("p.empty.wrong", null, error.message)); }
  }

  #name(kind, item) {
    let old = item.name;
    const field = h("input.name", { value: old, maxLength: 100, "aria-label": "Name" });
    field.addEventListener("keydown", (e) => e.key === "Enter" && field.blur());
    field.addEventListener("change", async () => {
      const wanted = field.value.trim();
      if (!wanted || wanted === old) return void (field.value = old);
      try {
        const name = await this.free(kind, wanted);
        await call("PUT", at(kind, name), { ...item.value, ...(kind === "recipes" ? { name } : {}) });
        await call("DELETE", at(kind, old));
        item.name = old = field.value = name;
      } catch (error) { field.value = old; toast(error.message); }
    });
    return field;
  }

  #forget(kind, item, el) {
    return h("button.quiet.small", { type: "button", onclick: async () => {
      try {
        await call("DELETE", at(kind, item.name));
        el().remove();
        toast(`“${item.name}” is gone.`, { name: "Bring it back", do: async () => { await call("PUT", at(kind, item.name), item.value); if (this.box.open) this.open(kind); } });
      } catch (error) { toast(error.message); }
    } }, "Throw away");
  }

  #card(item) {
    const v = item.value;
    const use = (act) => () => { this.box.close(); act(); };
    const el = h("article.card", null,
      h("div.card-side", null, smallMap(v), h("p.mono", { title: v.off.join(", ") }, what(v) || "nothing out")),
      h("div.card-main", null, this.#name("oddities", item), h("p.card-question", null, v.question),
        h("div.card-answers", null, v.normal ? h("p", null, h("b", null, "Normal"), v.normal) : null, h("p.changed", null, h("b", null, what(v) ? "Changed" : "Said"), v.changed ? pieces(v.changed, [v.changed], v.marks ?? [])[0].map(([text, under]) => (under ? h("span.under", null, text) : text)) : "(nothing)")),
        h("p.faint", null, `${v.model}, ${day(item)}`),
        h("div.turn-buttons", null,
          h("button.quiet.small", { type: "button", onclick: use(() => this.hooks.replay(v, `“${item.name}” is set up again.`)) }, "Try it again"),
          h("button.quiet.small", { type: "button", onclick: () => this.#save(item) }, "Save as a picture"),
          this.#forget("oddities", item, () => el))));
    return el;
  }

  async #save(item) {
    const url = URL.createObjectURL(await picture(item.name, item.value));
    h("a", { href: url, download: `${item.name.replace(/[^\p{L}\p{N} -]/gu, "").trim() || "oddity"}.png` }).click();
    setTimeout(() => URL.revokeObjectURL(url), 10000);
  }

  #set(item) {
    const v = item.value;
    const el = h("article.line", null, this.#name("recipes", item), h("p.mono", { title: v.off.join(", ") }, what(v)), h("p.faint", null, `${v.model.layers} layers, ${day(item)}`),
      h("div.turn-buttons", null, h("button.quiet.small", { type: "button", onclick: () => { this.box.close(); this.hooks.pull(v.off, `“${item.name}” is set up.`, v.push); } }, "Pull these"), this.#forget("recipes", item, () => el)));
    return el;
  }

  #chat(item) {
    const turns = item.value.turns;
    const el = h("article.line", null, h("p.line-title", null, turns[0].question), h("p.faint", null, `${turns.length} ${turns.length === 1 ? "question" : "questions"}, ${item.value.model}, ${day(item)}`),
      h("div.turn-buttons", null, h("button.quiet.small", { type: "button", onclick: () => { this.box.close(); this.hooks.open(item); } }, "Open"), this.#forget("chats", item, () => el)));
    return el;
  }

  async records() {
    const { items } = await call("GET", "/api/records");
    return new Map(items.map((i) => [i.name, i.value]));
  }

  /** Write down a dare that was met. Gives true when it is the best so far. */
  async record(dare, score, turn) {
    const key = `${dare.id} ${this.hooks.model()}`.slice(0, 120), best = (await this.records()).get(key);
    if (!beats(dare, score, best?.score)) return false;
    await call("PUT", at("records", key), { score, off: turn.off.slice(0, 2000), push: turn.push ?? [], question: turn.question });
    return true;
  }

  async #dares() {
    const records = await this.records(), model = this.hooks.model();
    const tree = this.hooks.tree(), seen = tree ? SEEN.filter((s) => s.fits(tree)) : [];
    return [seen.length ? h("section", null, h("h3", null, "Seen"), h("p.empty", null, `${seen[0].by[0].toUpperCase()}${seen[0].by.slice(1)} said these at temperature 0. Below each: how far it held. Another version may say something else.`),
      h("div.seen", null, seen.map((s) => h("article", null, h("p.line-title", null, s.title), h("p.faint", null, s.ask), h("p", null, `“${s.said}”`), s.normal ? h("p.faint", null, `Unchanged it said: “${s.normal}”`) : null, h("p.faint", null, s.held), h("p.mono", null, what(s)),
        h("div.turn-buttons", null, h("button.quiet.small", { type: "button", onclick: () => { this.box.close(); this.hooks.replay({ question: s.ask, off: s.off, push: s.push, settings: { temperature: 0, seed: 0, thinking: false } }, "It is set up."); } }, "Try it")))))) : null,
      h("h3", null, "Dares"), h("p.empty", null, "A dare checks itself: ask with something out and Side by side on. The best score for each model is kept."),
      h("div.lines", null, DARES.map((d) => {
        const best = model && records.get(`${d.id} ${model}`.slice(0, 120));
        return h("article.line", null, h("p.line-title", null, d.title, best ? h("span.stamp", null, `best: ${best.score} ${d.unit}`) : null), h("p", null, d.text),
          h("div.turn-buttons", null,
            h("button.quiet.small", { type: "button", onclick: () => { this.box.close(); this.hooks.dare(d); } }, "Take it on"),
            best ? h("button.quiet.small", { type: "button", onclick: () => { this.box.close(); this.hooks.pull(best.off, "Your best is set up again.", best.push); } }, "Pull your best") : null));
      }))];
  }
}
