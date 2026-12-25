// Small helpers. Text always goes in as text, never as HTML.

/** h("button.quiet", {onclick}, "Ask") */
export function h(tag, props, ...children) {
  const [name, ...classes] = tag.split(".");
  const el = document.createElement(name);
  if (classes.length) el.className = classes.join(" ");
  for (const [key, value] of Object.entries(props ?? {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key in el && !key.startsWith("aria") && key !== "list") el[key] = value;
    else el.setAttribute(key, value === true ? "" : value);
  }
  el.append(...children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false));
  return el;
}

/** Put new children into an element. Nothing (null, false) is left out. */
export function fill(el, ...children) {
  el.replaceChildren(...children.flat(Infinity).filter((c) => c !== null && c !== undefined && c !== false && c !== ""));
}

export const $ = (id) => document.getElementById(id);

let gone;
/** A short message, with an optional button. */
export function toast(text, action) {
  const box = $("toast");
  clearTimeout(gone);
  fill(box, h("span", null, text), action ? h("button.quiet", { type: "button", onclick: () => { box.hidden = true; action.do(); } }, action.name) : null);
  box.hidden = false;
  gone = setTimeout(() => (box.hidden = true), action ? 9000 : 5000);
}

const AWAY = "The server does not answer. Is openqwen still running?";

export async function call(method, path, body) {
  let reply;
  try {
    reply = await fetch(path, { method, ...(body === undefined ? {} : { headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }) });
  } catch {
    throw new Error(AWAY);
  }
  const data = await reply.json();
  if (!reply.ok) throw Object.assign(new Error(data.error ?? `The server answered ${reply.status}.`), { status: reply.status });
  return data;
}

/** The events of one run, or of other work that takes long, as they come. */
export async function* events(body, signal, path = "/api/run") {
  let reply;
  try {
    reply = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal });
  } catch { throw new Error(signal.aborted ? "Stopped." : AWAY); }
  if (!reply.ok) throw new Error((await reply.json()).error);
  const reader = reply.body.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) return;
    const lines = (rest + value).split("\n");
    rest = lines.pop();
    for (const line of lines) if (line.startsWith("data: ")) yield JSON.parse(line.slice(6));
  }
}

export const colour = (name) => getComputedStyle(document.documentElement).getPropertyValue(`--${name}`).trim();

/** A canvas made sharp for this screen, ready to draw in CSS pixels. */
export function sharp(canvas, width, height) {
  const scale = window.devicePixelRatio || 1;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  canvas.style.height = `${height}px`;
  const pen = canvas.getContext("2d");
  pen.setTransform(scale, 0, 0, scale, 0, 0);
  pen.clearRect(0, 0, width, height);
  return pen;
}
