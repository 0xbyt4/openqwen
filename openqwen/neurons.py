"""Finding neurons, and telling what is known of one. The answers are lists of plain values for the page."""

import mlx.core as mx
import numpy as np

from openqwen import pushes
from openqwen.address import NEURONS, AddressError, check
from openqwen.inside import FRAME, MARK, as_message, as_tokens, inside_of
from openqwen.scan import ORDINARY, Group, Scan, columns, neuron_points, ordinary, usual, values_by_group
from openqwen.weigh import silence
from openqwen.weigh import weigh as _weigh

LIMIT = 60
AMONG = 50  # a word must be among this many strongest pushes of a neuron that is said to push towards it


class FindError(ValueError):
    """A search that cannot be made. The text is a sentence for the person."""


def find(lab, kind, limit=LIMIT, off=(), **rest):
    """Neurons, the best first.

    kind "text"        text, or tokens; at: only these places     neurons that this text wakes more than ordinary text does
    kind "difference"  text, other                                neurons that are stronger on one of the two texts
    kind "words"       words                                      neurons that push towards the words, read from the weights
    kind "like"        address                                    neurons that write in the same direction, or against it
    kind "single"      layer, experts                             neurons of a layer that push hardest towards one word

    Each has `address`, `value`, `token` and `where`, and what else its kind can say. `left_out` counts the neurons that a plain
    list would have shown and why this one does not.
    """
    kinds = {"text": _by_text, "difference": _by_difference, "words": _by_words, "like": _like, "single": _single}
    if kind not in kinds:
        raise FindError(f"There is no search of the kind {kind}. There are {', '.join(kinds)}.")
    return kinds[kind](inside_of(lab), max(1, min(int(limit), 500)), off, **rest)


def one_neuron(inside, address):
    """`(group, number)` of an address that names a single neuron."""
    (found,) = check([address], inside.points)
    if found.kind not in NEURONS or max(len(found.layers), len(found.items), len(found.neurons)) > 1:
        raise AddressError(f"{address} is not one neuron. One neuron is written like L12.N401 or L12.E37.N401.")
    kind = {"neuron": "N", "expert neuron": "E", "shared neuron": "S"}[found.kind]
    return Group(found.layers[0], kind, found.items[0] if kind == "E" else 0), found.neurons[0]


def _text(inside, text=None, tokens=None):
    if tokens is not None:
        read = as_tokens(inside, tokens)
    elif isinstance(text, str) and text.strip():
        read = as_message(inside, text.strip())
    else:
        raise FindError("There is no text to read.")
    if not read.places():
        raise FindError("There is no word in this text, only marks.")
    return read


def _tops(scan, score, limit):
    """The best `(score, group, neuron)` of a scan. `score(group, deeds)` gives one number for each neuron."""
    best = []
    for group, deeds in scan.deeds.items():
        row = score(group, deeds)
        k = min(limit, len(row))
        best += [(float(row[i]), group, int(i)) for i in np.argpartition(row, len(row) - k)[-k:]]
    return sorted(best, key=lambda b: (-b[0], b[1].address(b[2])))[:limit]


def _row(inside, scan, group, n):
    deeds = scan.deeds[group]
    place = int(deeds.where[n])
    return {
        "address": group.address(n),
        "value": float(deeds.value[n]),
        "token": inside.word(scan.text.tokens[place]),
        "where": place,
        "around": around(inside, scan.text.tokens, place),
    }


def around(inside, tokens, place, reach=6):
    """The text before and after a place."""
    before = inside.tokenizer.decode(tokens[max(0, place - reach) : place])
    return [before, inside.word(tokens[place]), inside.tokenizer.decode(tokens[place + 1 : place + 1 + reach])]


def _by_text(inside, limit, off, text=None, tokens=None, at=None):
    read = _text(inside, text, tokens)
    if at is not None:
        at = [int(i) for i in at]
        if not at or min(at) < 0 or max(at) >= len(read.tokens):
            raise FindError(f"The places to look at must be between 0 and {len(read.tokens) - 1}.")
    scan = Scan(inside, read, off, at=at)

    def lift(group, deeds):
        own, level = usual(inside, group)
        elsewhere = at is None and deeds.peak_any > 2 * deeds.peak
        return np.where(elsewhere, 0, deeds.peak / np.sqrt(own**2 + level**2 + 1e-30))

    found = _tops(scan, lift, limit)
    rows = [_row(inside, scan, g, n) | {"lift": round(score, 1)} for score, g, n in found if score > 0]
    shown = {(g, n) for _, g, n in found}
    left = {FRAME: 0, MARK: 0, "anything": 0}
    level = {}
    for _, g, n in _tops(scan, lambda g, d: d.peak_any / max(level.setdefault(g, usual(inside, g)[1]), 1e-30), limit):
        if (g, n) in shown:
            continue
        kind = read.kinds[scan.deeds[g].where_any[n]]
        left[kind if kind in left else "anything"] += 1
    note = "Fired more here than on ordinary text. `lift` says how many times more."
    return _answer(rows, scan, left, note)


def _answer(rows, scan, left, note):
    if scan.text.cut:
        note += f" The last {scan.text.cut} tokens of the text were too many and were not read."
    ran = sum(len(d.peak) for d in scan.deeds.values())
    return {"neurons": rows, "scanned": ran, "words": scan.words, "left_out": left, "note": note}


def _by_difference(inside, limit, off, text=None, other=None):
    sides = [Scan(inside, _text(inside, t), off) for t in (text, other)]
    rows = []

    def part(scan, group, base):
        deeds = scan.deeds.get(group)
        if deeds is None:
            return 0.0, base / scan.words
        mean = deeds.total / scan.words
        return mean, (np.maximum(deeds.square / scan.words - mean**2, 0) + base) / scan.words

    def score(group, deeds):
        own, level = usual(inside, group)
        base = own**2 + level**2 + 1e-30
        (a, va), (b, vb) = (part(s, group, base) for s in sides)
        return np.abs(a - b) / np.sqrt(va + vb)

    found = {}
    for scan in sides:
        for value, g, n in _tops(scan, score, limit):
            found[g, n] = value
    for (g, n), value in sorted(found.items(), key=lambda f: -f[1])[:limit]:
        means = [float(s.deeds[g].total[n] / s.words) if g in s.deeds else 0.0 for s in sides]
        stronger = int(abs(means[1]) > abs(means[0]))
        if g not in sides[stronger].deeds:
            continue
        rows.append(
            _row(inside, sides[stronger], g, n)
            | {"side": ("text", "other")[stronger], "score": round(value, 1), "means": [round(m, 4) for m in means]}
        )
    note = "Different on the two texts, word for word on average. `side` is the text on which it is stronger."
    if min(s.words for s in sides) < 8:
        note += " One of the texts has fewer than 8 words, so much of this can be chance."
    return _answer(rows, sides[0], {}, note)


def _push_rows(inside, found, limit, words=None):
    """Rows for `[(group, n, _)]` from the weights. With `words`, only neurons that have one of them among their strongest pushes."""
    rows, left = [], 0
    for start in range(0, len(found), 32):
        some = found[start : start + 32]
        table = pushes.pushes(inside, mx.stack([pushes.direction(inside, g, n) for g, n, _ in some]))
        mx.eval(table)
        for (g, n, cosine), row in zip(some, table):
            up, down = pushes.strongest_words(inside, row, 6)
            entry = {"address": g.address(n), "up": up, "down": down, "cosine": round(cosine, 3), "where": None}
            if words is None:
                entry |= {"value": round(cosine, 3), "token": (up if cosine > 0 else down)[0][0]}
            else:
                push = row[mx.array(words)]
                ranks = [int(((row > p) if p > 0 else (row < p)).sum()) for p in push]
                if min(ranks) >= AMONG:
                    left += 1
                    continue
                best = ranks.index(min(ranks))
                value = float(push[best])
                entry |= {"value": round(value, 2), "token": inside.word(words[best]), "rank": ranks[best]}
            entry["sign"] = 1 if entry["value"] > 0 else -1
            rows.append(entry)
    return rows, left


STRAIGHT = (
    "Read from the weights, along the straight way to the output; the layers in between are left out. "
    "With sign -1 the neuron does it when its value is below zero."
)


def _by_words(inside, limit, off, words=()):
    if isinstance(words, str):
        words = words.split()
    words = [w for w in words if w.strip()]
    if not words:
        raise FindError("There is no word to look for.")
    tokens = [pushes.token_of(inside, w) for w in words]
    ids = [t for t, _ in tokens]
    found = pushes.closest(inside, pushes.word_target(inside, ids), 2 * limit)
    rows, left = _push_rows(inside, found, limit, ids)
    rows.sort(key=lambda r: -abs(r["value"]))
    note = STRAIGHT
    if broken := [w for w, (_, whole) in zip(words, tokens) if not whole]:
        note += f" The model writes {', '.join(broken)} in several pieces; only the first piece was looked for."
    return {"neurons": rows[:limit], "scanned": total(inside), "left_out": {"weak": left}, "note": note}


def _like(inside, limit, off, address=""):
    group, n = one_neuron(inside, address)
    found = pushes.closest(inside, pushes.direction(inside, group, n), limit + 1)
    rows, _ = _push_rows(inside, [f for f in found if f[:2] != (group, n)][:limit], limit)
    note = (
        f"Neurons that write in the direction of {address}, or against it where the cosine is below zero. " + STRAIGHT
    )
    return {"neurons": rows, "scanned": total(inside), "left_out": {}, "note": note}


def _single(inside, limit, off, layer=0, experts=None):
    if not isinstance(layer, int) or not 1 <= layer <= inside.layers:
        raise FindError(f"This search needs a layer from 1 to {inside.layers}.")
    count = inside.points.parts[layer]["experts"]
    note = STRAIGHT
    if count:
        experts = list(range(8)) if experts is None else [int(e) for e in experts]
        if not experts or min(experts) < 0 or max(experts) >= count:
            raise FindError(f"Layer {layer} has the experts 0 to {count - 1}.")
        note += f" Only {len(experts)} of {count} experts and the shared one were read."
    found = pushes.single_minded(inside, layer, limit, experts)
    rows = [
        {
            "address": g.address(n),
            "value": round(v, 1),
            "token": inside.word(w),
            "where": None,
            "sign": 1 if v > 0 else -1,
        }
        for g, n, v, w in found
    ]
    parts = inside.points.parts[layer]
    scanned = len(experts) * parts["neurons"] + parts["shared"] if count else parts["neurons"]
    return {"neurons": rows, "scanned": scanned, "left_out": {}, "note": note}


def total(inside):
    return sum((p["experts"] or 1) * p["neurons"] + (p["shared"] or 0) for p in inside.points.parts.values())


def trace(lab, address, text=None, tokens=None, off=()):
    """The value of one neuron on every token of a text: what a page needs to colour the text."""
    inside = inside_of(lab)
    group, n = one_neuron(inside, address)
    read = _text(inside, text, tokens)
    values = [0.0] * len(read.tokens)

    def listen(name, value, about):
        for g, places, rows, _ in values_by_group(name, value, about):
            if g == group:
                for place, row in zip(places, rows):
                    values[place] = float(row[n])

    inside.forward(read.tokens, (neuron_points(inside.points, [group.layer]), listen), off=off)
    words = [{"text": inside.word(t), "value": v, "kind": k} for t, v, k in zip(read.tokens, values, read.kinds)]
    return {"address": group.address(n), "words": words}


def describe(lab, address):
    """What is known of one neuron: the words that it pushes up and down, and where it fired in the ordinary text."""
    inside = inside_of(lab)
    group, n = one_neuron(inside, address)
    row = pushes.pushes(inside, pushes.direction(inside, group, n)[None])[0]
    up, down = pushes.strongest_words(inside, row)
    scan = ordinary(inside)
    seen = trace(inside, address, text=ORDINARY)["words"]
    fired = [i for i, w in enumerate(seen) if w["value"] and w["kind"] != FRAME]
    top = sorted(fired, key=lambda i: -abs(seen[i]["value"]))[:5]
    own, level = usual(inside, group)
    inside_text = [i for i, w in enumerate(seen) if w["kind"] != FRAME]
    note = (
        "`up` holds while its value is above zero; below zero the two lists change places. "
        + STRAIGHT.split(" With")[0]
    )
    if not fired:
        note += " Its expert was not called once on the ordinary text."
    return {
        "address": group.address(n),
        "up": up,
        "down": down,
        "fired": [{"value": seen[i]["value"], "around": around(inside, scan.text.tokens, i)} for i in top],
        "above_zero": round(sum(seen[i]["value"] > 0 for i in fired) / len(fired), 2) if fired else None,
        "ran": round(len(fired) / len(inside_text), 3),
        "usual": round(float(own[n] / level), 2) if level else 0.0,
        "length": round(float(mx.linalg.norm(columns(inside, group)[:, n])), 3),
        "trust": inside.kept.get("trust", {}).get(group.layer),
        "note": note,
    }


def weigh(lab, address, text=None, tokens=None, off=()):
    """Switch one neuron off on a text and compare with other neurons that were as strong there: see `openqwen.weigh`."""
    inside = inside_of(lab)
    group, n = one_neuron(inside, address)
    return _weigh(inside, group, n, _text(inside, text, tokens), off)


TRUST_TEXT = "The patient has a fever and a cough, so the doctor gave him an antibiotic."


def trust(lab, layers=8, each=4):
    """How far the words read from the weights can be believed, layer by layer: `{layer: correlation}`, measured on this model.

    In some layers the strongest neurons of a text are switched off one by one. The change of all words' scores at the neuron's
    strongest place is compared with the push that the weights tell. 1 is the same picture, 0 is none. The layers in between are
    drawn as straight lines.
    """
    inside = inside_of(lab)

    def measure():
        text = as_message(inside, TRUST_TEXT)
        normal = inside.forward(text.tokens, fine=True)
        mx.eval(normal)
        scan = Scan(inside, text)
        known = {}
        for layer in sorted({round(n) for n in np.linspace(1, inside.layers, layers)}):
            here = [(g, d) for g, d in scan.deeds.items() if g.layer == layer]
            level = {g: max(usual(inside, g)[1], 1e-30) for g, _ in here}
            best = [(float(d.peak[n] / level[g]), g, int(n)) for g, d in here for n in np.argsort(-d.peak)[:each]]
            fits = []
            for _, g, n in sorted(best, key=lambda b: -b[0])[:each]:
                place, value = int(scan.deeds[g].where[n]), float(scan.deeds[g].value[n])
                off = inside.forward(text.tokens, silence(g, n), fine=True)
                real = np.array(inside.readout.scores((normal[place] - off[place])[None])[0].astype(mx.float32))
                told = np.array(pushes.pushes(inside, pushes.direction(inside, g, n)[None])[0]) * np.sign(value)
                fits.append(float(np.corrcoef(real, told)[0, 1]) if real.any() else 0.0)
            known[layer] = float(np.median(fits))
        rows = range(1, inside.layers + 1)
        return {n: round(float(v), 2) for n, v in zip(rows, np.interp(rows, list(known), list(known.values())))}

    return inside.kept_or("trust", measure)


def callers(lab, texts, limit=5, off=()):
    """Which experts each of some texts calls more than the others do: `texts` is `{name: text}`.

    `share` is the part of a text's words that call the expert. The experts of a text are ordered by its share less the largest
    share in another text.
    """
    inside = inside_of(lab)
    points = [p for p in inside.points.names if p.endswith(".experts")]
    if not points:
        raise FindError("This model has no experts.")
    if len(texts) < 2:
        raise FindError("It takes two texts or more to tell their experts apart.")
    table = {}
    for name, text in texts.items():
        read = _text(inside, text)
        shares = {}

        def listen(point, value, about):
            layer = int(point[1:].split(".")[0])
            chosen = np.array(about["experts"][0])[read.places()]
            count = inside.points.parts[layer]["experts"]
            shares[layer] = np.bincount(chosen.ravel(), minlength=count) / len(chosen)

        inside.forward(read.tokens, (points, listen), off=off)
        table[name] = np.stack([shares[n] for n in sorted(shares)])
        numbers = sorted(shares)
    names = list(table)
    every = np.stack([table[name] for name in names])
    result = {}
    for i, name in enumerate(names):
        lead = every[i] - np.delete(every, i, axis=0).max(axis=0)
        order = np.argsort(-lead, axis=None, kind="stable")[:limit]
        result[name] = [
            {
                "address": f"L{numbers[layer]}.E{expert}",
                "share": {other: round(float(every[j, layer, expert]), 3) for j, other in enumerate(names)},
            }
            for layer, expert in (divmod(int(o), every.shape[2]) for o in order)
            if lead[layer, expert] > 0
        ]
    return {"texts": result, "called": {n: float((table[n] > 0).mean().round(3)) for n in names}}
