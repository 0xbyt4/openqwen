"""What each layer would have said: the state after a layer, sent straight through the model's last steps."""

import mlx.core as mx
import numpy as np

from openqwen.inside import TOO_LARGE, ReadError, inside_of

TOP = 5
SEEN = 10  # a word counts as seen by a layer when it is among this many likeliest


def look(lab, tokens, position, off=()):
    """What each layer would have said at the place of `tokens[position]`, the word that was said there.

    The state read is the one that led to the word, so the one at `position - 1`. `position` may be one past the end: then the
    word is not known yet. `rank_of_token` is 0 for the likeliest word.
    """
    inside = inside_of(lab)
    if not 1 <= position <= len(tokens):
        raise ReadError(f"There is no place {position} to look at: it must be between 1 and {len(tokens)}.")
    said = int(tokens[position]) if position < len(tokens) else None
    states, parts = {}, {}

    def listen(name, value, about):
        n, part = name[1:].split(".", 1)
        n = int(n)
        if part == "out":
            states[n] = value[:, -1:]
            parts[n]["before"] = about["before"][:, -1:]
        else:
            gates = about.get("gates")
            spread = 1.0 if gates is None else mx.linalg.norm(gates[0, -1].astype(mx.float32))
            parts.setdefault(n, {})[part] = length(value) * spread

    names = [f"L{n}.{part}" for n in range(1, inside.layers + 1) for part in ("attn.out", "mlp.out", "out")]
    inside.forward(tokens[:position], (names, listen), off=off)

    layers = []
    for n in range(1, inside.layers + 1):
        chances = _chances(inside.readout.logits(states[n])[0, 0])
        if not mx.isfinite(chances.sum()).item():
            raise ReadError(TOO_LARGE)
        before = length(parts[n]["before"])
        idle = mx.array_equal(
            states[n], parts[n]["before"]
        ).item()  # the layer is off: what its parts did was thrown away
        row = {"n": n, "top": top_words(inside, chances)}
        row["rank_of_token"] = None if said is None else int((chances > chances[said]).sum())
        row["p_of_token"] = None if said is None else float(chances[said])
        for part in ("attn", "mlp"):
            size = parts[n].get(f"{part}.out")
            row[part] = 0.0 if size is None or idle else float(size / mx.maximum(before, 1e-12))
        layers.append(row)
    favourites = [row["top"][0][0] for row in layers]
    return {
        "token": None if said is None else inside.word(said),
        "layers": layers,
        "decided": settled([f == favourites[-1] for f in favourites]),
    }


def length(state):
    return mx.linalg.norm(state[0, -1].astype(mx.float32))


def _chances(logits):
    return mx.softmax(logits.astype(mx.float32), axis=-1, precise=True)


def top_words(inside, chances, count=TOP):
    row = np.array(chances)
    order = np.argpartition(-row, count)[:count]
    order = order[np.argsort(-row[order], kind="stable")]
    return [[inside.word(i), float(row[i])] for i in order]


def settled(agree):
    """The first layer, from 1, from which it stays true to the end."""
    n = len(agree)
    while n > 0 and agree[n - 1]:
        n -= 1
    return min(n + 1, len(agree))


def decisions(lab, tokens, start=1, off=()):
    """For every word from `tokens[start]` on: the layer where the model made up its mind.

    `decided` is the first layer from which the final favourite stays the favourite to the end, `seen` the first one that has the
    said word among its ten likeliest. One pass over the tokens; a layer's scores are dropped before the next layer runs.
    """
    inside = inside_of(lab)
    start = max(1, start)
    said = mx.array([int(t) for t in tokens[start:]])
    if said.size == 0:
        raise ValueError("There is no word to look at.")
    favourite, rank, chance = [], [], []

    def listen(name, value, about):
        rows = []
        for i in range(0, said.size, 32):
            scores = inside.readout.logits(value[:, start - 1 + i : min(start - 1 + i + 32, len(tokens) - 1)])[0]
            word = said[i : i + 32, None]
            own = mx.take_along_axis(scores, word, axis=-1)
            p = mx.take_along_axis(_chances(scores), word, axis=-1)
            rows.append((mx.argmax(scores, axis=-1), (scores > own).sum(axis=-1), p[:, 0]))
            mx.eval(rows[-1])
        for store, parts in zip((favourite, rank, chance), zip(*rows)):
            store.append(np.concatenate([np.array(p) for p in parts]))

    inside.forward(tokens[:-1], ([f"L{n}.out" for n in range(1, inside.layers + 1)], listen), off=off)
    favourite, rank, chance = (np.stack(s) for s in (favourite, rank, chance))
    words = []
    for i in range(said.size):
        seen = np.flatnonzero(rank[:, i] < SEEN)
        words.append(
            {
                "i": start + i,
                "text": inside.word(tokens[start + i]),
                "decided": settled((favourite[:, i] == favourite[-1, i]).tolist()),
                "seen": int(seen[0]) + 1 if len(seen) else None,
                "p": float(chance[-1, i]),
                "favourite": inside.word(favourite[-1, i]),
                "early": inside.word(favourite[len(favourite) // 2, i]),
            }
        )
    return {"layers": inside.layers, "words": words}
