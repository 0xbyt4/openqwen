"""Who the router calls: for every word of an answer while it is written, and for the texts of the map (see atlas.py)."""

import time

import mlx.core as mx
import numpy as np

from openqwen import atlas
from openqwen.inside import FRAME, as_message, inside_of


def spots(points, part="chosen"):
    return [name for name in points.names if name.endswith(f".{part}")]


class Watch:
    """The experts that were called for the newest word that the model read. It only reads, so the answer stays the same."""

    def __init__(self, points):
        self.names = spots(points)
        self.last = {}
        self.pairs = [(self.names, self._listen)] if self.names else []

    def _listen(self, name, value, about):
        self.last[name] = value  # its numbers are there as soon as the answer's next word is

    def take(self):
        """Layer after layer, in one row. An empty dict when the model has no experts, or read nothing since."""
        if not self.last:
            return {}
        found = [e for name in self.names for e in np.array(self.last[name])[0, -1].tolist()]
        self.last.clear()
        return {"calls": found}


def make(lab, folder, emit, stop):
    """Let the model read the texts of the map. Each one is kept at once, so a stopped run goes on where it was."""
    inside = inside_of(lab)
    names = spots(inside.points)
    if not names:
        raise atlas.AtlasError("This model has no experts, so there is no map of them.")
    left = atlas.missing(folder)
    done, of, start = len(atlas.TEXTS) - len(left), len(atlas.TEXTS), time.perf_counter()
    for text in left:
        if stop is not None and stop.is_set():
            break
        read(inside, folder, names, text)
        done += 1
        emit({"event": "progress", "read": done, "of": of, "seconds": round(time.perf_counter() - start, 1)})
    emit({"event": "end", "reason": "stop" if done == of else "stopped", "read": done, "of": of})


def read(inside, folder, names, text):
    layers = [int(name[1:].split(".")[0]) for name in names]
    message = as_message(inside, text.body)
    body = [i for i, kind in enumerate(message.kinds) if kind != FRAME]
    seen = {}

    def listen(name, value, about):
        seen[name] = value

    inside.forward(message.tokens, (names + spots(inside.points, "route"), listen))
    experts, weights = [], []
    for n in layers:
        chosen = seen[f"L{n}.chosen"]
        share = mx.take_along_axis(mx.softmax(seen[f"L{n}.route"], axis=-1, precise=True), chosen, axis=-1)
        if inside.model.model.layers[n - 1].mlp.norm_topk_prob:
            share = share / share.sum(axis=-1, keepdims=True)
        experts.append(chosen[0])
        weights.append(share[0].astype(mx.float32))
    experts, weights = mx.stack(experts, axis=1), mx.stack(weights, axis=1)
    mx.eval(experts, weights)
    count = inside.points.parts[layers[0]]["experts"]
    words = pieces(inside.tokenizer, [message.tokens[i] for i in body])
    atlas.keep(folder, text, words, layers, count, np.array(experts)[body], np.array(weights)[body])


def pieces(tokenizer, tokens):
    """The text of each token. A letter that takes several tokens comes with the last of them."""
    from openqwen.run import Text

    text = Text(tokenizer)
    return [text.add(token) for token in tokens]


ASKED = "Write a short text."


def as_answer(inside, text):
    """A text in the place where the model writes, and where it begins there.

    A model that was trained to answer never learned to foresee what a person types: in the person's place its chances mean little.
    """
    from openqwen.run import RunError, _prompt

    try:
        before = _prompt(inside, [{"role": "user", "content": ASKED}], False)
    except RunError:  # a tokenizer without a template for talks
        before = inside.encode("\n")
    return before + inside.encode(text), len(before)


def weigh(lab, folder, key, emit, stop):
    """Switch one group of the map off and measure what becomes harder to write: see `Map.weigh`."""
    inside = inside_of(lab)

    def loss(text, off):
        tokens, begin = as_answer(inside, text.body)
        scores = inside.readout.scores(inside.forward(tokens, off=off)[begin:-1]).astype(mx.float32)
        coming = mx.array(tokens[begin + 1 :])
        return np.array(mx.logsumexp(scores, axis=-1) - mx.take_along_axis(scores, coming[:, None], axis=-1)[:, 0])

    result = atlas.Map(folder).weigh(key, loss, emit, stop)
    if result is not None:
        emit({"event": "weighed", "result": result})
    emit({"event": "end", "reason": "stopped" if result is None else "stop"})
