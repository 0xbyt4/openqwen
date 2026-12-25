"""How much every part of the model matters for one word, estimated in one pass forward and one back.

A part's output times the slope of a score at that output says how far the score would move if the part were off: the first term of
a series, no more. `openqwen.hunt` uses it to know where to look and then really switches parts off.

The way back goes layer by layer. The states between the layers are kept, and each layer is computed again when its turn comes, so the
memory is that of one layer, not of the whole model. The library's fast kernels have no way back; while a layer is differentiated it
runs in float32 and as in training, and the library then takes its plain operations by itself.
"""

from contextlib import contextmanager

import mlx.core as mx
import numpy as np

SHARED = -1  # the group number of the shared expert; experts have their own number, a dense part is group 0


class Trail:
    """Some rows of tokens on their way through the layers, one layer at a time, without a cache."""

    def __init__(self, inside, rows, fine=False):
        self.inside = inside
        self.model = inside.model.model
        self.streams = inside.readout.streams
        self.tokens = mx.array(rows)
        self.fine = fine
        count, length = self.tokens.shape
        places = mx.arange(length, dtype=mx.int32)
        self.places = mx.broadcast_to(places[None], (count, length))

    def start(self):
        state = self.model.embed_tokens(self.tokens)
        if self.fine:
            state = state.astype(mx.float32)
        return mx.tile(state, (1, 1, self.streams)) if self.streams > 1 else state

    def step(self, n, state):
        """The state after layer n (from 1), from the state before it."""
        self.inside.points.at(
            "words", self.tokens, start=0
        )  # noise hangs on a word's place, and the model's own call is not used here
        layer = self.model.layers[n - 1]
        mask = None if layer.is_linear or state.shape[1] == 1 else "causal"
        rows = state.shape[0]
        places = (
            self.places if rows == self.tokens.shape[0] else mx.broadcast_to(self.places[:1], (rows, state.shape[1]))
        )
        if self.streams > 1:
            tokens = self.tokens if rows == self.tokens.shape[0] else mx.broadcast_to(self.tokens[:1], places.shape)
            return layer(state, tokens, mask=mask, cache=None, position_ids=places)
        return layer(state, mask=mask, cache=None, position_ids=places)

    def walk(self, state, first=1, keep=None):
        for n in range(first, self.inside.layers + 1):
            if keep is not None:
                keep.append(state)
            state = self.step(n, state)
            mx.eval(state)
        return state


@contextmanager
def plain(layer):
    """While the block runs, the library uses only operations that have a way back.

    Qwen4's full attention chooses the blocks of the text that it reads. A choice has no slope, so it is held as it is.
    """
    training, indexer = layer.training, layer.get("self_attn", {}).get("indexer")
    layer.train(True)
    if indexer is not None:
        choose = indexer.select
        object.__setattr__(indexer, "select", lambda x, *rest: choose(mx.stop_gradient(x), *rest))
    try:
        yield
    finally:
        if indexer is not None:
            object.__delattr__(indexer, "select")
        layer.train(training)


def _spots(points, n):
    parts = points.parts[n]
    return [f"L{n}.attn.heads"] + ([f"L{n}.experts", f"L{n}.shared"] if parts["experts"] else [f"L{n}.neurons"])


def slopes(inside, rows, score, off=(), stop=None, step=None):
    """What each neuron and each head did for each row's score: `({layer: heads}, {layer: {group: neurons}})`, both with a first axis
    for the rows: value times slope, summed over the tokens. `score(settled)` gets the hidden state that the output layer reads,
    `(rows, tokens, hidden)`, and returns one number (the sum over rows that do not touch each other). `step(n)` is called before each layer.
    """
    trail = Trail(inside, rows, fine=True)
    listeners = inside.changes(off)
    with inside.points.listening(*listeners):
        before = []
        last = trail.walk(trail.start(), keep=before)
    with inside.points.listening(*[pair for pair in listeners if not str(pair[0]).startswith("L")]):
        value, back = mx.vjp(lambda s: score(inside.readout.settle(s)), [last], [mx.ones(())])
    back = back[0]
    mx.eval(value, back)
    heads, neurons = {}, {}
    for n in range(inside.layers, 0, -1):
        if stop is not None and stop.is_set():
            return None
        if step is not None:
            step(n)
        state = before.pop()
        names, seen = _spots(inside.points, n), {}

        def note(name, value, about):
            seen[name] = value, about
            return None

        layer = inside.model.model.layers[n - 1]
        with plain(layer):
            with inside.points.listening(*listeners, (names, note)):
                trail.step(n, state)
                values = [mx.stop_gradient(seen[name][0]) for name in names]
                experts = seen[names[1]][1].get("experts")
                mx.eval(values, *([experts] if experts is not None else []))
            nudge = {name: i for i, name in enumerate(names)}

            def pushed(state, *nudges):
                add = lambda name, value, about: value + nudges[nudge[name]]  # noqa: E731
                with inside.points.listening(*listeners, (names, add)):
                    return trail.step(n, state)

            _, found = mx.vjp(pushed, [state, *[mx.zeros_like(v) for v in values]], [back])
        back, did = found[0], [v * s for v, s in zip(values, found[1:])]
        heads[n] = did[0].sum(axis=(1, 3))
        rest = did[2].sum(axis=1) if experts is not None else did[1].sum(axis=1)
        mx.eval(back, did, heads[n], rest)
        heads[n] = np.array(heads[n].astype(mx.float32))
        rest = np.array(rest.astype(mx.float32))
        if experts is None:
            neurons[n] = {0: rest}
        else:
            neurons[n] = {SHARED: rest, **_by_expert(np.array(did[1].astype(mx.float32)), np.array(experts))}
    return heads, neurons


def _by_expert(did, experts):
    """`(rows, tokens, chosen, neurons)` to one table of `(rows, neurons)` for each expert that was called."""
    out = {}
    for e in np.unique(experts):
        row, token, slot = np.nonzero(experts == e)
        table = np.zeros((did.shape[0], did.shape[3]), np.float32)
        np.add.at(table, row, did[row, token, slot])
        out[int(e)] = table
    return out
