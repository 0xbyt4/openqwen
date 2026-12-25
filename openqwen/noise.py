"""Drunk: noise at a layer or a part.

    L12~0.5        the state after layer 12, plus noise half as large as the state
    L12.attn~1     what the attention adds, plus noise as large as that
    L12~0.5#7      the same, drawn with the seed 7. Without a number the seed is 0

**Size.** The noise is measured against the thing itself, on each word anew: its root mean square is the number times the root mean square of the
thing. The thing is what the address names. For a layer or a part it is the row of numbers that leaves it, for a head its output, for an expert or
the shared expert its row of neurons, for a neuron its own value, for `L12.E3.route` the spread of the router's scores on that word. A range means
each of its members by itself, as everywhere.

**Four streams.** Qwen4 carries four streams, each with a size of its own. Every stream gets a draw of its own, times its own size. Measured on
Qwen4: the streams point different ways (a cosine of 0.18 to 0.32 in layers 4 to 37), and noise of 0.5 on each comes out behind the model's last
mixer as 0.45 to 0.60 up to layer 28. One draw for all four comes out as 0.69 to 0.81, because it adds up where the streams do not.

**Seed.** A number is drawn from the seed, the part and the word's place in the text, and from nothing else. So the blocks in which a prompt is
read, a later look at the same words, and other switches change nothing in the draw. Two noises on one part with one seed are one noise.
"""

import hashlib

import mlx.core as mx
import numpy as np

STEP = 0x9E3779B1  # odd, so that no two experts or heads of a layer get the same key


def draw(seed, name, places, width, items=None):
    """Normal numbers (T, width), or (T, K, width) for `items` (T, K): what each row draws depends on its own place and item only."""
    base = int.from_bytes(hashlib.blake2b(f"{seed}/{name}".encode(), digest_size=4).digest())
    places = mx.array(np.asarray(places, np.uint32))
    if items is None:
        first = mx.full(places.shape, base, mx.uint32)
    else:
        first = items.astype(mx.uint32) * mx.array(STEP, mx.uint32) + mx.array(base, mx.uint32)
        places = mx.broadcast_to(places[:, None], first.shape)
    keys = mx.stack([first.flatten(), places.flatten()], axis=-1)
    return mx.vmap(lambda key: mx.random.normal((width,), key=key))(keys).reshape(*first.shape, width)


def size(value):
    """The root mean square of each row."""
    return mx.sqrt(mx.mean(mx.square(value), axis=-1, keepdims=True))


class Whole:
    """Noise on what a whole part, a layer or a norm hands on."""

    def __init__(self, clock):
        self.clock = clock
        self.amounts = {}  # seed -> how much

    def add(self, address):
        self.amounts[address.seed] = self.amounts.get(address.seed, 0.0) + address.noise

    def __call__(self, name, value):
        out = value.astype(mx.float32)
        args = self.clock.lab.language_model.args
        streams = getattr(args, "hc_count", 1)
        many = streams > 1 and value.ndim == 3 and value.shape[-1] == streams * args.hidden_size
        rows = out.reshape(*value.shape[:-1], streams, -1) if many else out
        sizes, places = size(rows), self.clock.rows(name, value)
        items = None
        if value.ndim == 4:  # a norm inside the attention: one row for each head
            items = mx.broadcast_to(mx.arange(value.shape[2]), value.shape[1:3])
        for seed, amount in self.amounts.items():
            drawn = draw(seed, name, places, value.shape[-1], items)
            rows = rows + amount * sizes * (drawn.reshape(rows.shape[1:]) if many else drawn)
        return rows.reshape(value.shape).astype(value.dtype)


class Things:
    """Noise on a row of things (heads, neurons), or on a table of them (experts by neurons)."""

    def __init__(self, clock, *shape):
        self.clock = clock
        self.shape = shape
        self.amounts = {}  # (seed, whether each number is a thing by itself) -> how much, for each thing

    def add(self, where, address):
        alone = address.kind in ("neuron", "expert neuron", "shared neuron")
        shape = self.shape if alone else self.shape[:1] if address.kind != "shared" else (1,)
        table = self.amounts.setdefault((address.seed, alone), np.zeros(shape, np.float32))
        table[where] += address.noise

    def __call__(self, name, value, rows=None):
        if not self.amounts:
            return value
        places = self.clock.rows(name, value)
        before = value.astype(mx.float32)
        out = before
        items = None
        if rows is not None:  # the rows of a batch call experts of their own
            items, places = rows.flatten(0, 1), np.tile(places, value.shape[0])
        if items is None and value.ndim == 4:
            items = mx.broadcast_to(mx.arange(value.shape[2]), value.shape[1:3])
        for (seed, alone), table in self.amounts.items():
            amount = mx.array(table)
            if rows is not None:
                amount = amount[rows]
            if not alone and value.ndim == 4:
                amount = amount[..., None]
            sizes = mx.abs(before) if alone else size(before)
            drawn = draw(seed, name, places, value.shape[-1], items)
            out = out + amount * sizes * (drawn.reshape(value.shape) if rows is not None else drawn)
        return out.astype(value.dtype)


class Route:
    """Noise on the router's scores: it sends words to other experts, and the experts themselves stay sober."""

    def __init__(self, clock, experts):
        self.clock = clock
        self.amounts = {}
        self.experts = experts

    def add(self, where, address):
        self.amounts.setdefault(address.seed, np.zeros(self.experts, np.float32))[where] += address.noise

    def __call__(self, name, value, about):
        before = value.astype(mx.float32)
        spread = size(before - before.mean(axis=-1, keepdims=True))
        out = before
        for seed, amount in self.amounts.items():
            out = out + mx.array(amount) * spread * draw(seed, name, self.clock.rows(name, value), value.shape[-1])
        return out.astype(value.dtype)
