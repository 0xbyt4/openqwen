"""Switches: from addresses to listeners at the points.

Off is exact: the value becomes zero, or the input goes on in its place. Factors on one part multiply. A neuron that holds a value holds it
whatever its factor is, unless it is off: off always wins.

An expert that is off adds nothing. The router does not know: it can still choose the expert, and then that share of the answer is missing.
`L12.E37.route` is the other meaning: the router cannot choose the expert, and the next best takes its place.
"""

import mlx.core as mx
import numpy as np

from openqwen.address import AddressError, check


class Change:
    """Factors and held values for a row of things (heads, neurons), or for a table of them (experts by neurons)."""

    def __init__(self, *shape):
        self.times = np.ones(shape, np.float32)
        self.hold = np.full(shape, np.nan, np.float32)
        self.ready = None

    def add(self, where, address):
        if address.hold is None:
            self.times[where] *= address.times
        else:
            self.hold[where] = address.hold

    def __call__(self, value, rows=None):
        if self.ready is None:
            held = ~np.isnan(self.hold)
            off = self.times == 0
            scaled = not np.all(off | (self.times == 1))
            self.ready = (
                mx.array(self.times).astype(value.dtype) if scaled else None,
                mx.array(held) if held.any() else None,
                mx.array(np.nan_to_num(self.hold)).astype(value.dtype),
                mx.array(off) if off.any() else None,
            )
        times, held, hold, off = [a if a is None or rows is None else a[rows] for a in self.ready]
        nothing = mx.array(0, value.dtype)
        if times is not None:
            value = value * times
        if held is not None:
            value = mx.where(held, hold, value)
        if off is not None:
            value = mx.where(off, nothing, value)
        return value


def _whole(times):
    """A part that adds something: what it adds, times a factor."""
    return lambda name, value, about: mx.zeros_like(value) if times == 0 else value * times


def _step(times):
    """A layer or a norm: how far it moves its input, times a factor. With 0 the input goes on unchanged."""

    def listener(name, value, about):
        before = about["before"]
        return before if times == 0 else before + (value - before) * times

    return listener


class Switches:
    """What a list of addresses does to one model. `pairs` goes into `points.listening(*pairs)`."""

    def __init__(self, texts, points):
        self.addresses = check(texts, points)
        self.points = points
        self.wholes = {}  # point -> factor
        self.changes = {}  # point -> Change
        self.barred = {}  # layer -> which experts the router cannot choose
        for address in self.addresses:
            for n in address.layers or [None]:
                self._add(address, n)
        self.pairs = [self._pair(point) for point in points.names if point in self.wholes]
        self.pairs += [(point, self._listener(change)) for point, change in self.changes.items()]
        self.pairs += [(f"L{n}.route", self._bar(n, barred)) for n, barred in self.barred.items()]

    @property
    def texts(self):
        return [str(a) for a in self.addresses]

    def _add(self, address, n):
        kind = address.kind
        steps = {
            "layer": f"L{n}.out",
            "attn": f"L{n}.attn.out",
            "mlp": f"L{n}.mlp.out",
            "ple": f"L{n}.ple.out",
            "norm": f"L{n}.norm.{address.name}",
            "last norm": f"norm.{address.name}",
        }
        if kind in steps:
            point = steps[kind]
            self.wholes[point] = self.wholes.get(point, 1.0) * address.times
            return
        parts = self.points.parts[n]
        items, neurons = (slice(r.start, r.stop) for r in (address.items, address.neurons))
        if kind == "route":
            self.barred.setdefault(n, np.zeros(parts["experts"], bool))[items] = True
        elif kind == "head":
            self._change(f"L{n}.attn.heads", parts["heads"], 1).add(items, address)
        elif kind == "neuron":
            self._change(f"L{n}.neurons", parts["neurons"]).add(neurons, address)
        elif kind == "shared":
            self._change(f"L{n}.shared", parts["shared"]).add(slice(None), address)
        elif kind == "shared neuron":
            self._change(f"L{n}.shared", parts["shared"]).add(neurons, address)
        else:
            where = items if kind == "expert" else (items, neurons)
            self._change(f"L{n}.experts", parts["experts"], parts["neurons"]).add(where, address)

    def _change(self, point, *shape):
        return self.changes.setdefault(point, Change(*shape))

    def _pair(self, point):
        times = self.wholes[point]
        moves = ".norm." in f".{point}" or point.split(".")[1:] == ["out"]
        return point, (_step(times) if moves else _whole(times))

    @staticmethod
    def _listener(change):
        return lambda name, value, about: change(value, about.get("experts"))

    @staticmethod
    def _bar(n, barred):
        if barred.all():
            raise AddressError(f"L{n}: the router needs at least one expert that it can choose.")
        barred = mx.array(barred)
        return lambda name, value, about: mx.where(barred, mx.array(-mx.inf, value.dtype), value)
