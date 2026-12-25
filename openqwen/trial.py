"""Many small changes of the model tried at once: each row of a batch gets its own set of parts that are off or bent.

A `Place` is a text and what is asked of the next words there. A `Trial` holds some places and the states of the unchanged model between
all layers. A set is tried from its first changed layer on, because everything before it is the same. This is the search's quick look.
What a hunt claims at its end comes from `lab.run`.
"""

from dataclasses import dataclass, field

import mlx.core as mx
import numpy as np

from openqwen.slope import SHARED, Trail, slopes

FAR = 1e9


@dataclass(frozen=True)
class Part:
    """A neuron, a head or an expert, and the factor on what it does: 0 is off."""

    kind: str  # "neuron", "head" or "expert"
    layer: int
    group: (
        int  # for a neuron: 0 in a dense part, SHARED, or the expert's number; for a head or an expert: its own number
    )
    n: int = 0
    dense: bool = True
    times: float = 0.0

    @property
    def address(self):
        if self.kind == "neuron":
            middle = "" if self.dense else "S." if self.group == SHARED else f"E{self.group}."
            middle = f"{middle}N{self.n}"
        else:
            middle = f"attn.H{self.group}" if self.kind == "head" else f"E{self.group}"
        return f"L{self.layer}.{middle}" + ("" if self.times == 0 else f"*{self.times:g}")

    @property
    def point(self):
        if self.kind == "head":
            return f"L{self.layer}.attn.heads"
        if self.kind == "neuron" and self.dense:
            return f"L{self.layer}.neurons"
        return f"L{self.layer}.shared" if self.kind == "neuron" and self.group == SHARED else f"L{self.layer}.experts"


@dataclass(frozen=True)
class Place:
    """`tokens` is a text. At each of its last `len(asked)` places the next word shall be one of the ids asked for (`want`), or none."""

    tokens: tuple
    asked: tuple  # one tuple of ids for each place
    want: bool

    @classmethod
    def after(cls, tokens, ids, want):
        return cls(tuple(tokens), (tuple(ids),), want)

    @classmethod
    def answer(cls, prompt, said):
        """The whole answer shall stay as it is. `said` is one tuple of ids for each place; the first of them is taken as said."""
        return cls((*prompt, *(ids[0] for ids in said[:-1])), tuple(said), True)

    @property
    def begin(self):
        return len(self.tokens) - len(self.asked)


@dataclass
class Look:
    """What one set does at one place. `margin` is above zero when it is as asked, everywhere in the place's text."""

    margin: float
    p: float  # the chance of the ids asked for, where the margin is smallest
    says: int  # the likeliest next word there
    at: int  # which of the asked places that is


@dataclass
class Trial:
    inside: object
    places: list
    off: tuple = ()
    room: int = 640  # tokens computed at once
    runs: int = 0  # how many sets were tried
    kept: list = field(default_factory=list)  # the state before each layer, for all places

    def __post_init__(self):
        self.length = max(len(p.tokens) for p in self.places)
        # Nothing looks forward, so what fills the end of a short row changes nothing before it.
        self.rows = [[*p.tokens, *[p.tokens[-1]] * (self.length - len(p.tokens))] for p in self.places]
        trail = Trail(self.inside, self.rows, fine=True)
        with self.inside.points.listening(*self.inside.changes(list(self.off))):
            trail.walk(trail.start(), keep=self.kept)

    def tryout(self, sets, stop=None):
        """For each set a list with one `Look` for each place. None when it was stopped."""
        self.runs += len(sets)
        order = sorted(range(len(sets)), key=lambda i: -self._first(sets[i]))  # sets that begin late go together
        size = max(1, self.room // (self.length * len(self.places)))
        out = [None] * len(sets)
        for i in range(0, len(order), size):
            if stop is not None and stop.is_set():
                return None
            some = order[i : i + size]
            for k, looks in zip(some, self._batch([sets[k] for k in some])):
                out[k] = looks
        return out

    def _first(self, parts):
        return min((p.layer for p in parts), default=self.inside.layers)

    def _batch(self, sets):
        first = min(map(self._first, sets))
        trail = Trail(self.inside, self.rows * len(sets), fine=True)
        state = mx.tile(self.kept[first - 1], (len(sets), 1, 1))
        bends = _bend(sets, len(self.places), self.inside.points)
        with self.inside.points.listening(*self.inside.changes(list(self.off)), *bends):
            state = trail.walk(state, first=first)
            settled = self.inside.readout.settle(state)
        ends = [
            (s * len(self.places) + i, place.begin + j, ids)
            for s in range(len(sets))
            for i, place in enumerate(self.places)
            for j, ids in enumerate(place.asked)
        ]
        read = []
        for i in range(0, len(ends), 64):  # a row of scores has 250,000 numbers
            rows, spots, asked = zip(*ends[i : i + 64])
            read += _read(
                self.inside.readout.scores(settled[mx.array(rows), mx.array(spots)]).astype(mx.float32), asked
            )
        read = iter(read)
        return [[_worst([next(read) for _ in place.asked], place.want) for place in self.places] for _ in sets]

    def gains(self, parts, weights, stop=None, step=None):
        """What each part holds up, by its slope: how far a sum of margins would rise if the part were off.

        `parts` are already changed. `weights[i][j]` says how much the j-th asked word of place i counts; the scores of a place
        are its log odds. Returns `(heads, neurons)` as `slopes` does, with one row for each place.
        """

        def score(settled):
            total = mx.zeros(())
            for i, (place, weight) in enumerate(zip(self.places, weights)):
                for j, (ids, w) in enumerate(zip(place.asked, weight)):
                    if w:
                        row = self.inside.readout.scores(settled[i, place.begin + j].astype(mx.float32)[None])[0]
                        mine = mx.any(mx.arange(row.size)[None] == mx.array(ids)[:, None], axis=0)
                        odds = mx.logsumexp(mx.where(mine, row, -FAR)) - mx.logsumexp(mx.where(mine, -FAR, row))
                        total = total + (-w if place.want else w) * odds  # to switch off is to go down the slope
            return total

        return slopes(self.inside, self.rows, score, [*self.off, *(p.address for p in parts)], stop, step)


def _worst(read, want):
    sign = 1 if want else -1
    at = min(range(len(read)), key=lambda j: sign * read[j][0])
    margin, p, says = read[at]
    # A model whose numbers are broken gives no answer to anything.
    return Look(sign * margin if np.isfinite(margin) and np.isfinite(p) else -FAR, p, says, at)


def _read(scores, asked):
    """For each row of scores: how far the best id asked for is above the best other word, the chance of all of them, the likeliest word."""
    width = max(map(len, asked))
    ids = mx.array([[*a, *[a[0]] * (width - len(a))] for a in asked])
    mine = mx.take_along_axis(scores, ids, axis=-1).max(axis=-1)
    others = mx.put_along_axis(scores, ids, mx.array(-FAR), axis=-1)
    chance = mx.sigmoid(mx.logsumexp(mx.where(others == -FAR, scores, -FAR), axis=-1) - mx.logsumexp(others, axis=-1))
    parts = mine - others.max(axis=-1), chance, mx.argmax(scores, axis=-1)
    mx.eval(parts)
    return list(zip(*(a.tolist() for a in parts)))


def _bend(sets, copies, points):
    """The listeners that change each row of the batch in its own way. Each set takes `copies` rows after another."""
    by_point = {}
    for row, parts in enumerate(sets):
        for part in parts:
            by_point.setdefault(part.point, []).append((row, part))
    return [(point, _bend_one(some, len(sets), copies, points)) for point, some in by_point.items()]


def _bend_one(some, count, copies, points):
    first = some[0][1]
    sizes = points.parts[first.layer]
    if first.point.endswith(".experts"):
        used = sorted({p.group for _, p in some})
        slot = np.zeros(sizes["experts"], np.int32)
        slot[used] = np.arange(1, len(used) + 1)
        table = np.ones((count, len(used) + 1, sizes["neurons"]), np.float32)
        for row, p in some:
            table[row, slot[p.group], slice(None) if p.kind == "expert" else p.n] *= p.times
        slot, table = mx.array(slot), mx.array(np.repeat(table, copies, axis=0))
        rows = mx.arange(count * copies)[:, None, None]
        return lambda name, value, about: value * table[rows, slot[about["experts"]]]
    width = sizes["heads" if first.kind == "head" else "neurons" if first.dense else "shared"]
    table = np.ones((count, width), np.float32)
    for row, p in some:
        table[row, p.group if p.kind == "head" else p.n] *= p.times
    table = mx.array(np.repeat(table, copies, axis=0))[:, None]
    if first.kind == "head":
        table = table[..., None]
    return lambda name, value, about: value * table
