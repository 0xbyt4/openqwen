"""What a head looks at: how much each earlier word counts when the model is about to say one word.

The library's attention does not hand out its weights. A `Reading` runs the untouched model once over the text and keeps what went into each
attention. The weights are worked out beside it, for any word of the text, and proven: weights times values must give the head's own output.

**Full attention.** The weight of an earlier word is softmax(query · key). Qwen4 leaves words out by an index when the text is long; the
library's own index says which, and those words have the weight 0.

**Linear attention.** It keeps a table S and no words. For each word: S = g S, then S = S + b (v - S k) k', and the head's answer is S q. This is
linear in v, so the answer is a sum over all earlier words after all, sum of c[j] v[j], with one exact number for each word:

    u = q;  from the newest word back to the oldest:  c = b (k · u),  u = g (u - c k)

So c[j] says how much of what was stored at word j is still in the answer. Three things differ from a weight of full attention: c can be below
zero, the c do not add up to 1, and k, v and q are made from a word and the three before it.

Three measures for a word:
    looked     the weight itself. For linear attention its share of all |c|, with its sign.
    fetched    the length of what the weight carried from that word into the hidden state: a large weight on an empty value fetches nothing
    mattered   `mattered()`: the chance of the said word when the head, the layer or the whole model cannot see that word
"""

import copy
import random
import time
from dataclasses import dataclass, field

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_vlm.models.qwen3_5.gated_delta import _compute_g_beta

from openqwen.inside import FRAME, MARK, WORD, inside_of, kind_of
from openqwen.push import Changed
from openqwen.when import Retold

LONGEST = 6000  # tokens of a text
BLOCK = 512  # tokens read at once, as an answer does
WINDOW = 512  # so many places can be asked for after one reading
KEEP = 600 << 20  # bytes of keys and values of the linear layers that may stay between two questions
STEPS = 64  # tokens in one compiled piece of the way back
LAYERS = 6  # linear layers that go back together
TRIED = 16  # words that `mattered` hides one by one
LOT = 4  # and words drawn by lot beside them
SECONDS = 8.0  # it tries as many words as fit into this time


class GazeError(ValueError):
    """The text is a sentence for the person."""


class _Start:
    """What `_prepare_projected_qkv` asks of a cache: the place of the first word. It stores nothing."""

    def __init__(self, offset):
        self.offset = offset

    def update_and_fetch(self, keys, values):
        return keys, values


@dataclass
class Memory:
    """What a linear layer stored at each word: keys (T, Hk, Dk), values (T, H, Dv), g and b (T, H)."""

    k: mx.array
    v: mx.array
    g: mx.array
    b: mx.array


@mx.compile
def _back(u, k, b, g):
    """`STEPS` words back. u (..., Hk, R, Dk); k (S, ..., Hk, 1, Dk); b and g (S, ..., Hk, R, 1). R heads share one key."""
    out = []
    for i in range(k.shape[0] - 1, -1, -1):
        c = b[i] * (k[i] * u).sum(axis=-1, keepdims=True)
        u = g[i] * (u - k[i] * c)
        out.append(c[..., 0])
    return u, mx.stack(out[::-1])


def _way_back(u, size, piece):
    """The numbers c (size, ..., Hk, R) for the queries u. `piece(cut)` gives k, b and g of some words.

    It runs on the CPU: thousands of tiny steps, one after the other. Words that are not there (b = 0, g = 1) fill up the oldest piece.
    """
    found = []
    for stop in range(size, 0, -STEPS):
        cut = slice(max(0, stop - STEPS), stop)
        rows = [a.astype(mx.float32) for a in piece(cut)]
        mx.eval(u, rows)
        with mx.stream(mx.cpu):
            gap = STEPS - (cut.stop - cut.start)
            if gap:
                rows = [
                    mx.concatenate([mx.full((gap, *a.shape[1:]), empty, mx.float32), a])
                    for a, empty in zip(rows, (0.0, 0.0, 1.0))
                ]
            u, c = _back(u, *rows)
            mx.eval(u, c)
            found.append(c[gap:])
    with mx.stream(mx.cpu):
        found = mx.concatenate(found[::-1])
        mx.eval(found)
    return found


class Reading:
    """One pass over a text, with what is needed to say for each place in the window what every head looked at."""

    def __init__(self, inside, tokens, changes, first, last, clock=None):
        self.inside, self.tokens, self.changes, self.clock = inside, tokens, changes, clock
        self.first, self.last = first, last  # the places that can be asked for, both included
        self.size = len(tokens)
        self.modules = {
            n: layer.linear_attn if layer.is_linear else layer.self_attn
            for n, layer in enumerate(inside.model.model.layers, start=1)
        }
        self.linear = {n: layer.is_linear for n, layer in enumerate(inside.model.model.layers, start=1)}
        self.inputs = {n: [] for n in self.modules}  # of the linear layers, for every word
        self.queries = {n: [] for n in self.modules}  # of the full layers: (query, gate) for the window
        self.seen = {n: [] for n in self.modules}  # Qwen4: which words the index let through, for the window
        self.before = {n: [] for n in self.modules}  # the heads' output, for the window
        self.after = {n: [] for n in self.modules}  # the same after the switches
        self.scale = {
            n: [] for n in self.modules
        }  # what turns a length at the output of a layer into a share of the state
        self.memories = {}
        self.grams = {}
        self.glance = None
        self.prefix = None
        self._read()

    # ---- the pass over the text ----

    def _read(self):
        model = self.inside.model
        self.cache = model.make_cache()
        places = model._position_ids, model._rope_deltas
        model._position_ids = model._rope_deltas = None
        names = {
            part: [f"L{n}.{part}" for n in self.modules] for part in ("in", "attn.in", "attn.heads", "attn.out", "out")
        }
        halves = {}

        def outside(name, value, about):
            n, part = _name(name)
            if part == "in":
                halves[n] = {"state": _lengths(value[0, self._cut])}
            elif part == "attn.in":
                self._keep_input(n, value)
            elif part == "attn.heads":
                self.after[n].append(value[0, self._cut])
            elif part == "attn.out":
                gates = about.get("gates")
                spread = 1.0 if gates is None else _lengths(gates[0, self._cut])
                was = halves[n]["added"]
                halves[n]["added"] = (
                    mx.where(was > 0, _lengths(value[0, self._cut]) / mx.maximum(was, 1e-20), 0.0) * spread
                )
            else:
                moved = _lengths(value[0, self._cut].astype(mx.float32) - about["before"][0, self._cut]) > 0
                half = halves.pop(n)
                self.scale[n].append(mx.where(moved, half["added"] / mx.maximum(half["state"], 1e-20), 0.0))
                mx.eval(self.inputs[n][-1:], self.queries[n][-1:], self.seen[n][-1:])
                mx.eval(self.before[n][-1], self.after[n][-1], self.scale[n][-1])

        def first(name, value, about):
            n, part = _name(name)
            if part == "attn.heads":
                self.before[n].append(value[0, self._cut])
            else:
                halves[n]["added"] = _lengths(value[0, self._cut])

        try:
            early = (names["attn.heads"] + names["attn.out"], first)
            late = ([name for part in names.values() for name in part], outside)
            with self.inside.points.listening(early, *self.changes, late):
                for begin in range(0, self.size, BLOCK):
                    block = self.tokens[begin : begin + BLOCK]
                    self._begin = begin
                    self._cut = slice(max(0, self.first - begin), max(0, self.last + 1 - begin))
                    out = model(mx.array([block]), cache=self.cache, skip_logits=True)
                    del out
                    mx.eval([c.state for c in self.cache])
        finally:
            model._position_ids, model._rope_deltas = places
        for kept in (self.inputs, self.before, self.after, self.scale):
            for n, pieces in kept.items():
                kept[n] = mx.concatenate(pieces) if pieces else None
        for n, pieces in self.queries.items():
            if pieces:
                self.queries[n] = tuple(mx.concatenate(rows) for rows in zip(*pieces))
        mx.eval(self.inputs, self.before, self.after, self.scale, self.queries)

    def _keep_input(self, n, x):
        """Before the attention runs. Its own modules are asked, so a norm that is switched off is off here too."""
        module = self.modules[n]
        if self.linear[n]:
            self.inputs[n].append(x[0])
            return
        if self._cut.stop <= self._cut.start:
            return
        q, _, _, gate, _ = module._prepare_projected_qkv(
            module.q_proj(x), module.k_proj(x), module.v_proj(x), _Start(self._begin), None, None, None
        )
        heads = module.num_attention_heads
        gate = mx.sigmoid(gate).reshape(x.shape[1], heads, -1)
        self.queries[n].append((q[0].transpose(1, 0, 2)[self._cut], gate[self._cut]))
        if "indexer" in module:
            choice = module.indexer.select(x, copy.copy(self.cache[n - 1]), None)
            if choice is not None:
                mask = module.indexer.build_mask(choice)[0, 0, self._cut]
                self.seen[n].append(mask)
            else:
                self.seen[n].append(mx.ones((q.shape[2], self._begin + x.shape[1]), mx.bool_)[self._cut])

    # ---- one place ----

    def look(self, t):
        """A `Glance` from place t: the state after token t, which leads to token t + 1."""
        if self.glance is None or self.glance.t != t:
            self.glance = Glance(self, t)
        return self.glance

    def keys(self, n):
        cache = self.cache[n - 1]
        return cache.keys[0, :, : self.size], cache.values[0, :, : self.size]

    def visible(self, n, t):
        """Which words up to t the index let through; None when it left out nothing."""
        row = t - self.first
        for block in self.seen[n]:
            if row < block.shape[0]:
                mask = block[row, : t + 1]
                return None if mask.all().item() else mask
            row -= block.shape[0]
        return None

    def memory(self, n):
        if n in self.memories:
            return self.memories[n]
        k, v = _stored(self.modules[n], self.inputs[n])
        g, b = _fading(self.modules[n], self.inputs[n])
        found = Memory(k, v, g, b)
        mx.eval(k, v, g, b)
        layers = sum(self.linear.values())
        if layers * sum(a.nbytes for a in (k, v, g, b)) <= KEEP:
            self.memories[n] = found
        return found

    def query(self, n, t):
        """What a linear layer asks at place t, (Hk, Dk)."""
        return _asked(self.modules[n], self.inputs[n], t)

    def gram(self, n):
        """For each head the table G with x' G x = the squared length of what x becomes in the hidden state."""
        if n not in self.grams:
            module = self.modules[n]
            last = module.out_proj if self.linear[n] else module.o_proj
            heads = self.before[n].shape[1]
            rows = _rows(last).reshape(self.inside.readout.hidden, heads, -1).transpose(1, 0, 2)
            self.grams[n] = rows.transpose(0, 2, 1) @ rows
            mx.eval(self.grams[n])
        return self.grams[n]


@dataclass
class Glance:
    """What every head looked at from one place."""

    reading: Reading
    t: int
    weights: dict = field(default_factory=dict)  # layer -> (heads, t + 1)
    layers: dict = field(default_factory=dict)  # layer -> what the whole attention fetched from each word

    def weigh(self, wanted):
        """The weights of some layers, worked out if they are not there yet."""
        missing = [n for n in wanted if n not in self.weights]
        for n in missing:
            if not self.reading.linear[n]:
                self.weights[n] = self._full(n)
        fading = [n for n in missing if self.reading.linear[n]]
        for i in range(0, len(fading), LAYERS):
            group = fading[i : i + LAYERS]
            for n, found in zip(group, self._linear(group)):
                self.weights[n] = found
        mx.eval([self.weights[n] for n in wanted])

    def _full(self, n):
        reading, t = self.reading, self.t
        return attend(
            reading.modules[n],
            reading.queries[n][0][t - reading.first],
            reading.keys(n)[0][:, : t + 1],
            reading.visible(n, t),
        )

    def _linear(self, group):
        reading, t = self.reading, self.t
        heads = reading.modules[group[0]].num_k_heads
        stored = [reading.memory(n) for n in group]
        each = stored[0].b.shape[1] // heads
        u = mx.stack([reading.query(n, t) for n in group]).astype(mx.float32)[:, :, None]
        u = mx.broadcast_to(u, (len(group), heads, each, u.shape[-1]))

        def piece(cut):
            k = mx.stack([m.k[cut] for m in stored], axis=1)[..., None, :]
            b, g = (
                mx.stack(rows, axis=1).reshape(k.shape[0], len(group), heads, each, 1)
                for rows in zip(*[(m.b[cut], m.g[cut]) for m in stored])
            )
            return k, b, g

        c = _way_back(u, t + 1, piece)
        return [row.T for row in c.reshape(t + 1, len(group), -1).transpose(1, 0, 2)]

    def pieces(self, n):
        """What each head carried from each word, just before the last projection: (heads, t + 1, width), after the switches."""
        self.weigh([n])
        reading, row = self.reading, self.t - self.reading.first
        v, factor = self._values(n)
        before, after = (a[row].astype(mx.float32) for a in (reading.before[n], reading.after[n]))
        kept = (after * before).sum(-1) / mx.maximum(
            mx.square(before).sum(-1), 1e-20
        )  # 1, or what a switch left of the head
        return self.weights[n][..., None] * v * (factor * kept[:, None])[:, None]

    def _values(self, n):
        """The values (heads, t + 1, width), and what one unit of them becomes after the gate (and the norm of a linear layer)."""
        reading, row = self.reading, self.t - self.reading.first
        if not reading.linear[n]:
            v, gate = reading.keys(n)[1][:, : self.t + 1], reading.queries[n][1][row]
            return mx.repeat(v, gate.shape[0] // v.shape[0], axis=0).astype(mx.float32), gate.astype(mx.float32)
        v = reading.memory(n).v[: self.t + 1].transpose(1, 0, 2).astype(mx.float32)
        y = (self.weights[n][:, None] @ v)[:, 0]
        out = reading.before[n][row].astype(mx.float32)
        return v, mx.where(
            y == 0, 0.0, out / mx.where(y == 0, 1.0, y)
        )  # the norm divides the whole head by one number, the gate acts entry by entry

    def fetched_by_heads(self, n):
        """(heads, t + 1): the length in the hidden state of what each head carried from each word."""
        z = self.pieces(n)
        return mx.sqrt(mx.maximum((z @ self.reading.gram(n) * z).sum(-1), 0.0))

    def fetched(self, n):
        """The same for the attention as a whole: what its heads carried from one word is added first, so opposite parts cancel."""
        if n not in self.layers:
            module = self.reading.modules[n]
            last = module.out_proj if self.reading.linear[n] else module.o_proj
            z = self.pieces(n)
            self.layers[n] = _lengths(last(z.transpose(1, 0, 2).reshape(z.shape[1], -1)))
            mx.eval(self.layers[n])
        return self.layers[n]

    def everywhere(self):
        """Over all layers: each layer's part is measured against the size of the state that it is added to."""
        layers = list(self.reading.modules)
        self.weigh(layers)
        row = self.t - self.reading.first
        total = mx.zeros((self.t + 1,))
        for n in layers:
            total = total + self.fetched(n) * self.reading.scale[n][row]
            mx.eval(total)
        return total

    def check(self, n):
        """How far weights times values are from the head's own output: the largest miss of a head, as a share of that output's size."""
        self.weigh([n])
        reading, row = self.reading, self.t - self.reading.first
        out = reading.before[n][row].astype(mx.float32)
        v, gate = self._values(n)
        y = (self.weights[n][:, None] @ v)[:, 0]
        mine = y * gate if not reading.linear[n] else self._through_norm(n, y)
        miss = _lengths(mine - out) / mx.maximum(_lengths(out), 1e-12)
        return mx.where(_lengths(out) == 0, _lengths(mine), miss)

    def _through_norm(self, n, y):
        reading, module = self.reading, self.reading.modules[n]
        x = reading.inputs[n][self.t]
        z = module.in_proj_z(x[None, None]).reshape(1, 1, *y.shape)
        if reading.clock is not None:
            reading.clock.stand(self.t)
        with reading.inside.points.listening(*reading.changes):
            return module.norm(y[None, None].astype(x.dtype), z)[0, 0].astype(mx.float32)

    def without(self, n, places):
        """The heads' output of a layer that cannot see one word, for each of `places` (None: it sees all). (len(places), heads, width)

        For a linear layer: before the norm. The word leaves no trace in the table, and the three words after it are made without it. What
        the head asks for stays as it was.
        """
        reading, t, module = self.reading, self.t, self.reading.modules[n]
        if not reading.linear[n]:
            q, gate = (rows[t - reading.first] for rows in reading.queries[n])
            keys, values = (a[:, : t + 1] for a in reading.keys(n))
            seen = reading.visible(n, t)
            values = mx.repeat(values, q.shape[0] // values.shape[0], axis=0).astype(mx.float32)
            out = []
            for place in places:
                mask = seen
                if place is not None:
                    mask = mx.arange(t + 1) != place
                    mask = mask if seen is None else mask & seen
                out.append((attend(module, q, keys, mask)[:, None] @ values)[:, 0] * gate)
            return mx.stack(out)
        m, x, count = reading.memory(n), reading.inputs[n], len(places)
        heads, each = module.num_k_heads, m.b.shape[1] // module.num_k_heads
        made = {}  # for each place: the words from it on that are made otherwise when it is not there
        for i, p in enumerate(places):
            if p is not None:
                begin, end = max(0, p - module.conv_kernel_size + 1), min(t + 1, p + module.conv_kernel_size)
                k, v = _stored(module, x[begin:end], hide=p - begin)
                made[i] = p, end, k[p - begin :], v[p - begin :]
        hidden = mx.array([-1 if p is None else p for p in places])[None, :, None, None, None]

        def piece(cut):
            k = m.k[cut][:, None]
            touched = [i for i, (p, end, _, _) in made.items() if p < cut.stop and end > cut.start]
            if touched:
                k = mx.broadcast_to(k, (k.shape[0], count, *k.shape[2:])) + 0
                for i in touched:
                    p, end, new, _ = made[i]
                    low, high = max(p, cut.start), min(end, cut.stop)
                    k[low - cut.start : high - cut.start, i] = new[low - p : high - p]
            blind = mx.arange(cut.start, cut.stop)[:, None, None, None, None] == hidden
            b, g = (a[cut].reshape(-1, 1, heads, each, 1) for a in (m.b, m.g))
            return k[..., None, :], mx.where(blind, 0.0, b), mx.where(blind, 1.0, g)

        u = reading.query(n, t).astype(mx.float32)[None, :, None]
        c = _way_back(mx.broadcast_to(u, (count, heads, each, u.shape[-1])), t + 1, piece).reshape(t + 1, count, -1)
        v = m.v[: t + 1].astype(mx.float32)
        y = (c.transpose(2, 1, 0) @ v.transpose(1, 0, 2)).transpose(1, 0, 2)
        for i, (p, end, _, new) in made.items():
            y[i] = y[i] + (c[p:end, i, :, None] * (new.astype(mx.float32) - v[p:end])).sum(axis=0)
        return y


def attend(module, q, keys, seen=None):
    """softmax(q · k), (heads, words), in float32. q (heads, width); keys (key heads, words, width)."""
    q = q.astype(mx.float32).reshape(keys.shape[0], -1, q.shape[-1])
    scores = (q @ keys.astype(mx.float32).transpose(0, 2, 1)).reshape(-1, keys.shape[1]) * module.scale
    if seen is not None:
        scores = mx.where(seen, scores, -mx.inf)
    return mx.softmax(scores, axis=-1, precise=True)


def _mixed(module, x, hide=None):
    """q, k and v of a linear layer for the words x (T, hidden), each made from a word and the three before it. `hide`: a word that is not there.

    When x begins inside a text, its first three rows are not the text's own.
    """
    rows = module.in_proj_qkv(x[None])
    if hide is not None:
        rows = mx.where((mx.arange(x.shape[0]) == hide)[None, :, None], mx.zeros((), rows.dtype), rows)
    rows = mx.concatenate([mx.zeros((1, module.conv_kernel_size - 1, module.conv_dim), rows.dtype), rows], axis=1)
    rows = nn.silu(module.conv1d(rows))
    q, k, v = mx.split(rows, [module.key_dim, 2 * module.key_dim], axis=-1)
    q, k = (a.reshape(1, x.shape[0], module.num_k_heads, -1) for a in (q, k))
    q, k = module._normalize_qk(q, k)
    return q[0], k[0], v.reshape(x.shape[0], module.num_v_heads, -1)


def _stored(module, x, hide=None):
    return _mixed(module, x, hide)[1:]


def _asked(module, x, t):
    return _mixed(module, x[max(0, t - module.conv_kernel_size + 1) : t + 1])[0][-1]


def _fading(module, x):
    b, a = module._project_gates(x[None])
    g, b = _compute_g_beta(module.A_log, a, b, module.dt_bias)
    return g[0], b[0]


def _rows(linear):
    weight = linear["weight"]
    if "scales" in linear:
        biases = linear.get("biases")
        weight = mx.dequantize(
            weight,
            linear["scales"].astype(mx.float32),
            None if biases is None else biases.astype(mx.float32),
            group_size=linear.group_size,
            bits=linear.bits,
            mode=getattr(linear, "mode", "affine"),
        )
    return weight.astype(mx.float32)


def _name(name):
    n, part = name[1:].split(".", 1)
    return int(n), part


def _lengths(rows):
    return mx.linalg.norm(rows.astype(mx.float32), axis=-1)


# ---- what the page asks ----


def read(lab, tokens, position, off=(), push=(), start=None):
    """The `Glance` that led to the word at `position`. The reading of a text is kept until another text or another set of switches comes."""
    inside = inside_of(lab)
    tokens, at = [int(t) for t in tokens], position - 1
    if not 1 <= position <= len(tokens):
        raise GazeError(f"There is no place {position} to look from: it must be between 1 and {len(tokens)}.")
    if len(tokens) > LONGEST:
        raise GazeError(f"This text has {len(tokens)} tokens. A look back works up to {LONGEST}.")
    key = tokens, list(off), [dict(p) for p in push]
    kept = inside.kept.get("gaze")
    if kept is None or kept[0] != key or not kept[1].first <= at <= kept[1].last:
        inside.kept.pop("gaze", None)  # its memory goes back before the next one takes its own
        changed = Changed(list(off), list(push))
        clock = None if lab is inside else Retold(lab, tokens, start)
        changes = list(inside.changes(changed.off) if clock is None else lab.listeners(changed, clock))
        first = max(0, min(at, (start or position) - 1))
        if at - first >= WINDOW:
            first = at - WINDOW // 2
        reading = Reading(inside, tokens, changes, first, min(len(tokens) - 1, first + WINDOW - 1), clock)
        inside.kept["gaze"] = kept = key, reading
    return kept[1].look(at)


def gaze(lab, tokens, position, off=(), push=(), start=None, layer=None, head=None, texts=False):
    """What the model looked back at to say `tokens[position]`: with one head, with a layer, or with all layers (neither given).

    `looked` and `fetched` hold a number for each token before `position`. For all layers, `looked` is the mean over the heads of full
    attention; for a layer, the mean over its heads. `left_out`: the ranges of tokens that Qwen4's index kept from this layer.
    """
    glance = read(lab, tokens, position, off, push, start)
    reading, inside = glance.reading, glance.reading.inside
    _exists(reading, layer, head)
    full = [n for n, linear in reading.linear.items() if not linear]
    answer = {
        "at": glance.t,
        "said": inside.word(tokens[position]) if position < len(tokens) else None,
        "layer": layer,
        "head": head,
    }
    if texts:
        answer["texts"], answer["kinds"] = words_of(inside, reading.tokens)
    if layer is None:
        fetched = glance.everywhere()
        looked = _mean_look(glance)
        answer |= {"kind": "all", "full": len(full), "linear": len(reading.linear) - len(full)}
        answer["check"] = max(glance.check(n).max().item() for n in reading.linear)
    else:
        glance.weigh([layer])
        weights, linear = glance.weights[layer], reading.linear[layer]
        shares = weights / mx.maximum(mx.abs(weights).sum(axis=-1, keepdims=True), 1e-20) if linear else weights
        by_heads = glance.fetched_by_heads(layer)
        looked = shares.mean(axis=0) if head is None else shares[head]
        fetched = glance.fetched(layer) if head is None else by_heads[head]
        answer |= {"kind": "linear" if linear else "full", "check": glance.check(layer).max().item()}
        if linear:
            answer["sum"] = weights.sum(axis=-1).mean().item() if head is None else weights[head].sum().item()
        mask = None if linear else reading.visible(layer, glance.t)
        answer["left_out"] = [] if mask is None else _ranges(~np.array(mask))
        answer["heads"] = _heads(reading, glance, layer, shares, by_heads)
    answer["looked"], answer["fetched"] = _plain(looked), _plain(fetched)
    return answer


def _mean_look(glance):
    full = [n for n, linear in glance.reading.linear.items() if not linear]
    glance.weigh(full)
    return mx.stack([glance.weights[n].mean(axis=0) for n in full]).mean(axis=0)


def _exists(reading, layer, head):
    if layer is None and head is None:
        return
    if type(layer) is not int or layer not in reading.modules:
        raise GazeError(f"This model has the layers 1 to {len(reading.modules)}.")
    count = reading.before[layer].shape[1]
    if head is not None and (type(head) is not int or not 0 <= head < count):
        raise GazeError(f"Layer {layer} has the heads 0 to {count - 1}.")


def _heads(reading, glance, layer, shares, fetched):
    """For each head of a layer: the word that it looked at most, that word's share, and how much the head brought in, among its layer's."""
    row = glance.t - reading.first
    silent = np.array(mx.abs(reading.after[layer][row].astype(mx.float32)).sum(axis=-1) == 0)
    top, size = np.array(mx.argmax(mx.abs(shares), axis=-1)), np.array(fetched.sum(axis=-1))
    shares, whole = np.array(shares), max(float(size.sum()), 1e-20)
    return [
        {
            "head": h,
            "top": int(top[h]),
            "share": round(float(shares[h, top[h]]), 4),
            "part": round(float(size[h]) / whole, 4),
            "off": bool(silent[h]),
        }
        for h in range(len(top))
    ]


def mattered(lab, tokens, position, off=(), push=(), start=None, layer=None, head=None, places=None, seconds=SECONDS):
    """The chance of the said word when one earlier word cannot be seen, for the words that fetched most (or for `places`).

    A head or a layer: only it is blind for the word, and only while it leads to the said word. Its other weights grow to fill the gap, as in
    the model itself. All layers: the text without that token; the words tried are then the ones that were looked at most, and no signs of
    the chat. A few words drawn by lot stand beside them (`lot`): what they move is the size below which a number says nothing.
    """
    if not 1 <= position < len(tokens):
        raise GazeError("There is no said word at this place.")
    glance = read(lab, tokens, position, off, push, start)
    reading, t, said = glance.reading, glance.t, int(tokens[position])
    _exists(reading, layer, head)
    if places is None:
        if layer is None:
            _, kinds = words_of(inside_of(lab), reading.tokens[: t + 1])
            size = _mean_look(glance)
            size = np.array(size) * np.array(
                [kind != "f" for kind in kinds]
            )  # without a sign of the chat it is no chat any more
        else:
            size = np.array(glance.fetched(layer) if head is None else glance.fetched_by_heads(layer)[head])
        order = [int(p) for p in np.argsort(-size, kind="stable") if size[p] > 0]
        lot = random.Random(t).sample(order[TRIED:], min(LOT, len(order[TRIED:])))
        places = order[:TRIED]
    else:
        if not all(type(p) is int and 0 <= p <= t for p in places):
            raise GazeError(f"The words that can be hidden stand at the places 0 to {t}.")
        lot = []
    trial = Trial(glance, layer, head) if layer is not None else Taken(glance)
    began = time.monotonic()
    whole = trial.chances(None)
    room = max(4, int(seconds / max(time.monotonic() - began, 1e-3)))  # so many can be tried in the time
    lot = lot[: max(1, room // 5)]
    rows = []
    for place in sorted({*places[: max(1, room - len(lot))], *lot}):
        now = trial.chances(place)
        moved = mx.abs(now - whole).sum().item() / 2
        rows.append({"place": place, "p": now[said].item(), "moved": moved, "lot": place in lot})
    answer = {"p": whole[said].item(), "rows": rows, "places": t + 1, "layer": layer, "head": head}
    if layer is not None:
        answer["without"] = trial.chances("all")[said].item()
    return answer


class Taken:
    """The text with one token taken out. Asked from the first place on, it reads what stands before that place only once."""

    def __init__(self, glance):
        self.reading, self.tokens = glance.reading, glance.reading.tokens[: glance.t + 1]
        self.done, self.cache, self.places = 0, self.reading.inside.model.make_cache(), (None, None)

    def chances(self, place):
        if place is None:
            return _run(self.reading, self.tokens, self.reading.inside.model.make_cache())[0]
        if len(self.tokens) == 1:
            raise GazeError("There is nothing left to read without this word.")
        last = place == len(self.tokens) - 1
        stop = place - 1 if last else place
        if stop > self.done:
            self.places = _run(self.reading, self.tokens[self.done : stop], self.cache, self.places)[1]
            self.done = stop
        rest, clock = self.tokens[stop:place] + self.tokens[place + 1 :], self.reading.clock
        try:
            if clock is not None:
                clock.gone = place
            return _run(self.reading, rest, [_copy(c) for c in self.cache], self.places)[0]
        finally:
            if clock is not None:
                clock.gone = None


class Trial:
    """The last step before the said word, again and again, each time with another word hidden from one head or one layer."""

    def __init__(self, glance, layer, head):
        self.glance, self.layer = glance, layer
        self.blind = slice(None) if head is None else slice(head, head + 1)
        reading, t = glance.reading, glance.t
        if reading.prefix is None or reading.prefix[0] != t:
            reading.prefix = None
            cache = reading.inside.model.make_cache()
            places = _run(reading, reading.tokens[:t], cache)[1] if t else (None, None)
            reading.prefix = t, cache, places

    def chances(self, place):
        """`place`: a word, None (all is seen), or "all" (the heads bring nothing)."""
        reading, module = self.glance.reading, self.glance.reading.modules[self.layer]
        out = None if place == "all" else self.glance.without(self.layer, [place])[0]

        def replace(name, value, about):
            if out is None:
                new = mx.zeros(value.shape[2:], value.dtype)
            elif reading.linear[self.layer]:
                z = module.in_proj_z(reading.inputs[self.layer][self.glance.t][None, None]).reshape(value.shape)
                new = module.norm(out[None, None].astype(value.dtype), z)[0, 0]
            else:
                new = out
            changed = value + 0
            changed[0, 0, self.blind] = new[self.blind].astype(value.dtype)
            return changed

        t, cache, places = reading.prefix
        fresh = [_copy(c) for c in cache]
        return _run(reading, [reading.tokens[t]], fresh, places, (f"L{self.layer}.attn.heads", replace))[0]


def _copy(cache):
    """A cache that goes on alone. Arrays are shared: the library writes only behind the words that are there."""
    new = copy.copy(cache)
    for name, value in vars(cache).items():
        if isinstance(value, list):
            setattr(new, name, list(value))
        elif isinstance(value, mx.array):
            setattr(new, name, value + 0)
    return new


def _run(reading, tokens, cache, places=(None, None), *first):
    """The chances of the next word after some tokens, and what the library's model remembers for the next call.

    The last product is made in 32 bits. In the model's 16 bits a score near 20 moves in steps of 0.125, and one step can move a chance by 6%.
    """
    model = reading.inside.model
    before = model._position_ids, model._rope_deltas
    model._position_ids, model._rope_deltas = places
    end = []
    try:
        with reading.inside.points.listening(
            *first, *reading.changes, ("final", lambda name, value, about: end.append(value))
        ):
            for begin in range(0, len(tokens), BLOCK):
                model(mx.array([tokens[begin : begin + BLOCK]]), cache=cache, skip_logits=True)
                mx.eval(end[-1], [c.state for c in cache])
        chances = mx.softmax(reading.inside.readout.scores(end[-1][:, -1:].astype(mx.float32))[0, 0])
        mx.eval(chances)
        return chances, (model._position_ids, model._rope_deltas)
    finally:
        model._position_ids, model._rope_deltas = before


def words_of(inside, tokens):
    """The text of each token and a letter for what it is: w a word, m a mark, f the chat's frame. A sign made of several tokens comes with the last."""
    from openqwen.run import Text

    text, special = Text(inside.tokenizer), set(getattr(inside.tokenizer, "all_special_ids", None) or [])
    pieces = [text.add(t) for t in tokens]
    kinds = [FRAME if i == 0 or t in special else kind_of(piece) for i, (t, piece) in enumerate(zip(tokens, pieces))]
    return pieces, "".join({WORD: "w", MARK: "m", FRAME: "f"}[kind] for kind in kinds)


def _ranges(there):
    edges = np.flatnonzero(np.diff(np.concatenate([[0], there.astype(np.int8), [0]])))
    return [[int(a), int(b) - 1] for a, b in zip(edges[::2], edges[1::2])]


def _plain(row):
    return [float(f"{x:.3g}") for x in np.array(row).tolist()]
