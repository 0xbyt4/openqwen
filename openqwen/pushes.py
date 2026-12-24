"""Which words a neuron pushes towards, and which neurons push towards a word. Read from the weights.

A neuron writes its value times one fixed column into the hidden state. The straight way from there to the next word is the last
norm (or the mixer of the streams) and the output layer. A *push* is what one unit of the neuron adds to each word's score on
that way, less the mean over all words. It is given in standard deviations over the vocabulary, so that neurons can be compared.

Two things make it an approximation. The layers in between also read what the neuron wrote, and their answer is left out. And the
last step depends on the state: here it has the slope that it has on average on the words of the ordinary text. In a model with
one stream that only sets the size, the order of the words is exact. With four streams it also sets the order a little.
"""

import mlx.core as mx
import numpy as np

from openqwen.inside import as_message
from openqwen.scan import ORDINARY, columns, down_of, groups_of

BLOCK = 16  # experts unpacked at once


def slopes(inside):
    """For each layer, what an entry of its feed-forward output counts for at the end: `(layers, hidden)`."""

    def make():
        text = as_message(inside, ORDINARY)
        words = mx.array(text.places())
        gates, last = {}, {}

        def listen(name, value, about):
            if name.endswith(".mlp.out"):
                gate = about.get("gates")
                gates[int(name[1:].split(".")[0])] = (
                    mx.ones((len(words), 1)) if gate is None else gate[0][words].astype(mx.float32)
                )
                mx.eval(list(gates.values()))
            else:
                last["state"] = value[0][words]

        names = [f"L{n}.mlp.out" for n in range(1, inside.layers + 1)] + [f"L{inside.layers}.out"]
        inside.forward(text.tokens, (names, listen))
        pull = inside.readout.pull(last["state"])
        rows = [mx.einsum("ts,tsh->h", gates[n], pull) / len(words) for n in range(1, inside.layers + 1)]
        slope = mx.stack(rows)
        mx.eval(slope)
        return slope

    return inside.kept_or("slopes", make)


def direction(inside, group, n):
    """What one unit of a neuron adds to the state that the output layer reads."""
    return slopes(inside)[group.layer - 1] * columns(inside, group)[:, n]


def pushes(inside, directions):
    """The push of each direction `(K, hidden)` on every word: `(K, vocabulary)`, mean 0 and deviation 1 in each row."""
    readout = inside.readout
    scores = readout.scores(directions.astype(mx.float32)).astype(mx.float32)
    scores = scores - scores.mean(axis=-1, keepdims=True)
    return scores / mx.maximum(mx.sqrt(mx.mean(mx.square(scores), axis=-1, keepdims=True)), 1e-12)


def strongest_words(inside, row, count=12):
    """`(up, down)`: the words with the largest and the smallest push, as `[text, push]`."""
    row = np.array(row)
    order = np.argpartition(row, [count, len(row) - count - 1])
    up = sorted(order[-count:], key=lambda i: -row[i])
    down = sorted(order[:count], key=lambda i: row[i])
    return tuple([[inside.word(i), round(float(row[i]), 2)] for i in side] for side in (up, down))


def spread(inside, n, kind):
    """The length of each neuron's direction in one layer, `(groups, neurons)`."""

    def make():
        weight = mx.square(slopes(inside)[n - 1])
        out = []
        groups = [g for g in groups_of(inside, n) if g.kind == kind]
        for start in range(0, len(groups), BLOCK):
            block = [mx.sqrt(weight @ mx.square(columns(inside, g))) for g in groups[start : start + BLOCK]]
            mx.eval(block)
            out += [np.array(b) for b in block]
        return np.stack(out)

    return inside.kept_or(("spread", n, kind), make)


def along(inside, target):
    """The cosine between a direction and every neuron's direction, layer by layer: yields `(groups, cosines)`."""
    target = target / mx.linalg.norm(target)
    for n in range(1, inside.layers + 1):
        row = (target * slopes(inside)[n - 1])[None]
        groups = groups_of(inside, n)
        for kind in sorted({g.kind for g in groups}):
            some = [g for g in groups if g.kind == kind]
            down = down_of(inside, some[0])
            if "scales" in down:
                weights = [down["weight"], down["scales"].astype(mx.float32), down.get("biases")]
                if weights[2] is not None:
                    weights[2] = weights[2].astype(mx.float32)
                if kind == "E":
                    row_here = mx.broadcast_to(row[None], (len(some), *row.shape))
                else:
                    row_here = row
                dot = mx.quantized_matmul(
                    row_here,
                    *weights,
                    transpose=False,
                    group_size=down.group_size,
                    bits=down.bits,
                    mode=getattr(down, "mode", "affine"),
                )
            else:
                dot = row @ down["weight"].astype(mx.float32)
            dot = np.array(dot.astype(mx.float32)).reshape(len(some), -1)
            yield some, dot / np.maximum(spread(inside, n, kind), 1e-12)


def closest(inside, target, limit):
    """The neurons whose direction lies closest to the target or to its opposite: `[(group, n, cosine)]`."""
    best = []
    for groups, cosine in along(inside, target):
        flat = np.abs(cosine).ravel()
        k = min(limit, flat.size)
        for i in np.argpartition(flat, flat.size - k)[-k:]:
            g, n = divmod(int(i), cosine.shape[1])
            best.append((groups[g], n, float(cosine[g, n])))
        best = sorted(best, key=lambda b: -abs(b[2]))[:limit]
    return best


def token_of(inside, word):
    """The token that stands for a word in the middle of a sentence, and whether it is the whole word."""
    spaced = inside.encode(" " + word.strip())
    alone = inside.encode(word.strip())
    ids = spaced if len(spaced) <= len(alone) else alone
    return ids[0], len(ids) == 1


def word_target(inside, tokens):
    """The direction that raises these words and leaves the mean of all words where it is."""
    rows = inside.readout.word_rows(tokens) - inside.readout.mean_row()
    rows = rows / mx.linalg.norm(rows, axis=-1, keepdims=True)
    return rows.mean(axis=0)


def single_minded(inside, layer, limit, experts=None):
    """The neurons of one layer that push hardest towards a single word, with that word.

    Only words of three letters and more are looked at, because bytes and signs win otherwise. A layer with experts is large,
    so `experts` says which ones to read.
    """
    words = inside.kept_or("letters", lambda: _letter_words(inside))
    found = []
    for group in groups_of(inside, layer):
        if group.kind == "E" and experts is not None and group.expert not in experts:
            continue
        slope = slopes(inside)[layer - 1]
        rows = (slope[:, None] * columns(inside, group)).T
        for start in range(0, rows.shape[0], 32):
            push = pushes(inside, rows[start : start + 32])[:, words]
            for sign in (1, -1):
                best = mx.argmax(sign * push, axis=-1, keepdims=True)
                value = mx.take_along_axis(push, best, axis=-1)[:, 0]
                mx.eval(best, value)
                for i, (b, v) in enumerate(zip(best[:, 0].tolist(), value.tolist())):
                    found.append((group, start + i, v, int(words[b])))
        found = sorted(found, key=lambda f: -abs(f[2]))[:limit]
    return found


def _letter_words(inside):
    size = min(inside.readout.vocab, len(inside.tokenizer))
    return mx.array([i for i in range(size) if len(w := inside.word(i).strip()) >= 3 and w.isalpha()])


