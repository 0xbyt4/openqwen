"""Does a neuron matter? What changes with it off, against other neurons of its layer that were as strong on the same text."""

import random

import mlx.core as mx
import numpy as np

from openqwen.scan import Scan

RIVALS = 8
NOTHING = 1e-6  # nats: below this a change is the rounding of float32


def silence(group, n):
    """The listener that sets one neuron to zero, as a pair for `Points.listening`."""

    def off(name, value, about):
        here = mx.arange(value.shape[-1]) == n
        if group.kind == "E":
            here = here & (about["experts"] == group.expert)[..., None]
        return mx.where(here, mx.zeros((), value.dtype), value)

    return f"L{group.layer}.{ {'N': 'neurons', 'S': 'shared', 'E': 'experts'}[group.kind] }", off


def change(inside, normal, others, start=0):
    """How far the next words moved in each of the other runs, place by place: `(divergence, before, after)` for each run.

    The divergence is Kullback and Leibler's, in nats, from the normal chances to the others; `before` and `after` are the
    likeliest words. Computed in float32 from the last hidden states, a few places at a time: a row of scores has 250,000 numbers.
    """
    step = max(1, 128 // (1 + len(others)))
    parts = []
    for i in range(start, normal.shape[0], step):
        states = mx.stack([h[i : i + step] for h in (normal, *others)]).astype(mx.float32)
        logs = inside.readout.scores(states)
        logs = logs - mx.logsumexp(logs, axis=-1, keepdims=True)
        moved = mx.maximum(mx.sum(mx.exp(logs[:1]) * (logs[:1] - logs[1:]), axis=-1), 0)
        part = moved, mx.argmax(logs, axis=-1)
        mx.eval(part)
        parts.append([np.array(p) for p in part])
    moved, best = (np.concatenate(p, axis=1) for p in zip(*parts))
    return [(row, best[0], after) for row, after in zip(moved, best[1:])]


def weigh(inside, group, n, text, off=(), rivals=RIVALS):
    """Switch one neuron off on a text, then `rivals` others of the same layer that were about as strong there."""
    start = text.places()[0] if text.places() else 0
    scan = Scan(inside, text, off, layers=[group.layer], at=range(len(text.tokens)))
    own = scan.deeds.get(group)
    result = {"address": group.address(n), "strength": 0.0, "change": 0.0, "flips": 0, "rivals": [], "beats": 0}
    if own is None or own.square[n] == 0:
        return result | {"note": "It did not run on this text, so switching it off changes nothing here."}
    strength = float(np.sqrt(own.square[n]))
    others = [
        (abs(np.log(s / strength)), g, i)
        for g, d in scan.deeds.items()
        if g.kind == group.kind
        for i, s in enumerate(np.sqrt(d.square))
        if s > 0 and (g, i) != (group, n) and 0.5 < s / strength < 2
    ]
    near = sorted(others, key=lambda o: (o[0], o[1].expert, o[2]))[: rivals * 4]
    picked = random.Random(group.address(n)).sample(near, min(rivals, len(near)))

    normal = inside.forward(text.tokens, off=off, fine=True)
    runs = []
    for g, i in [(group, n)] + [(g, i) for _, g, i in picked]:
        runs.append(inside.forward(text.tokens, silence(g, i), off=off, fine=True))
        mx.eval(normal, runs[-1])
    (moved, before, after), *theirs = change(inside, normal, runs, start)
    result["rivals"] = [
        {"address": g.address(i), "change": float(row.mean())} for (_, g, i), (row, _, _) in zip(picked, theirs)
    ]
    place = int(moved.argmax())
    mine = float(moved.mean())
    beats = sum(mine > r["change"] for r in result["rivals"])
    return result | {
        "strength": strength,
        "stronger": sum(
            int((np.sqrt(d.square) > strength).sum()) for g, d in scan.deeds.items() if g.kind == group.kind
        ),
        "change": mine,
        "flips": int((before != after).sum()),
        "places": len(moved),
        "beats": beats,
        "where": {
            "i": start + place,
            "after": inside.word(text.tokens[start + place]),
            "change": float(moved[place]),
            "normal": inside.word(before[place]),
            "changed": inside.word(after[place]),
        },
        "note": verdict(mine, beats, len(picked), group),
    }


def verdict(change, beats, count, group):
    if change < NOTHING:
        return "Off, it changes nothing that can be measured on this text."
    if count < 4:
        return f"Too few neurons of layer {group.layer} were about as strong here, so there is nothing fair to compare it with."
    line = f"Off, it changes the next words more than {beats} of {count} other neurons of layer {group.layer} that were as strong here."
    if beats == count:
        return line
    if beats * 2 <= count:
        return line + " So it does no more than any neuron of that strength."
    return line + " That can be chance."
