"""How much noise each layer can take before the model stops saying what it said.

The answer that the model gave is read again with noise at one layer. A word is kept when it is still the model's first choice at its
place, with all words before it as they were. A layer's limit is the smallest amount on the ladder at which fewer than half are kept.
"""

import time

import mlx.core as mx

from openqwen.inside import inside_of

LADDER = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]


def limits(lab, tokens, start, part="", seed=0, tell=None):
    """`tokens` is a prompt and the answer to it at temperature 0, `start` the place of the answer's first word.

    `part` names a part of the layers, such as ".attn" or ".mlp". `tell` gets each layer's result at once. `limit` is None when the layer took all of
    the ladder. Halving the ladder needs three passes a layer and takes for granted that more noise never keeps more words; `kept` has what was
    measured. One seed is one draw: another seed can move a limit by a step.
    """
    inside = inside_of(lab)
    tokens = [int(t) for t in tokens]
    said = mx.array(tokens[start:])
    if said.size == 0 or start < 1:
        raise ValueError("There is no answer to try.")

    def kept(off):
        state = inside.forward(tokens[:-1], off=off)[start - 1 :]
        hits = [
            mx.argmax(inside.readout.scores(state[i : i + 32]), axis=-1) == said[i : i + 32]
            for i in range(0, said.size, 32)
        ]
        return mx.concatenate(hits).astype(mx.float32).mean().item()

    normal, layers = kept([]), []
    for n in range(1, inside.layers + 1):
        low, high, found = 0, len(LADDER), {}
        while low < high:
            middle = (low + high) // 2
            share = found[LADDER[middle]] = kept([f"L{n}{part}~{LADDER[middle]:g}#{seed}"])
            low, high = (low, middle) if share < 0.5 else (middle + 1, high)
        row = {"n": n, "limit": LADDER[low] if low < len(LADDER) else None, "kept": sorted(found.items())}
        layers.append(row)
        if tell:
            tell(row)
    return {"words": said.size, "normal": normal, "layers": layers}


class _Stopped(Exception):
    pass


def watch(lab, tokens, start, part, emit, stop):
    """The limits as events, one for each layer as soon as it is known, and an end that says how it went."""
    began, end = time.perf_counter(), {"reason": "stop"}

    def tell(row):
        emit({"event": "limit", **row})
        if stop is not None and stop.is_set():
            raise _Stopped

    with lab.lock:
        try:
            found = limits(lab, tokens, start, part, tell=tell)
            end |= {"words": found["words"], "normal": found["normal"]}
        except _Stopped:
            end = {"reason": "stopped"}
    emit({"event": "end", **end, "seconds": round(time.perf_counter() - began, 3)})
