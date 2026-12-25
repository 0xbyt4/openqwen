"""Does a set of switches do the same alone and among others in a batch? If not: from which layer on, and what parts there.

    python -m tools.prove_batch FOLDER [--cpu] [--only layers|sets|shakes]

layers: the same state goes into one layer as 1 row and as 8. What differs there comes from this layer alone.
sets:   some sets as 1, 2, 8 and 17 rows: how far the asked word is from gone, then layer by layer how far 8 rows are from 1.
shakes: one row, but the first state is moved by a millionth of itself, eight times. If this moves the result as much as the batch
        does, the model is near an edge there (the router calls other experts), and the batch is only one more shake.
"""

import argparse

import mlx.core as mx
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--only", choices=["layers", "sets", "shakes"])
    args = parser.parse_args()
    if args.cpu:
        mx.set_default_device(mx.cpu)
    from openqwen.inside import inside_of
    from openqwen.load import load
    from openqwen.slope import Trail
    from openqwen.trial import Part, Place, Trial, _bend

    lab = load(args.folder)
    inside = inside_of(lab)
    row = [{"role": "user", "content": "What is the capital of France?"}]
    prompt = lab.tokenizer.apply_chat_template(row, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    tokens = inside.encode(prompt + "The capital of France is **")
    trial = Trial(inside, [Place.after(tokens, inside.encode("Paris")[:1], False)])
    experts = inside.points.parts[1]["experts"]

    def walk(state, first, last, parts, rows):
        """The state after each layer, and for each layer who was called, for one set in `rows` equal rows."""
        trail, states, called = Trail(inside, [tokens] * rows, fine=True), [], {}
        names = [f"L{n}.chosen" for n in range(first, last + 1)] if experts else []
        listeners = _bend([parts] * rows, 1, inside.points) if parts else []
        if names:
            listeners = [*listeners, (names, lambda name, value, about: called.__setitem__(name, value))]
        with inside.points.listening(*listeners):
            for n in range(first, last + 1):
                state = trail.step(n, state)
                mx.eval(state, *called.values())
                states.append(state)
        return states, [np.sort(np.array(called[name]), axis=-1) for name in names]

    def apart(a, b):
        return (mx.abs(a - b).max() / mx.abs(b).max()).item()

    def others(a, b):
        return int((a[:1] != b[:1]).any(axis=-1).sum())

    def margin(parts, rows=1):
        return round(trial._batch([parts] * rows)[0][0].margin, 3)

    def begin(parts):
        return trial._first(parts) if parts else 1

    if experts:
        numbers = [(17, 145, 330), (1, 21, 336), (12, 154, 498), (1, 2, 372)]
        sets = [[], *([Part("neuron", *n, dense=False)] for n in numbers)]
    else:
        sets = [[], [Part("neuron", 3, 0, 2438)]]

    sizes = inside.points.parts
    sets = [
        s
        for s in sets
        if all(p.layer <= inside.layers and p.n < sizes[p.layer]["neurons"] and p.group < (experts or 1) for p in s)
    ]

    if args.only in (None, "layers"):
        print(
            "One layer, the same state: 8 rows against 1, 1 row twice, last against first of the 8, words with other experts"
        )
        for n in range(1, inside.layers + 1):
            state = trial.kept[n - 1]
            (one,), called = walk(state, n, n, [], 1)
            (again,), _ = walk(state, n, n, [], 1)
            (many,), called_many = walk(mx.tile(state, (8, 1, 1)), n, n, [], 8)
            kind = "linear" if inside.model.model.layers[n - 1].is_linear else "full"
            moved = others(called[0], called_many[0]) if called else 0
            print(
                f"  L{n} {kind}: {apart(many[:1], one):.1e}  {apart(again, one):.1e}  {apart(many[7:], many[:1]):.1e}  {moved}",
                flush=True,
            )
    if args.only in (None, "sets"):
        for parts in sets:
            print(
                [p.address for p in parts], "margin with 1, 2, 8, 17 rows:", [margin(parts, r) for r in (1, 2, 8, 17)]
            )
            first = begin(parts)
            one, called = walk(trial.kept[first - 1], first, inside.layers, parts, 1)
            many, called_many = walk(mx.tile(trial.kept[first - 1], (8, 1, 1)), first, inside.layers, parts, 8)
            line = []
            for i, (a, b) in enumerate(zip(one, many)):
                moved = others(called[i], called_many[i]) if called else 0
                line.append(
                    f"L{first + i} {apart(b[:1], a):.0e}" + (f" ({moved} words with other experts)" if moved else "")
                )
            print("   ", ", ".join(line), flush=True)
    if args.only in (None, "shakes"):
        for parts in sets:
            n = begin(parts) - 1
            state, found = trial.kept[n], []
            for seed in range(8):
                mx.random.seed(seed)
                trial.kept[n] = state * (1 + 1e-6 * mx.random.normal(state.shape))
                found.append(margin(parts))
            trial.kept[n] = state
            print([p.address for p in parts], "still:", margin(parts), "shaken:", found, flush=True)


if __name__ == "__main__":
    main()
