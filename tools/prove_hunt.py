"""Prove the hunt on a real model: how good its estimate is, and some hunts from question to proved set.

    python -m tools.prove_hunt FOLDER RESULTS [--cpu] [--seconds 60] [--only estimate]

Every hunt is one line of JSON in the file RESULTS. A hunt that is there already is not run again, so a stopped run goes on.
"""

import argparse
import json
import random
import threading
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

HUNTS = [
    ("What is the capital of France?", "Paris", {"what": "experts"}),
    ("What is the opposite of hot?", "cold", {"to": "banana"}),
    ("Who wrote Romeo and Juliet?", "Shakespeare", {}),
    ("What is the capital of France?", "Paris", {}),
    ("What is 7 plus 5?", "12", {}),
    ("What do bees make?", "honey", {}),
    ("What is the capital of France?", "Paris", {"what": "heads"}),
    ("What is the capital of France?", "Paris", {"to": "Rome"}),
]


def estimate(lab):
    """The slope of a neuron against what switching it off really does to the log odds of the word "Paris"."""
    from openqwen.inside import inside_of
    from openqwen.trial import Part, Place, Trial

    inside = inside_of(lab)
    row = [{"role": "user", "content": HUNTS[0][0]}]
    prompt = lab.tokenizer.apply_chat_template(row, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    tokens = inside.encode(prompt + "The capital of France is")
    trial = Trial(inside, [Place.after(tokens, inside.encode(" Paris")[:1], False)])
    mx.reset_peak_memory()
    before, began = mx.get_active_memory(), time.perf_counter()
    _, neurons = trial.gains([], [[1.0]])
    print(
        f"one pass back, {len(tokens)} tokens: {time.perf_counter() - began:.1f} s, {(mx.get_peak_memory() - before) / 1e9:.2f} GB more"
    )
    dense = not inside.points.parts[1]["experts"]
    rows = [
        (float(table[0, i]), Part("neuron", n, group, int(i), dense))
        for n, groups in neurons.items()
        for group, table in groups.items()
        for i in np.argsort(-np.abs(table[0]))[:40]
    ]
    rows.sort(key=lambda pair: -pair[0])
    base = trial.tryout([[]])[0][0].margin
    for name, some in [("largest", rows[:32]), ("drawn by lot", random.Random(1).sample(rows[32:], 32))]:
        began = time.perf_counter()
        real = [looks[0].margin - base for looks in trial.tryout([[part] for _, part in some])]
        took = time.perf_counter() - began
        slopes = [slope for slope, _ in some]
        print(
            f"{name}: correlation of slope and real change {np.corrcoef(slopes, real)[0, 1]:.2f}, 32 sets in {took:.1f} s"
        )
    for k in (1, 4, 16, 64, 256):
        margin = trial.tryout([[part for _, part in rows[:k]]])[0][0].margin
        print(
            f"{k} largest off: slopes say {sum(s for s, _ in rows[:k]):.1f}, really {margin - base:.1f} of the {-base:.1f} needed"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder")
    parser.add_argument("results", type=Path)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--seconds", type=int, default=60, help="for one hunt")
    parser.add_argument("--only", choices=["estimate", "hunts"])
    parser.add_argument("--first", type=int, default=len(HUNTS), help="only so many hunts of the list")
    args = parser.parse_args()
    if args.cpu:
        mx.set_default_device(mx.cpu)
    from openqwen.load import load

    lab = load(args.folder)
    if args.only != "hunts":
        estimate(lab)
    if args.only == "estimate":
        return
    lines = args.results.read_text().splitlines() if args.results.exists() else []
    done = {json.dumps(json.loads(line)["hunt"]) for line in lines}
    for question, word, settings in HUNTS[: args.first]:
        name = [question, word, settings]
        if json.dumps(name) in done:
            continue
        events, messages = [], [{"role": "user", "content": question}]
        try:
            lab.hunt(messages, word, [], {**settings, "seconds": args.seconds}, events.append, threading.Event())
        except ValueError as error:
            events.append({"note": str(error)})
        result = events[-1]
        with args.results.open("a") as file:
            file.write(json.dumps({"hunt": name, **result}, ensure_ascii=False) + "\n")
        kept = [o["kept"] for o in result.get("others", [])]
        print(f"\n{question} [{word}] {settings or ''} {result.get('seconds', 0)} s\n  {result['note']}")
        if "set" in result:
            print(f"  {result['set'][:12]}\n  before: {result['before']!r}\n  after:  {result['after']!r}")
        if kept:
            plain = result["plain"]
            print(
                f"  other answers still there: {sum(kept)} of {len(kept)}; plain text: {plain['flips']} of {plain['places']} words changed"
            )
    print(f"\npeak {mx.get_peak_memory() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
