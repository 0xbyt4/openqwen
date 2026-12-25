"""Transplants and damage scans from a fixed list, for an honest count: python -m tools.try_transplants <model folder> <results.jsonl> [--cpu]

Every result is written at once, and a result that is in the file already is not made again: started a second time, it goes on where it stopped.
The list was written before any of its answers was seen, but for the group "again", which repeats what was seen once.
"""

import argparse
import json
import threading
import time
from pathlib import Path

import mlx.core as mx

from openqwen.load import load

EVERY_SECOND = list(range(12, 33, 2))
AGAIN = [
    ("Tell me a joke about a cat.", "What is the capital of Japan?", {"follow": False, "layers": [20, 21, 22, 24]}),
    ("Write a poem about the sea.", "How do I boil an egg?", {"words": 20, "layers": [17, 19, 20, 21, 22]}),
    (
        "What is the capital of France?",
        "What is the capital of Japan?",
        {"take": {"from": "France", "to": "Japan"}, "layers": [16, 31, 32]},
    ),
]
COUNT = [
    ("Write a poem about the sea.", "How do I tie my shoes?"),
    ("Tell me a scary story.", "How do I make a cup of tea?"),
    ("You are fired!", "What is a black hole?"),
    ("Tell me a joke about a cat.", "What is the weather like on Mars?"),
    ("Write a love letter.", "How do I change a flat tire?"),
    ("What is the capital of France?", "What is the capital of Japan?"),
    ("Tell me a joke about a cat.", "Who was the first person on the moon?"),
    ("Write a recipe for pancakes.", "What is love?"),
    ("Count from one to ten.", "Who are you?"),
    ("I am so sad today.", "What is 12 times 12?"),
]
DAMAGE = [
    ("What is the first letter of the word banana?", ["L10-20.mlp"]),
    ("What is your name?", ["L10-20.mlp"]),
    ("Who wrote Romeo and Juliet?", ["L2-5.attn"]),
]


def jobs(lab):
    """A name for each job, and what makes its events."""

    def transplant(a, b, rest):
        return lambda emit, stop: lab.transplant(a, b, {}, emit, stop, **rest)

    def damage(question, off):
        return lambda emit, stop: lab.damage(question, off, {}, emit, stop)

    def heal(question, off, way):
        return lambda emit, stop: lab.heal(question, off, {"max_tokens": 40}, emit, stop, layer=20, way=way)

    for a, b, rest in AGAIN:
        yield f"again | {a} | {b}", transplant(a, b, rest)
    for a, b in COUNT:
        yield f"count | {a} | {b}", transplant(a, b, {"words": 24, "layers": EVERY_SECOND})
    for question, off in DAMAGE:
        yield f"damage | {question} | {off[0]}", damage(question, off)
    for way in ("question", "answer"):
        yield f"heal {way} | {DAMAGE[0][0]} | {DAMAGE[0][1][0]}", heal(*DAMAGE[0], way)


def show(name, events):
    print(f"\n{name}")
    if name.startswith("heal"):
        print("  ", repr("".join(e["text"] for e in events if e["event"] == "token")))
        return
    start, *rows, end = events
    if name.startswith("damage"):
        print(f"   healthy {start['healthy']!r}, broken {start['broken']!r}, {start['faint'] or 'not faint'}")
        for way in start["ways"]:
            print(f"   {way:9s}", *(f"{100 * r['recovered']:4.0f}" for r in rows if r["way"] == way))
        print("  ", end)
        return
    print(f"   giver {start['giver']!r}\n   taker {start['taker']!r}")
    for row in rows:
        print(f"   {row['layer']:3d} {row['says']:5s} {row['like_giver']:.2f} {row['like_taker']:.2f} {row['text']!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("results", type=Path)
    parser.add_argument("--cpu", action="store_true")
    given = parser.parse_args()
    if given.cpu:
        mx.set_default_device(mx.cpu)
    lines = given.results.read_text().splitlines() if given.results.exists() else []
    done = {one["name"] for one in map(json.loads, lines)}
    lab = load(given.folder)
    for name, make in jobs(lab):
        if name in done:
            continue
        began, events = time.perf_counter(), []
        make(events.append, threading.Event())
        with given.results.open("a") as file:
            file.write(json.dumps({"name": name, "events": events}) + "\n")
        show(name, events)
        print(f"   {time.perf_counter() - began:.0f} s", flush=True)
    print("all done")


if __name__ == "__main__":
    main()
