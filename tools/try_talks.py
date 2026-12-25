"""Talks drawn by lot on tiny models: kept states against a talk that is read from its first word. Every number of every event must be the same.

    python -m tools.try_talks [--seed 1] [--seconds 120]

It draws the model, the talk, its edits, the switches (with factors, noise and times), pushes, thinking, chance, the watch on the experts and the room for kept states.
"""

import argparse
import random
import tempfile
import time

from openqwen.load import Lab
from openqwen.run import compare, run
from openqwen.talk import Talk
from tests import tiny
from tests.test_load import write_tokenizer
from tests.test_talk import SPENT, TEMPLATE, say, some

MAKES = {
    "qwen4": tiny.qwen4,
    "qwen4, 4 bits": lambda: tiny.qwen4(bits=4),
    "qwen4, sparse from 600": lambda: tiny.qwen4(indexer_budget=600),
    "experts": tiny.qwen35_experts,
    "dense": tiny.qwen35,
}


def switch(luck, lab, qwen4):
    count, experts = len(lab.points.parts), lab.points.parts[1]["experts"]
    n = luck.randint(1, count)
    wheres = [
        f"L{n}",
        f"L{n}-{luck.randint(n, count)}.attn",
        f"L{n}.mlp",
        f"L{n}.attn.H1",
        f"L{n}.norm.{luck.choice(lab.points.norms[n])}",
    ]
    wheres += [f"norm.{lab.points.norms[None][0]}"] + (["L2.ple"] if qwen4 else [])
    wheres += [f"L{n}.E2", f"L{n}.E1.route", f"L{n}.S.N3", f"L{n}.E1-3.N5"] if experts else [f"L{n}.N7"]
    where = luck.choice(wheres)
    how = luck.choice(["", "~0.5"] if where.endswith("route") else ["", "", "*0.5", "*2", "~0.3#4"])
    return where + how + luck.choice(["", "", "", "@read", "@answer", "@2-", "@think", "@3"])


def told(call, lab, *args):
    events = []
    try:
        call(lab, *args, events.append, None)
    except ValueError as error:
        return str(error)
    return [{k: v for k, v in e.items() if k not in SPENT} for e in events]


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument("--seed", type=int, default=1)
    ask.add_argument("--seconds", type=float, default=120)
    given = ask.parse_args()
    from transformers import AutoTokenizer

    with tempfile.TemporaryDirectory() as folder:
        write_tokenizer(folder)
        tokenizer = AutoTokenizer.from_pretrained(folder)
    tokenizer.chat_template = TEMPLATE
    luck, end, runs, wrong = random.Random(given.seed), time.monotonic() + given.seconds, 0, 0
    text = lambda *sizes: some(luck.choice(sizes), luck.randrange(9999))  # noqa: E731
    while time.monotonic() < end:
        name = luck.choice(list(MAKES))
        lab = Lab("tiny", MAKES[name](), tokenizer, set())
        layers, experts = len(lab.points.parts), lab.points.parts[1]["experts"]
        if luck.random() < 0.3:
            lab.talk = Talk(lab.language_model, lab.points, luck.choice([200_000, 1_000_000, 3_000_000]))
        talk = [say("user", text(5, 90, 300))]
        for _ in range(9):
            off = (
                []
                if luck.random() < 0.35
                else [switch(luck, lab, name.startswith("qwen4")) for _ in range(luck.choice([1, 1, 2, 3]))]
            )
            settings = {
                "max_tokens": luck.choice([1, 3, 6]),
                "calls": bool(experts) and luck.random() < 0.6,
                "thinking": luck.random() < 0.3,
            }
            if luck.random() < 0.2:
                settings |= {"temperature": 1.0, "seed": luck.randrange(3)}
            if luck.random() < 0.2:
                push = {"layer": luck.randint(1, layers), "from": "w20 w21", "to": "w50 w60 w61", "strength": 2}
                settings["push"] = [
                    push | ({"when": luck.choice(["answer", "2-", "read"])} if luck.random() < 0.5 else {})
                ]
            call = compare if luck.random() < 0.7 else run
            got = told(call, lab, talk, off, settings)
            kept, lab.talk = lab.talk, Talk(lab.language_model, lab.points)
            wanted = told(call, lab, talk, off, settings)
            lab.talk = kept
            runs += 1
            if got != wanted:
                wrong += 1
                print(f"DIFFERS: {name}, {call.__name__}, {off}, {settings}, {len(talk)} turns", flush=True)
            dice = luck.random()
            if dice < 0.4:
                talk = [*talk, say("assistant", text(3, 40, 90)), say("user", text(4, 70, 560))]
            elif dice < 0.5:
                i = luck.randrange(len(talk))
                talk = [*talk[:i], say(talk[i]["role"], text(70)), *talk[i + 1 :]]
            elif dice < 0.55 and len(talk) > 2:
                talk = talk[:-2]
    print(f"{runs} runs with the seed {given.seed}, {wrong} differ")


if __name__ == "__main__":
    main()
