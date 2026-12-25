"""Prove on a real model that a talk with kept states says the same as one read anew, and measure what it saves.

    python -m tools.prove_talk <model folder> [--cpu] [--turns 10] [--long 300] [--words 24]

Three ways to run the same questions: `kept` (as the program runs), `anew` (the same blocks, nothing kept: every number must be the same),
and `before` (blocks of 512, nothing kept, both sides computed: how it was without talk.py). Ends with an error if a number differs.
"""

import argparse
import sys
import time
from unittest import mock

import mlx.core as mx

from openqwen import talk
from openqwen.load import load
from openqwen.run import Answer, compare

STORY = "A ship left the harbour at dawn with nine sailors, two goats and a clock that ran backwards. "
ASIDE = "The third sailor kept a list of all the birds, and turn {} of the story is about the {} one. "
SPENT = ("seconds", "read", "from_layer", "again")


class Proof:
    def __init__(self, folder, words):
        self.lab = load(folder)
        self.words = words
        self.failed = 0
        self.layers = len(self.lab.points.parts)
        self.ask([{"role": "user", "content": STORY * 40}], [])  # the first run of a program is slow
        print(f"{self.layers} layers, the model takes {mx.get_active_memory() / 1e9:.2f} GB", flush=True)

    def ask(self, messages, off, way="kept"):
        events, first = [], {}
        start = time.perf_counter()

        def emit(event):
            events.append(event)
            if event["event"] in ("token", "end"):
                first.setdefault(event["side"], time.perf_counter() - start)

        def answer():
            compare(self.lab, messages, off, {"max_tokens": self.words}, emit, None)

        if way == "kept":
            answer()
        else:
            kept, self.lab.talk = self.lab.talk, talk.Talk(self.lab.language_model, self.lab.points)
            with mock.patch.object(talk, "SHORT", 10**9 if way == "before" else talk.SHORT):
                if way == "before":
                    self.lab.talk.key = lambda *_: None
                answer()
            self.lab.talk = kept
        return events, first["changed"], time.perf_counter() - start

    def row(self, name, messages, off):
        """One question in the three ways, and the check."""
        got, first, whole = self.ask(messages, off)
        anew, *_ = self.ask(messages, off, "anew")
        _, first_before, whole_before = self.ask(messages, off, "before")
        bare = [[{k: v for k, v in e.items() if k not in SPENT} for e in events] for events in (got, anew)]
        same = bare[0] == bare[1]
        self.failed += not same
        ends = {e["side"]: e for e in got if e["event"] == "end"}
        size = got[0]["prompt_tokens"]
        layer = ends["changed"]["from_layer"]
        print(
            f"{'ok  ' if same else 'FAIL'} {name:24} {size:5} tokens | both began to speak after {first_before:6.2f} s, now {first:6.2f} s"
            f" | whole {whole_before:6.2f} s, now {whole:6.2f} s | read {ends['normal']['read']} + {ends['changed']['read']}"
            f"{f' from layer {layer}' if layer > 1 else ''}{', normal answer told again' if ends['normal']['again'] else ''}",
            flush=True,
        )
        return got

    def go_on(self, turns, long):
        """A talk that goes on, each turn once. Then the last question again with other parts out."""
        self.lab.talk.clear()
        messages, middle = [], [f"L{self.layers // 2}.attn"]
        tokens = len(self.lab.tokenizer.encode(STORY))
        for n in range(1, turns + 1):
            text = ASIDE.format(n, n * 7) + STORY * round(long / tokens) + "What happened next? Say it in one sentence."
            messages.append({"role": "user", "content": text})
            got = self.row(f"turn {n}", messages, middle)
            said = "".join(e["text"] for e in got if e["event"] == "token" and e["side"] == "normal")
            messages.append({"role": "assistant", "content": said})
        messages.pop()
        for part in (0.95, 0.7, 0.45, 0.05):
            off = [f"L{max(1, round(self.layers * part))}.mlp"]
            self.row(f"again, without {off[0]}", messages, off)
        self.row("the same once more", messages, off)
        self.row("the question is edited", [*messages[:-1], {"role": "user", "content": "Who kept the list?"}], middle)
        kinds = {}
        for name in self.lab.talk.items:
            kinds[name[0]] = kinds.get(name[0], 0) + 1
        print(
            f"     kept: {self.lab.talk.bytes() / 1e6:.0f} MB of {self.lab.talk.limit / 1e6:.0f} MB in {kinds}",
            flush=True,
        )
        self.blocks(messages)

    def blocks(self, messages):
        """How much the last bits move when the same text is cut in other places."""
        rows = []
        for short in (talk.SHORT, 10**9):
            with mock.patch.object(talk, "SHORT", short):
                self.lab.talk.clear()
                answer = Answer(self.lab, messages, [], {"max_tokens": 1})
                list(answer.events(None))
                rows.append((answer.chances, len(answer.words.cuts)))
        (a, m), (b, n) = rows
        far = mx.abs(a - b)
        print(
            f"     the same text in {m} and in {n} blocks: the chance of a next word differs by up to {far.max().item():.2g}, "
            f"in all {far.sum().item() / 2:.2g} of 1 moved",
            flush=True,
        )

    def memory(self):
        """What is given back when all is forgotten."""
        before = mx.get_active_memory()
        self.lab.talk.clear()
        mx.clear_cache()
        print(
            f"     memory in use {before / 1e9:.2f} GB, after clear {mx.get_active_memory() / 1e9:.2f} GB, peak {mx.get_peak_memory() / 1e9:.2f} GB"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--turns", type=int, default=10)
    parser.add_argument("--long", type=int, default=300, help="tokens in one question of the long talk")
    parser.add_argument("--words", type=int, default=24, help="the longest answer")
    given = parser.parse_args()
    if given.cpu:
        mx.set_default_device(mx.cpu)
    proof = Proof(given.folder, given.words)
    print("A short talk")
    proof.go_on(3, 20)
    print(f"A long talk: {given.turns} questions of about {given.long} tokens")
    proof.go_on(given.turns, given.long)
    proof.memory()
    print(f"{proof.failed} failed")
    sys.exit(1 if proof.failed else 0)


if __name__ == "__main__":
    main()
