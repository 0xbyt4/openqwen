"""Prove "find the damage" and "transplant a thought" on a real model: python -m tools.prove_patch <model folder> [--cpu]

First the proofs, then the time, then two scans to look at. Ends with an error if a proof fails.
"""

import argparse
import sys
import threading
import time

import mlx.core as mx

from openqwen import patch
from openqwen.load import load
from tools.by_hand import by_hand

ASK = [{"role": "user", "content": "What is the capital of France?"}]
OTHER = "What is the capital of Japan?"


class Proof:
    def __init__(self, folder):
        self.lab = load(folder)
        self.count = len(self.lab.points.parts)
        self.failed = 0

    def tell(self, name, good, note=""):
        self.failed += not good
        print(f"{'ok  ' if good else 'FAIL'} {name}{note and ': ' + note}", flush=True)

    def events(self, call, *args, **rest):
        events = []
        call(*args, events.append, threading.Event(), **rest)
        return events

    def said(self, events):
        return [(e["id"], e["p"]) for e in events if e["event"] == "token"]

    def healing(self):
        half = self.count // 2
        off = [f"L{half}-{half + 3}.mlp", f"L{self.count - 1}.attn"]
        limit = {"max_tokens": 24}
        healthy = self.said(self.events(self.lab.run, ASK, [], limit))
        broken = self.said(self.events(self.lab.run, ASK, off, limit))
        every = list(range(1, self.count + 1))
        healed = self.said(self.events(patch.heal, self.lab, ASK, off, limit, layer=every))
        self.tell("the switches break something", healthy != broken)
        self.tell(
            "a free answer with every healthy state given back is the healthy one, chances too", healed == healthy
        )
        scan = patch.Scan(self.lab, ASK, off, {}, 6, None)
        pairs = [patch._known(point, scan.healthy_states) for point in scan.broken_states]
        same = bool(mx.array_equal(scan.chances(scan.off, *pairs), scan.healthy))
        self.tell("the measured run with every healthy state given back is the healthy run, bit for bit", same)
        pairs = [patch._known(point, scan.broken_states) for point in scan.broken_states]
        same = bool(mx.array_equal(scan.chances(scan.off, *pairs), scan.broken))
        self.tell("the broken run with its own states put back is the broken run, bit for bit", same)
        model, places = self.lab.language_model, list(range(len(scan.tokens)))
        k = len(scan.answer)

        def chances(scores):
            return mx.softmax(scores[-k:].astype(mx.float32), axis=-1, precise=True)

        worst = 0
        for n in (2, half, half + 1, self.count - 2):
            for way in ("all", "question", "answer", "attn", "mlp"):
                _, given = by_hand(model, scan.tokens, n, way)
                mx.eval(given)
                there = {"question": places[: scan.edge], "answer": places[scan.edge :]}.get(way, places)
                with self.lab.points.listening(*self.lab.listeners(off)):
                    scores = chances(by_hand(model, scan.tokens, n, way, there, given)[0])
                wanted = 1 - (mx.abs(scores - scan.healthy).sum(axis=-1) / 2).mean().item() / scan.moved
                worst = max(worst, abs(wanted - scan.give_back(n, way)["recovered"]))
        self.tell("what comes back, against layers wrapped by hand", worst < 1e-3, f"at most {worst:.2g} apart")

    def transplants(self):
        lab, every = self.lab, list(range(1, self.count + 1))
        a, _ = patch._question(lab, ASK, False)
        plain = list(patch.Graft(lab, None, {}, a, [], [], [None] * len(a), False).words(12, None))
        points = [f"L{n}.out" for n in every]
        for follow in (False, True):
            giver = patch.Reader(lab, [])
            states = giver.keep(points, a)
            got = list(patch.Graft(lab, giver, states, a, [], points, range(len(a)), follow).words(12, None))
            same = len(got) == len(plain) and all(s == t and mx.array_equal(p, q) for (s, p), (t, q) in zip(got, plain))
            self.tell(
                f"a run with its own states at every layer is itself, bit for bit{', word after word' * follow}", same
            )
        rows = self.events(patch.transplant, lab, ASK, OTHER, {}, layers=[self.count], words=1)
        self.tell(
            "after the last layer the first word is the giver's", rows[1]["like_giver"] == 1.0, repr(rows[1]["text"])
        )

    def show(self):
        half = self.count // 2
        began = time.perf_counter()
        rows = self.events(patch.damage, self.lab, ASK, [f"L{half}-{half + 3}.mlp"], {})
        print(
            f"damage of L{half}-{half + 3}.mlp, {len(rows) - 2} rows in {time.perf_counter() - began:.1f} s", rows[-1]
        )
        for way in patch.WAYS:
            line = " ".join(f"{100 * r['recovered']:4.0f}" for r in rows if r.get("way") == way)
            print(f"  {way:9s}{line}")
        for take in ("end", {"from": "France", "to": "Japan"}):
            rows = self.events(patch.transplant, self.lab, ASK, OTHER, {}, take=take)
            print(f"transplant of {take}, {rows[-1]['seconds']} s")
            for row in rows[1:-1]:
                print(f"  {row['layer']:3d} {row['like_giver']:.2f} {row['like_taker']:.2f} {row['text']!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--cpu", action="store_true")
    given = parser.parse_args()
    if given.cpu:
        mx.set_default_device(mx.cpu)
    start = time.perf_counter()
    proof = Proof(given.folder)
    proof.healing()
    proof.transplants()
    proof.show()
    print(f"{time.perf_counter() - start:.0f} s, at most {mx.get_peak_memory() / 1e9:.1f} GB, {proof.failed} failed")
    sys.exit(1 if proof.failed else 0)


if __name__ == "__main__":
    main()
