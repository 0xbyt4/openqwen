"""Prove times and noise on a real model: python -m tools.prove_when <model folder> [--cpu]

Needs no second model: weights are set to zero by hand between two steps of one answer, and put back. Ends with an error if a proof fails.
"""

import argparse
import sys
import threading
import time

import mlx.core as mx

from openqwen import run, sober, talk
from openqwen.points import Points
from openqwen.switches import Switches
from openqwen.when import Clock
from tools.prove import Proof

QUESTION = [{"role": "user", "content": "Tell me about your day in two sentences."}]
COUNT, FROM = 16, 6  # words of an answer; the switch works from this word on


class ProofOfTime(Proof):
    def answer(self, off, block=talk.BLOCK, count=COUNT):
        """The answer's chances, word by word, from the program's own way."""
        kept, talk.BLOCK = talk.BLOCK, block
        self.lab.talk.clear()  # what is proven here is computed here
        try:
            answer = run.Answer(self.lab, QUESTION, off, {"max_tokens": count})
            chances = [answer.chances for e in answer.events(None) if e["event"] == "token"]
        finally:
            talk.BLOCK = kept
        return mx.stack(chances), answer.words.ids

    def by_hand(self, prompt, count, changes, step, cut=None):
        """The library alone. Before word `step` (from 0) the weights are changed, and the cache stays."""
        self.model._position_ids = self.model._rope_deltas = None
        cache, out, kept = self.model.make_cache(), [], []
        ids = prompt
        if cut:
            mx.eval(self.model(mx.array([prompt[:cut]]), cache=cache).logits, [c.state for c in cache])
            ids = prompt[cut:]
        for i in range(count):
            if i == step:
                kept = [(module, part, module[part]) for module, part, _ in changes]
                for module, part, where in changes:
                    weight = module[part] + 0
                    weight[where] = 0
                    module[part] = weight
            scores = self.model(mx.array([ids]), cache=cache, logits_to_keep=1).logits[0, -1].astype(mx.float32)
            out.append(mx.softmax(scores))
            ids = [mx.argmax(scores).item()]
        for module, part, weight in kept:
            module[part] = weight
        return mx.stack(out)

    def times(self):
        layers = self.model.model.layers
        full = next(i for i, layer in enumerate(layers, start=1) if i > len(layers) // 3 and not layer.is_linear)
        linear = next(i for i, layer in enumerate(layers, start=1) if i > len(layers) // 2 and layer.is_linear)
        cases = []
        for n in (full, linear):
            layer = layers[n - 1]
            owner, name = (layer.linear_attn, "out_proj") if layer.is_linear else (layer.self_attn, "o_proj")
            attn = [(self._open(owner, name), "weight", ...)]
            mlp = layer.mlp
            if "switch_mlp" in mlp:
                down = mlp.switch_mlp.down_proj
                feed = [(down, part, ...) for part in ("scales", "biases") if part in down] or [(down, "weight", ...)]
                feed.append((self._open(mlp.shared_expert, "down_proj"), "weight", ...))
            else:
                feed = [(self._open(mlp, "down_proj"), "weight", ...)]
            cases += [(f"L{n}.attn", attn), (f"L{n}.mlp", feed), (f"L{n}", attn + feed)]
        self.lab.points = self.points = Points(self.model)
        normal, prompt = self.answer([])
        self.tell("the normal answer is the library's", normal, self.by_hand(prompt, len(normal), [], -1))
        for off, changes in cases:
            got, _ = self.answer([f"{off}@{FROM}-"])
            wanted = self.by_hand(prompt, len(got), changes, FROM - 1)
            self.tell(f"{off}@{FROM}-, against weights zeroed before word {FROM}", got, wanted)
            self.tell(f"{off}@{FROM}-, the words before", got[: FROM - 1], normal[: FROM - 1])
            self.differs(f"{off}@{FROM}-, word {FROM}", got[FROM - 1], normal[FROM - 1])
        off, changes = cases[-1]
        cut = len(prompt) - 1
        got, _ = self.answer([f"{off}@answer"], block=cut)
        self.tell(
            f"{off}@answer, prompt cut before its last word", got, self.by_hand(prompt, len(got), changes, 0, cut)
        )

    def differs(self, name, a, b):
        same = bool(mx.array_equal(a, b))
        self.failed += same
        print(f"{'FAIL' if same else 'ok  '} {name}: {'the switch does nothing' if same else 'changed'}")

    def noise(self):
        """Its size at every layer, the seed, the blocks, and what is left of it behind the mixer of four streams."""
        prompt = run._prompt(self.lab, QUESTION, False)
        streams = getattr(self.model.args, "hc_count", 1)
        sizes = []
        for n in range(1, len(self.model.model.layers) + 1):
            before, after = self.around(f"L{n}.out", [f"L{n}~0.5"], prompt)
            before, after = (v.reshape(len(prompt), streams, -1) for v in (before, after))
            ratio = mx.linalg.norm(after - before, axis=-1) / mx.linalg.norm(before, axis=-1)
            sizes.append((ratio.min().item(), ratio.max().item()))
        low, high = min(s[0] for s in sizes), max(s[1] for s in sizes)
        good = low > 0.4 and high < 0.6
        self.failed += not good
        print(f"{'ok  ' if good else 'FAIL'} ~0.5 at each layer, word and stream: {low:.3f} to {high:.3f} of the state")
        n = len(self.model.model.layers) // 2
        off = [f"L1-{n}~0.1#7"]
        once, _ = self.answer(off)
        self.tell("the same seed again", self.answer(off)[0], once)
        self.differs("another seed", self.answer([f"L1-{n}~0.1#8"])[0][0], once[0])
        for block in (7, 1):
            # Whether the draw is the same is a matter of the draw alone: the scores also carry the library's rounding.
            whole = self.around(f"L{n}.out", [f"L{n}~0.5"], prompt)
            parts = self.around(f"L{n}.out", [f"L{n}~0.5"], prompt, block)
            drawn = [(after - before).flatten() for before, after in (whole, parts)]
            alike = (mx.inner(*drawn) / mx.linalg.norm(drawn[0]) / mx.linalg.norm(drawn[1])).item()
            self.failed += alike < 0.99
            print(
                f"{'ok  ' if alike >= 0.99 else 'FAIL'} the draw with the prompt in blocks of {block}: {alike:.4f} alike"
            )
        if streams > 1:
            self.streams(prompt, streams)

    def around(self, point, off, ids, block=None):
        """The value at a point before and after the noise, on a text that is read."""
        self.model._position_ids = self.model._rope_deltas = None
        clock, kept, block = Clock(self.lab, prompt=ids), ([], []), block or len(ids)
        first, last = [(point, lambda name, value, about, keep=keep: keep.append(value)) for keep in kept]
        cache = self.model.make_cache()
        with self.points.listening(first, *clock.pairs(Switches(off, self.points, clock).pairs), last):
            for i in range(0, len(ids), block):
                out = self.model(mx.array([ids[i : i + block]]), cache=cache, logits_to_keep=1).logits
                mx.eval(out, kept, [c.state for c in cache])
        return [mx.concatenate(k, axis=1)[0].astype(mx.float32) for k in kept]

    def streams(self, prompt, streams):
        """Noise of 0.5, seen behind the mixer: one draw for each stream against one for all. No proof, a measurement."""
        mixer = self.model.model.hyper_connection_mixer
        print("     layer, how alike the streams are, noise of 0.5 behind the mixer with four draws and with one")
        for n in range(1, len(self.model.model.layers) + 1, 3):
            state, shaken = self.around(f"L{n}.out", [f"L{n}~0.5"], prompt)
            rows = state.reshape(len(prompt), streams, -1)
            unit = rows / mx.linalg.norm(rows, axis=-1, keepdims=True)
            alike = ((unit @ unit.transpose(0, 2, 1)).sum(axis=(1, 2)) - streams) / (streams * (streams - 1))
            size = mx.sqrt(mx.mean(mx.square(rows), axis=-1, keepdims=True))
            drawn = mx.random.normal((len(prompt), 1, rows.shape[-1]), key=mx.random.key(n))
            one = (rows + 0.5 * size * drawn).reshape(state.shape)
            clean = mixer(state[None])[0]
            left = [
                (mx.linalg.norm(mixer(x[None])[0] - clean, axis=-1) / mx.linalg.norm(clean, axis=-1)).mean().item()
                for x in (shaken, one)
            ]
            print(f"     {n:3} {alike.mean().item():.2f} {left[0]:.2f} {left[1]:.2f}")

    def limits(self):
        events = []
        self.lab.run(QUESTION, [], {"max_tokens": 32}, events.append, None)
        ids = events[0]["ids"]
        found = sober.limits(self.lab, ids + [e["id"] for e in events if e["event"] == "token"], len(ids))
        row = " ".join("-" if r["limit"] is None else f"{r['limit']:g}" for r in found["layers"])
        print(f"     noise at one layer at which half of {found['words']} words are lost, layer by layer: {row}")

    def speed(self):
        n = len(self.model.model.layers)
        for name, off in {
            "nothing": [],
            "a layer off, always": ["L5"],
            "a layer off from word 1000 on, so idle": ["L5@1000-"],
            "a layer off from word 64 on": ["L5@64-"],
            "noise at one layer": ["L5~0.1"],
            "noise at every layer": [f"L1-{n}~0.01"],
        }.items():
            events = []
            messages = [{"role": "user", "content": "Write a long story about a lighthouse."}]
            self.lab.run(messages, off, {"max_tokens": 128}, events.append, threading.Event())
            print(f"     {name}: {events[-1]['tokens'] / events[-1]['seconds']:.1f} tokens a second, prompt included")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--cpu", action="store_true")
    given = parser.parse_args()
    if given.cpu:
        mx.set_default_device(mx.cpu)
    start = time.perf_counter()
    proof = ProofOfTime(given.folder)
    proof.speed()
    proof.times()
    proof.noise()
    proof.limits()
    print(f"{time.perf_counter() - start:.0f} s, at most {mx.get_peak_memory() / 1e9:.1f} GB, {proof.failed} failed")
    sys.exit(1 if proof.failed else 0)


if __name__ == "__main__":
    main()
