"""Prove the core on a real model: python -m tools.prove <model folder> [--cpu]

The model is held once, so "the library" here is the same weights with nobody listening. Prints one line for each proof and ends with
an error if one fails. Weights are changed in memory only, and put back.
"""

import argparse
import sys
import threading
import time

import mlx.core as mx
import mlx.nn as nn

from openqwen.load import load
from openqwen.points import Points

TEXT = "A ship left the harbour at dawn with nine sailors, two goats and a clock that ran backwards. "
# Tokens of the prompt, tokens in one block. Qwen4's attention leaves words out only after 2,048 tokens: the first shape is for that.
SHAPES = [(2300, 512), (300, 300), (300, 64), (5, 5), (1, 1)]


class Proof:
    def __init__(self, folder):
        start = time.perf_counter()
        self.lab = load(folder)
        self.model = self.lab.language_model
        self.points = self.lab.points
        self.ids = self.lab.tokenizer.encode(TEXT * 150)
        self.failed = 0
        print(f"loaded in {time.perf_counter() - start:.1f} s, {mx.get_active_memory() / 1e9:.1f} GB")

    def scores(self, prompt=300, block=300, words=12, off=(), pairs=()):
        """The scores at every place of a prompt and of some words after it, which are read one by one with the cache.

        Of a long prompt only the scores after each block: all of them would need gigabytes.
        """
        self.model._position_ids = self.model._rope_deltas = None
        cache, out = self.model.make_cache(), []
        blocks = [self.ids[i : min(i + block, prompt)] for i in range(0, prompt, block)]
        blocks += [[i] for i in self.ids[prompt : prompt + words]]
        with self.points.listening(*self.lab.listeners(list(off)), *pairs):
            for ids in blocks:
                out.append(self.model(mx.array([ids]), cache=cache, logits_to_keep=1 if prompt > 300 else 0).logits)
                mx.eval(out[-1], [c.state for c in cache])
        return mx.concatenate(out, axis=1).astype(mx.float32)

    def tell(self, name, got, wanted, must_differ_from=None):
        same = bool(mx.array_equal(got, wanted))
        far = mx.abs(got - wanted).max().item()
        idle = must_differ_from is not None and bool(mx.array_equal(wanted, must_differ_from))
        good = same and not idle
        self.failed += not good
        note = "every bit the same" if same else f"DIFFERS, by up to {far:.3g}"
        print(f"{'ok  ' if good else 'FAIL'} {name}: {note}{', but the change does nothing' if idle else ''}")

    def nothing_off(self):
        for prompt, block in SHAPES:
            shape = f"prompt of {prompt} in blocks of {block}, then word by word"
            plain = self.scores(prompt, block)
            for name, listener in {
                "somebody reads every point": lambda name, value, about: None,
                "every value put back as a copy": lambda name, value, about: value + 0,
            }.items():
                self.tell(f"{name}, {shape}", self.scores(prompt, block, pairs=[(self.points.names, listener)]), plain)

    def against_weights(self):
        """Switches against weights set to zero by hand. A quantized projection is opened first: its columns share numbers."""
        layers = self.model.model.layers
        n = len(layers) // 2
        other = min(
            (i for i, layer in enumerate(layers, start=1) if layer.is_linear != layers[n - 1].is_linear),
            key=lambda i: abs(i - n),
        )
        cases = []
        for i in (n, other):
            layer = layers[i - 1]
            owner, name = (layer.linear_attn, "out_proj") if layer.is_linear else (layer.self_attn, "o_proj")
            width = self._open(owner, name).weight.shape[1] // self.points.parts[i]["heads"]
            cases.append((f"L{i}.attn.H2", [(owner[name], "weight", (..., slice(2 * width, 3 * width)))]))
            cases.append((f"L{i}.attn", [(owner[name], "weight", ...)]))
        mlp = layers[n - 1].mlp
        if "switch_mlp" in mlp:
            down = mlp.switch_mlp.down_proj
            parts = [part for part in ("scales", "biases") if part in down] or ["weight"]
            half = mlp.num_experts // 2
            cases.append((f"L{n}.E0-{half - 1}", [(down, part, slice(0, half)) for part in parts]))
            shared = self._open(mlp.shared_expert, "down_proj")
            cases.append((f"L{n}.S.N7-50", [(shared, "weight", (..., slice(7, 51)))]))
            whole = [(down, part, ...) for part in parts] + [(shared, "weight", ...)]
        else:
            dense = self._open(mlp, "down_proj")
            cases.append((f"L{n}.N7-50", [(dense, "weight", (..., slice(7, 51)))]))
            whole = [(dense, "weight", ...)]
        cases.append((f"L{n}.mlp", whole))
        owner, name = (
            (layers[n - 1].linear_attn, "out_proj") if layers[n - 1].is_linear else (layers[n - 1].self_attn, "o_proj")
        )
        if "ple" not in layers[n - 1]:
            cases.append((f"L{n}", [*whole, (owner[name], "weight", ...)]))
        for i, layer in enumerate(layers, start=1):
            if "ple" in layer:
                value = self._open(layer.ple, "value_proj")
                cases.append((f"L{i}.ple", [(value, "weight", ...)]))
        self.lab.points = self.points = Points(self.model)  # the opened projections are new modules
        normal = self.scores()
        for off, changes in cases:
            switched = self.scores(off=[off])
            kept = [(module, part, module[part]) for module, part, _ in changes]
            for module, part, where in changes:
                weight = module[part] + 0
                weight[where] = 0
                module[part] = weight
            wanted = self.scores()
            for module, part, weight in kept:
                module[part] = weight
            self.tell(f"{off} off, against zeroed weights", switched, wanted, must_differ_from=normal)
        self.tell("everything back on", self.scores(), normal)

    @staticmethod
    def _open(owner, name):
        """Put a plain projection with the same numbers in the place of a quantized one."""
        module = owner[name]
        if isinstance(module, nn.QuantizedLinear):
            weight = mx.dequantize(
                module.weight, module.scales, module.get("biases"), module.group_size, module.bits, mode=module.mode
            )
            plain = nn.Linear(1, 1, bias=False)
            plain.weight = weight
            owner[name] = plain.eval()
            mx.eval(weight)
        return owner[name]

    def speed(self):
        n = len(self.model.model.layers)
        experts = self.points.parts[1]["experts"]
        one = f"L1-{{}}.E0-{min(9, experts - 1)}.N3" if experts else "L1-{}.N3"
        for name, off in {
            "nothing off": [],
            "three layers touched": ["L3.attn", f"L{n // 2}.mlp", one.format(2)],
            "neurons off in every layer": [one.format(n)],
        }.items():
            events = []
            messages = [{"role": "user", "content": "Write a long story about a lighthouse."}]
            settings = {"max_tokens": 128}
            self.lab.run(messages, off, settings, events.append, threading.Event())
            print(f"     {name}: {events[-1]['tokens'] / events[-1]['seconds']:.1f} tokens a second, prompt included")

    def talk(self):
        n = len(self.model.model.layers)
        for off, push in [
            ([f"L{n // 2}.attn"], []),
            ([f"L{n // 4}-{n // 2}.mlp"], []),
            (
                [],
                [{"layer": n // 2, "from": "The weather is nice today.", "to": "Arr, the pirate captain drinks rum!"}],
            ),
        ]:
            said = {"normal": "", "changed": ""}

            def emit(event, said=said):
                if event["event"] == "token":
                    said[event["side"]] += event["text"]
                elif event["event"] == "parted":
                    print("     parted at", event["i"], event["said"])

            messages = [{"role": "user", "content": "Tell me about your day in two sentences."}]
            self.lab.compare(messages, off, {"max_tokens": 60, "push": push}, emit, threading.Event())
            print("    ", off or push, said)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--cpu", action="store_true")
    given = parser.parse_args()
    if given.cpu:
        mx.set_default_device(mx.cpu)
    start = time.perf_counter()
    proof = Proof(given.folder)
    proof.talk()
    proof.speed()
    proof.nothing_off()
    proof.against_weights()
    print(f"{time.perf_counter() - start:.0f} s, at most {mx.get_peak_memory() / 1e9:.1f} GB, {proof.failed} failed")
    sys.exit(1 if proof.failed else 0)


if __name__ == "__main__":
    main()
