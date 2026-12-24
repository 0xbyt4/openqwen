"""The same proofs on a real small model with one stream and dense feed-forward parts. Set OPENQWEN_SMALL to its folder."""

import os
import threading
import unittest

import mlx.core as mx

import tests.tiny as tiny
from openqwen.load import load

FOLDER = os.environ.get("OPENQWEN_SMALL")
ASK = [{"role": "user", "content": "Count from one to ten."}]


@unittest.skipUnless(FOLDER, "OPENQWEN_SMALL is not set")
class SmallModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pathlib import Path

        from mlx_vlm.utils import load_model

        cls.lab = load(FOLDER)
        cls.library = load_model(Path(FOLDER), lazy=True).language_model  # untouched by openqwen
        cls.ids = cls.lab.tokenizer.encode(
            "Three ducks cross the road, and the first one says to the others: hurry up, a lorry!"
        )

    @classmethod
    def tearDownClass(cls):
        del cls.lab, cls.library

    def scores(self, model, prompt=12):
        model._position_ids = model._rope_deltas = None
        cache, out = model.make_cache(), []
        for block in [self.ids[:prompt], *[[i] for i in self.ids[prompt:]]]:
            out.append(model(mx.array([block]), cache=cache).logits)
            mx.eval(out)
        return mx.concatenate(out, axis=1)

    def switched(self, *off):
        with self.lab.points.listening(*self.lab.listeners(list(off))):
            return self.scores(self.lab.language_model)

    def test_with_nothing_off_no_bit_differs(self):
        wanted = self.scores(self.library)
        self.assertTrue(tiny.same(self.scores(self.lab.language_model), wanted))
        self.assertTrue(tiny.same(self.switched(), wanted))
        with self.lab.points.listening((self.lab.points.names, lambda name, value, about: value + 0)):
            self.assertTrue(tiny.same(self.scores(self.lab.language_model), wanted))

    def test_switches_against_zeroed_weights(self):
        layers = self.library.model.layers
        cases = {
            "L6.N100-2000": [(layers[5].mlp.down_proj, (..., slice(100, 2001)))],
            "L8.attn.H3": [(layers[7].self_attn.o_proj, (..., slice(3 * 256, 4 * 256)))],
            "L9.attn.H15": [(layers[8].linear_attn.out_proj, (..., slice(15 * 128, 16 * 128)))],
            "L4": [(layers[3].self_attn.o_proj, ...), (layers[3].mlp.down_proj, ...)],
        }
        normal = self.scores(self.library)
        for off, changes in cases.items():
            with self.subTest(off):
                kept = [module.weight for module, _ in changes]
                for module, where in changes:
                    weight = module.weight + 0
                    weight[where] = 0
                    module.weight = weight
                wanted = self.scores(self.library)
                for (module, _), weight in zip(changes, kept):
                    module.weight = weight
                self.assertFalse(tiny.same(wanted, normal))
                self.assertTrue(tiny.same(self.switched(off), wanted))

    def test_it_counts_to_ten_and_without_one_attention_it_only_says_that_it_can(self):
        said = {"normal": "", "changed": ""}

        def emit(event):
            if event["event"] == "token":
                said[event["side"]] += event["text"]

        self.lab.compare(ASK, ["L12.attn"], {"max_tokens": 40}, emit, threading.Event())
        self.assertEqual(said["normal"], "1, 2, 3, 4, 5, 6, 7, 8, 9, 10")
        self.assertEqual(said["changed"], "I can count to ten!")


if __name__ == "__main__":
    unittest.main()
