"""Reading and switching together, through `Lab` only, on a real small model. Set OPENQWEN_SMALL to its folder."""

import json
import os
import threading
import unittest

from tests import tiny  # noqa: F401  it chooses the CPU

import mlx.core as mx

from openqwen.address import AddressError
from openqwen.load import load
from openqwen.neurons import FindError

FOLDER = os.environ.get("OPENQWEN_SMALL")
ASK = [{"role": "user", "content": "What is the capital of France?"}]
FEVER = "The patient has a fever and a cough, so the doctor gave him an antibiotic."


@unittest.skipUnless(FOLDER, "OPENQWEN_SMALL is not set")
class ThroughTheLab(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mx.set_cache_limit(200 << 20)
        cls.lab = load(FOLDER)

    @classmethod
    def tearDownClass(cls):
        del cls.lab

    def answer(self, off=()):
        """The ids of the prompt, and the events of the words."""
        events = []
        self.lab.run(ASK, list(off), {"max_tokens": 12}, events.append, threading.Event())
        self.assertEqual(events[-1]["event"], "end", events[-1])
        return events[0]["ids"], [e for e in events if e["event"] == "token"]

    def test_a_look_at_every_word_of_an_answer(self):
        for off in ([], ["L12.attn"], ["L5-7.mlp*0.5", "L20.N3=2"]):
            with self.subTest(off):
                prompt, words = self.answer(off)
                ids = prompt + [w["id"] for w in words]
                for i, word in enumerate(words):
                    seen = self.lab.look(ids, len(prompt) + i, off)
                    json.dumps(seen)
                    last = seen["layers"][-1]
                    self.assertEqual(len(seen["layers"]), 24)
                    self.assertAlmostEqual(last["p_of_token"], word["p"], delta=0.15)  # 16 bits: see docs/DESIGN.md
                    if word["p"] > 0.6:
                        self.assertEqual(last["rank_of_token"], 0)

    def test_looking_does_not_change_the_talk(self):
        before = self.answer()
        self.lab.find("text", text=FEVER, off=["L3.attn"], limit=5)
        self.lab.neuron("L4.N1156")
        self.lab.look(before[0], len(before[0]), ["L2"])
        self.assertEqual(self.answer(), before)

    def test_a_found_neuron_can_be_switched_off(self):
        found = self.lab.find("text", text=FEVER, off=[], limit=5)
        json.dumps(found)
        address = found["neurons"][0]["address"]
        self.assertEqual(self.lab.check([address]), [address])
        gone = self.lab.find("text", text=FEVER, off=[address], limit=60)
        self.assertNotIn(address, [row["address"] for row in gone["neurons"]])

    def test_the_searches_that_the_page_sends(self):
        for kind, rest in [
            ("difference", {"text": FEVER, "other": "The baker has bread and a cake, so the child gave him a coin."}),
            ("words", {"words": ["water"]}),
        ]:
            found = self.lab.find(kind, off=["L1.attn.H0-3"], limit=60, **rest)
            json.dumps(found)
            self.assertTrue(found["neurons"])
        told = self.lab.neuron(found["neurons"][0]["address"])
        json.dumps(told)
        self.assertIn("water", " ".join(w for w, _ in told["up"] + told["down"]).lower())

    def test_the_tree_fits_the_switches(self):
        tree = self.lab.anatomy()
        self.assertEqual(tree["neurons_total"], 24 * 3584)
        every = [f"L{x['n']}.norm.{name}" for x in tree["layers"] for name in x["norms"]]
        every += [f"norm.{name}" for name in tree["norms"]]
        every += [f"L{x['n']}.attn.H{x['heads'] - 1}" for x in tree["layers"]]
        every += [f"L{x['n']}.N{x['neurons'] - 1}" for x in tree["layers"]]
        self.assertEqual(self.lab.check(every), every)

    def test_mistakes_are_sentences(self):
        with self.assertRaises(FindError):
            self.lab.find("text", text="", off=[])
        with self.assertRaises(AddressError):
            self.lab.neuron("L99.N1")
        with self.assertRaises(ValueError):
            self.lab.look([5, 6], 0, [])


if __name__ == "__main__":
    unittest.main()
