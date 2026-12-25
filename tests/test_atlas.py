"""The map of the experts: against separate counts, on planted experts, and on a small model with random weights."""

import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from openqwen import atlas, calls
from openqwen.inside import Inside, as_message
from openqwen.points import Points
from openqwen.switches import Switches
from tests import tiny
from tests.words import Words

FEWER = [t for t in atlas.TEXTS if t.kind in ("code", "prose")]


def inside(model):
    points = Points(model)
    return Inside(model, points, Words(), lambda off: Switches(off, points).pairs)


def plant(folder, seed=0, count=64, layers=3, chosen=4):
    """A map drawn by lot, in which 5 is called for code, 6 for digits, 7 only on the texts that choose, and 9 never."""
    luck = np.random.default_rng(seed)
    for text in atlas.TEXTS:
        words = [w + " " for w in text.body.split()]
        experts = np.zeros((len(words), layers, chosen), int)
        for i, word in enumerate(words):
            for n in range(layers):
                wanted = [5] * (text.kind == "code") + [6] * any(c.isdigit() for c in word)
                wanted += [7] * (text.kind == "code" and not text.tells)
                rest = luck.permutation(np.arange(10, count))
                experts[i, n] = [*wanted, *rest][:chosen]
        weights = np.tile(np.linspace(0.4, 0.1, chosen), (len(words), layers, 1))
        atlas.keep(folder, text, words, [2, 3, 5][:layers], count, experts, weights)
    return atlas.Map(folder)


class Texts(unittest.TestCase):
    def test_nine_subjects_in_ten_ways(self):
        self.assertEqual(len(atlas.TEXTS), 90)
        self.assertEqual(len({(t.kind, t.subject) for t in atlas.TEXTS}), 90)
        self.assertEqual({t.kind for t in atlas.TEXTS}, set(atlas.KINDS))
        self.assertEqual(sum(t.tells for t in atlas.TEXTS), 30)
        self.assertTrue(all(len(t.body) > 60 for t in atlas.TEXTS))

    def test_first_words(self):
        words = ["“", "He", " came", ".", " \n", "Who", "?", " I", " 3", "!", "7", " x"]
        self.assertEqual(np.flatnonzero(atlas.starts(words)).tolist(), [1, 5, 7, 11])


class Planted(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.map = plant(cls.temp.name)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def experts(self, key, which="members"):
        members = self.map.groups[key]["members"]
        return {self.map.address(i) for i in members if which == "members" or self.map.groups[key]["holds"][i]}

    def test_the_planted_ones_are_found_and_nothing_else(self):
        layers = [2, 3, 5]
        self.assertEqual(self.experts("code"), {f"L{n}.E{e}" for n in layers for e in (5, 7)})
        self.assertLess(self.map.groups["numbers"]["by_chance"], 2)
        self.assertEqual(self.experts("code", "holds"), {f"L{n}.E5" for n in layers})
        self.assertEqual(self.experts("numbers"), {f"L{n}.E6" for n in layers})
        for key in ("french", "verse", "english", "first"):
            self.assertEqual(self.experts(key), set(), key)
        self.assertTrue({f"L{n}.E9" for n in layers} <= self.experts("quiet"))
        self.assertLess(self.map.groups["code"]["by_chance"], 2)
        self.assertLess(self.map.groups["code"]["holds_by_chance"], 0.2)

    def test_a_face_counts_what_is_there(self):
        face = self.map.face("L3.E5")
        code = [t for t in atlas.TEXTS if t.kind == "code"]
        self.assertEqual(face["calls"], sum(len(t.body.split()) for t in code))
        self.assertEqual([k["calls"] for k in face["kinds"] if k["kind"] != "code"], [0] * 9)
        self.assertEqual(len(face["strongest"]), 8)
        self.assertEqual(face["groups"][0]["words"], sum(len(t.body.split()) for t in code if t.tells))
        self.assertTrue(self.map.face("L3.E9")["few"])
        for wrong in ("L1.E5", "L3.E64", "L3"):
            with self.assertRaises(atlas.AtlasError):
                self.map.face(wrong)

    def test_the_overview_is_json_and_adds_up(self):
        seen = json.loads(json.dumps(self.map.overview()))
        self.assertEqual(sum(seen["calls"]), seen["words"] * 3 * 4)
        self.assertEqual([g["key"] for g in seen["groups"]], list(atlas.GROUPS))

    def test_the_lot_draws_others_with_as_many_calls(self):
        members = set(self.map.groups["code"]["members"].tolist())
        for how in ("busy", "alike", "any"):
            drawn, _, _ = self.map.drawn("code", how, 1)
            self.assertEqual(len(set(drawn)), len(members))
            self.assertFalse(members & set(drawn))
            self.assertEqual(sorted(i // 64 for i in drawn), sorted(i // 64 for i in members))

    def test_the_proof_tells_a_real_group_from_a_dull_one_and_goes_on_after_a_stop(self):
        asked = []

        def loss(harm):
            def one(text, off):
                asked.append(text)
                hit = "L2.E5" in off or "L2.E5.route" in off
                return np.full(9, 2.0 + harm * (hit and text.kind == "code") + 0.01 * len(off))

            return one

        stop = threading.Event()

        def stop_soon(event):
            if event["read"] == 45:
                stop.set()

        self.assertIsNone(self.map.weigh("code", loss(1.0), stop_soon, stop))
        self.assertEqual(len(asked), 45)
        result = self.map.weigh("code", loss(1.0), lambda e: None, None)
        self.assertEqual(len(asked), 45 + 270 - 30)  # the set that was done is not measured again
        self.assertAlmostEqual(result["own"]["off"], 1.06, places=3)
        self.assertAlmostEqual(result["rest"]["off"], 0.06, places=3)
        self.assertIn("The group is real", result["verdict"])
        self.assertEqual(self.map.weighed("code"), json.loads(json.dumps(result)))
        with tempfile.TemporaryDirectory() as folder:
            dull = plant(folder).weigh("code", loss(0.0), lambda e: None, None)
            self.assertIn("no more here than others", dull["verdict"])
            with self.assertRaises(atlas.AtlasError):
                atlas.Map(folder).weigh("french", loss(0), lambda e: None, None)

    def test_the_proof_speaks_of_the_mean_chance(self):
        """Half of the words stay as they were and half become nearly impossible: the chance halves, whatever the surprise does."""

        def loss(text, off):
            hit = "L2.E5" in off or "L2.E5.route" in off
            return np.where(np.arange(10) % 2, 0.0, 12.0 if hit and text.kind == "code" else 0.0) + np.log(2)

        with tempfile.TemporaryDirectory() as folder:
            result = plant(folder).weigh("code", loss, lambda e: None, None)
            self.assertAlmostEqual(np.exp(-result["own"]["off"]), 0.0025, places=4)
            self.assertEqual((result["own"]["chance"]["normal"], result["own"]["chance"]["off"]), (0.5, 0.25))
            self.assertIn("a chance of 50% on average, and 25% without", result["verdict"])
            path = Path(folder) / "proof-code.json"
            for row in (*result["rows"], result["own"], result["rest"]):  # as proofs were kept before
                row.pop("chance", None)
            path.write_text(json.dumps({**result, "verdict": "0.00 times the chance"}))
            self.assertIn("25% without", atlas.Map(folder).weighed("code")["verdict"])
            next((Path(folder) / "loss").glob("*.npz")).unlink()
            self.assertIsNone(atlas.Map(folder).weighed("code"))

    def test_without_all_texts_there_is_no_map(self):
        with tempfile.TemporaryDirectory() as folder, self.assertRaisesRegex(atlas.AtlasError, "90 of 90"):
            atlas.Map(folder)


class OnAModel(unittest.TestCase):
    def test_the_kept_calls_are_the_routers_own(self):
        for name, model in (("streams", tiny.qwen4()), ("one stream", tiny.qwen35_experts())):
            with self.subTest(name), tempfile.TemporaryDirectory() as folder:
                look = inside(model)
                names, text = calls.spots(look.points), FEWER[0]
                calls.read(look, folder, names, text)
                with np.load(Path(folder) / f"{text.key}.npz") as kept:
                    kept = {n: kept[n] for n in kept.files}
                seen = {}
                message = as_message(look, text.body)
                look.forward(message.tokens, (calls.spots(look.points, "experts"), lambda n, v, a: seen.update({n: a})))
                at = message.kinds.index("word")
                for i, layer in enumerate(kept["layers"]):
                    about = seen[f"L{layer}.experts"]
                    np.testing.assert_array_equal(kept["experts"][0, i], np.array(about["experts"])[0, at])
                    np.testing.assert_allclose(kept["weights"][0, i], np.array(about["scores"])[0, at], atol=1e-3)

    def test_a_stopped_run_goes_on(self):
        look, stop, seen = inside(tiny.qwen4()), threading.Event(), []

        def emit(event):
            seen.append(event)
            if len(seen) == 3:
                stop.set()

        with tempfile.TemporaryDirectory() as folder:
            calls.make(look, folder, emit, stop)
            self.assertEqual(seen[-1], {"event": "end", "reason": "stopped", "read": 3, "of": 90})
            seen.clear()
            calls.make(look, folder, seen.append, None)
            self.assertEqual((seen[0]["read"], len(seen), seen[-1]["reason"]), (4, 88, "stop"))
            found = atlas.Map(folder)
            self.assertEqual((found.layers, found.count, found.chosen), ([1, 2, 3, 4, 5], 6, 3))
            events = []
            with patch.object(atlas, "TIMES", 1.05), patch.object(atlas, "SURE", 0):
                groups = atlas.Map(folder).groups
                key = min(groups, key=lambda k: len(groups[k]["members"]) or 99)
                self.assertTrue(len(groups[key]["members"]))
                calls.weigh(look, folder, key, events.append, None)
            self.assertEqual(events[-2]["result"]["own"]["worse_in"] <= 30, True)
            self.assertEqual(events[-1]["reason"], "stop")

    def test_a_dense_model_says_that_it_has_no_experts(self):
        with self.assertRaisesRegex(atlas.AtlasError, "no experts"):
            calls.make(inside(tiny.qwen35()), "/nowhere", print, None)

    def test_a_hair_is_not_told_as_a_difference(self):
        for off, first in ((0.517, "no more and no less"), (0.54, "easier to do without"), (0.45, "missed more")):
            own = {
                "name": "any text",
                "words": 2006,
                "chance": {"normal": 0.517, "off": off, "any": [0.513, 0.514, 0.515]},
            }
            self.assertIn(first, atlas.verdict(510, own, None).split(". ")[0])

    def test_the_loss_is_the_models_own(self):
        look = inside(tiny.qwen4())
        seen = {}

        class Stub:
            def __init__(self, folder):
                pass

            def weigh(self, key, loss, emit, stop):
                seen["loss"] = loss(FEWER[0], ["L2.E1"])

        library, atlas.Map = atlas.Map, Stub
        try:
            calls.weigh(look, "", "code", lambda e: None, None)
        finally:
            atlas.Map = library
        tokens, begin = calls.as_answer(look, FEWER[0].body)
        self.assertEqual(tokens[begin:], look.encode(FEWER[0].body))
        logits = look.forward(tokens, off=["L2.E1"], logits=True).astype(mx.float32)
        logs = np.array(logits - mx.logsumexp(logits, axis=-1, keepdims=True))
        by_hand = [-logs[i, tokens[i + 1]] for i in range(begin, len(tokens) - 1)]
        np.testing.assert_allclose(seen["loss"], by_hand, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
