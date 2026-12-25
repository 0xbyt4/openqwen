"""The reading part on small models with random weights: every number against a separate calculation."""

import json
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
import numpy as np

from openqwen import anatomy, lens, neurons, pushes, scan
from openqwen.address import AddressError
from openqwen.inside import WORD, Inside, ReadError, as_message
from openqwen.points import Points
from openqwen.switches import Switches
from openqwen.weigh import silence
from tests import tiny
from tests.words import Words
from tools.prove_look import fire_by_hand, states_before_mlp

TEXT = "Rain fell on the old town, and nobody went out before noon."


def inside(model):
    points = Points(model)
    return Inside(model, points, Words(), lambda off: Switches(off, points).pairs)


def in_float32(model):
    model.set_dtype(mx.float32)
    return model


def models(change=in_float32):
    yield "dense", change(tiny.qwen35())
    yield "experts", change(tiny.qwen35_experts())
    yield "streams", change(tiny.qwen4())


def as_built(model):
    return model


class Tree(unittest.TestCase):
    def test_counts_and_names_are_the_models_own(self):
        for name, model in models():
            with self.subTest(name):
                points = Points(model)
                tree = anatomy.anatomy(points)
                self.assertEqual(tree["neurons_total"], neurons.total(inside(model)))
                for layer in tree["layers"]:
                    for norm in layer["norms"]:
                        self.assertIn(f"L{layer['n']}.norm.{norm}", points.names)

    def test_the_folder_alone_gives_the_same_tree(self):
        model = tiny.qwen4()
        with tempfile.TemporaryDirectory() as folder:
            text = dict(tiny.QWEN4, ple_storage={"manifest": "not-there.json"})
            config = {"model_type": "qwen4_moe", "text_config": text, "tie_word_embeddings": False}
            (Path(folder) / "config.json").write_text(json.dumps(config))
            tree = anatomy.read(folder)
        self.assertEqual(tree["layers"], anatomy.anatomy(Points(model))["layers"])


class Lens(unittest.TestCase):
    def test_the_last_layer_says_what_the_model_says(self):
        for change in (in_float32, as_built):
            for name, model in models(change):
                with self.subTest(name, change=change.__name__):
                    ins = inside(model)
                    kept = []
                    last = f"L{ins.layers}.out"
                    logits = ins.forward(tiny.TOKENS, (last, lambda n, v, a: kept.append(v)), logits=True)
                    self.assertTrue(tiny.same(ins.readout.logits(kept[0])[0], logits))

    def test_a_layer_that_is_off_added_nothing(self):
        for name, model in models():
            with self.subTest(name):
                rows = lens.look(inside(model), tiny.TOKENS, 9, ["L2"])["layers"]
                self.assertEqual((rows[1]["attn"], rows[1]["mlp"]), (0.0, 0.0))
                self.assertGreater(min(rows[2]["attn"], rows[2]["mlp"]), 0)

    def test_numbers_that_grow_too_large_are_told(self):
        off = ["L1-4*1000000"] * 7
        ins = inside(tiny.qwen4())
        for read in (
            lambda: lens.look(ins, tiny.TOKENS, 9, off),
            lambda: neurons.find(ins, "text", off=off, text=TEXT),
        ):
            with self.assertRaisesRegex(ReadError, "too large"):
                read()

    def test_look_and_decisions_agree_with_the_scores(self):
        for name, model in models():
            with self.subTest(name):
                ins = inside(model)
                place = 9
                chances = np.array(mx.softmax(ins.forward(tiny.TOKENS, logits=True)[place - 1]))
                said = tiny.TOKENS[place]
                seen = lens.look(ins, tiny.TOKENS, place)
                end = seen["layers"][-1]
                self.assertAlmostEqual(end["p_of_token"], float(chances[said]), places=5)
                self.assertEqual(end["rank_of_token"], int((chances > chances[said]).sum()))
                self.assertAlmostEqual(end["top"][0][1], float(chances.max()), places=5)
                word = lens.decisions(ins, tiny.TOKENS, place)["words"][0]
                self.assertEqual((word["i"], word["decided"]), (place, seen["decided"]))
                self.assertAlmostEqual(word["p"], end["p_of_token"], places=5)

    def test_a_part_that_is_off_adds_nothing(self):
        ins = inside(in_float32(tiny.qwen4()))
        rows = lens.look(ins, tiny.TOKENS, 9, ["L2.attn", "L4.mlp"])["layers"]
        self.assertEqual((rows[1]["attn"], rows[3]["mlp"]), (0, 0))
        self.assertGreater(rows[1]["mlp"], 0)

    def test_the_place_must_exist(self):
        ins = inside(tiny.qwen35())
        self.assertIsNone(lens.look(ins, tiny.TOKENS, len(tiny.TOKENS))["token"])
        for place in (0, len(tiny.TOKENS) + 1):
            with self.assertRaises(ValueError):
                lens.look(ins, tiny.TOKENS, place)


class Values(unittest.TestCase):
    def test_a_reported_value_is_the_neurons_value(self):
        for name, model in models():
            with self.subTest(name):
                ins = inside(model)
                text = as_message(ins, TEXT)
                states = states_before_mlp(ins, text.tokens)
                found = neurons.find(ins, "text", text=TEXT, limit=40)["neurons"]
                self.assertEqual(len(found), 40)
                for row in found:
                    group, n = neurons.one_neuron(ins, row["address"])
                    by_hand = fire_by_hand(model, group, states[group.layer])[row["where"], n]
                    self.assertAlmostEqual(row["value"], float(by_hand), delta=2e-4 * max(1, abs(by_hand)))
                    self.assertEqual(text.kinds[row["where"]], WORD)

    def test_a_scan_keeps_sums_and_peaks(self):
        ins = inside(in_float32(tiny.qwen4()))
        text = as_message(ins, TEXT)
        own = scan.Scan(ins, text)
        words = text.places()
        group = next(g for g, d in own.deeds.items() if g.kind == "E" and d.ran > 2)
        kept = {}
        ins.forward(text.tokens, (f"L{group.layer}.experts", lambda n, v, a: kept.update(a, value=v)))
        table = np.zeros((len(text.tokens), 64))
        for t in range(len(text.tokens)):
            for k in range(3):
                if int(kept["experts"][0, t, k]) == group.expert:
                    size = np.linalg.norm(np.array(scan.columns(ins, group)), axis=0)
                    table[t] = np.array(kept["value"][0, t, k]) * float(kept["scores"][0, t, k]) * size
        deeds = own.deeds[group]
        np.testing.assert_allclose(deeds.total, table[words].sum(axis=0), atol=1e-4)
        np.testing.assert_allclose(deeds.square, np.square(table[words]).sum(axis=0), rtol=1e-3)
        np.testing.assert_allclose(deeds.peak, np.abs(table[words]).max(axis=0), rtol=1e-3)

    def test_trace_and_find_say_the_same(self):
        ins = inside(in_float32(tiny.qwen4()))
        for row in neurons.find(ins, "text", text=TEXT, limit=5)["neurons"]:
            words = neurons.trace(ins, row["address"], text=TEXT)["words"]
            self.assertAlmostEqual(words[row["where"]]["value"], row["value"], places=5)

    def test_only_words_that_were_asked_for(self):
        ins = inside(in_float32(tiny.qwen35()))
        found = neurons.find(ins, "text", tokens=tiny.TOKENS, at=[7], limit=10)["neurons"]
        self.assertEqual({row["where"] for row in found}, {7})


class Pushes(unittest.TestCase):
    def test_the_slope_gives_back_the_last_step(self):
        """The last step is the state times its own slope, summed over the streams. That holds exactly."""
        for name, model in models():
            with self.subTest(name):
                ins = inside(model)
                kept = []
                end = ins.forward(tiny.TOKENS, (f"L{ins.layers}.out", lambda n, v, a: kept.append(v)))
                streams = kept[0][0].reshape(len(tiny.TOKENS), ins.readout.streams, -1)
                again = (ins.readout.pull(kept[0][0]) * streams).sum(axis=1)
                np.testing.assert_allclose(np.array(again), np.array(end), atol=1e-4)

    def test_the_nearest_neurons_are_the_nearest(self):
        for name, model in [*models(), ("4 bits", tiny.qwen4(bits=4))]:
            with self.subTest(name):
                ins = inside(model)
                target = pushes.word_target(ins, [5, 17])
                rows = []
                for n in range(1, ins.layers + 1):
                    for group in scan.groups_of(ins, n):
                        ways = np.array(pushes.slopes(ins)[n - 1][:, None] * scan.columns(ins, group))
                        cosine = (
                            np.array(target) @ ways / np.linalg.norm(ways, axis=0) / np.linalg.norm(np.array(target))
                        )
                        rows += [(group.address(i), c) for i, c in enumerate(cosine)]
                best = sorted(rows, key=lambda r: -abs(r[1]))[:20]
                found = pushes.closest(ins, target, 20)
                every = dict(rows)
                np.testing.assert_allclose(
                    [every[g.address(n)] for g, n, _ in found], [c for *_, c in found], atol=1e-4
                )
                np.testing.assert_allclose([abs(c) for *_, c in found], [abs(c) for _, c in best], atol=1e-4)

    def test_words_of_a_neuron(self):
        ins = inside(in_float32(tiny.qwen4()))
        told = neurons.describe(ins, "L3.E2.N7")
        group, n = neurons.one_neuron(ins, "L3.E2.N7")
        head = np.array(ins.model.lm_head.weight)
        row = head @ np.array(pushes.direction(ins, group, n))
        row = (row - row.mean()) / row.std()
        self.assertAlmostEqual(told["up"][0][1], float(row.max()), places=1)
        self.assertEqual(told["up"][0][0], ins.word(row.argmax()))
        self.assertEqual(told["down"][0][0], ins.word(row.argmin()))

    def test_every_search_answers(self):
        for name, model in models():
            with self.subTest(name):
                ins = inside(model)
                one = "L2.N3" if name == "dense" else "L2.E1.N3"
                for kind, rest in [
                    ("difference", {"text": TEXT, "other": "He asked for bread and cheese at the counter."}),
                    ("words", {"words": ["rain"]}),
                    ("like", {"address": one}),
                    ("single", {"layer": 2} if name == "dense" else {"layer": 2, "experts": [0, 1]}),
                ]:
                    found = neurons.find(ins, kind, limit=5, **rest)
                    json.dumps(found)
                    self.assertTrue(found["neurons"], kind)
                    for row in found["neurons"]:
                        neurons.one_neuron(ins, row["address"])


class Weight(unittest.TestCase):
    def test_trust_is_full_after_the_last_layer_of_one_stream(self):
        for name, model in models():
            with self.subTest(name):
                told = neurons.trust(inside(model))
                self.assertEqual(len(told), model.args.num_hidden_layers)
                self.assertTrue(all(-1 <= v <= 1 for v in told.values()))
                if name != "streams":
                    self.assertGreater(told[max(told)], 0.95)

    def test_silence_is_the_switch(self):
        for name, model in models(as_built):
            with self.subTest(name):
                ins = inside(model)
                for address in ["L2.N3"] if name == "dense" else ["L2.E1.N3", "L2.S.N3"]:
                    group, n = neurons.one_neuron(ins, address)
                    mine = ins.forward(tiny.TOKENS, silence(group, n), logits=True)
                    theirs = ins.forward(tiny.TOKENS, off=[address], logits=True)
                    self.assertTrue(tiny.same(mine, theirs))
                    self.assertFalse(tiny.same(mine, ins.forward(tiny.TOKENS, logits=True)))

    def test_the_change_is_the_divergence(self):
        ins = inside(in_float32(tiny.qwen4()))
        found = neurons.find(ins, "text", text=TEXT, limit=1)["neurons"][0]["address"]
        told = neurons.weigh(ins, found, text=TEXT)
        text = as_message(ins, TEXT)
        start = text.places()[0]
        a, b = (
            np.array(mx.softmax(ins.forward(text.tokens, off=off, logits=True)[start:], axis=-1), np.float64)
            for off in ([], [found])
        )
        moved = (a * np.log(a / b)).sum(axis=-1)
        self.assertAlmostEqual(told["change"], moved.mean(), delta=0.02 * moved.mean() + 1e-6)
        self.assertEqual(told["where"]["i"], start + int(moved.argmax()))
        self.assertEqual(told["beats"], sum(told["change"] > r["change"] for r in told["rivals"]))

    def test_an_expert_that_was_not_called_changes_nothing(self):
        ins = inside(in_float32(tiny.qwen4()))
        ran = scan.Scan(ins, as_message(ins, "rain")).deeds
        quiet = next(g for g in scan.groups_of(ins, 2) if g not in ran)
        told = neurons.weigh(ins, quiet.address(0), text="rain")
        self.assertEqual((told["change"], told["rivals"]), (0.0, []))
        self.assertIn("did not run", told["note"])

    def test_a_look_leaves_the_models_memory_of_places_alone(self):
        ins = inside(tiny.qwen35())
        ins.model._rope_deltas = marker = mx.array([[3]])
        neurons.find(ins, "text", text=TEXT)
        self.assertIs(ins.model._rope_deltas, marker)


class Callers(unittest.TestCase):
    def test_shares_are_counts_of_calls(self):
        ins = inside(in_float32(tiny.qwen4()))
        texts = {"one": TEXT, "two": "He asked for bread and cheese at the counter."}
        told = neurons.callers(ins, texts)
        for name, experts in told["texts"].items():
            for expert in experts:
                layer, number = (int(x) for x in expert["address"][1:].split(".E"))
                text = as_message(ins, texts[name])
                kept = []
                ins.forward(text.tokens, (f"L{layer}.experts", lambda n, v, a: kept.append(a["experts"])))
                calls = [number in kept[0][0, t].tolist() for t in text.places()]
                self.assertAlmostEqual(expert["share"][name], np.mean(calls), places=3)
                self.assertGreater(expert["share"][name], max(v for k, v in expert["share"].items() if k != name))

    def test_a_dense_model_has_none(self):
        with self.assertRaises(neurons.FindError):
            neurons.callers(inside(tiny.qwen35()), {"a": "rain", "b": "sun"})


class Errors(unittest.TestCase):
    def test_sentences_for_the_person(self):
        ins = inside(tiny.qwen35())
        for kind, rest in [
            ("text", {"text": " "}),
            ("text", {"text": "..."}),
            ("words", {"words": []}),
            ("single", {"layer": 99}),
            ("smell", {}),
        ]:
            with self.assertRaises(neurons.FindError):
                neurons.find(ins, kind, **rest)
        for address in ("L2", "L2.N0-5", "L2.N5000", "L2.E1.N3"):
            with self.assertRaises(AddressError):
                neurons.describe(ins, address)


if __name__ == "__main__":
    unittest.main()
