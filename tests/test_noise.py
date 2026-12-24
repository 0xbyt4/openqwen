"""Drunk: the size of the noise, its seed, and that it does not depend on how the text was read."""

import unittest
from unittest import mock

import mlx.core as mx
import numpy as np

import tests.tiny as tiny
from openqwen import lens, noise, run, sober, talk
from openqwen.switches import Switches
from openqwen.when import Clock
from tests import test_run
from tests.test_run import PROMPT
from tests.test_when import scores


def measured(lab, point, off, ids=tiny.TOKENS, blocks=None):
    """The value at a point before and after the noise. Whatever comes earlier in the model is the same in both."""
    model, points = lab.language_model, lab.points
    model._position_ids = model._rope_deltas = None
    clock = Clock(lab, prompt=ids)
    pairs = Switches(off, points, clock).pairs
    before, after = [], []
    cache = model.make_cache()
    first, last = [(point, lambda n, v, a, keep=keep: keep.append(v)) for keep in (before, after)]
    with points.listening(first, *clock.pairs(pairs), last):
        for i in range(0, len(ids), blocks or len(ids)):
            mx.eval(model(mx.array([ids[i : i + (blocks or len(ids))]]), cache=cache).logits, before, after)
    return [np.array(mx.concatenate(v, axis=1).astype(mx.float32))[0] for v in (before, after)]


def rms(x):
    return np.sqrt((x.astype(np.float64) ** 2).mean(axis=-1))


class NoiseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_run.RunTest.setUpClass()
        cls.lab_of = test_run.RunTest.lab_of
        cls.lab = cls.lab_of(tiny.qwen4())
        cls.dense = cls.lab_of(tiny.qwen35())

    def test_the_size_is_the_same_at_every_layer_in_both_families(self):
        """Relative to the state on that word, and in Qwen4 to each stream by itself."""
        for lab, streams in ((self.lab, 4), (self.dense, 1)):
            for n in range(1, len(lab.points.parts) + 1):
                for part, many in ((".out", streams), (".attn.out", 1), (".mlp.out", 1)):
                    point = f"L{n}{part}"
                    before, after = measured(lab, point, [f"L{n}{part.removesuffix('.out')}~0.5"])
                    before, after = (v.reshape(len(tiny.TOKENS), many, -1) for v in (before, after))
                    sizes = rms(after - before) / rms(before)
                    self.assertAlmostEqual(sizes.mean(), 0.5, delta=0.03, msg=point)  # 64 numbers a word, 24 words
                    self.assertLess(np.abs(sizes - 0.5).max(), 0.25)

    def test_every_stream_gets_a_draw_of_its_own(self):
        before, after = (v.reshape(24, 4, 64) for v in measured(self.lab, "L4.out", ["L4~1"]))
        drawn = ((after - before) / rms(before)[..., None]).transpose(1, 0, 2).reshape(4, -1)
        self.assertLess(np.abs(np.corrcoef(drawn) - np.eye(4)).max(), 0.1)

    def test_neurons_heads_and_experts_are_measured_by_their_own_size(self):
        before, after = measured(self.lab, "L4.shared", ["L4.S.N10-19~0.5"])
        self.assertTrue(np.array_equal(np.delete(before, range(10, 20), 1), np.delete(after, range(10, 20), 1)))
        ratio = (after - before)[:, 10:20] / before[:, 10:20]
        self.assertAlmostEqual(ratio.std(), 0.5, delta=0.08)
        before, after = measured(self.lab, "L4.attn.heads", ["L4.attn.H2~0.5"])
        self.assertTrue(np.array_equal(before[:, [0, 1, 3]], after[:, [0, 1, 3]]))
        self.assertAlmostEqual((rms(after - before) / rms(before))[:, 2].mean(), 0.5, delta=0.08)
        before, after = measured(self.lab, "L4.experts", ["L4.E0-5~0.5"])
        self.assertAlmostEqual((rms(after - before) / rms(before)).mean(), 0.5, delta=0.05)
        before, after = measured(self.lab, "L4.route", ["L4.E0-5.route~0.5"])
        self.assertAlmostEqual((rms(after - before) / before.std(axis=-1)).mean(), 0.5, delta=0.08)

    def test_a_range_means_each_of_its_members(self):
        for whole, members in {
            "L4.S.N10-12~0.5": ["L4.S.N10~0.5", "L4.S.N11-12~0.5"],
            "L4.E1-3~0.5": ["L4.E1~0.5", "L4.E2~0.5", "L4.E3~0.5"],
            "L4.E1-3.N4-5~0.5": ["L4.E1.N4-5~0.5", "L4.E2-3.N4~0.5", "L4.E2-3.N5~0.5"],
            "L4.attn.H0-1~0.5": ["L4.attn.H0~0.5", "L4.attn.H1~0.5"],
            "L2-4~0.5": ["L2~0.5", "L3~0.5", "L4~0.5"],
        }.items():
            self.assertTrue(tiny.same(scores(self.lab, [whole])[1], scores(self.lab, members)[1]), whole)

    def test_an_expert_draws_the_same_wherever_the_router_put_it(self):
        items = mx.array([[3, 1, 5], [5, 3, 1]])
        a = np.array(noise.draw(0, "L4.experts", [8, 8], 16, items))
        self.assertTrue(np.array_equal(a[0], a[1][[1, 2, 0]]))
        self.assertFalse(np.array_equal(a[0, 0], a[0, 1]))

    def test_the_blocks_in_which_a_text_was_read_change_no_draw(self):
        whole = np.array(noise.draw(7, "L4.out", range(100), 64))
        parts = [np.array(noise.draw(7, "L4.out", range(a, b), 64)) for a, b in ((0, 33), (33, 34), (34, 100))]
        self.assertTrue(np.array_equal(whole, np.concatenate(parts)))
        self.assertAlmostEqual(whole.std(), 1, delta=0.03)
        self.assertAlmostEqual(whole.mean(), 0, delta=0.03)
        for lab, off in (
            (self.lab, ["L1-5~0.2", "L3.E0-5~0.5#4", "L2-4.E0-5.route~0.3", "L2.norm.linear_attn.norm~0.4"]),
            (self.lab, ["L3.norm.self_attn.indexer.k_layernorm~1", "L5.norm.self_attn.q_norm~0.5"]),
            (self.dense, ["L1-6~0.2", "L2.N3-50~1", "L4.attn.H1~1"]),
        ):
            want = scores(lab, off)
            for block in (1, 5):
                with self.subTest(off, block=block), mock.patch.object(talk, "BLOCK", block):
                    lab.talk.clear()
                    said, chances, _ = scores(lab, off)
                    self.assertEqual(said, want[0])
                    self.assertLess(mx.abs(chances - want[1]).max().item(), 1e-4)  # the library rounds otherwise

    def test_the_seed_brings_the_same_answer_again(self):
        a, b, c = (scores(self.lab, [f"L2~0.8{seed}"])[1] for seed in ("", "#0", "#1"))
        self.assertTrue(tiny.same(a, b))
        self.assertFalse(tiny.same(a, c))
        self.assertTrue(tiny.same(c, scores(self.lab, ["L2~0.8#1"])[1]))

    def test_with_other_switches(self):
        same = lambda one, other: self.assertTrue(tiny.same(scores(self.lab, one)[1], scores(self.lab, other)[1]), one)  # noqa: E731
        same(["L2~0"], [])
        same(["L2.attn~3", "L2.attn"], ["L2.attn"])
        same(["L2~3", "L2"], ["L2"])
        same(["L4.S.N3~3", "L4.S.N3"], ["L4.S.N3"])
        same(["L4.E2.route~3", "L4.E2.route"], ["L4.E2.route"])
        before, after = measured(self.lab, "L4.shared", ["L4.S.N10-19~0.1", "L4.S.N10-19=8"])
        self.assertAlmostEqual(after[:, 10:20].mean(), 8, delta=0.3)
        self.assertAlmostEqual(after[:, 10:20].std(), 0.8, delta=0.15)

    def test_noise_with_a_time(self):
        normal, drunk, later = (scores(self.lab, off)[1] for off in ([], ["L2~1"], ["L2~1@4-"]))
        self.assertTrue(tiny.same(normal[:3], later[:3]))
        self.assertFalse(tiny.same(normal[3], later[3]))
        self.assertFalse(tiny.same(normal[0], drunk[0]))
        self.assertEqual(len(PROMPT), 14)

    def test_how_much_a_layer_can_take(self):
        """The share of kept words, against a count by plain passes over the same text."""
        said = scores(self.lab, [])[0]
        heard = []
        found = sober.limits(self.lab, PROMPT + said, len(PROMPT), seed=3, tell=heard.append)
        self.assertEqual(heard, found["layers"])
        self.assertEqual((found["words"], found["normal"], len(heard)), (12, 1.0, 5))
        for row in heard:
            for amount, share in row["kept"]:
                off = [f"L{row['n']}~{amount}#3"]
                hits = 0
                for i, word in enumerate(said):
                    top = lens.look(self.lab, PROMPT + said, len(PROMPT) + i, off)["layers"][-1]["top"][0][0]
                    hits += top == f"w{word}"
                self.assertAlmostEqual(share, hits / 12, places=5)
                self.assertEqual(share < 0.5, row["limit"] is not None and amount >= row["limit"])

    def test_in_four_bits(self):
        lab = self.lab_of(tiny.qwen4(bits=4))
        off = ["L1-5~0.3", "L4.E0-5.route~0.5", "L4.E1~0.5@3-"]
        self.assertTrue(tiny.same(scores(lab, off)[1], scores(lab, off)[1]))
        self.assertFalse(tiny.same(scores(lab, off)[1], scores(lab, [])[1]))


if __name__ == "__main__":
    unittest.main()
