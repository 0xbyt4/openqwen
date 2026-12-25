"""A batch of sets against the same sets as switches, one at a time."""

import unittest
from types import SimpleNamespace

import mlx.core as mx
import numpy as np

from openqwen.inside import Inside
from openqwen.load import Lab
from openqwen.slope import SHARED
from openqwen.trial import Part, Place, Trial
from tests import tiny
from tests.test_slope import inside_of

HEAD = Part("head", 3, 1)
DENSE = [[], [Part("neuron", 2, 0, 5), Part("neuron", 5, 0, 60)], [HEAD], [Part("neuron", 6, 0, 3, times=4.0), HEAD]]


def expert_sets():
    one = lambda layer, group, n, times=0.0: Part("neuron", layer, group, n, False, times)  # noqa: E731
    return [
        [],
        [one(2, 3, 41), one(2, 3, 56), one(2, 0, 9, 4.0)],
        [Part("expert", 1, 1, dense=False)],
        [one(4, SHARED, 5), one(4, 2, 7), HEAD],
        [Part("expert", 3, 3, dense=False), one(3, 3, 8), one(1, SHARED, 0, 4.0)],
    ]


class Trials(unittest.TestCase):
    def test_a_batch_says_what_the_switches_say(self):
        places = [
            Place.after(tiny.TOKENS[:14], (7, 90), False),
            Place.answer(tiny.TOKENS[:6], [(i,) for i in tiny.TOKENS[6:9]]),
        ]
        models = [("dense", tiny.qwen35(), DENSE), ("experts", tiny.qwen35_experts(), expert_sets())]
        models += [("qwen4", tiny.qwen4(), expert_sets()), ("qwen4 in 4 bits", tiny.qwen4(bits=4), expert_sets())]
        for name, model, sets in models:
            for off in ([], ["L2.attn", "L3.mlp*0.5"]):
                inside = inside_of(model)
                looks = Trial(inside, places, tuple(off), room=60).tryout(sets)
                for parts, look in zip(sets, looks):
                    with self.subTest(name, off=off, parts=[p.address for p in parts]):
                        rows = [
                            inside.forward(p.tokens, off=[*off, *(q.address for q in parts)], logits=True, fine=True)
                            for p in places
                        ]
                        rows = [np.array(r.astype(mx.float32)) for r in rows]
                        end = rows[0][-1]
                        rest = np.delete(end, [7, 90]).max()
                        self.assertAlmostEqual(look[0].margin, rest - max(end[7], end[90]), delta=2e-3)
                        self.assertEqual(look[0].says, end.argmax())
                        chances = np.exp(end - end.max())
                        self.assertAlmostEqual(look[0].p, (chances[7] + chances[90]) / chances.sum(), delta=1e-3)
                        margins = []
                        for row, said in zip(rows[1][-3:], tiny.TOKENS[6:9]):
                            margins.append(row[said] - np.delete(row, said).max())
                        self.assertAlmostEqual(look[1].margin, min(margins), delta=2e-3)
                        self.assertEqual(look[1].at, int(np.argmin(margins)))

    def test_noise_is_the_same_in_a_batch(self):
        """Every row of the batch calls experts of its own, and each gets the noise that it has in a run."""
        lab = Lab("tiny", tiny.qwen4(), SimpleNamespace(convert_tokens_to_ids=lambda name: None), set())
        lab.beginnings = []  # no word of these texts was said by the model
        inside = Inside(lab.language_model, lab.points, lab.tokenizer, lab.listeners)
        places = [Place.after(tiny.TOKENS[:14], (7, 90), False), Place.after(tiny.TOKENS[8:20], (7, 90), False)]
        for off in (["L1.E0-5~0.8#3"], ["L2~0.5"], ["L3.attn.H1~1"], ["L4.E0-5.route~1"]):
            looks = Trial(inside, places, tuple(off)).tryout(expert_sets())
            plain = Trial(inside, places).tryout([[]])
            for parts, look in zip(expert_sets(), looks):
                for place, mine in zip(places, look):
                    end = inside.forward(place.tokens, off=[*off, *(q.address for q in parts)], logits=True, fine=True)[
                        -1
                    ]
                    end = np.array(end.astype(mx.float32))
                    with self.subTest(off=off, parts=[p.address for p in parts]):
                        self.assertAlmostEqual(
                            mine.margin, np.delete(end, [7, 90]).max() - max(end[7], end[90]), delta=2e-3
                        )
            self.assertNotAlmostEqual(looks[0][0].margin, plain[0][0].margin, places=2)


if __name__ == "__main__":
    unittest.main()
