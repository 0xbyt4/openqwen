"""The slopes against small real steps, on models with random weights."""

import unittest

import mlx.core as mx
import numpy as np

from tests import tiny
from tests.words import Words

from openqwen.inside import Inside
from openqwen.points import Points
from openqwen.slope import SHARED, Trail, slopes
from openqwen.switches import Switches


def inside_of(model):
    points = Points(model)
    return Inside(model, points, Words(), lambda off: Switches(off, points).pairs)


class Slopes(unittest.TestCase):
    def models(self):
        yield "qwen3.5", tiny.qwen35()
        yield "qwen3.5 with experts", tiny.qwen35_experts()
        yield "qwen4", tiny.qwen4()
        yield "qwen4 in 4 bits", tiny.qwen4(bits=4)

    def test_the_walk_is_the_library_s_own(self):
        for name, model in self.models():
            with self.subTest(name):
                inside = inside_of(model)
                trail = Trail(inside, [tiny.TOKENS])
                mine = inside.readout.logits(trail.walk(trail.start()))
                self.assertTrue(tiny.same(mine[0], inside.forward(tiny.TOKENS, logits=True)))

    def test_a_slope_is_what_a_small_step_does(self):
        for name, model in self.models():
            with self.subTest(name):
                inside = inside_of(model)

                def score(settled):
                    row = inside.readout.scores(settled[0, -1].astype(mx.float32))
                    return row[7] - mx.logsumexp(row)

                off = ["L2.attn.H1"]
                heads, neurons = slopes(inside, [tiny.TOKENS], score, off)
                self.assertEqual(float(heads[2][0, 1]), 0.0)
                # The step scales a part that does something by 1 + h and by 1 - h.
                spots = []
                for n in range(1, inside.layers + 1):
                    if n != 2:
                        spots.append((f"L{n}.attn.H0", heads[n][0, 0]))
                    for group, table in neurons[n].items():
                        middle = {SHARED: ".S"}.get(group, f".E{group}" if SHARED in neurons[n] else "")
                        best = int(np.abs(table[0]).argmax())
                        spots.append((f"L{n}{middle}.N{best}", table[0, best]))
                h, checked = 0.002, 0
                for address, slope in spots:
                    ends = []
                    for times in (1 + h, 1 - h):
                        state = inside.forward(tiny.TOKENS, off=[*off, f"{address}*{times}"], fine=True)
                        ends.append(float(score(state[None])))
                    real = (ends[0] - ends[1]) / (2 * h)
                    if abs(real) > 0.05:
                        checked += 1
                        self.assertAlmostEqual(slope / real, 1, delta=0.05, msg=f"{address}: {slope} {real}")
                self.assertGreater(checked, 5)


if __name__ == "__main__":
    unittest.main()
