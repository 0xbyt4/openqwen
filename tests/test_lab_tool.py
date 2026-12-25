"""tools.lab on tiny models: many changed models in one go say what each says alone."""

import unittest

from tests import test_run, tiny
from tools.lab import answer, groups, together

QUESTION = test_run.ASK[0]["content"]
OFFS = [
    [],
    ["L2"],
    ["L3.attn"],
    ["L1-2.mlp"],
    ["L4.attn.H1"],
    ["L1.mlp*-2"],
    ["L2.norm.input_layernorm"],
    ["L3.mlp", "L1.attn.H0"],
    ["L1-3~0.4#2"],
]
EXPERTS = [["L1.E0-3"], ["L2-3.E1.route"], ["L1-4.E0-5.N3-40"], ["L2.S"], ["L3.S.N5=4"]]


class TogetherTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_run.RunTest.setUpClass()

    def test_every_row_is_the_answer_of_its_own_model(self):
        push = [{"layer": 2, "from": "w5 w6", "to": "w40 w41 w42", "strength": 3}]
        for make, offs in (
            (tiny.qwen4, [*OFFS[:6], *OFFS[7:], ["L2.ple"], *EXPERTS]),
            (tiny.qwen35, [*OFFS, ["L1-6.N0-50"]]),
            (tiny.qwen35_experts, [*OFFS, *EXPERTS]),
        ):
            lab = test_run.RunTest.lab_of(make(), ends={7})
            jobs = [{"ask": QUESTION, "off": off, "tokens": 14} for off in offs] + [
                {"ask": QUESTION, "push": push, "tokens": 14}
            ]
            alone = [answer(lab, job) for job in jobs]
            self.assertGreater(len({a["said"] for a in alone}), len(jobs) // 2)
            for job, one, row in zip(jobs, alone, together(lab, jobs), strict=True):
                with self.subTest(make=make.__name__, job=job):
                    self.assertEqual(
                        {k: row[k] for k in ("said", "end", "words")}, {k: one[k] for k in ("said", "end", "words")}
                    )
                    self.assertAlmostEqual(row["p"] or 0, one["p"] or 0, places=3)

    def test_only_what_can_be_asked_together_is_put_together(self):
        jobs = [
            {"ask": "a", "off": ["L1"]},
            {"ask": "b"},
            {"ask": "a"},
            {"ask": "a", "heat": 0.8},
            {"ask": "a", "tokens": 9},
            {"ask": "a", "off": ["L2"]},
            {"ask": "a", "off": ["L2@4"]},
            {"ask": "a", "push": [{"layer": 1, "from": "x", "to": "y", "when": "4-"}]},
        ]
        self.assertEqual([len(lot) for lot in groups(jobs, 8)], [3, 1, 1, 1, 1, 1])
        self.assertEqual([len(lot) for lot in groups(jobs, 2)], [2, 1, 1, 1, 1, 1, 1])
        self.assertEqual([len(lot) for lot in groups(jobs, 1)], [1] * 8)


if __name__ == "__main__":
    unittest.main()
