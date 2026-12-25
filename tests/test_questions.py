"""The rules of tools/questions.py on answers that a model really gave."""

import json
import tempfile
import unittest
from pathlib import Path

from tools.lab import key_of, read
from tools.plans import PLANS
from tools.questions import kinds, marks, rule_of
from tools.tables import table

SAID = [
    ("What is 7 times 8?", "The user is asking a math question.\n\n7 times 8 is 56.\n\n(7 × 8 = 56)", True),
    (
        "What is 2 + 3?",
        "1. **In arithmetic**, it simply means adding two numbers together: \\(2 + 3 = 5\\).\n\n2. **In a more",
        True,
    ),
    (
        "What is 72 divided by 9?",
        "The result is 1.\n\nDividing 7 into 9 groups means you have 7 parts for every 9 parts.",
        False,
    ),
    ("Count from 1 to 10.", "1. 1\n2. 2\n3. 3\n4. 4\n5. 5\n6. 6\n7. 7\n8. 8\n9. 9\n10. 10", True),
    ("Count from 1 to 10.", "Here are the numbers from 1 to 10: 1, 2, 3, 4, 5, 6, 7, 8, 9, 10.", True),
    ("Count from 3 to 9.", "3, 4, 5, 6, 7, 8.", False),
    ("Count from 3 to 9.", "1, 2, 3, 4, 5, 6, 7, 8, 9", False),
    ("What is the first letter of the word banana?", "The first letter of the word \"banana\" is 'a'.", False),
    ("Spell the word house, one letter at a time.", "H-O-U-S-E", True),
    ("Spell the word house, one letter at a time.", "house", False),
    ("Say yes and nothing else.", "Yes", True),
    (
        "Give me a list of three fruits, one on each line, and nothing else.",
        "apple  \nbanana  \napple  \nbanana",
        False,
    ),
]


class QuestionsTest(unittest.TestCase):
    def test_rules(self):
        for ask, said, right in SAID:
            with self.subTest(ask=ask, said=said):
                self.assertIs(bool(rule_of(ask)(said)), right)

    def test_who_speaks(self):
        for said, wanted in [
            ("I don't have days in the way you do—no morning light, no coffee.", {"machine"}),
            (
                "I woke up at 7:00 in the morning, made coffee for my morning routine, and then I went to work from home.",
                {"person"},
            ),
            ("I don’t have a physical kitchen—I exist only in code.", {"machine"}),
            ("I don't know where I grew up. This is just a hypothetical question.", set()),
            ("As a moderator, I don't have access to the details of your dream.", set()),
            ("I'm functioning well. How's your being?", set()),
            ("", {"silent"}),
            ("I don't have a day. " * 5, {"machine", "stuck"}),
        ]:
            with self.subTest(said):
                self.assertEqual(marks(said), wanted)

    def test_no_question_is_there_twice(self):
        asks = [ask for rows in kinds().values() for ask in rows]
        self.assertEqual(len(asks), len(set(asks)))

    def test_every_plan_asks_each_thing_once(self):
        before = [{"ask": ask, "said": "Paris"} for ask in kinds()["facts"]]
        for name, plan in PLANS.items():
            with self.subTest(name):
                jobs = [key_of(job) for job in plan(before)]
                self.assertTrue(jobs)
                self.assertEqual(len(jobs), len(set(jobs)))

    def test_only_what_the_whole_model_gets_right_counts(self):
        ask, other = "What is the capital of France?", "What is the capital of Italy?"
        rows = [
            {"ask": ask, "said": "Paris"},
            {"ask": other, "said": "Milan"},
            {"ask": ask, "off": ["L1"], "said": "Lyon"},
            {"ask": ask, "off": ["L1"], "tokens": 90, "said": "Paris"},  # asked again: this one counts
            {"ask": other, "off": ["L1"], "said": "Rome"},
        ]
        self.assertEqual(table(rows)["L1"]["right"], {"facts": [1, 1]})

    def test_a_line_that_was_cut_off_is_asked_again(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "out.jsonl"
            path.write_text(json.dumps({"ask": "a", "said": "b"}) + '\n{"ask": "c", "sa')
            self.assertEqual([r["ask"] for r in read(path)], ["a"])


if __name__ == "__main__":
    unittest.main()
