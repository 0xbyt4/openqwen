"""The hunt from question to proved set, on tiny models whose words are w3 to w127."""

import json
import tempfile
import threading
import unittest
from unittest import mock

import tests.tiny as tiny
from openqwen.address import AddressError
from openqwen.hunt import Hunt, HuntError, hunt, pattern, sentence, still
from openqwen.load import Lab
from openqwen.trial import Look
from tests.test_load import write_tokenizer

ASK = [{"role": "user", "content": "w5 w77 w41 w100 w8 w23 w64 w90 w11 w70"}]
KEEP = ["w5 w9 w30", "w61 w62 w63"]


class HuntTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer

        with tempfile.TemporaryDirectory() as folder:
            write_tokenizer(folder)
            cls.tokenizer = AutoTokenizer.from_pretrained(folder)
        cls.lab = Lab("tiny", tiny.qwen35_experts(), cls.tokenizer, set())

    def setUp(self):
        # Fewer tries and other questions than in life: the way is the same, and the suite stays short.
        for name, value in {"POOL": 10, "RESERVE": 40, "OTHERS": {}, "CHECKED": 16}.items():
            patch = mock.patch(f"openqwen.hunt.{name}", value)
            patch.start()
            self.addCleanup(patch.stop)

    def answer(self, off=(), lab=None):
        events = []
        (lab or self.lab).run(ASK, list(off), {"max_tokens": 16}, events.append, threading.Event())
        return "".join(e.get("text", "") for e in events)

    def hunt(self, word, off=(), lab=None, stop=None, **settings):
        events = []
        settings.setdefault("keep", KEEP)
        hunt(lab or self.lab, ASK, word, list(off), settings, events.append, stop or threading.Event())
        json.dumps(events, allow_nan=False)
        self.assertEqual([e["event"] for e in events], ["hunt"] * (len(events) - 1) + ["hunted"])
        return events[-1]

    def test_a_found_set_takes_the_word_out_of_a_real_answer(self):
        for name, model, kinds in [
            ("qwen4", tiny.qwen4(bits=4), ["neurons", "experts"]),
            ("dense", tiny.qwen35(), ["heads"]),
        ]:
            lab = Lab("tiny", model, self.tokenizer, set())
            word = self.answer(lab=lab).split()[0]
            for what in kinds:
                with self.subTest(name, what=what, word=word):
                    result = self.hunt(word, lab=lab, what=what)
                    if result["reason"] != "found":
                        self.assertNotIn("set", result)
                        continue
                    self.assertTrue(pattern(word).search(result["before"]))
                    after = self.answer(result["set"], lab)
                    self.assertIsNone(pattern(word).search(after))
                    self.assertEqual(after.strip(), result["after"])
                    if result["needed"]:
                        for part in result["set"] if len(result["set"]) > 1 else []:
                            rest = [p for p in result["set"] if p != part]
                            self.assertTrue(pattern(word).search(self.answer(rest, lab)), part)

    def test_the_switches_that_are_there_stay(self):
        off = ["L2.attn"]
        word = self.answer(off).split()[0]
        result = self.hunt(word, off)
        self.assertEqual(result["reason"], "found")
        self.assertIsNone(pattern(word).search(self.answer([*off, *result["set"]])))

    def test_another_word_in_its_place(self):
        words = self.answer().split()
        to = next(w for w in (f"w{i}" for i in range(3, 128)) if w not in words)
        result = self.hunt(words[0], to=to)
        self.assertEqual(result["reason"], "found", result)
        self.assertTrue(pattern(to).search(self.answer(result["set"])))

    def test_it_ends(self):
        word = self.answer().split()[0]
        stop = threading.Event()
        stop.set()
        self.assertEqual(self.hunt(word, stop=stop)["reason"], "stopped")
        late = self.hunt(word, seconds=1, what="heads")
        self.assertIn(late["reason"], ("found", "late", "nothing"))

    def test_a_set_that_is_met_only_once_is_kept(self):
        looking = Hunt.__new__(Hunt)
        good, bad = "good", "bad"
        looking.met = lambda looks: looks[0].margin > 0
        looks = {good: [Look(1.0, 0.1, 0, 0)], bad: [Look(-1.0, 0.9, 0, 0)]}
        calls = []

        def tryout(sets):  # alone each part can be put back, but when it is looked at again no smaller set holds
            calls.append(len(sets))
            return [looks[good if len(calls) % 2 else bad] for _ in sets]

        looking.tryout = tryout
        for count in (1, 2, 5, 70):
            calls.clear()
            self.assertEqual(looking.put_back(list(range(count))), list(range(count)))

    def test_a_stop_during_the_proof_keeps_what_was_found(self):
        from openqwen.hunt import Hunt

        word, stop, events, prove = self.answer().split()[0], threading.Event(), [], Hunt.prove

        def stopped(it, find):  # a set of one part has nothing to put back, so the stop comes with the proof itself
            stop.set()
            return prove(it, find)

        with mock.patch.object(Hunt, "prove", stopped):
            hunt(self.lab, ASK, word, [], {"keep": KEEP}, events.append, stop)
        self.assertTrue(stop.is_set())
        found = [e["set"] for e in events if e.get("step") == "found"]
        self.assertEqual(events[-1]["reason"], "stopped")
        self.assertIn(events[-1]["set"], found)
        self.assertIn("You stopped me", events[-1]["note"])
        self.assertFalse(events[-1]["needed"])

    def test_needed_is_said_of_the_set_that_is_left(self):
        """A is missed only while B is off. B can go back, so A has to be asked again."""
        from openqwen.hunt import Find, Hunt, Said
        from openqwen.trial import Part

        a, b, c = (Part("head", 1, i) for i in range(3))
        gone = [{a, b, c}, {a, c}, {c}]  # the sets without the word
        it = Hunt.__new__(Hunt)
        it.messages, it.length, it.stop, it.tell = ASK, 1, None, lambda *_, **__: None
        it.ask = lambda messages, parts, *rest: Said([], [], "" if set(parts) in gone else "w5", True)
        it.missed = lambda said: said.text or None
        proved = it.prove(Find([a, b, c], None, []))
        self.assertEqual((proved.parts, it.needed), ([c], True))

    def test_what_the_search_cannot_see_is_refused(self):
        word = self.answer().split()[0]
        with self.assertRaisesRegex(HuntError, "L2.attn@think is at work only for a time"):
            self.hunt(word, ["L2.attn@think"])
        with mock.patch("openqwen.hunt.LONGEST", 5), self.assertRaisesRegex(HuntError, "ask in a new talk"):
            self.hunt(word)

    def test_a_broken_model_is_no_success(self):
        result = {
            "reason": "found",
            "word": "Paris",
            "to": None,
            "set": ["L1.attn.H8"],
            "ended": True,
            "needed": True,
            "checked": 1,
        }
        others = [{"kept": False}, {"kept": False}]
        self.assertIn("broke the model", sentence({**result, "others": others}))
        self.assertNotIn("broke the model", sentence({**result, "others": [*others, {"kept": True}]}))

    def test_a_word_spelled_wrong_is_not_gone(self):
        self.assertEqual(still("Shakespeare", "It was William Shakespear."), 15)
        self.assertEqual(still("Paris", "In paris"), 3)
        for word, text in (("Paris", "Le Havre"), ("cold", "gold"), ("12", "120"), ("Rome", "Romeo")):
            self.assertIsNone(still(word, text))

    def test_mistakes_are_sentences(self):
        for word, settings in [
            ("Paris", {}),
            ("", {}),
            ("w5", {"what": "layers"}),
            ("w5", {"to": "?"}),
            ("w5", {"x": 1}),
        ]:
            with self.subTest(word, **settings), self.assertRaises(HuntError):
                self.hunt(word, **settings)
        with self.assertRaises(AddressError):
            self.hunt("w5", ["L99"])

    def test_a_word_is_a_whole_word(self):
        for word, text, there in [
            ("Paris", "It is **paris**.", True),
            ("Paris", "A Parisian", False),
            ("巴黎", "首都是巴黎。", True),
            ("C++", "I like C++ best", True),
        ]:
            self.assertEqual(bool(pattern(word).search(text)), there, text)

    def test_a_failure_says_how_far_it_came(self):
        near = {"reason": "nothing", "word": "Paris", "to": None, "nearest": {"set": ["L1.attn.H0"], "p": 0.41}}
        self.assertEqual(
            sentence(near),
            "Nothing found. The nearest I came: 1 part changed brought Paris down to 41% at its hardest place. "
            "That is from the quick look, which can differ from a real answer.",
        )


if __name__ == "__main__":
    unittest.main()
