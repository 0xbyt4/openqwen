"""One answer and two side by side, on tiny models whose words are w3 to w127."""

import json
import tempfile
import threading
import unittest

import mlx.core as mx

import tests.tiny as tiny
from openqwen.address import AddressError
from openqwen.load import Lab
from openqwen.push import PushError
from openqwen.run import RunError, Text
from tests.test_load import write_tokenizer

ASK = [{"role": "user", "content": "w5 w77 w41 w100 w8 w23 w64 w90 w11 w70"}]
PROMPT = [9, 5, 77, 41, 100, 8, 23, 64, 90, 11, 70, 10, 1, 2]


def greedy(model, prompt, count):
    """The library's model alone, as plainly as possible."""
    model._position_ids = model._rope_deltas = None
    cache, ids, said = model.make_cache(), prompt, []
    for _ in range(count):
        ids = [mx.argmax(model(mx.array([ids]), cache=cache).logits[0, -1]).item()]
        said += ids
    return said


class RunTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer

        with tempfile.TemporaryDirectory() as folder:
            write_tokenizer(folder)
            cls.tokenizer = AutoTokenizer.from_pretrained(folder)
        cls.lab = cls.lab_of(tiny.qwen4())

    @classmethod
    def lab_of(cls, model, ends=()):
        return Lab("tiny", model, cls.tokenizer, set(ends))

    def run_(self, off=(), lab=None, stop=None, call="run", **settings):
        events = []
        settings.setdefault("max_tokens", 12)
        getattr(lab or self.lab, call)(ASK, list(off), settings, events.append, stop or threading.Event())
        json.dumps(events, allow_nan=False)
        return events

    @staticmethod
    def said(events, side=None):
        return [e["id"] for e in events if e["event"] == "token" and e.get("side") == side]

    def test_the_normal_answer_is_the_librarys(self):
        for make in (tiny.qwen4, tiny.qwen35, tiny.qwen35_experts):
            lab = self.lab_of(make())
            events = self.run_(lab=lab)
            self.assertEqual(events[0], {"event": "start", "prompt_tokens": 14, "ids": PROMPT})
            self.assertEqual(self.said(events), greedy(lab.language_model, PROMPT, 12))
            self.assertEqual([events[-1][k] for k in ("event", "reason", "tokens")], ["end", "length", 12])

    def test_the_changed_answer_is_the_one_of_changed_weights(self):
        """Prompt and answer: the first word already comes from the changed model, and no cache of a normal run is used."""
        self.run_()
        changed = self.said(self.run_(["L2.S", "L2.E0-5"]))
        model = tiny.qwen4()
        model.model.layers[1].mlp.switch_mlp.down_proj.weight *= 0
        model.model.layers[1].mlp.shared_expert.down_proj.weight *= 0
        self.assertEqual(changed, greedy(model, PROMPT, 12))
        self.assertNotEqual(changed, self.said(self.run_()))

    def test_the_called_experts_come_with_each_word_and_change_nothing(self):
        """They are the ones of the newest word that was read, also when some are closed to the router."""
        plain = self.run_(["L2.E1.route"])
        rows = {}
        names = [name for name in self.lab.points.names if name.endswith(".experts")]
        with self.lab.points.listening(
            (names, lambda n, v, a: rows.setdefault(n, []).append(a["experts"][0, -1].tolist()))
        ):
            watched = self.run_(["L2.E1.route"], calls=True)
        told = [e.pop("calls") for e in watched if e["event"] == "token"]
        self.assertEqual(told, [[e for n in names for e in rows[n][i]] for i in range(12)])
        self.assertNotIn(1, [e for row in told for e in row[3:6]])
        self.assertEqual(watched[:-1], plain[:-1])
        dense = self.run_(lab=self.lab_of(tiny.qwen35()), calls=True)
        self.assertNotIn("calls", dense[1])

    def test_a_token_event(self):
        events = self.run_(max_tokens=2)
        first = events[1]
        self.assertEqual((first["i"], first["text"], first["thinking"]), (0, f"w{first['id']}", False))
        self.assertEqual(len(first["top"]), 5)
        self.assertEqual(first["top"][0], [first["text"], first["p"]])
        self.assertEqual([p for _, p in first["top"]], sorted((p for _, p in first["top"]), reverse=True))

    def test_thinking(self):
        self.assertTrue(all(e["thinking"] for e in self.run_(thinking=True) if e["event"] == "token" and e["id"] != 2))

    def test_the_end_words_end_it(self):
        third = self.said(self.run_())[2]
        events = self.run_(lab=self.lab_of(self.lab.language_model, ends=[third]))
        self.assertEqual(events[-1]["reason"], "stop")
        self.assertNotIn(third, self.said(events))

    def test_chance(self):
        warm = [self.said(self.run_(temperature=1.5, seed=s)) for s in (1, 1, 2)]
        self.assertEqual(warm[0], warm[1])
        self.assertNotEqual(warm[0], warm[2])

    def test_stop(self):
        stop, events = threading.Event(), []

        def emit(event):
            events.append(event)
            if event.get("i") == 1:
                stop.set()

        self.lab.run(ASK, [], {}, emit, stop)
        self.assertEqual((events[-1]["reason"], events[-1]["tokens"]), ("stopped", 2))

    def test_two_sides_are_the_two_single_runs(self):
        off = ["L4.E0"]
        both = self.run_(off, call="compare")
        normal, changed = self.said(self.run_()), self.said(self.run_(off))
        self.assertEqual(self.said(both, "normal"), normal)
        self.assertEqual(self.said(both, "changed"), changed)
        i = next(i for i in range(12) if normal[i] != changed[i])
        parted = [e for e in both if e["event"] == "parted"]
        self.assertEqual([e["i"] for e in parted], [i])
        said = parted[0]["said"]
        self.assertEqual((said["normal"][0], said["changed"][0]), (f"w{normal[i]}", f"w{changed[i]}"))
        self.assertGreater(said["normal"][1], said["changed"][1])
        self.assertGreater(said["changed"][2], said["normal"][2])
        shifts = [e.get("shift") for e in both if e["event"] == "token" and e["side"] == "changed"]
        self.assertTrue(all(0 < s <= 1 for s in shifts[: i + 1]))
        self.assertEqual(set(shifts[i + 1 :]), {None} if i < 11 else set())

    def test_two_sides_without_a_switch_never_part(self):
        both = self.run_(call="compare", temperature=1.0, seed=5)
        self.assertEqual([e for e in both if e["event"] == "parted"], [])
        self.assertEqual({e["shift"] for e in both if "shift" in e}, {0})

    def test_numbers_that_grow_too_large(self):
        events = self.run_(["L1-5*1000000"] * 7, call="compare")
        self.assertEqual([e["side"] for e in events if e["event"] == "error"], ["changed"])
        self.assertEqual(len(self.said(events, "normal")), 12)
        self.assertEqual([e for e in events if e["event"] == "parted"], [])

    def test_what_cannot_run_says_so_before_it_starts(self):
        for error, off, settings in [
            (AddressError, ["L9"], {}),
            (RunError, [], {"max_tokens": 0}),
            (RunError, [], {"temperature": -1}),
            (RunError, [], {"heat": 1}),
            (PushError, [], {"push": [{"layer": 9, "from": "w3", "to": "w4"}]}),
            (PushError, [], {"push": [{"layer": 2, "from": "", "to": "w4"}]}),
            (PushError, [], {"push": [{"layer": 2, "from": "w3"}]}),
        ]:
            with self.subTest(settings), self.assertRaises(error):
                events = []
                self.lab.run(ASK, off, settings, events.append, None)
                self.assertEqual(events, [])
        with self.assertRaises(RunError):
            self.lab.run([], [], {}, print, None)

    def test_push(self):
        """The same answer as from a model whose layer 2 adds a fixed row of numbers, worked out here by hand."""
        push = {"layer": 2, "from": "w5 w6 w7", "to": "w50 w60", "strength": 2}
        pushed = self.said(self.run_(push=[push]))
        self.assertNotEqual(pushed, self.said(self.run_()))
        model = tiny.qwen4()

        def state(ids):
            hidden = mx.tile(model.model.embed_tokens(mx.array([ids])), (1, 1, 4))
            for layer in model.model.layers[:2]:
                hidden = layer(hidden, mx.array([ids]), None, None, None)
            return hidden[0, 1:].mean(axis=0)

        way = 2 * (state([50, 60]) - state([5, 6, 7]))
        plain = type(model.model.layers[1]).__call__
        layer = model.model.layers[1]
        layer.__class__ = type("Pushed", (type(layer),), {"__call__": lambda self, *a, **k: plain(self, *a, **k) + way})
        # the library's one-token path goes past the layer's call, so the whole text is read again for each word
        ids = list(PROMPT)
        for _ in range(12):
            model._position_ids = model._rope_deltas = None
            ids.append(mx.argmax(model(mx.array([ids]), cache=model.make_cache()).logits[0, -1]).item())
        self.assertEqual(pushed, ids[len(PROMPT) :])

    def test_a_look_sees_the_pushed_model(self):
        """What the last layer says at a word is what the answer said there, with switches and pushes at work."""
        push = [{"layer": 2, "from": "w5 w6 w7", "to": "w50 w60", "strength": 2}]
        events = self.run_(["L4.mlp"], push=push)
        ids = PROMPT + self.said(events)
        for i, word in enumerate(e for e in events if e["event"] == "token"):
            last = self.lab.look(ids, len(PROMPT) + i, ["L4.mlp"], push)["layers"][-1]
            self.assertEqual(last["rank_of_token"], 0)
            self.assertAlmostEqual(last["p_of_token"], word["p"], places=4)

    def test_letters_of_several_tokens_come_whole(self):
        class Bytes:
            @staticmethod
            def decode(ids):
                return bytes(ids).decode("utf-8", errors="replace")

        text = Text(Bytes)
        pieces = [text.add(b) for b in "aß\N{SNOWMAN}!".encode()]
        self.assertEqual(pieces, ["a", "", "ß", "", "", "\N{SNOWMAN}", "!"])


if __name__ == "__main__":
    unittest.main()
