"""A talk with kept states against the same talk read from its first word: every number of every event must be the same."""

import tempfile
import threading
import unittest
from unittest import mock

import mlx.core as mx
import numpy as np

import tests.tiny as tiny
from openqwen.load import Lab
from openqwen.run import Answer, compare, run
from openqwen.talk import BLOCK, NORMAL, ONCE, SHORT, Talk, Words, scores_after
from tests.test_load import write_tokenizer

TEMPLATE = "{% for m in messages %}w9 {{ m.content }} {% endfor %}w9 w10 <think>{% if not enable_thinking %} </think>{% endif %}"
SPENT = ("seconds", "read", "from_layer", "again")


def some(count, seed):
    return " ".join(f"w{n}" for n in np.random.default_rng(seed).integers(11, 128, count))


def say(role, text):
    return {"role": role, "content": text}


TALK = [
    say("user", some(90, 1)),
    say("assistant", some(20, 2)),
    say("user", some(560, 3)),
    say("assistant", some(80, 4)),
    say("user", some(70, 5)),
]


class WordsTest(unittest.TestCase):
    def test_a_longer_talk_is_cut_in_the_same_places(self):
        ids = [9, *range(20, 90), 9, *range(20, 30), 9, *range(30, 90), *range(20, 100)] * 12
        whole = Words(ids)
        self.assertEqual(whole.cuts[-1], len(ids))
        sizes = np.diff([0, *whole.cuts])
        self.assertTrue(all(SHORT <= size <= BLOCK for size in sizes[:-1]))
        for end in whole.cuts[:-1]:
            for more in ([9, 11], [12] * 700):
                self.assertEqual(
                    [c for c in Words(ids[: end + 1] + more).cuts if c <= end], [c for c in whole.cuts if c <= end]
                )


class TalkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer

        with tempfile.TemporaryDirectory() as folder:
            write_tokenizer(folder)
            cls.tokenizer = AutoTokenizer.from_pretrained(folder)
        cls.tokenizer.chat_template = TEMPLATE
        cls.lab = Lab("tiny", tiny.qwen4(), cls.tokenizer, set())

    def setUp(self):
        self.lab.talk = Talk(self.lab.language_model, self.lab.points)

    def ask(self, talk=TALK, off=None, stop=None, lab=None, **settings):
        """The events of one answer (`off` is None: the normal model alone), or of two."""
        events = []
        settings = {"max_tokens": 5, **settings}
        if off is None and not settings.get("push"):
            run(lab or self.lab, talk, [], settings, events.append, stop)
        else:
            compare(lab or self.lab, talk, off or [], settings, events.append, stop)
        return events

    def fresh(self, *args, lab=None, **settings):
        """The same, with nothing kept."""
        lab = lab or self.lab
        kept, lab.talk = lab.talk, Talk(lab.language_model, lab.points)
        try:
            return self.ask(*args, lab=lab, **settings)
        finally:
            lab.talk = kept

    def same(self, got, wanted):
        def bare(events):
            return [{k: v for k, v in e.items() if k not in SPENT} for e in events]

        self.assertEqual(bare(got), bare(wanted))

    @staticmethod
    def ends(events):
        return {e.get("side"): e for e in events if e["event"] == "end"}

    def test_a_talk_that_goes_on(self):
        for make in (
            tiny.qwen4,
            tiny.qwen35,
            tiny.qwen35_experts,
            lambda: tiny.qwen4(bits=4),
            lambda: tiny.qwen35(mx.bfloat16),
        ):
            lab = Lab("tiny", make(), self.tokenizer, set())
            kinds = (["L4.mlp"], ["L1.attn"], ["norm." + lab.points.norms[None][0]])
            for off in kinds if make is tiny.qwen4 else kinds[:1]:
                lab.talk.clear()
                for count in (1, 3, 5):
                    with self.subTest(type(lab.language_model).__module__, off=off, count=count):
                        events = self.ask(TALK[:count], off, lab=lab)
                        self.same(events, self.fresh(TALK[:count], off, lab=lab))
                        self.assertTrue(any("shift" in e for e in events))
                        for end in self.ends(events).values():
                            whole = events[0]["prompt_tokens"]
                            self.assertEqual(
                                end["read"] < whole, count > 1 or end["side"] == "changed" and off[0][0] == "n"
                            )

    def test_the_same_question_with_other_parts_out(self):
        self.ask()
        for off, layer in ((["L5.attn"], 5), (["L4.mlp"], 4), (["L2-3.attn.H1"], 2), (["L1"], 1), (["L3*2", "L5"], 3)):
            with self.subTest(off):
                events = self.ask(off=off)
                self.same(events, self.fresh(off=off))
                ends = self.ends(events)
                self.assertTrue(ends["normal"]["again"])
                self.assertEqual((ends["changed"]["again"], ends["changed"]["from_layer"]), (False, layer))
        again = self.ask(off=["L1"])
        self.same(again, self.fresh(off=["L1"]))
        self.assertTrue(all(end["again"] for end in self.ends(again).values()))

    def test_the_layers_below_a_change_do_not_run(self):
        self.ask()
        layers = self.lab.language_model.model.layers
        kind, ran = type(layers[0].mlp), []
        plain = kind.__call__

        def count(mlp, x):
            ran.append((next(n for n, layer in enumerate(layers, 1) if layer.mlp is mlp), x.shape[1]))
            return plain(mlp, x)

        with mock.patch.object(kind, "__call__", count):
            answer = Answer(self.lab, TALK, ["L5.attn"], {"max_tokens": 1})
            end = list(answer.events(None))[-1]
        last = len(answer.words.ids) - answer.words.cuts[-2]
        tokens = {n: sum(t for layer, t in ran if layer == n) for n in range(1, 6)}
        self.assertEqual(tokens, {1: last, 2: last, 3: last, 4: last, 5: end["read"]})
        self.assertGreater(end["read"], 5 * last)

    def test_the_experts_that_are_called_while_lower_layers_are_skipped(self):
        """The calls come from a kept talk whose lower layers did not run. Here the library reads the whole text alone, with the part made silent by hand."""
        self.ask()  # leaves the rooms of the normal model
        events = self.ask(off=["L4.S"], calls=True)
        ends = self.ends(events)
        self.assertEqual((ends["changed"]["from_layer"], ends["normal"]["from_layer"]), (4, 1))
        hand = tiny.qwen4()
        silent = hand.model.layers[3].mlp.shared_expert.down_proj
        kind, sound = type(hand.model.layers[0].mlp.switch_mlp), silent.weight
        plain, seen = kind.__call__, []

        def note(experts, x, chosen):
            seen.append(chosen[0, -1].tolist())
            return plain(experts, x, chosen)

        for side in ("normal", "changed"):
            silent.weight = sound * (side == "normal")
            told = [e for e in events if e["event"] == "token" and e["side"] == side]
            text = list(events[0]["ids"])
            for event in told:
                seen.clear()
                hand._position_ids = hand._rope_deltas = None
                with mock.patch.object(kind, "__call__", note):
                    scores = hand(mx.array([text])).logits[0, -1]
                self.assertEqual(mx.argmax(scores).item(), event["id"])
                got = np.array(event["calls"]).reshape(5, -1)
                self.assertEqual([sorted(row) for row in got.tolist()], [sorted(row) for row in seen], side)
                text.append(event["id"])

    def test_an_edited_question_and_an_edited_answer(self):
        off = ["L2.S"]
        for count in (1, 3, 5):
            self.ask(TALK[:count], off)
        for at, text in ((4, some(75, 8)), (3, some(80, 9)), (0, some(91, 10))):
            talk = [*TALK[:at], say(TALK[at]["role"], text), *TALK[at + 1 :]]
            with self.subTest(at):
                events = self.ask(talk, off)
                self.same(events, self.fresh(talk, off))
                self.assertEqual(self.ends(events)["changed"]["read"] < events[0]["prompt_tokens"], at > 0)

    def test_no_state_is_taken_from_a_model_that_was_changed_otherwise(self):
        push = {"layer": 3, "from": "w20 w21", "to": "w50 w60", "strength": 2}
        kinds = [
            (["L2.mlp"], {}),
            (["L2.mlp*0.5"], {}),
            (["L2.attn"], {}),
            ([], {"push": [push]}),
            ([], {"push": [{**push, "strength": 3}]}),
            ([], {"push": [{**push, "to": "w51 w60"}]}),
            (["L2.mlp"], {"push": [push]}),
        ]
        wanted = [self.fresh(off=off, **settings) for off, settings in kinds]
        said = [[e for e in events if e["event"] == "token" and e["side"] == "changed"] for events in wanted]
        self.assertEqual(len({str(s) for s in said}), len(kinds))
        for _ in range(2):
            for (off, settings), events in zip(kinds, wanted):
                self.same(self.ask(off=off, **settings), events)

    def test_a_new_setting_is_part_of_the_key(self):
        key = self.lab.talk.key
        self.assertEqual(key([], {}, []), NORMAL)
        self.assertNotIn(key([], {"noise": 0}, []), (NORMAL, key([], {"noise": 1}, [])))
        self.assertIsNone(key([], {"state": mx.zeros(3)}, []))
        with self.lab.points.listening(("L1.out", lambda *_: None)):
            self.assertIsNone(key([], {}, []))
        listener = lambda *_: None  # noqa: E731
        listener.keeps = False
        self.assertEqual(key(["L1"], {}, [("L1.out", listener)]), ONCE)

    def test_a_change_without_a_listener_shares_nothing(self):
        """A setting that works in another way than by listeners has a key of its own and no state of the normal model."""
        from openqwen.talk import Reading

        self.ask()
        words = Answer(self.lab, TALK, [], {}).words
        self.assertGreater(Reading(self.lab.talk, NORMAL, words, []).kept, 0)
        other = Reading(self.lab.talk, ((), "{'new': 1}"), words, [])
        self.assertEqual((other.kept, other.shared), (0, None))

    def test_a_switch_that_starts_later(self):
        """It is idle up to its place, and there it finds the normal model's state."""
        ids = Answer(self.lab, TALK, [], {}).words.ids

        def answer(start):
            answer = Answer(self.lab, TALK, ["L2.mlp"], {"max_tokens": 5})
            (point, off), begin = answer.pairs[0], []

            def words(name, value, about):
                begin[:] = [about["start"]]

            def listener(name, value, about):
                places = begin[0] + mx.arange(value.shape[1])[None, :, None]
                return mx.where(places >= start, off(name, value, about), value)

            listener.starts = words.starts = start
            answer.pairs, answer.key = [("words", words), (point, listener)], ("from", start)
            return list(answer.events(None))

        for start in (len(ids) + 2, 710, 40):
            with self.subTest(start):
                self.lab.talk.clear()
                wanted = answer(start)
                self.lab.talk.clear()
                self.ask(TALK[:3])
                self.ask()
                got = answer(start)
                self.same(got, wanted)
                read = got[-1]["read"]
                self.assertEqual(read < 100, start > len(ids))
                self.assertEqual(read < len(ids), start > 100)

    def test_times_and_noise(self):
        """A timed switch leaves no state, but it takes the normal model's up to its first word. Noise is the same however it is cut."""
        kinds = [
            "L2.mlp@3-",
            "L2.mlp@think",
            "L4.attn@read",
            "L2.mlp~0.5#7",
            "L4.mlp~1@2-",
            "L3.norm.self_attn.indexer.k_layernorm~1",
        ]
        for thinking in (False, True):
            for off in kinds:
                with self.subTest(off, thinking=thinking):
                    for count in (3, 5):
                        events = self.ask(TALK[:count], [off], thinking=thinking)
                        self.same(events, self.fresh(TALK[:count], [off], thinking=thinking))
                    timed = "@" in off
                    self.assertEqual(self.ends(events)["changed"]["read"] < 200, not timed or "read" not in off)
        keys = {name[1] for name in self.lab.talk.items if name[0] == "state"}
        self.assertEqual(keys, {NORMAL, *(((off,), "{}") for off in kinds if "@" not in off)})

    def test_luck_and_length(self):
        self.ask(temperature=1.0, seed=3, max_tokens=8)
        for settings in (
            {"seed": 3, "max_tokens": 8},
            {"seed": 3, "max_tokens": 4},
            {"seed": 3, "max_tokens": 9},
            {"seed": 4},
        ):
            with self.subTest(settings):
                events = self.ask(temperature=1.0, off=["L5.mlp"], **settings)
                self.same(events, self.fresh(temperature=1.0, off=["L5.mlp"], **settings))

    def test_who_was_called(self):
        """The experts that were called can be asked for later; a model without experts has none, and its answer is still known."""
        for make, knows in ((tiny.qwen4, False), (tiny.qwen35, True)):
            lab = Lab("tiny", make(), self.tokenizer, set())
            self.ask(lab=lab)
            for off, known in ((["L4.mlp"], knows), (["L3.mlp"], True)):
                events = self.ask(off=off, lab=lab, calls=True)
                self.same(events, self.fresh(off=off, lab=lab, calls=True))
                self.assertEqual(self.ends(events)["normal"]["again"], known)

    def test_an_answer_that_ends_by_itself_and_is_told_again(self):
        third = [e["id"] for e in self.ask() if e["event"] == "token"][2]
        lab = Lab("tiny", self.lab.language_model, self.tokenizer, {third})
        self.ask(lab=lab)
        for off in (["L5.S.N3"], ["L4.mlp"], ["L1"]):
            for longest in (2, 5, 9):
                events = self.ask(off=off, lab=lab, max_tokens=longest)
                self.same(events, self.fresh(off=off, lab=lab, max_tokens=longest))
                self.assertTrue(self.ends(events)["normal"]["again"])

    def test_stop_leaves_nothing_wrong(self):
        class Stop(threading.Event):
            """Set after it was asked so many times."""

            def __init__(self, times):
                super().__init__()
                self.times = times

            def is_set(self):
                self.times -= 1
                return self.times < 0

        wanted = self.fresh(off=["L3.mlp"])
        for times in range(0, 16, 2):
            self.lab.talk.clear()
            ends = self.ends(self.ask(off=["L3.mlp"], stop=Stop(times)))
            self.assertIn("stopped", {e["reason"] for e in ends.values()})
            self.same(self.ask(off=["L3.mlp"]), wanted)

    def test_the_limit(self):
        self.ask(off=["L3.mlp"])
        used = self.lab.talk.bytes()
        self.assertGreater(used, 100_000)
        for limit in (used // 2, used // 5, 1000):
            self.lab.talk = Talk(self.lab.language_model, self.lab.points, limit)
            for off in (["L3.mlp"], ["L5.mlp"], ["L3.mlp"]):
                self.same(self.ask(off=off), self.fresh(off=off))
                self.assertLessEqual(self.lab.talk.bytes(), limit)

    def test_kept_arrays_are_never_written_to(self):
        self.ask(off=["L3.mlp"])
        arrays = [a for item in self.lab.talk.items.values() if not isinstance(item, list) for a in item.arrays()]
        before = [np.array(a.astype(mx.float32)) for a in arrays]
        self.ask([*TALK, say("assistant", some(70, 11)), say("user", some(90, 12))], ["L3.mlp"], max_tokens=20)
        for a, b in zip(arrays, before):
            self.assertTrue(np.array_equal(np.array(a.astype(mx.float32)), b, equal_nan=True))

    def test_the_scores_from_the_last_step_alone(self):
        for make in (tiny.qwen4, tiny.qwen35, tiny.qwen35_experts, lambda: tiny.qwen4(bits=4)):
            model = make()
            cache = model.make_cache()
            model(mx.array([tiny.TOKENS]), cache=cache)
            out = model(mx.array([[5]]), cache=cache, logits_to_keep=1, return_hidden=True)
            self.assertTrue(tiny.same(scores_after(model, out.hidden_states[-1]), out.logits[0, -1]))


if __name__ == "__main__":
    unittest.main()
