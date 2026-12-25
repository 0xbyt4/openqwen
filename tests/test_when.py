"""Switches with a time: against a library model whose weights are changed by hand between two steps, its cache kept."""

import unittest
from unittest import mock

import mlx.core as mx

import tests.tiny as tiny
from openqwen import lens, run, talk
from openqwen.address import AddressError, parse
from openqwen.push import PushError
from openqwen.switches import Switches
from openqwen.when import READ, Clock, Story, prompt_length
from tests import test_run
from tests.test_run import ASK, PROMPT
from tests.test_switches import silence

# Every kind of switch, one that Qwen4 has and one with a dense part.
QWEN4 = [
    "L2",
    "L4*0.5",
    "L3.attn",
    "L1.attn.H1-2",
    "L2.mlp*-1",
    "L2.ple",
    "L1-5.E0-3.N3-40=2",
    "L2.E1-4",
    "L1-5.E2-4.route",
    "L4.S",
    "L4.S.N3-50*3",
    "L3.norm.self_attn.q_norm",
    "L5.norm.self_attn.indexer.k_layernorm",
    "L4.norm.linear_attn.norm",
    "norm.hyper_connection_mixer.hc_norm",
]
DENSE = ["L2.N3-60", "L3.N7=9", "L5.attn*2", "norm.norm"]


def scores(lab, off, settings=None, **more):
    """The words of an answer and the chances that each one was taken from."""
    settings = {"max_tokens": 12, **(settings or {})}
    answer = run.Answer(lab, ASK, off, settings)
    said, chances, times = [], [], []
    for event in answer.events(None):
        if event["event"] == "token":
            said.append(event["id"])
            chances.append(answer.chances)
            times.append(event["when"])
    return said, mx.stack(chances), times


def by_hand(model, changes, count=12, prompt=PROMPT, cut=None):
    """The library's model alone. `changes[i]` is called before the step that chooses word i, counted from 0; `"read"` before all."""
    model._position_ids = model._rope_deltas = None
    cache, said, chances = model.make_cache(), [], []
    changes.get("read", lambda: None)()
    if cut:
        mx.eval(model(mx.array([prompt[:cut]]), cache=cache, logits_to_keep=1).logits, [c.state for c in cache])
        prompt = prompt[cut:]
    ids = prompt
    for i in range(count):
        changes.get(i, lambda: None)()
        row = mx.softmax(model(mx.array([ids]), cache=cache, logits_to_keep=1).logits[0, -1].astype(mx.float32))
        ids = [mx.argmax(row).item()]
        said += ids
        chances.append(row)
    return said, mx.stack(chances)


class WhenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        test_run.RunTest.setUpClass()
        cls.lab_of = test_run.RunTest.lab_of
        cls.lab = cls.lab_of(tiny.qwen4())

    def test_how_a_time_is_written(self):
        for text, normal in {
            "L12.attn@think": "L12.attn@think",
            "L12@answer": "L12@answer",
            "L12@1-": "L12@answer",
            "L12@answer10-20": "L12@10-20",
            "L12@-20": "L12@1-20",
            "L12@7-7": "L12@7",
            "L12@think007-": "L12@think7-",
            "L1-4.E0-9.N3=8@read": "L1-4.E0-9.N3=8@read",
            "L3.E2.route@10-": "L3.E2.route@10-",
            "L3.E2-9.route~0.50#07@10-": "L3.E2-9.route~0.5#7@10-",
            "L12~.5#0": "L12~0.5",
            "norm.norm*2.50@think1-3": "norm.norm*2.5@think1-3",
        }.items():
            self.assertEqual(str(parse(text)), normal)
            self.assertEqual(parse(normal), parse(text))
        for bad in [
            "L1@",
            "L1@-",
            "L1@0",
            "L1@9-3",
            "L1@read3",
            "L1@read-",
            "L1@later",
            "L1@think-",
            "L1@3@4",
            "@think",
        ]:
            with self.subTest(bad), self.assertRaises(AddressError):
                parse(bad)
        for bad in ["L1~", "L1~-1", "L1~1#", "L1*2~1", "L1~1*2", "L1#3"]:
            with self.subTest(bad), self.assertRaises(AddressError):
                parse(bad)
        self.assertEqual(self.lab.check(["L2.attn@10-", "L1-5~0.2#3@think"]), ["L2.attn@10-", "L1-5~0.2#3@think"])

    def test_which_word_a_border_belongs_to(self):
        story = Story(1, 2, thinking=True)
        labels = []
        for token in [50, 51, 2, 60, 1, 52, 2, 61]:
            labels.append(story.label)
            story.say(token)
        self.assertEqual(labels, ["@think1", "@think2", "@think3", "@1", "@2", "@think4", "@think5", "@3"])
        clock = Clock(self.lab, prompt=[9, 5, 10, 1])
        clock.hear("words", mx.array([[9, 5, 10]]), {"start": 0})
        self.assertEqual(clock.places, [(READ, 0)] * 3)
        clock.hear("words", mx.array([[1]]), {"start": 3})
        self.assertEqual(clock.places, [("think", 1)])
        clock.hear("words", mx.array([[2]]), {"start": 4})
        self.assertEqual(clock.places, [("answer", 1)])

    def test_from_a_word_on_it_is_the_model_with_changed_weights_and_the_old_cache(self):
        """Bit for bit, words and chances: the normal model's before, those of weights set to zero by hand from then on."""
        for make, n in ((tiny.qwen4, 4), (tiny.qwen4, 1), (tiny.qwen35, 4), (tiny.qwen35_experts, 3)):
            with self.subTest(make.__name__, layer=n):
                # The tiny model with experts opens a thought in its answer. Two addresses are two times.
                said, chances, times = scores(self.lab_of(make()), [f"L{n}@5-", f"L{n}@think"])
                self.assertEqual(times[:5], ["@1", "@2", "@3", "@4", "@think1" if 1 in said[:4] else "@5"])
                model = make()
                normal = by_hand(make(), {})
                wanted = by_hand(model, {4: lambda: silence(model.model.layers[n - 1])})
                self.assertEqual(said, wanted[0])
                self.assertTrue(tiny.same(chances, wanted[1]))
                self.assertTrue(tiny.same(chances[:4], normal[1][:4]))
                self.assertFalse(tiny.same(chances[4], normal[1][4]))

    def test_and_back_on(self):
        for make in (tiny.qwen4, tiny.qwen35):
            model = make()
            layer = model.model.layers[3]
            kept = dict(tiny.nn.utils.tree_flatten(layer.parameters()))
            wanted = by_hand(
                model, {4: lambda: silence(layer), 7: lambda: layer.load_weights(list(kept.items()), strict=False)}
            )
            said, chances, _ = scores(self.lab_of(make()), ["L4@5-7"])
            self.assertEqual(said, wanted[0])
            self.assertTrue(tiny.same(chances, wanted[1]))

    def test_the_first_word_is_chosen_by_the_last_step_of_the_prompt(self):
        """With the prompt cut there, `@read` and `@answer` are changes of the weights at the cut, bit for bit."""
        for make in (tiny.qwen4, tiny.qwen35):
            lab, cut = self.lab_of(make()), len(PROMPT) - 1
            for off in ("L4@answer", "L4@read"):
                with self.subTest(off, model=make.__name__):
                    model = make()
                    layer = model.model.layers[3]
                    kept = dict(tiny.nn.utils.tree_flatten(layer.parameters()))
                    changes = {
                        "L4@answer": {0: lambda: silence(layer)},
                        "L4@read": {
                            "read": lambda: silence(layer),
                            0: lambda: layer.load_weights(list(kept.items()), strict=False),
                        },
                    }[off]
                    wanted = by_hand(model, changes, cut=cut)
                    with mock.patch.object(talk, "BLOCK", cut):
                        said, chances, _ = scores(lab, [off])
                    self.assertEqual(said, wanted[0])
                    self.assertTrue(tiny.same(chances, wanted[1]))
                    # In one block the border lies inside it. Only the library's rounding differs then.
                    self.assertLess(mx.abs(scores(lab, [off])[1] - wanted[1]).max().item(), 1e-5)

    def test_only_in_the_thought(self):
        """The mark that ends the thought is chosen by the changed model, the word after it by the normal one."""
        lab = self.lab_of(tiny.qwen4())
        prompt = PROMPT[:-1]
        model = tiny.qwen4()
        layer = model.model.layers[3]
        kept = dict(tiny.nn.utils.tree_flatten(layer.parameters()))
        silence(layer)
        end = by_hand(model, {}, prompt=prompt)[0][3]  # the fourth word of the thought plays `</think>`
        with (
            mock.patch("openqwen.when.marks", return_value=(1, end)),
            mock.patch("openqwen.run.marks", return_value=(1, end)),
        ):
            with mock.patch.object(talk, "BLOCK", len(prompt) - 1):
                said, chances, times = scores(lab, ["L4@think"], {"thinking": True})
        first = said.index(end)
        layer.load_weights(list(kept.items()), strict=False)
        wanted = by_hand(
            model,
            {0: lambda: silence(layer), first + 1: lambda: layer.load_weights(list(kept.items()), strict=False)},
            prompt=prompt,
            cut=len(prompt) - 1,
        )
        self.assertEqual(said, wanted[0])
        self.assertTrue(tiny.same(chances, wanted[1]))
        self.assertEqual(times[first : first + 2], [f"@think{first + 1}", "@1"])

    def test_every_kind_of_switch(self):
        """At every step the timed switch is the switch without a time, or nothing. Those are proven against weights."""
        for make, offs in ((tiny.qwen4, QWEN4), (tiny.qwen35, DENSE), (lambda: tiny.qwen4(bits=4), QWEN4[6:9])):
            lab = self.lab_of(make())
            for off in offs:
                with self.subTest(off):
                    said, chances, _ = scores(lab, [f"{off}@4-8"])
                    model, points = lab.language_model, lab.points
                    model._position_ids = model._rope_deltas = None
                    cache, ids = model.make_cache(), PROMPT
                    for i in range(12):
                        with points.listening(*(Switches([off], points).pairs if 3 <= i < 8 else ())):
                            out = model(mx.array([ids]), cache=cache, logits_to_keep=1).logits[0, -1]
                            mx.eval(out, [c.state for c in cache])
                        self.assertTrue(tiny.same(chances[i], mx.softmax(out.astype(mx.float32))), i)
                        ids = [said[i]]
                    normal = scores(lab, [])[1]
                    self.assertTrue(tiny.same(normal[:3], chances[:3]))
                    if not off.endswith(
                        "k_layernorm"
                    ):  # at work only once the text is longer than what the attention may see
                        self.assertFalse(tiny.same(normal[3], chances[3]))

    def test_switches_of_several_times_on_one_part(self):
        """Factors multiply where their times meet, a held value beats a factor, and off beats both, each in its time only."""
        lab = self.lab
        for off, same in [
            (["L2.mlp*2", "L2.mlp*3@4-6"], {0: ["L2.mlp*2"], 3: ["L2.mlp*6"], 6: ["L2.mlp*2"]}),
            (["L2.S.N0-63=2@4-", "L2.S.N0-63*3"], {0: ["L2.S.N0-63*3"], 3: ["L2.S.N0-63=2"]}),
            (["L2.S.N0-63@4-", "L2.S.N0-63=2"], {0: ["L2.S.N0-63=2"], 3: ["L2.S.N0-63"]}),
            (["L2.S.N0-63=2@4-", "L2.S.N0-63"], {0: ["L2.S.N0-63"]}),
            (["L1.E0-2.route@1-3", "L1.E3-5.route@4-"], {0: ["L1.E0-2.route"], 3: ["L1.E3-5.route"]}),
        ]:
            with self.subTest(off), mock.patch.object(talk, "BLOCK", len(PROMPT) - 1):
                said, chances, _ = scores(lab, off)
                model, points = lab.language_model, lab.points
                model._position_ids = model._rope_deltas = None
                cache = model.make_cache()
                steady = [o for o in off if "@" not in o]
                with points.listening(*Switches(steady, points).pairs):
                    mx.eval(model(mx.array([PROMPT[:-1]]), cache=cache).logits, [c.state for c in cache])
                ids, now = PROMPT[-1:], []
                for i in range(12):
                    now = same.get(i, now)
                    with points.listening(*Switches(now, points).pairs):
                        out = model(mx.array([ids]), cache=cache).logits[0, -1]
                        mx.eval(out, [c.state for c in cache])
                    self.assertTrue(tiny.same(chances[i], mx.softmax(out.astype(mx.float32))), i)
                    ids = [said[i]]
        with self.assertRaisesRegex(AddressError, "at least one expert"):
            lab.check(["L1.E0-3.route@3-9", "L1.E4-5.route@9-"])
        lab.check(["L1.E0-3.route@3-9", "L1.E4-5.route@10-"])

    def test_two_sides_part_not_before_the_time(self):
        events = []
        self.lab.compare(ASK, ["L4.mlp*-3@5-"], {"max_tokens": 12}, events.append, None)
        shifts = [e["shift"] for e in events if "shift" in e]
        self.assertEqual(shifts[:4], [0] * 4)
        self.assertGreater(shifts[4], 0)
        self.assertGreaterEqual(next(e["i"] for e in events if e["event"] == "parted"), 4)

    def test_a_push_with_a_time(self):
        push = {"layer": 2, "from": "w5 w6 w7", "to": "w50 w60", "strength": 3}
        normal, always = scores(self.lab, []), scores(self.lab, [], {"push": [push]})
        later = scores(self.lab, [], {"push": [{**push, "when": "@4-"}]})
        self.assertTrue(tiny.same(later[1][:3], normal[1][:3]))
        self.assertFalse(tiny.same(later[1][3], normal[1][3]))
        self.assertNotEqual(always[0], later[0])
        with self.assertRaises(PushError):
            scores(self.lab, [], {"push": [{**push, "when": "later"}]})

    def test_a_look_afterwards_sees_what_was_there(self):
        """One pass over prompt and answer finds the borders by itself, also in a Lab that never saw the prompt."""
        for off in (["L4@5-"], ["L4@answer"], ["L4@read"], ["L1-5~0.5@4-9"], ["L2.mlp~1#3"]):
            said, chances, _ = scores(self.lab, off)
            for lab in (self.lab, self.lab_of(self.lab.language_model)):
                for i in (2, 4, 9):
                    seen = lens.look(lab, PROMPT + said, len(PROMPT) + i, off)
                    self.assertAlmostEqual(seen["layers"][-1]["p_of_token"], chances[i, said[i]].item(), places=4)

    def test_where_a_prompt_ends(self):
        lab = self.lab_of(self.lab.language_model)
        self.assertEqual(prompt_length(lab, [*PROMPT, 50, 60]), len(PROMPT))
        self.assertEqual(prompt_length(lab, [*PROMPT, 50, *PROMPT[:-1], 60]), 2 * len(PROMPT))
        self.assertGreater(prompt_length(lab, [50, 60]), 2)
        lab.prompts = [
            PROMPT,
            [*PROMPT, 50, 60, 70, *PROMPT],
        ]  # the talk went on, and then the first answer is looked at
        self.assertEqual(prompt_length(lab, [*PROMPT, 50, 60]), len(PROMPT))

    def test_what_a_kept_state_is_good_for(self):
        """Word n of the answer is chosen at the earliest n - 1 steps after the prompt's last one."""
        push = {"layer": 2, "from": "w5", "to": "w6", "when": "9-"}
        for off, pushed, starts in [
            (["L4@5-", "L3@7"], [], len(PROMPT) + 3),
            (["L4@5-"], [push], len(PROMPT) + 3),
            (["L4@5-", "L3@read"], [], 0),
            (["L4@5-", "L3"], [], 0),
        ]:
            pairs = run.Answer(self.lab, ASK, off, {"push": pushed}).pairs
            self.assertEqual({listener.keeps for _, listener in pairs}, {False})
            self.assertEqual(min(getattr(listener, "starts", 0) for _, listener in pairs), starts)
        self.assertTrue(all(getattr(f, "keeps", True) for _, f in run.Answer(self.lab, ASK, ["L4~1"], {}).pairs))

    def test_nothing_of_ours_runs_without_a_time_and_noise(self):
        self.assertEqual(run.Answer(self.lab, ASK, [], {}).pairs, [])
        names = [name for name, _ in run.Answer(self.lab, ASK, ["L2.attn", "L3.E1"], {}).pairs]
        self.assertEqual(names, ["L2.attn.out", "L3.experts"])


if __name__ == "__main__":
    unittest.main()
