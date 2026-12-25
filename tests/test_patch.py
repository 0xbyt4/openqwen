"""States of one run in another, against a small calculation that knows nothing of points: a layer or a part is wrapped by hand, and every
word is computed from the whole text again, with no cache."""

import json
import tempfile
import threading
import unittest

import mlx.core as mx

import tests.tiny as tiny
from openqwen import patch
from openqwen.load import Lab
from tests.test_load import write_tokenizer
from tests.test_run import greedy
from tools.by_hand import by_hand

A = "w5 w77 w41 w100 w8 w23 w64 w90 w11 w70"
B = "w120 w3 w99 w41 w56 w20 w61"
MAKES = (tiny.qwen4, tiny.qwen35, tiny.qwen35_experts)


def silence_mlp(model, n):
    mlp = model.model.layers[n - 1].mlp
    for down in [mlp.switch_mlp.down_proj, mlp.shared_expert.down_proj] if "switch_mlp" in mlp else [mlp.down_proj]:
        down.weight = down.weight * 0


def ask(text):
    return [{"role": "user", "content": text}]


class PatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer

        with tempfile.TemporaryDirectory() as folder:
            write_tokenizer(folder)
            cls.tokenizer = AutoTokenizer.from_pretrained(folder)
        frame = "{% if add_generation_prompt %}w10 <think> </think>{% endif %}"
        cls.tokenizer.chat_template = "{% for m in messages %}w9 {{ m.content }} {% endfor %}" + frame

    def lab(self, model):
        return Lab("tiny", model, self.tokenizer, set())

    def events(self, call, *args, stop=None, **rest):
        events = []
        call(*args, events.append, stop or threading.Event(), **rest)
        json.dumps(events, allow_nan=False)
        return events

    def damage(self, lab, off, **rest):
        return self.events(patch.damage, lab, ask(A), off, {}, **rest)

    def transplant(self, lab, a=A, b=B, **rest):
        return self.events(patch.transplant, lab, a, b, {}, **rest)

    def test_every_healthy_state_given_back_is_the_healthy_run(self):
        for make in MAKES:
            lab = self.lab(make())
            count = len(lab.points.parts)
            off = ["L2.mlp", f"L{count}.attn"]
            prompt, _ = patch._question(lab, ask(A), False)
            healthy = greedy(make(), prompt, 8)
            broken = patch._say(lab, prompt, lab.listeners(off), 8, None)
            self.assertNotEqual(healthy, broken)
            for way in ("all", "attn"):  # of the parts, the attention alone leaves the other damage in
                told = self.events(
                    patch.heal, lab, ask(A), off, {"max_tokens": 8}, layer=list(range(1, count + 1)), way=way
                )
                said = [e["id"] for e in told if e["event"] == "token"]
                (self.assertEqual if way == "all" else self.assertNotEqual)(said, healthy)
            scan = patch.Scan(lab, ask(A), off, {}, 4, None)
            pairs = [(point, patch._known(point, scan.healthy_states)[1]) for point in scan.broken_states]
            self.assertTrue(tiny.same(scan.chances(scan.off, *pairs), scan.healthy))
            wanted = mx.softmax(by_hand(make(), scan.tokens)[0][-4:].astype(mx.float32), axis=-1, precise=True)
            self.assertTrue(tiny.same(scan.healthy, wanted))

    def test_a_state_put_where_it_came_from_changes_nothing(self):
        for make in MAKES:
            lab = self.lab(make())
            prompt, _ = patch._question(lab, A, False)
            pairs = lab.listeners(["L1.mlp"])
            plain = list(patch.Graft(lab, None, {}, prompt, pairs, [], [None] * len(prompt), False).words(8, None))
            points = [f"L{n}.out" for n in lab.points.parts]
            for follow in (False, True):
                giver = patch.Reader(lab, pairs)
                states = giver.keep(points, prompt)
                places = list(range(len(prompt)))
                graft = patch.Graft(lab, giver, states, prompt, pairs, points, places, follow)
                got = list(graft.words(8, None))
                self.assertEqual([t for t, _ in got], [t for t, _ in plain])
                self.assertTrue(all(tiny.same(x, y) for (_, x), (_, y) in zip(got, plain)))
            rows = self.transplant(lab, b=A, off=["L1.mlp"], words=4)
            self.assertEqual({r["says"] for r in rows if r["event"] == "place"}, {"taker"})
            self.assertEqual({r["like_taker"] for r in rows if r["event"] == "place"}, {1.0})

    def test_what_is_given_back_against_wrapped_layers(self):
        for make in MAKES:
            lab = self.lab(make())
            count = len(lab.points.parts)
            scan = patch.Scan(lab, ask(A), ["L2.mlp"], {}, 4, None)
            healthy, broken = make(), make()
            silence_mlp(broken, 2)
            whole = range(len(scan.tokens))
            ways = {
                "all": whole,
                "question": whole[: scan.edge],
                "answer": whole[scan.edge :],
                "attn": whole,
                "mlp": whole,
                3: [3],
            }

            def chances(scores):
                return mx.softmax(scores[-4:].astype(mx.float32), axis=-1, precise=True)

            right = chances(by_hand(healthy, scan.tokens)[0])
            wrong = chances(by_hand(broken, scan.tokens)[0])
            far = mx.abs(wrong - right).sum()
            for n in range(1, count + 1):
                for way, places in ways.items():
                    _, given = by_hand(healthy, scan.tokens, n, way)
                    scores, _ = by_hand(broken, scan.tokens, n, way, places, given)
                    wanted = 1 - (mx.abs(chances(scores) - right).sum() / far).item()
                    with self.subTest(make=make.__name__, n=n, way=way):
                        self.assertAlmostEqual(scan.give_back(n, way)["recovered"], wanted, places=4)

    def test_the_scan_in_words(self):
        lab = self.lab(tiny.qwen4())
        events = self.damage(lab, ["L2.mlp"], words=4)
        self.assertEqual([e["event"] for e in events], ["start"] + ["place"] * 25 + ["end"])
        rows = {(e["layer"], e["way"]): e["recovered"] for e in events[1:-1]}
        self.assertEqual([rows[n, "all"] for n in range(1, 6)], [0, 1, 1, 1, 1])
        self.assertEqual((rows[2, "mlp"], rows[5, "answer"], rows[5, "question"]), (1, 1, 0))
        self.assertEqual(events[-1]["whole_from"], 2)

    def test_a_transplant_against_a_whole_text_read_again_for_each_word(self):
        for make in MAKES:
            lab = self.lab(make())
            hand = make()
            a, edge_a = patch._question(lab, A, False)
            b, edge_b = patch._question(lab, B, False)
            self.assertNotEqual(len(a), len(b))
            for take, places in {
                "end": dict(zip(range(edge_b, len(b)), range(edge_a, len(a)))),
                "all": {j: j + len(a) - len(b) for j in range(len(b)) if j + len(a) - len(b) >= 0},
                "word": {4: 3},
            }.items():
                given = {"from": "w41", "to": "w41"} if take == "word" else take
                start, *rows, _ = self.transplant(lab, take=given, words=4, follow=False)
                self.assertNotEqual(start["giver"], start["taker"])
                for n, row in enumerate(rows, start=1):
                    _, states = by_hand(hand, a, n, "all")
                    said = []
                    for _ in range(4):
                        text = b + said
                        moved = mx.zeros((1, len(text), states.shape[-1]))
                        for j, i in places.items():
                            moved[:, j] = states[:, i]
                        scores, _ = by_hand(hand, text, n, "all", places, moved)
                        said.append(mx.argmax(scores[-1]).item())
                    with self.subTest(make=make.__name__, take=take, n=n):
                        self.assertEqual(row["text"], self.tokenizer.decode(said))

    def test_a_giver_that_reads_along(self):
        lab, hand = self.lab(tiny.qwen4()), tiny.qwen4()
        a, _ = patch._question(lab, A, False)
        b, edge_b = patch._question(lab, B, False)
        start, *rows, _ = self.transplant(lab, words=4, follow=True)
        for n, row in enumerate(rows, start=1):
            said = []
            for _ in range(4):
                _, states = by_hand(hand, a + said, n, "all")
                shift = len(a) - len(b)
                moved = mx.concatenate(
                    [mx.zeros((1, max(0, -shift), states.shape[-1])), states[:, max(0, shift) :]], axis=1
                )
                scores, _ = by_hand(hand, b + said, n, "all", range(edge_b, len(b) + len(said)), moved)
                said.append(mx.argmax(scores[-1]).item())
            self.assertEqual(row["text"], self.tokenizer.decode(said))
        self.assertEqual(rows[-1]["text"], start["giver"])

    def test_a_share_of_nothing_and_of_all(self):
        lab = self.lab(tiny.qwen4())
        none = [r for r in self.transplant(lab, share=0, words=4) if r["event"] == "place"]
        self.assertEqual({r["says"] for r in none}, {"taker"})
        whole, half = (self.transplant(lab, share=s, words=4, layers=[5])[1] for s in (1.0, 0.5))
        self.assertEqual(whole["like_giver"], 1)
        self.assertNotEqual(half["like_giver"], whole["like_giver"])

    def test_a_healed_free_answer_against_layers_called_one_by_one(self):
        """`heal` for a part of the words. Here the layers are called in a loop, two models side by side, the whole text for each new word."""

        def walk(model, state, tokens, first, last):
            for layer in model.model.layers[first:last]:
                mask = None if layer.is_linear else "causal"
                places = mx.arange(len(tokens))[None]
                more = (mx.array([tokens]),) if state.shape[-1] > 64 else ()
                state = layer(state, *more, mask=mask, cache=None, position_ids=places)
            return state

        def begin(model, tokens):
            state = model.model.embed_tokens(mx.array([tokens]))
            return mx.tile(state, (1, 1, 4)) if hasattr(model.model, "hyper_connection_mixer") else state

        for make in (tiny.qwen4, tiny.qwen35):
            lab, healthy, broken = self.lab(make()), make(), make()
            silence_mlp(broken, 2)
            settle = getattr(healthy.model, "hyper_connection_mixer", None) or healthy.model.norm
            prompt, edge = patch._question(lab, ask(A), False)
            answers = set()
            for n in (2, 4):
                for way in ("question", "answer", "all"):
                    said = []
                    for _ in range(5):
                        text = prompt + said
                        good, bad = (walk(m, begin(m, text), text, 0, n) for m in (healthy, broken))
                        at = mx.arange(len(text))[None, :, None]
                        mine = at < edge if way == "question" else at >= edge if way == "answer" else at >= 0
                        end = walk(broken, mx.where(mine, good, bad), text, n, None)
                        said.append(mx.argmax(healthy.lm_head(settle(end))[0, -1]).item())
                    told = self.events(patch.heal, lab, ask(A), ["L2.mlp"], {"max_tokens": 5}, layer=n, way=way)
                    with self.subTest(make=make.__name__, n=n, way=way):
                        self.assertEqual([e["id"] for e in told if e["event"] == "token"], said)
                    answers.add(tuple(said))
            self.assertGreater(len(answers), 1)

    def test_what_cannot_be_done_is_said_before_the_first_event(self):
        lab = self.lab(tiny.qwen35())
        for call in (
            lambda: self.damage(lab, []),
            lambda: self.damage(lab, ["L2.mlp"], ways=["left"]),
            lambda: self.damage(lab, ["L2.mlp"], layers=[7]),
            lambda: self.damage(lab, ["L2.mlp"], words=0),
            lambda: self.transplant(lab, take={"from": "w5", "to": "w77"}),
            lambda: self.transplant(lab, take="start"),
            lambda: self.transplant(lab, share="much"),
            lambda: self.transplant(lab, a=" ".join(["w5"] * 600)),
        ):
            with self.assertRaises(patch.PatchError):
                call()

    def test_a_switch_with_a_time_works_in_its_time(self):
        """Off from the third word of the answer on: the damage begins there, the free answers are those of a run, and healing is whole."""
        off = ["L2.mlp@3-", "L3.attn~0.5#4@3-"]
        for make in MAKES:
            lab = self.lab(make())
            every = list(lab.points.parts)
            scan = patch.Scan(lab, ask(A), off, {}, 6, None)
            self.assertEqual(scan.moved_at[:2], [0, 0])
            self.assertGreater(scan.moved_at[2], 0)
            self.assertEqual(scan.give_back(3, "all")["recovered"], 1)
            told, asked = {}, ask(A)
            for name, call, rest in (
                ("healthy", lambda *a: lab.run(asked, [], {"max_tokens": 6}, *a), {}),
                ("broken", lambda *a: lab.run(asked, off, {"max_tokens": 6}, *a), {}),
                ("healed", lambda *a, **k: lab.heal(asked, off, {"max_tokens": 6}, *a, **k), {"layer": every}),
            ):
                told[name] = [(e["id"], e["p"]) for e in self.events(call, **rest) if e["event"] == "token"]
            self.assertNotEqual(told["healthy"], told["broken"])
            self.assertEqual(told["healthy"], told["healed"])
            self.assertEqual(scan.said["broken"], self.tokenizer.decode([i for i, _ in told["broken"]]))
            self.transplant(lab, off=off, words=4)

    def test_the_chances_are_compared_where_the_own_answers_part(self):
        class Told(patch.Heard):
            def __init__(self, said):
                self.said, self.chances = said, [mx.eye(9)[t] for t in said]

        giver, taker = Told([1, 2, 3, 4]), Told([1, 2, 5])
        self.assertEqual((giver.parts(taker), giver.parts(Told([1, 2])), giver.parts(giver)), (2, 1, 3))
        self.assertEqual((giver.far(taker, 1), giver.far(taker, 2)), (0, 1))

    def test_stop(self):
        lab = self.lab(tiny.qwen35())
        for call in (lambda **k: self.damage(lab, ["L2.mlp"], **k), lambda **k: self.transplant(lab, **k)):
            stop = threading.Event()
            stop.set()
            self.assertEqual([e.get("reason") for e in call(stop=stop)], ["stopped"])


if __name__ == "__main__":
    unittest.main()
