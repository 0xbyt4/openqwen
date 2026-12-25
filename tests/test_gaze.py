"""What a head looked at, against separate calculations, on small models with random weights."""

import json
import unittest

import mlx.core as mx
import numpy as np

from openqwen import gaze, habits
from openqwen.inside import Inside
from openqwen.when import Clock
from tests import test_run, tiny
from tests.test_look import in_float32, inside
from tests.test_when import scores

TOKENS = tiny.TOKENS * 3
AT = 60  # the said word; the model stands at the word before it
HERE = AT - 1


def models():
    yield "dense", tiny.qwen35()
    yield "dense, 16 bits", tiny.qwen35(mx.bfloat16)
    yield "experts", tiny.qwen35_experts()
    yield "streams", tiny.qwen4()
    yield "streams, 4 bits", tiny.qwen4(bits=4)


def attention(model, n):
    layer = model.model.layers[n - 1]
    return layer.linear_attn if layer.is_linear else layer.self_attn


def told(ins, name, tokens=TOKENS, off=()):
    """What a point says when the text is read in one go."""
    kept = []
    mx.eval(ins.forward(tokens, (name, lambda n, v, a: kept.append(v)), off=off))
    return np.array(kept[0][0].astype(mx.float32))


class Weights(unittest.TestCase):
    def test_weights_times_values_are_the_heads_output(self):
        """The values come from the weight tables by plain NumPy, the output from the library's own pass."""
        for name, model in models():
            ins = inside(model)
            loose = 0.02 if "bits" in name else 1e-3
            glance = gaze.read(ins, TOKENS, AT)
            for n in glance.reading.modules:
                with self.subTest(name, layer=n):
                    module = attention(model, n)
                    out = told(ins, f"L{n}.attn.heads")[HERE]
                    glance.weigh([n])
                    w = np.array(glance.weights[n])
                    x = told(ins, f"L{n}.attn.in")[:AT]
                    if glance.reading.linear[n]:
                        made = x @ np.array(gaze._rows(module.in_proj_qkv)).T
                        kernel = np.array(module.conv1d.weight[:, :, 0].astype(mx.float32))
                        padded = np.concatenate([np.zeros((3, made.shape[1])), made])
                        mixed = sum(padded[i : i + AT] * kernel[:, i] for i in range(4))
                        v = (mixed / (1 + np.exp(-mixed)))[:, 2 * module.key_dim :].reshape(AT, module.num_v_heads, -1)
                        y = np.einsum("ht,thd->hd", w, v)
                        opening = (x[HERE] @ np.array(gaze._rows(module.in_proj_z)).T).reshape(y.shape)
                        opening = (
                            opening / (1 + np.exp(-opening)) if "streams" not in name else 1 / (1 + np.exp(-opening))
                        )
                        scale = np.array(module.norm.weight.astype(mx.float32)) / np.sqrt(
                            (y**2).mean(-1, keepdims=True) + module.norm.eps
                        )
                        mine = y * scale * opening
                    else:
                        v = (x @ np.array(gaze._rows(module.v_proj)).T).reshape(AT, module.num_key_value_heads, -1)
                        v = np.repeat(v, module.num_attention_heads // module.num_key_value_heads, axis=1)
                        asked = (x[HERE] @ np.array(gaze._rows(module.q_proj)).T).reshape(
                            module.num_attention_heads, -1
                        )
                        mine = np.einsum("ht,thd->hd", w, v) / (1 + np.exp(-asked[:, asked.shape[1] // 2 :]))
                        np.testing.assert_allclose(w.sum(-1), 1, atol=1e-5)
                    miss = np.linalg.norm(mine - out, axis=-1) / np.linalg.norm(out, axis=-1)
                    self.assertLess(miss.max(), loose)
                    self.assertLess(glance.check(n).max().item(), loose)

    def test_the_check_sees_a_wrong_weight(self):
        ins = inside(tiny.qwen4())
        for n in (1, 3):
            glance = gaze.read(ins, TOKENS, AT)
            glance.weigh([n])
            glance.weights[n] = glance.weights[n][:, ::-1]
            self.assertGreater(glance.check(n).min().item(), 0.05)
            ins.kept.clear()

    def test_what_was_fetched_adds_up_to_what_the_attention_added(self):
        """The pieces of all words, sent through the last projection and summed, are the attention's output, with switches too."""
        for name, model in models():
            ins = inside(model)
            for off in ([], ["L1-4.attn.H1", "L1-4.attn.H2*3", "L2.attn*0.5"]):
                glance = gaze.read(ins, TOKENS, AT, off)
                for n in glance.reading.modules:
                    with self.subTest(name, layer=n, off=off):
                        module = attention(model, n)
                        last = np.array(gaze._rows(module.out_proj if glance.reading.linear[n] else module.o_proj))
                        pieces = np.array(glance.pieces(n))
                        into = pieces.transpose(1, 0, 2).reshape(AT, -1) @ last.T
                        out = told(ins, f"L{n}.attn.heads", off=off)[HERE].reshape(-1) @ last.T
                        self.assertLess(np.linalg.norm(into.sum(0) - out) / np.linalg.norm(out), 0.02)
                        np.testing.assert_allclose(
                            np.array(glance.fetched(n)), np.linalg.norm(into, axis=-1), rtol=0.02, atol=1e-4
                        )
                        by_heads = np.array(glance.fetched_by_heads(n))
                        for h in (0, 1):
                            alone = np.zeros_like(pieces)
                            alone[h] = pieces[h]
                            size = np.linalg.norm(alone.transpose(1, 0, 2).reshape(AT, -1) @ last.T, axis=-1)
                            np.testing.assert_allclose(by_heads[h], size, rtol=0.02, atol=1e-3)

    def test_every_place_of_one_reading_is_the_reading_of_the_shorter_text(self):
        ins = inside(tiny.qwen4())
        for at in (2, 9, 30, 72):
            whole = gaze.gaze(ins, TOKENS, at, start=1, layer=3, head=2)
            one = ins.kept["gaze"][1]
            short = gaze.gaze(
                Inside(ins.model, ins.points, ins.tokenizer, ins.changes), TOKENS[:at], at, layer=3, head=2
            )
            np.testing.assert_allclose(whole["looked"], short["looked"], atol=1e-4)
            self.assertIs(ins.kept["gaze"][1], one)

    def test_long_texts_are_read_in_blocks(self):
        for make in (tiny.qwen35, tiny.qwen4):
            ins = inside(make())
            tokens = (TOKENS * 20)[:1300]
            for position in (1290, 700, 511, 512, 513):
                self.assertLess(gaze.gaze(ins, tokens, position, start=position)["check"], 5e-3)


class Index(unittest.TestCase):
    def test_what_the_index_left_out_is_what_the_model_did_not_see(self):
        """With the words that were left out put back, or with others left out, the output is not the model's any more."""
        model = tiny.qwen4()
        ins = inside(model)
        found = gaze.gaze(ins, TOKENS, AT, layer=3)
        gone = np.zeros(AT, bool)
        for a, b in found["left_out"]:
            gone[a : b + 1] = True
        self.assertEqual(AT - gone.sum(), 8)  # its budget: two blocks of four words
        self.assertTrue(all((np.array(found["looked"]) == 0) == gone))
        glance = ins.kept["gaze"][1].look(HERE)
        self.assertLess(glance.check(3).max().item(), 1e-3)
        reading, module = glance.reading, attention(model, 3)
        for seen in (None, mx.array(np.roll(~gone, 4))):
            glance.weights[3] = gaze.attend(
                module, reading.queries[3][0][HERE - reading.first], reading.keys(3)[0][:, :AT], seen
            )
            self.assertGreater(glance.check(3).min().item(), 0.05)

    def test_a_short_text_loses_nothing(self):
        self.assertEqual(gaze.gaze(inside(tiny.qwen4()), TOKENS, 8, layer=3)["left_out"], [])


class Mattered(unittest.TestCase):
    def test_a_linear_head_without_a_word_is_the_librarys_own_with_a_mask(self):
        for name, model in models():
            if "bits" in name:
                continue
            ins = inside(model)
            glance = gaze.read(ins, TOKENS, AT)
            module = attention(model, 1)
            x = glance.reading.inputs[1][None, :AT]
            places = [0, 1, 17, 40, HERE - 4]
            mine = glance.without(1, [None, *places])
            z = module.in_proj_z(x[:, -1:]).reshape(1, 1, *mine.shape[1:])
            for place, y in zip([None, *places], mine):
                with self.subTest(name, place=place):
                    kept = []
                    mask = None if place is None else mx.arange(AT)[None] != place
                    with ins.points.listening(("L1.attn.heads", lambda n, v, a: kept.append(v[0, -1]))):
                        module(x, mask=mask)
                    np.testing.assert_allclose(
                        np.array(module.norm(y[None, None], z)[0, 0]), np.array(kept[0]), atol=2e-3
                    )

    def test_a_full_head_without_a_word_shares_its_weight_among_the_rest(self):
        ins = inside(tiny.qwen35())
        glance = gaze.read(ins, TOKENS, AT)
        glance.weigh([3])
        w, v = np.array(glance.weights[3][1]), np.repeat(np.array(glance.reading.keys(3)[1]), 2, axis=0)[1, :AT]
        w[17] = 0
        gate = np.array(glance.reading.queries[3][1][HERE - glance.reading.first][1])
        np.testing.assert_allclose(np.array(glance.without(3, [17])[0][1]), (w / w.sum()) @ v * gate, atol=1e-4)

    def test_hiding_nothing_changes_nothing(self):
        for name, model in models():
            ins = inside(model)
            for off in ([], ["L2.attn.H1", "L1.mlp*2"]):
                plain = np.array(mx.softmax(ins.forward(TOKENS[:AT], logits=True, off=off)[-1].astype(mx.float32)))
                for layer, head in ((1, 0), (3, None), (None, None)):
                    with self.subTest(name, layer=layer, off=off):
                        found = gaze.mattered(ins, TOKENS, AT, off, layer=layer, head=head)
                        self.assertAlmostEqual(found["p"], float(plain[TOKENS[AT]]), delta=0.03 * plain.max())
                        json.dumps(found)

    def test_a_word_that_the_index_left_out_matters_nothing_to_the_head(self):
        ins = inside(tiny.qwen4())
        gone = gaze.gaze(ins, TOKENS, AT, layer=3)["left_out"][0][0]
        row = gaze.mattered(ins, TOKENS, AT, layer=3, places=[gone])["rows"][0]
        self.assertLess(row["moved"], 1e-6)

    def test_the_whole_head_gone_is_the_switch(self):
        ins = inside(tiny.qwen35())
        found = gaze.mattered(ins, TOKENS, AT, layer=3, head=1, places=[2])
        plain = mx.softmax(ins.forward(TOKENS[:AT], logits=True, off=["L3.attn.H1"])[-1])[TOKENS[AT]].item()
        self.assertAlmostEqual(found["without"], plain, places=5)

    def test_a_taken_word_is_the_shorter_text(self):
        ins = inside(tiny.qwen35())
        found = gaze.mattered(ins, TOKENS, AT, places=[4])
        plain = mx.softmax(ins.forward(TOKENS[:4] + TOKENS[5:AT], logits=True)[-1])[TOKENS[AT]].item()
        self.assertAlmostEqual(found["rows"][0]["p"], plain, places=5)


class Habits(unittest.TestCase):
    def test_all_places_at_once_are_the_places_one_by_one(self):
        for name, model in models():
            ins = inside(model)
            for n, table in habits.everywhere(ins, TOKENS):
                for position in (1, 9, 40, 72):
                    with self.subTest(name, layer=n, position=position):
                        glance = gaze.read(ins, TOKENS, position, start=1)
                        glance.weigh([n])
                        w = np.abs(np.array(glance.weights[n]))
                        if glance.reading.linear[n] or "streams" not in name:  # the index is not used for the tables
                            np.testing.assert_allclose(
                                table[:, position - 1, :position], w / w.sum(-1, keepdims=True), atol=0.02
                            )

    def test_a_rule_names_the_words_that_it_says(self):
        table = habits.rules(inside(tiny.qwen35()), [5, 9, 101, 5, 9, 7])
        named = {kind: [np.flatnonzero(row).tolist() for row in rule] for kind, rule in table.items()}
        self.assertEqual(named["after"], [[], [], [], [1], [2], []])
        self.assertEqual(named["same"], [[], [], [], [0], [1], []])
        self.assertEqual(named["before"], [[], [0], [1], [2], [3], [4]])
        self.assertEqual(named["marks"], [[], [], [2], [2], [2], [2]])
        self.assertEqual(named["back 2"][4], [2])

    def test_random_weights_have_few_habits_and_the_answer_can_be_sent(self):
        found = habits.habits(inside(tiny.qwen35()))
        json.dumps(found)
        self.assertEqual(found["asked"], 24)


class Asked(unittest.TestCase):
    def test_an_answer_can_be_sent_and_the_model_stays_as_it_was(self):
        for name, model in models():
            with self.subTest(name):
                before = tiny.forward(model)
                ins = inside(model)
                for layer, head in ((None, None), (1, None), (3, 1)):
                    found = gaze.gaze(ins, TOKENS, AT, layer=layer, head=head, texts=True)
                    json.dumps(found, allow_nan=False)
                    self.assertEqual(len(found["looked"]), AT)
                    self.assertEqual(len(found["texts"]), len(found["kinds"]))
                    gaze.mattered(ins, TOKENS, AT, layer=layer, head=head)
                self.assertTrue(tiny.same(before, tiny.forward(model)))

    def test_mistakes_are_sentences(self):
        ins = inside(tiny.qwen35())
        for wrong in ({"position": 0}, {"position": 99}, {"layer": 9}, {"layer": 1, "head": 4}, {"head": 1}):
            with self.assertRaises(gaze.GazeError):
                gaze.gaze(ins, TOKENS, **{"position": AT, **wrong})
        with self.assertRaises(gaze.GazeError):
            gaze.mattered(ins, TOKENS, AT, places=[AT])
        with self.assertRaises(gaze.GazeError):
            gaze.gaze(ins, [1] * (gaze.LONGEST + 1), 5)


class Times(unittest.TestCase):
    """Switches that are at work only in their time, when the text is read again from its middle or without one of its words."""

    @classmethod
    def setUpClass(cls):
        test_run.RunTest.setUpClass()
        cls.lab = staticmethod(lambda model: test_run.RunTest.lab_of(in_float32(model)))

    OFF = [
        "L2@think",
        "L3.attn@2-",
        "L1.attn.H1-2@3",
        "L3.norm.self_attn.q_norm@2-4",
        "L4.norm.linear_attn.norm@2-",
        "L2.mlp~0.5#7@2-",
    ]

    def test_the_chance_is_the_one_of_the_answer(self):
        lab = self.lab(tiny.qwen4())
        push = [{"layer": 2, "from": "a b c", "to": "d e f", "strength": 3.0, "when": "3-"}]
        said, chances, _ = scores(lab, self.OFF, {"push": push, "max_tokens": 6})
        for i in range(1, 6):
            for layer in (None, 3, 4):
                with self.subTest(word=i, layer=layer):
                    at = len(test_run.PROMPT) + i
                    found = gaze.mattered(
                        lab, test_run.PROMPT + said, at, self.OFF, push, len(test_run.PROMPT), layer=layer, places=[2]
                    )
                    self.assertAlmostEqual(found["p"], chances[i][said[i]].item(), delta=1e-4)
            self.assertLess(
                gaze.gaze(lab, test_run.PROMPT + said, at, self.OFF, push, len(test_run.PROMPT))["check"], 1e-2
            )

    def test_a_missing_word_does_not_move_the_times(self):
        lab, off = self.lab(tiny.qwen4()), self.OFF[:-1]
        said = scores(lab, off, {"max_tokens": 6})[0]
        prompt, i = test_run.PROMPT, 4
        found = gaze.mattered(lab, prompt + said, len(prompt) + i, off, start=len(prompt), places=[3])["rows"][0]["p"]
        short = prompt[:3] + prompt[4:]
        pairs = lab.listeners(off, Clock(lab, short))
        model = lab.language_model
        model._position_ids = model._rope_deltas = None
        with lab.points.listening(*pairs):
            plain = mx.softmax(model(mx.array([short + said[:i]]), cache=model.make_cache()).logits[0, -1])
        self.assertAlmostEqual(found, plain[said[i]].item(), delta=1e-4)


if __name__ == "__main__":
    unittest.main()
