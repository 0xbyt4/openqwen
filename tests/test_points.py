import unittest

import tests.tiny as tiny
import mlx.core as mx

from openqwen.points import Points

MODELS = {
    "qwen4": tiny.qwen4,
    "qwen4, 4 bits": lambda: tiny.qwen4(bits=4),
    "qwen3.5": lambda: tiny.qwen35(mx.bfloat16),
    "qwen3.5 experts": tiny.qwen35_experts,
}


class PointsTest(unittest.TestCase):
    def each(self, check):
        for name, make in MODELS.items():
            with self.subTest(name):
                model = make()
                check(model, Points(model))

    def test_a_reader_at_every_point_changes_no_bit(self):
        def check(model, points):
            for block in (None, 5):
                plain = tiny.forward(model, block=block)
                asked = {}

                def read(name, value, about):
                    asked[name] = asked.get(name, 0) + 1
                    mx.eval(value, [v for v in about.values()])

                with points.listening((points.names, read)):
                    heard = tiny.forward(model, block=block)
                self.assertTrue(tiny.same(plain, heard))
                calls = {None: 9, 5: 12}[block]
                # the indexer norms its keys only when a block of four tokens is full
                rare = {name for name in points.names if name.endswith("indexer.k_layernorm")}
                self.assertEqual(set(asked), set(points.names))
                self.assertEqual({asked[name] for name in asked if name not in rare}, {calls})

        self.each(check)

    def test_values_put_back_as_copies_change_no_bit(self):
        def check(model, points):
            plain = tiny.forward(model)
            with points.listening((points.names, lambda name, value, about: value + 0)):
                self.assertTrue(tiny.same(plain, tiny.forward(model)))

        self.each(check)

    def test_afterwards_the_model_is_the_librarys_again(self):
        def check(model, points):
            before = [(id(m), type(m), "_taps" in vars(m)) for _, m in model.named_modules()]
            with self.assertRaises(ZeroDivisionError):
                with points.listening((points.names, lambda *_: 1 / 0)):
                    tiny.forward(model)
            after = [(id(m), type(m), "_taps" in vars(m)) for _, m in model.named_modules()]
            self.assertEqual(before, after)

        self.each(check)

    def test_only_the_layers_asked_for_are_tapped(self):
        def check(model, points):
            with points.listening(("L2.mlp.out", lambda *_: None)):
                tapped = {p for p, m in model.named_modules() if "_taps" in vars(m)}
            self.assertTrue(tapped)
            self.assertTrue(all(p.startswith("model.layers.1.") for p in tapped), tapped)

        self.each(check)

    def test_listeners_are_asked_in_order(self):
        model = tiny.qwen35()
        points = Points(model)
        seen = []
        with points.listening(("L1.mlp.out", lambda n, v, a: v * 2)):
            with points.listening(("L1.mlp.out", lambda n, v, a: seen.append(v))):
                tiny.forward(model)
        plain = []
        with points.listening(("L1.mlp.out", lambda n, v, a: plain.append(v))):
            tiny.forward(model)
        self.assertTrue(tiny.same(seen[0], plain[0] * 2))

    def test_what_a_value_means(self):
        """Each value is checked against the weights: the library's result follows from it."""
        model = tiny.qwen4()
        points = Points(model)
        got = {}

        def keep(name, value, about):
            got.setdefault(name, (value, about))

        with points.listening((points.names, keep)):
            tiny.forward(model)
        layer = model.model.layers[2]
        value, about = got["L3.experts"]
        down = layer.mlp.switch_mlp.down_proj.weight[about["experts"]]
        experts = (value[..., None, :] * down).sum(-1)
        experts = (experts * about["scores"][..., None]).sum(-2)
        shared, more = got["L3.shared"]
        shared = more["scale"] * (shared @ layer.mlp.shared_expert.down_proj.weight.T)
        out, gates = got["L3.mlp.out"]
        self.assertTrue(mx.allclose(out, experts + shared, atol=1e-4))
        heads = got["L3.attn.heads"][0]
        attention = heads.reshape(*heads.shape[:2], -1) @ layer.self_attn.o_proj.weight.T
        self.assertTrue(mx.allclose(got["L3.attn.out"][0], attention, atol=1e-4))
        state = got["L3.in"][0]
        for part in ("attn", "mlp"):
            added, more = got[f"L3.{part}.out"]
            state = state + (added[..., None, :] * more["gates"][..., None]).reshape(state.shape)
        self.assertTrue(mx.allclose(got["L3.out"][0], state, atol=1e-3))
        self.assertTrue(tiny.same(got["L3.out"][1]["before"], got["L3.in"][0]))


if __name__ == "__main__":
    unittest.main()
