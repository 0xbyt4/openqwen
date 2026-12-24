"""Every kind of switch against a model whose weights were changed by hand. The proof does not use the switches' code."""

import time
import unittest

import mlx.core as mx

import tests.tiny as tiny
from openqwen.address import AddressError, check, parse
from openqwen.points import Points
from openqwen.switches import Switches


def zero(module, where, name="weight"):
    weight = module[name] + 0
    weight[where] = 0
    module[name] = weight


def silence(layer):
    """A layer whose parts all add nothing."""
    zero(layer.linear_attn.out_proj if layer.is_linear else layer.self_attn.o_proj, ...)
    mlp = layer.mlp
    if "switch_mlp" in mlp:
        zero(mlp.switch_mlp.down_proj, ...)
        zero(mlp.shared_expert.down_proj, ...)
    else:
        zero(mlp.down_proj, ...)
    if "ple" in layer:
        zero(layer.ple.value_proj, ...)


class Unnormed(tiny.nn.Module):
    """In the place of a norm: hands on what it gets, times the opened gate if there is one."""

    def __init__(self, gate=None):
        super().__init__()
        self.gate = gate

    def __call__(self, x, z=None):
        return x if z is None else x * self.gate(z)


def times(module, where, factor, name="weight"):
    weight = module[name] + 0
    weight[where] = weight[where] * factor
    module[name] = weight


class SwitchTest(unittest.TestCase):
    def prove(self, make, off, by_hand, exact=True, prompt=16):
        """The switched model answers as the one changed by hand, for a prompt and token by token, and not as the normal one."""
        with self.subTest(off=off):
            model = make()
            points = Points(model)
            normal = tiny.forward(model, prompt)
            with points.listening(*Switches(off, points).pairs):
                switched = tiny.forward(model, prompt)
            self.assertTrue(tiny.same(normal, tiny.forward(model, prompt)), "the model did not come back")
            by_hand(model.model.layers, model)
            wanted = tiny.forward(model, prompt)
            self.assertFalse(bool(mx.allclose(normal, wanted, atol=1e-3)), "the change by hand does nothing")
            if exact:
                self.assertTrue(tiny.same(switched, wanted), mx.abs(switched - wanted).max())
            else:
                self.assertTrue(
                    bool(mx.allclose(switched, wanted, atol=1e-3, rtol=1e-3)), mx.abs(switched - wanted).max()
                )

    def test_dense(self):
        make = tiny.qwen35
        self.prove(make, ["L2.N7"], lambda ls, m: zero(ls[1].mlp.down_proj, (..., 7)))
        self.prove(make, ["L2-3.N7-60"], lambda ls, m: [zero(x.mlp.down_proj, (..., slice(7, 61))) for x in ls[1:3]])
        self.prove(make, ["L2.mlp"], lambda ls, m: zero(ls[1].mlp.down_proj, ...))
        self.prove(make, ["L4"], lambda ls, m: silence(ls[3]))

    def test_the_first_full_attention_layer_off(self):
        """The library reads the place in the text from this layer's cache, so its cache must go on."""
        self.prove(tiny.qwen35, ["L3"], lambda ls, m: silence(ls[2]))
        self.prove(tiny.qwen4, ["L3"], lambda ls, m: silence(ls[2]))

    def test_every_layer_off(self):
        for make in (tiny.qwen35, tiny.qwen4):
            self.prove(make, [f"L1-{len(make().model.layers)}"], lambda ls, m: [silence(x) for x in ls])

    def test_heads(self):
        for make in (tiny.qwen35, tiny.qwen4):
            for n in (1, 3):

                def by_hand(ls, m):
                    a = ls[n - 1]
                    last = a.linear_attn.out_proj if a.is_linear else a.self_attn.o_proj
                    width = last.weight.shape[1] // 4
                    zero(last, (..., slice(2 * width, 3 * width)))

                self.prove(make, [f"L{n}.attn.H2"], by_hand)

    def test_attention(self):
        self.prove(tiny.qwen4, ["L1.attn"], lambda ls, m: zero(ls[0].linear_attn.out_proj, ...))
        self.prove(tiny.qwen4, ["L5.attn"], lambda ls, m: zero(ls[4].self_attn.o_proj, ...))

    def test_ngram_part(self):
        self.prove(tiny.qwen4, ["L2.ple"], lambda ls, m: zero(ls[1].ple.value_proj, ...))

    def test_experts(self):
        for make in (tiny.qwen4, tiny.qwen35_experts):
            self.prove(make, ["L2.E4"], lambda ls, m: zero(ls[1].mlp.switch_mlp.down_proj, 4))
            self.prove(
                make, ["L1-4.E1-3"], lambda ls, m: [zero(x.mlp.switch_mlp.down_proj, slice(1, 4)) for x in ls[:4]]
            )
            self.prove(make, ["L2.E0-5.N9"], lambda ls, m: zero(ls[1].mlp.switch_mlp.down_proj, (..., 9)))
            self.prove(make, ["L2.S"], lambda ls, m: zero(ls[1].mlp.shared_expert.down_proj, ...))
            self.prove(make, ["L2.S.N5-40"], lambda ls, m: zero(ls[1].mlp.shared_expert.down_proj, (..., slice(5, 41))))
            self.prove(make, ["L2.E0-5", "L2.S"], lambda ls, m: silence_mlp(ls[1].mlp))

    def test_expert_in_four_bits(self):
        def by_hand(ls, m):
            down = ls[1].mlp.switch_mlp.down_proj
            zero(down, 4, "scales")
            zero(down, 4, "biases")

        self.prove(lambda: tiny.qwen4(bits=4), ["L2.E4"], by_hand)

    def test_many_chosen_experts(self):
        """From 64 choices on the library sorts them. Two neurons of two experts must still be the right ones."""

        def by_hand(ls, m):
            zero(ls[0].mlp.switch_mlp.down_proj, (2, ..., 11))
            zero(ls[0].mlp.switch_mlp.down_proj, (5, ..., 30))

        self.assertGreaterEqual(22 * tiny.EXPERTS["num_experts_per_tok"], 64)
        self.prove(tiny.qwen4, ["L1.E2.N11", "L1.E5.N30"], by_hand, prompt=22)

    def test_an_expert_that_the_router_cannot_choose(self):
        """The same as a model that never had this expert."""

        def by_hand(ls, m):
            mlp = ls[1].mlp
            rest = mx.array([0, 1, 2, 3, 5])
            mlp.gate.weight = mlp.gate.weight[rest]
            for name in ("up_proj", "gate_proj", "down_proj"):
                mlp.switch_mlp[name].weight = mlp.switch_mlp[name].weight[rest]

        self.prove(tiny.qwen4, ["L2.E4.route"], by_hand, exact=False)

    def test_norms(self):
        def swap(path, gate=None):
            def by_hand(ls, m):
                *way, last = path.split(".")
                owner = m.model
                for step in way:
                    owner = owner[int(step)] if step.isdigit() else getattr(owner, step)
                setattr(owner, last, Unnormed(gate))

            return by_hand

        q35, q4 = tiny.qwen35, tiny.qwen4
        self.prove(q35, ["L2.norm.input_layernorm"], swap("layers.1.input_layernorm"))
        self.prove(q35, ["L3.norm.self_attn.q_norm"], swap("layers.2.self_attn.q_norm"))
        self.prove(q35, ["L1.norm.linear_attn.norm"], swap("layers.0.linear_attn.norm", tiny.nn.silu))
        self.prove(q35, ["norm.norm"], swap("norm"))
        self.prove(q4, ["L1.norm.linear_attn.norm"], swap("layers.0.linear_attn.norm", mx.sigmoid))
        self.prove(q4, ["L2.norm.mlp_hyper_connection.hc_norm"], swap("layers.1.mlp_hyper_connection.hc_norm"))
        self.prove(q4, ["L2.norm.ple.norm_conv"], swap("layers.1.ple.norm_conv"))
        self.prove(q4, ["norm.hyper_connection_mixer.hc_norm"], swap("hyper_connection_mixer.hc_norm"))

    def test_stronger_weaker_and_turned_round(self):
        near = dict(exact=False)
        self.prove(tiny.qwen35, ["L2.mlp*2"], lambda ls, m: times(ls[1].mlp.down_proj, ..., 2), **near)
        self.prove(tiny.qwen35, ["L2.attn*-1"], lambda ls, m: times(ls[1].linear_attn.out_proj, ..., -1), **near)
        self.prove(tiny.qwen35, ["L2.N3*5"], lambda ls, m: times(ls[1].mlp.down_proj, (..., 3), 5), **near)
        self.prove(tiny.qwen4, ["L2.E4*0.5"], lambda ls, m: times(ls[1].mlp.switch_mlp.down_proj, 4, 0.5), **near)
        self.prove(tiny.qwen4, ["L2.S*3"], lambda ls, m: times(ls[1].mlp.shared_expert.down_proj, ..., 3), **near)

        def both(ls, m):
            times(ls[1].linear_attn.out_proj, ..., 0.5)
            layer = ls[1]
            norm, out = layer.post_attention_layernorm, layer.mlp.down_proj
            times(out, ..., 0.5)
            layer.post_attention_layernorm = Undo(norm)

        class Undo(tiny.nn.Module):
            """The layer works as at full strength, only what it adds is halved: this norm gets the halved attention back whole."""

            def __init__(self, norm):
                super().__init__()
                self.norm = norm

            def __call__(self, x):
                return self.norm(2 * x - self.came_in)

        def layer_by_hand(ls, m):
            both(ls, m)
            layer = ls[1]
            undo, first = layer.post_attention_layernorm, layer.input_layernorm

            class Note(tiny.nn.Module):
                def __call__(self, x):
                    object.__setattr__(undo, "came_in", x)
                    return first(x)

            layer.input_layernorm = Note()

        self.prove(tiny.qwen35, ["L2*0.5"], layer_by_hand, **near)

    def test_a_neuron_that_holds_a_value(self):
        def by_hand(ls, m):
            down = ls[1].mlp.down_proj
            constant = 8 * down.weight[:, 7]
            zero(down, (..., 7))
            down.bias = constant

        self.prove(tiny.qwen35, ["L2.N7=8"], by_hand, exact=False)

    def test_off_wins(self):
        self.prove(
            tiny.qwen35,
            ["L2.N7=8", "L2.N0-20", "L2.N7*3"],
            lambda ls, m: zero(ls[1].mlp.down_proj, (..., slice(0, 21))),
        )

    def test_bfloat16(self):
        self.prove(lambda: tiny.qwen35(mx.bfloat16), ["L2.N7"], lambda ls, m: zero(ls[1].mlp.down_proj, (..., 7)))


def silence_mlp(mlp):
    zero(mlp.switch_mlp.down_proj, ...)
    zero(mlp.shared_expert.down_proj, ...)


class AddressTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dense = Points(tiny.qwen35())
        cls.experts = Points(tiny.qwen4())

    def test_normal_form(self):
        for text, normal in {
            " L2 ": "L2",
            "L2-2.attn": "L2.attn",
            "L1-3.N0-9": "L1-3.N0-9",
            "L2.mlp*0": "L2.mlp",
            "L2.mlp*1.50": "L2.mlp*1.5",
            "L2.mlp*-1": "L2.mlp*-1",
            "L2.N4=-3": "L2.N4=-3",
        }.items():
            self.assertEqual(str(check([text], self.dense)[0]), normal)

    def test_wrong_ones_are_named(self):
        for text, says in {
            "": "not an address",
            "L": "not an address",
            "L2.attn.N3": "not an address",
            "L2.mlp*x": "not an address",
            "L0": "layers 1 to 6",
            "L7.attn": "layers 1 to 6",
            "L5-7": "layers 1 to 6",
            "L3-2": "runs backwards",
            "L2.attn.H4": "heads 0 to 3",
            "L2.N96": "neurons 0 to 95",
            "L2.E1": "no experts",
            "L2.S": "no experts",
            "L2.ple": "no n-gram part",
            "L2.norm.foo": "input_layernorm",
            "norm.foo": "It has norm.",
            "L2.mlp=3": "only a neuron",
            "L2.N3=9999999": "too large",
        }.items():
            with self.subTest(text), self.assertRaisesRegex(AddressError, says) as caught:
                check([text], self.dense)
            self.assertIn(text, str(caught.exception))
        for text, says in {
            "L2.N3": "L2.E0.N0",
            "L1.ple": "no n-gram",
            "L1.E6": "experts 0 to 5",
            "L1.E0.route*2": "only be off",
        }.items():
            with self.subTest(text), self.assertRaisesRegex(AddressError, says):
                check([text], self.experts)
        for bad in ("L2", None, [3]):
            with self.assertRaises(AddressError):
                check(bad, self.dense)

    def test_a_router_without_any_choice(self):
        with self.assertRaisesRegex(AddressError, "at least one"):
            Switches(["L1.E0-5.route"], self.experts)

    def test_a_range_over_a_whole_big_model_is_quick(self):
        """As large as Qwen4: 40 layers, 256 experts, 512 neurons each."""

        class Big:
            parts = {
                n: {"heads": 16, "neurons": 512, "experts": 256, "shared": 512, "ple": False} for n in range(1, 41)
            }
            norms = {n: [] for n in range(1, 41)}
            names = []

        start = time.perf_counter()
        switches = Switches(["L1-40.E0-255.N0-511"], Big)
        self.assertLess(time.perf_counter() - start, 1)
        self.assertEqual(switches.texts, ["L1-40.E0-255.N0-511"])
        self.assertEqual(len(switches.pairs), 40)

    def test_parse_needs_no_model(self):
        self.assertEqual(parse("L12.E37.N401").where, "L12.E37.N401")


class Said(unittest.TestCase):
    def test_a_number_is_said_in_full(self):
        from openqwen.address import parse

        for text in ("L12.mlp*1.2345678", "L12.mlp*0.00001", "L12.N401=123456.75", "L12.N401=-8"):
            self.assertEqual(str(parse(text)), text)


if __name__ == "__main__":
    unittest.main()
