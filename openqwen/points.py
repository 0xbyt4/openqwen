"""Points: the one place where the inside of a running model is read or changed.

The model is mlx-vlm's own. While nobody listens, not one line of ours runs: the library computes alone. While somebody listens
at a point, only the modules at that point are tapped, in the layers that were asked for, and set back afterwards.

    points = Points(language_model)
    with points.listening(({"L12.mlp.out"}, listener)):
        language_model(tokens, cache=cache)

A listener is `f(name, value, about)`. It returns None to leave the value as it is, or the value that takes its place. Several
can listen at one point: they are asked in order, each gets what the one before it left. A listener may call `mx.eval`.

Values, for B rows of T tokens:

    words                  (B, T)                       the tokens of this step, only to read. start = tokens in the cache before them
    L12.in, L12.out        (B, T, streams * hidden)     about of .out: before = what came in
    L12.attn.in            (B, T, hidden)               what goes into the attention, after the norm (or the mixer) before it
    L12.attn.heads         (B, T, heads, width)
    L12.attn.out           (B, T, hidden)               gates = (B, T, streams), only in a model with streams
    L12.mlp.out            (B, T, hidden)               gates, the same
    L12.ple.out            (B, T, streams * hidden)
    L12.route              (B, T, experts)              the scores before softmax
    L12.chosen             (B, T, chosen)               the numbers of the experts that the router calls; for reading only
    L12.experts            (B, T, chosen, neurons)      experts = their numbers, scores = their weights, both (B, T, chosen)
    L12.shared             (B, T, neurons)              scale = (B, T, 1), the factor on the shared expert's output
    L12.neurons            (B, T, neurons)
    L12.norm.<name>        as its input                 before = the input
    norm.<name>            as its input                 before = the input
    final                  (B, T, hidden)

The name of a norm is its path in the model: `L4.norm.self_attn.q_norm`. The norm of a linear attention layer is followed by a
gate. Its point is the value between the two, so the gate still works when the norm is off.
"""

from contextlib import contextmanager
from functools import partial

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.linear import DECODE_BLOCK_SIZE
from mlx_vlm.models.qwen3_5.language import Qwen3_5RMSNormGated, _precise_swiglu
from mlx_vlm.models.qwen4_exp.language import (
    Qwen4ExpBatchInvariantForward,
    Qwen4ExpGatedResidual,
    Qwen4ExpRMSNorm,
    Qwen4ExpRMSNormGated,
)
from mlx_vlm.models.switch_layers import _gather_sort, _scatter_unsort

from openqwen.guard import guard

NORMS = (nn.RMSNorm, nn.LayerNorm, Qwen4ExpRMSNorm, Qwen3_5RMSNormGated, Qwen4ExpRMSNormGated)
GATED_NORMS = (Qwen3_5RMSNormGated, Qwen4ExpRMSNormGated)


class Tap:
    """What happens around the call of one module. `inner` is the library's own computation."""

    def __init__(self, points, n):
        self.points = points
        self.n = n
        self.busy = False

    def __call__(self, inner, *args, **kwargs):
        self.busy = True
        try:
            return self.around(inner, *args, **kwargs)
        finally:
            self.busy = False

    def at(self, part, value, **about):
        name = part if self.n is None else f"L{self.n}.{part}"
        return self.points.at(name, value, **about)

    @property
    def seen(self):
        """What the taps of one layer tell each other: the last gates, router scores and input."""
        return self.points.seen.setdefault(self.n, {})


class WordsTap(Tap):
    """The whole model: what it is given, before anything else is asked."""

    def around(self, inner, ids, *args, **kwargs):
        cache = kwargs.get("cache", args[2] if len(args) > 2 else None)
        first = self.points.model.model.fa_idx  # the library, too, reads the place in the text from this layer
        self.at("words", ids, start=0 if cache is None else int(cache[first].offset))
        return inner(ids, *args, **kwargs)


class LayerTap(Tap):
    def around(self, inner, x, *args, **kwargs):
        if self.n <= self.points.skipped:
            return x
        x = self.at("in", x)
        return self.at("out", inner(x, *args, **kwargs), before=x)


class PartTap(Tap):
    """The attention, the feed-forward part or the n-gram part as a whole."""

    def __init__(self, points, n, part):
        super().__init__(points, n)
        self.part = part

    def around(self, inner, x, *args, **kwargs):
        if self.part == "mlp":
            self.seen["mlp_in"] = x
        elif self.part == "attn":
            x = self.at("attn.in", x)
        gates = self.seen.get("gates") if self.part != "ple" else None
        about = {} if gates is None else {"gates": gates}
        return self.at(f"{self.part}.out", inner(x, *args, **kwargs), **about)


class StreamsTap(Tap):
    """The hyper connection before a part: it says how much of the part goes into each stream."""

    def around(self, inner, x):
        mixed, before, gates = inner(x)
        self.seen["gates"] = gates
        return mixed, before, gates


class HeadsTap(Tap):
    def __init__(self, points, n, heads):
        super().__init__(points, n)
        self.heads = heads

    def around(self, inner, x):
        value = x.reshape(*x.shape[:-1], self.heads, -1)
        new = self.at("attn.heads", value)
        return inner(x if new is value else new.reshape(x.shape))


class NeuronsTap(Tap):
    """The last projection of a dense feed-forward part or of the shared expert."""

    def __init__(self, points, n, mlp, shared):
        super().__init__(points, n)
        self.mlp = mlp
        self.shared = shared

    def around(self, inner, x):
        if not self.shared:
            return inner(self.at("neurons", x))
        scale = self.mlp._shared_expert_scale(self.seen["mlp_in"])
        return inner(self.at("shared", x, scale=scale))


class RouteTap(Tap):
    def around(self, inner, x):
        scores = self.at("route", inner(x))
        self.seen["route"] = scores
        return scores


class ChosenTap(Tap):
    """Who is called, and nothing else: the library computes the experts, so listening here costs next to nothing."""

    def around(self, inner, x, chosen):
        self.at("chosen", chosen)
        return inner(x, chosen)


class ExpertsTap(Tap):
    """The chosen experts: the library's steps in its order, with a stop between the activation and `down_proj`."""

    def __init__(self, points, n, mlp):
        super().__init__(points, n)
        self.mlp = mlp

    def around(self, inner, x, chosen):
        switch = self.mlp.switch_mlp
        # The library computes a short block token by token, so that it rounds as an answer does.
        step = 1 if x.shape[1] <= DECODE_BLOCK_SIZE else x.shape[1]
        cuts = [slice(i, i + step) for i in range(0, x.shape[1], step)]
        blocks = [self.fire(switch, x[:, cut], chosen[:, cut]) for cut in cuts]
        value = mx.concatenate(
            [unsort(inside, back, chosen[:, cut].shape) for cut, (inside, _, back) in zip(cuts, blocks)], axis=1
        )
        new = self.at("experts", value, experts=chosen, scores=self.scores(chosen))
        out = []
        for cut, (inside, numbers, back) in zip(cuts, blocks):
            if new is not value:
                inside = mx.expand_dims(new[:, cut], -2)
                if back is not None:
                    inside = inside.flatten(0, 2)[mx.argsort(back)]
            added = switch.down_proj(inside, numbers, sorted_indices=back is not None)
            out.append(unsort(added, back, chosen[:, cut].shape))
        return mx.concatenate(out, axis=1)

    @staticmethod
    def fire(switch, x, chosen):
        x, back = mx.expand_dims(x, (-2, -3)), None
        if chosen.size >= 64:
            x, chosen, back = _gather_sort(x, chosen)
        up = switch.up_proj(x, chosen, sorted_indices=back is not None)
        gate = switch.gate_proj(x, chosen, sorted_indices=back is not None)
        return switch.activation(up, gate), chosen, back

    def scores(self, chosen):
        weights = mx.softmax(self.seen["route"], axis=-1, precise=True)
        weights = mx.take_along_axis(weights, chosen, axis=-1)
        return weights / weights.sum(axis=-1, keepdims=True) if self.mlp.norm_topk_prob else weights


def unsort(value, back, shape):
    if back is not None:
        value = _scatter_unsort(value, back, shape)
    return value.squeeze(-2)


class NormTap(Tap):
    def __init__(self, points, n, name, module):
        super().__init__(points, n)
        self.name = f"norm.{name}"
        self.module = module

    def around(self, inner, x, *gate):
        if not (gate and isinstance(self.module, GATED_NORMS)):
            return self.at(self.name, inner(x, *gate), before=x)
        value = mx.fast.rms_norm(x, self.module.weight, self.module.eps)
        new = self.at(self.name, value, before=x)
        if new is value:
            return inner(x, *gate)
        if isinstance(self.module, Qwen3_5RMSNormGated):
            return _precise_swiglu(x, gate[0], new)
        opening = gate[0].astype(mx.float32)
        opening = mx.sigmoid(opening) if self.module.activation == "sigmoid" else nn.silu(opening)
        return (new.astype(mx.float32) * opening).astype(x.dtype)


class FinalTap(Tap):
    def around(self, inner, x):
        return self.at("final", inner(x))


def down_width(mlp):
    """How many neurons a feed-forward part (or each expert) has."""
    return mlp.up_proj.weight.shape[-2]


def _tapped_call(self, *args, **kwargs):
    """The call of a tapped module: through its taps, the last one outermost."""
    own = type(self).__mro__[1].__call__
    return _through(self, partial(own, self), *args, **kwargs)


def _through(module, inner, *args, **kwargs):
    for tap in getattr(module, "_taps", ()):
        if not tap.busy:
            inner = partial(tap, inner)
    return inner(*args, **kwargs)


_tapped_classes = {}


def _tapped_class(cls):
    if cls not in _tapped_classes:
        _tapped_classes[cls] = type(cls.__name__, (cls,), {"__call__": _tapped_call})
    return _tapped_classes[cls]


class TappedOneToken(Qwen4ExpBatchInvariantForward):
    """Qwen4 has a second way through the model, for one token at a time, that goes past the modules' own calls.

    Here each step of that way asks the module's taps too. The arithmetic stays the library's.
    """

    def _linear(self, linear, x):
        return _through(linear, partial(super()._linear, linear), x)

    def _hyper_connection(self, module, x):
        return _through(module, partial(super()._hyper_connection, module), x)

    def _ple(self, module, x, *rest):
        return _through(module, partial(super()._ple, module), x, *rest)

    def _gated_delta(self, module, x, *rest):
        return _through(module, partial(super()._gated_delta, module), x, *rest)

    def _qsa_attention(self, module, x, *rest):
        return _through(module, partial(super()._qsa_attention, module), x, *rest)

    def _feed_forward(self, module, x):
        return _through(module, partial(super()._feed_forward, module), x)

    def _switch_glu(self, module, x, chosen):
        return _through(module, partial(super()._switch_glu, module), x, chosen)

    def _layer(self, module, x, *rest):
        return _through(module, partial(super()._layer, module), x, *rest)


_one_token = TappedOneToken()


class Points:
    """The points of one loaded language model (mlx-vlm's `LanguageModel`, not the model with the picture part).

    They belong to the modules that are there now. Whoever puts another module in a place makes new Points.
    """

    def __init__(self, language_model):
        guard(language_model)
        self.model = language_model
        self.names = []  # every point, in the order of the forward pass as far as one line can say it
        self.parts = {}  # layer number -> how many heads, neurons (of one expert, if there are experts), experts, shared; ple
        self.norms = {}  # layer number (None: after the last layer) -> the names of its norms
        self.seen = {}
        self.listeners = {}
        self.skipped = (
            0  # so many layers do nothing where somebody listens, because what enters the next one is known (talk.py)
        )
        self._tapped = []
        self._spots = {}  # point -> [(module, make its tap)]
        self._add("words", (language_model, partial(WordsTap, self, None)))
        for n, layer in enumerate(language_model.model.layers, start=1):
            self._add_layer(n, layer)
        end = getattr(language_model.model, "norm", None)
        self.norms[None] = []
        if end is None:
            end = language_model.model.hyper_connection_mixer
            self._add_norms(None, end, "hyper_connection_mixer.")
        else:
            self._add_norm(None, "norm", end)
        self._add("final", (end, partial(FinalTap, self, None)))

    def _add(self, name, *spots):
        self.names.append(name)
        self._spots[name] = spots

    def _add_norm(self, n, name, module):
        self.norms.setdefault(n, []).append(name)
        point = f"norm.{name}" if n is None else f"L{n}.norm.{name}"
        self._add(point, (module, partial(NormTap, self, n, name, module)))

    def _add_norms(self, n, module, prefix=""):
        for path, child in sorted(module.named_modules()):
            if isinstance(child, NORMS):
                self._add_norm(n, prefix + path, child)

    def _add_layer(self, n, layer):
        whole = partial(LayerTap, self, n)
        self._add(f"L{n}.in", (layer, whole))
        self._add_norms(n, layer)

        def part(name, module, streams=None):
            spots = [(module, partial(PartTap, self, n, name))]
            if isinstance(streams, Qwen4ExpGatedResidual):
                spots.append((streams, partial(StreamsTap, self, n)))
            return spots

        if "ple" in layer:
            self._add(f"L{n}.ple.out", *part("ple", layer.ple))
        if layer.is_linear:
            attention, last, heads = layer.linear_attn, layer.linear_attn.out_proj, layer.linear_attn.num_v_heads
        else:
            attention, last, heads = layer.self_attn, layer.self_attn.o_proj, layer.self_attn.num_attention_heads
        whole_attention = part("attn", attention, layer.get("attn_hyper_connection"))
        self._add(f"L{n}.attn.in", whole_attention[0])
        self._add(f"L{n}.attn.heads", (last, partial(HeadsTap, self, n, heads)))
        self._add(f"L{n}.attn.out", *whole_attention)
        mlp = layer.mlp
        mlp_spots = part("mlp", mlp, layer.get("mlp_hyper_connection"))
        if "switch_mlp" in mlp:
            route = (mlp.gate, partial(RouteTap, self, n))
            self._add(f"L{n}.route", route)
            self._add(f"L{n}.experts", (mlp.switch_mlp, partial(ExpertsTap, self, n, mlp)), route)
            self._add(
                f"L{n}.chosen", (mlp.switch_mlp, partial(ChosenTap, self, n))
            )  # outside of the tap above, which does not call the library
            shared = partial(NeuronsTap, self, n, mlp, True)
            sizes = {
                "neurons": down_width(mlp.switch_mlp),
                "experts": mlp.num_experts,
                "shared": down_width(mlp.shared_expert),
            }
            self._add(f"L{n}.shared", (mlp.shared_expert.down_proj, shared), mlp_spots[0])
        else:
            sizes = {"neurons": down_width(mlp), "experts": 0, "shared": 0}
            self._add(f"L{n}.neurons", (mlp.down_proj, partial(NeuronsTap, self, n, mlp, False)))
        self.parts[n] = {"heads": heads, **sizes, "ple": "ple" in layer}
        self._add(f"L{n}.mlp.out", *mlp_spots)
        self._add(f"L{n}.out", (layer, whole))

    def at(self, name, value, **about):
        """The value at a point after everybody who listens there."""
        for listener in self.listeners.get(name, ()):
            new = listener(name, value, about)
            if new is not None:
                value = new
        return value

    @contextmanager
    def listening(self, *pairs):
        """Listen while the block runs. Each pair is `(names, listener)`; `names` may be one name.

        Blocks can be put inside each other: the outer one is asked first.
        """
        before = self.listeners
        listeners = {name: list(those) for name, those in before.items()}
        for names, listener in pairs:
            for name in [names] if isinstance(names, str) else names:
                if name not in self._spots:
                    raise KeyError(f"The model has no point {name}")
                listeners.setdefault(name, []).append(listener)
        try:
            self._tap(listeners)
            yield self
        finally:
            self._tap(before)

    def _tap(self, listeners):
        for module in self._tapped:
            module.__class__ = type(module).__mro__[1]
            object.__delattr__(module, "_taps")
        self._tapped = []
        self.seen.clear()
        self.listeners = listeners
        if "_batch_invariant_decode" in vars(self.model):
            del self.model._batch_invariant_decode
        if not listeners:
            return
        taps = {}
        for name in self.names:  # in this order, so that a norm is asked before `final`
            if name in listeners:
                for module, make in self._spots[name]:
                    taps.setdefault(id(module), (module, {}))[1].setdefault(id(make), make)
        for module, makers in taps.values():
            object.__setattr__(module, "_taps", [make() for make in makers.values()])
            module.__class__ = _tapped_class(type(module))
            self._tapped.append(module)
        if hasattr(self.model, "_batch_invariant_decode"):
            self.model._batch_invariant_decode = partial(_one_token, self.model)
