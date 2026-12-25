"""What every neuron did on a text, in memory that does not grow with the text.

A neuron's *value* is the number between the activation function and `down_proj`. Its *strength* on a token is the size of
what it adds to the layer's output: |value| times the length of its column in `down_proj`, times the weight of its expert.
Values of two neurons cannot be compared, strengths in one layer can.

A scan never holds the values of more than one layer. It keeps six numbers for a neuron. In a layer with experts it keeps
them only for the experts that the text called, because no other neuron ran.
"""

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from openqwen.anatomy import width
from openqwen.inside import TOO_LARGE, WORD, ReadError, as_message

# Plain text of many kinds. A neuron that is strong here is strong on anything.
ORDINARY = """The train to the coast leaves at seven in the morning, and most people sleep until the sea comes into view.
My sister asked whether we still had flour, because she wanted to bake bread before the guests came.
1. Wash the rice. 2. Add two cups of water. 3. Cook it for 15 minutes with the lid on.
def total(prices, tax=0.2):
    return sum(p * (1 + tax) for p in prices if p > 0)
The committee found no evidence that the bridge was unsafe; however, it advised a new inspection in 2031.
"Who's there?" he shouted. Nobody answered, only the wind and a door that would not stay shut.
Le chat dort sur la chaise pendant que la pluie tombe sur le jardin.
Der Zug hat heute zehn Minuten Verspätung, aber das Wetter ist schön.
El médico le dijo que descansara y bebiera mucha agua.
今天的天气很好，我们去公园散步吧。
Water boils at a lower temperature on a mountain, since the pressure of the air is lower there.
| name | age | city |
|---|---|---|
| Ana | 34 | Lima |
I am so sorry for your loss. Please tell me if there is anything at all that I can do.
The function f(x) = 3x + 2 is increasing, so f(5) = 17 is larger than f(4).
LIMITED OFFER!!! Buy one lamp and get the second one free, only this weekend."""


@dataclass(frozen=True)
class Group:
    """Neurons that run together: a dense part, a shared expert, or one expert."""

    layer: int
    kind: str  # "N", "S" or "E"
    expert: int = 0

    def address(self, n):
        middle = {"N": "", "S": ".S", "E": f".E{self.expert}"}[self.kind]
        return f"L{self.layer}{middle}.N{n}"


@dataclass
class Deeds:
    """What the neurons of one group did on the words of a text, one entry for each neuron."""

    peak: np.ndarray  # the largest strength
    value: np.ndarray  # the value there, with its sign
    where: np.ndarray  # the token there
    total: np.ndarray  # the sum of the strengths with the sign of the value
    square: np.ndarray  # the sum of the squared strengths
    ran: int  # on how many words the group ran
    peak_any: np.ndarray  # the largest strength on any token, marks and frame included
    where_any: np.ndarray


def down_of(inside, group):
    mlp = inside.model.model.layers[group.layer - 1].mlp
    if group.kind == "N":
        return mlp.down_proj
    return mlp.shared_expert.down_proj if group.kind == "S" else mlp.switch_mlp.down_proj


def columns(inside, group):
    """What each neuron of the group writes, as `(hidden, neurons)` in float32."""
    down = down_of(inside, group)
    pick = (lambda a: a[group.expert]) if group.kind == "E" else (lambda a: a)
    if "scales" not in down:
        return pick(down["weight"]).astype(mx.float32)
    biases = down.get("biases")
    return mx.dequantize(
        pick(down["weight"]),
        pick(down["scales"]).astype(mx.float32),  # in the 16 bits of the file the product would be rounded once more
        None if biases is None else pick(biases).astype(mx.float32),
        group_size=down.group_size,
        bits=down.bits,
        mode=getattr(down, "mode", "affine"),
    )


def lengths(inside, group):
    def make():
        return np.array(mx.linalg.norm(columns(inside, group), axis=0))

    return inside.kept_or(("lengths", group), make)


def groups_of(inside, n):
    """All groups of neurons of a layer."""
    mlp = inside.model.model.layers[n - 1].mlp
    if "switch_mlp" not in mlp:
        return [Group(n, "N")]
    return [Group(n, "E", e) for e in range(mlp.num_experts)] + [Group(n, "S")]


def count_of(inside, group):
    return width(down_of(inside, group))


def neuron_points(points, layers=None):
    """The points at which neurons are read."""
    ends = (".neurons", ".experts", ".shared")
    return [p for p in points.names if p.endswith(ends) and (layers is None or int(p[1:].split(".")[0]) in layers)]


def values_by_group(name, value, about):
    """The neurons at one point, group by group: `(group, tokens, values, weight of each token)`.

    `tokens` are the places at which the group ran: all, or those that called the expert.
    """
    layer, part = name[1:].split(".")
    layer = int(layer)
    value = np.array(value[0].astype(mx.float32))
    every = np.arange(value.shape[0])
    if part == "neurons":
        yield Group(layer, "N"), every, value, np.ones(len(every), np.float32)
    elif part == "shared":
        yield Group(layer, "S"), every, value, np.array(about["scale"][0, :, 0].astype(mx.float32))
    else:
        experts = np.array(about["experts"][0])
        scores = np.array(about["scores"][0].astype(mx.float32))
        for e in np.unique(experts):
            tokens, slot = np.nonzero(experts == e)
            yield Group(layer, "E", int(e)), tokens, value[tokens, slot], scores[tokens, slot]


class Scan:
    """One pass over a text with `Deeds` for each group that ran."""

    def __init__(self, inside, text, off=(), layers=None, at=None):
        self.inside = inside
        self.text = text
        allowed = text.places(WORD) if at is None else sorted(at)
        self.allowed = np.zeros(len(text.tokens), bool)
        self.allowed[allowed] = True
        self.words = len(allowed)
        self.deeds = {}
        inside.forward(text.tokens, (neuron_points(inside.points, layers), self._listen), off=off)

    def _listen(self, name, value, about):
        mx.eval(value, *[a for a in about.values() if a is not None])
        for group, tokens, values, weight in values_by_group(name, value, about):
            signed = values * weight[:, None] * lengths(self.inside, group)
            size = np.abs(signed)
            if not np.isfinite(size).all():
                raise ReadError(TOO_LARGE)
            column = np.arange(size.shape[1])
            top = size.argmax(axis=0)
            ok = self.allowed[tokens]
            some = ok.any()
            inner = np.where(ok[:, None], size, -1.0) if some else size * 0
            best = inner.argmax(axis=0)
            self.deeds[group] = Deeds(
                peak=inner[best, column] if some else np.zeros(size.shape[1], np.float32),
                value=values[best, column],
                where=tokens[best],
                total=signed[ok].sum(axis=0),
                square=np.square(signed[ok]).sum(axis=0),
                ran=int(ok.sum()),
                peak_any=size[top, column],
                where_any=tokens[top],
            )


def ordinary(inside):
    """The scan of the ordinary text, made once for a model."""
    return inside.kept_or("ordinary", lambda: Scan(inside, as_message(inside, ORDINARY)))


def usual(inside, group):
    """How strong each neuron of a group is on an ordinary word (root mean square), and the same for the layer as a whole."""
    scan = ordinary(inside)
    deeds = scan.deeds.get(group)
    mean = deeds.square / scan.words if deeds is not None else np.zeros(count_of(inside, group), np.float32)
    return np.sqrt(mean), layer_level(inside, group.layer, group.kind)


def layer_level(inside, layer, kind):
    """The strength of a neuron of this layer while it runs: the root mean square over the neurons that the ordinary text used."""

    def make():
        scan = ordinary(inside)
        same = [d for g, d in scan.deeds.items() if g.layer == layer and g.kind == kind and d.ran]
        squares = [d.square / d.ran for d in same]
        return float(np.sqrt(np.mean(np.concatenate(squares)))) if squares else 0.0

    return inside.kept_or(("level", layer, kind), make)


