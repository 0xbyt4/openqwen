"""Addresses: how a person names a part of the model, and what a switch does with it.

    L12   L12.attn   L12.attn.H3   L12.mlp   L12.ple   L12.norm.<name>   norm.<name>
    L12.N401                       a neuron of a dense feed-forward part
    L12.E37   L12.E37.N401         an expert, one neuron of it
    L12.E37.route                  the expert as a choice of the router
    L12.S   L12.S.N44              the shared expert, one neuron of it

Layers count from 1, the rest from 0. A range can stand for each number: `L1-40.E0-255.N3`. A range stays a range here: it is never
written out, however many parts it names.

An address alone means off. Three endings say something else:

    L12.mlp*2      the part's work, times two. *0 is off, *-1 turns it round
    L12.N401=8     the neuron holds this value on every word (neurons only)
    L12~0.5        noise, half as large as the part's own work (noise.py). ~0.5#7 draws it with the seed 7

A time can stand after all of these: `L12.attn@think`, `L12.mlp*2@10-`, `L12~0.5@answer` (when.py).
"""

import math
import re
from dataclasses import dataclass, replace

import numpy as np

from openqwen.when import When, WhenError
from openqwen.when import parse as parse_when

RANGE = r"\d+(?:-\d+)?"
NUMBER = r"-?(?:\d+(?:\.\d*)?|\.\d+)"
ENDING = re.compile(
    rf"^(?P<where>[^*=~@]+?)(?:\*(?P<times>{NUMBER})|=(?P<hold>{NUMBER})|~(?P<noise>{NUMBER})(?:#(?P<seed>\d{{1,9}}))?)?(?:@(?P<when>.*))?$"
)
WHERE = [
    (re.compile(rf"^{pattern}$"), kind)
    for pattern, kind in [
        (rf"L(?P<layers>{RANGE})", "layer"),
        (rf"L(?P<layers>{RANGE})\.attn", "attn"),
        (rf"L(?P<layers>{RANGE})\.attn\.H(?P<items>{RANGE})", "head"),
        (rf"L(?P<layers>{RANGE})\.mlp", "mlp"),
        (rf"L(?P<layers>{RANGE})\.ple", "ple"),
        (rf"L(?P<layers>{RANGE})\.N(?P<neurons>{RANGE})", "neuron"),
        (rf"L(?P<layers>{RANGE})\.E(?P<items>{RANGE})", "expert"),
        (rf"L(?P<layers>{RANGE})\.E(?P<items>{RANGE})\.N(?P<neurons>{RANGE})", "expert neuron"),
        (rf"L(?P<layers>{RANGE})\.E(?P<items>{RANGE})\.route", "route"),
        (rf"L(?P<layers>{RANGE})\.S", "shared"),
        (rf"L(?P<layers>{RANGE})\.S\.N(?P<neurons>{RANGE})", "shared neuron"),
        (rf"L(?P<layers>{RANGE})\.norm\.(?P<name>[A-Za-z0-9_.]+)", "norm"),
        (r"norm\.(?P<name>[A-Za-z0-9_.]+)", "last norm"),
    ]
]
NEURONS = ("neuron", "expert neuron", "shared neuron")


class AddressError(ValueError):
    """An address that says nothing, or that this model does not have. The text is a sentence for the person."""


@dataclass(frozen=True)
class Address:
    kind: str
    layers: range = range(0)
    items: range = range(0)  # heads or experts
    neurons: range = range(0)
    name: str = ""  # of a norm
    times: float = 0.0
    hold: float | None = None
    noise: float | None = None  # then `times` is 1
    seed: int = 0
    when: When | None = None  # None: always

    @property
    def where(self):
        """The address in its normal form, without the ending."""
        layer = f"L{_say(self.layers)}"
        n, i = f"N{_say(self.neurons)}", _say(self.items)
        return {
            "layer": layer,
            "attn": f"{layer}.attn",
            "head": f"{layer}.attn.H{i}",
            "mlp": f"{layer}.mlp",
            "ple": f"{layer}.ple",
            "neuron": f"{layer}.{n}",
            "expert": f"{layer}.E{i}",
            "expert neuron": f"{layer}.E{i}.{n}",
            "route": f"{layer}.E{i}.route",
            "shared": f"{layer}.S",
            "shared neuron": f"{layer}.S.{n}",
            "norm": f"{layer}.norm.{self.name}",
            "last norm": f"norm.{self.name}",
        }[self.kind]

    def __str__(self):
        if self.hold is not None:
            change = f"={_plain(self.hold)}"
        elif self.noise is not None:
            change = f"~{_plain(self.noise)}" + (f"#{self.seed}" if self.seed else "")
        else:
            change = "" if self.times == 0 else f"*{_plain(self.times)}"
        return self.where + change + (f"@{self.when}" if self.when else "")


def _plain(number):
    """All its digits and no exponent, so that the text says the same number when it is read again."""
    return np.format_float_positional(number, trim="-")


def _say(numbers):
    first, last = (numbers[0], numbers[-1]) if len(numbers) else ("", "")
    return f"{first}" if first == last else f"{first}-{last}"


def _range(text, address):
    first, _, last = text.partition("-")
    first, last = int(first), int(last or first)
    if last < first:
        raise AddressError(f"{address}: the range {text} runs backwards.")
    return range(first, last + 1)


def parse(text):
    """The address that a text says, not yet compared with a model."""
    if not isinstance(text, str):
        raise AddressError(f"An address is a text such as L12.attn, not {text!r}.")
    text = text.strip()
    ending = ENDING.match(text)
    if ending:
        for pattern, kind in WHERE:
            if found := pattern.match(ending["where"]):
                parts = found.groupdict()
                ranges = {k: _range(v, text) for k, v in parts.items() if k != "name"}
                address = Address(kind, name=parts.get("name", ""), **ranges)
                break
        else:
            ending = None
    if not ending:
        raise AddressError(
            f"{text or 'An empty text'} is not an address. Examples: L12, L12.attn, L12.attn.H3, L12.N401."
        )
    if ending["when"] is not None:
        try:
            address = replace(address, when=parse_when(ending["when"]))
        except WhenError as error:
            raise AddressError(f"{text}: {error}") from error
    if ending["noise"] is not None:
        noise = _number(ending["noise"], text)
        if noise < 0:
            raise AddressError(f"{text}: noise has no direction, so its size is not below zero.")
        return replace(address, noise=noise, seed=int(ending["seed"] or 0), times=1.0)
    if ending["hold"] is not None:
        if kind not in NEURONS:
            raise AddressError(f"{text}: only a neuron can hold a value. Use *2 to make a part stronger.")
        return replace(address, hold=_number(ending["hold"], text))
    if ending["times"] is not None:
        address = replace(address, times=_number(ending["times"], text))
        if kind == "route" and address.times != 0:
            raise AddressError(f"{text}: a route can only be off.")
    return address


def _number(text, address):
    value = float(text)
    if not math.isfinite(value) or abs(value) > 1e6:
        raise AddressError(f"{address}: the number is too large.")
    return value + 0.0


def check(texts, points):
    """The addresses that the texts say, each one compared with the model behind `points`."""
    if isinstance(texts, str) or not hasattr(texts, "__iter__"):
        raise AddressError("The switches are a list of addresses.")
    return [_check(parse(text), text, points) for text in texts]


def _check(address, text, points):
    count = len(points.parts)
    if address.kind == "last norm":
        if address.name not in points.norms[None]:
            raise AddressError(
                f"{text}: this model has no such norm after its last layer. It has {_list(points.norms[None])}."
            )
        return address
    if address.layers[0] < 1 or address.layers[-1] > count:
        raise AddressError(f"{text}: this model has the layers 1 to {count}.")
    for n in address.layers:
        _check_layer(address, text, n, points.parts[n], points.norms[n])
    return address


def _check_layer(address, text, n, parts, norms):
    kind = address.kind
    if kind == "norm" and address.name not in norms:
        raise AddressError(f"{text}: layer {n} has no such norm. It has {_list(norms)}.")
    if kind == "ple" and not parts["ple"]:
        raise AddressError(f"{text}: layer {n} has no n-gram part.")
    if kind == "neuron" and parts["experts"]:
        raise AddressError(f"{text}: layer {n} has experts. Its neurons are named L{n}.E0.N0 or L{n}.S.N0.")
    if kind in ("expert", "expert neuron", "route", "shared", "shared neuron") and not parts["experts"]:
        raise AddressError(f"{text}: layer {n} has no experts. Its neurons are named L{n}.N0.")
    if kind == "head":
        _inside(address.items, parts["heads"], "heads", text, n)
    if kind in ("expert", "expert neuron", "route"):
        _inside(address.items, parts["experts"], "experts", text, n)
    if kind in NEURONS:
        size = parts["shared"] if kind == "shared neuron" else parts["neurons"]
        _inside(address.neurons, size, "neurons", text, n)


def _inside(numbers, size, what, text, n):
    if numbers[-1] >= size:
        raise AddressError(f"{text}: layer {n} has the {what} 0 to {size - 1}.")


def _list(names):
    return ", ".join(names)
