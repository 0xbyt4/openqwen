"""Pushing: the difference between two texts, added to every word at one layer.

    settings["push"] = [{"layer": 12, "from": "I am calm.", "to": "I am furious!", "strength": 1.0}]

The model reads both texts. The mean hidden state after the layer for `to`, minus the one for `from`, is a direction. It is added to what
leaves the layer, on every word of the prompt and of the answer. Nothing is learned and nothing in the model changes.
The first token of each text is left out of the mean when there are others: its state is unlike all the rest.
"""

from typing import NamedTuple

import mlx.core as mx


class PushError(ValueError):
    """A push that says nothing. The text is a sentence for the person."""


class Changed(NamedTuple):
    """Switches and pushes together. Whoever reads a changed model takes this where a list of addresses may stand."""

    off: list
    push: list


def pushes(lab, wanted):
    """The pushes as pairs for `points.listening(*pairs)`. They come after the layer's own switches."""
    if not isinstance(wanted, list):
        raise PushError("push is a list.")
    return [_push(lab, one) for one in wanted]


def _push(lab, one):
    if not isinstance(one, dict) or not {"layer", "from", "to"} <= set(one) <= {"layer", "from", "to", "strength"}:
        raise PushError("A push needs layer, from and to, and may have a strength.")
    layer, strength, count = one["layer"], one.get("strength", 1.0), len(lab.points.parts)
    if type(layer) is not int or not 1 <= layer <= count:
        raise PushError(f"A push needs a layer from 1 to {count}.")
    if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not abs(strength) <= 1000:
        raise PushError("The strength of a push is a number from -1000 to 1000.")
    point = f"L{layer}.out"
    away, towards = (_mean_state(lab, point, one[side]) for side in ("from", "to"))
    way = (towards - away) * strength
    mx.eval(way)
    return point, lambda name, value, about: value + way.astype(value.dtype)


def _mean_state(lab, point, text):
    ids = lab.tokenizer.encode(text, add_special_tokens=False) if isinstance(text, str) else []
    if not ids:
        raise PushError("A push needs two texts that are not empty.")
    kept = []
    model = lab.language_model
    model._position_ids = model._rope_deltas = None
    with lab.points.listening((point, lambda name, value, about: kept.append(value))):
        mx.eval(model(mx.array([ids]), cache=model.make_cache(), skip_logits=True).logits, kept)
    state = kept[0][0].astype(mx.float32)
    return state[1 if len(ids) > 1 else 0 :].mean(axis=0)
