"""Another model's states put into a run without any point: a layer or a part is wrapped by hand, and the whole text is read with no cache.

The check for openqwen/patch.py. Nothing of openqwen is used here.
"""

import mlx.core as mx
import mlx.nn as nn


class Wrapped(nn.Module):
    """In the place of a layer or a part: keeps what it gives out, and puts given states at some places."""

    def __init__(self, inner, places=(), given=None):
        super().__init__()
        self.inner, self.places, self.given = inner, list(places), given
        self.seen = None
        for name in ("is_linear", "self_attn", "rotary_emb"):  # what the library asks of a layer from outside
            if hasattr(inner, name):
                setattr(self, name, getattr(inner, name))

    def __call__(self, *args, **kwargs):
        value = self.inner(*args, **kwargs)
        for place in self.places:
            value = mx.concatenate([value[:, :place], self.given[:, place : place + 1], value[:, place + 1 :]], axis=1)
        self.seen = value
        return value


def spot(model, n, way):
    layer = model.model.layers[n - 1]
    if way == "mlp":
        return layer, "mlp"
    if way == "attn":
        return layer, "linear_attn" if layer.is_linear else "self_attn"
    return model.model.layers, n - 1


def by_hand(model, tokens, n=None, way=None, places=(), given=None):
    """The scores after each token, and what came out at the place."""
    model._position_ids = model._rope_deltas = None
    if n is None:
        return model(mx.array([tokens])).logits[0], None
    owner, name = spot(model, n, way)
    kept = owner[name]
    owner[name] = wrapped = Wrapped(kept, places, given)
    try:
        return model(mx.array([tokens])).logits[0], wrapped.seen
    finally:
        owner[name] = kept
