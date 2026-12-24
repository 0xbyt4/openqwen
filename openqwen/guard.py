"""One repair of the library's Qwen4, put in place when a model is taken into use. The installed package is not touched.

Sparse attention (`Qwen4ExpQSAIndexer`) chooses blocks of four tokens. A place of the choice that stays empty is the block -1, and
`build_mask` makes the tokens -4 to -1 of it. They count as valid there, because only `< key_len` is asked, and they are written into a row of
`key_len + 1`. From three tokens on, -4 still lies inside the row, and what is written there is not used. In a text of two tokens
it lies one byte before the row: on the processor a crash now and then, on the graphics part a write into memory of something else.

Here an empty place becomes a block behind the last token. That is what the library itself calls not valid, and it puts all of those into the
one entry that it cuts off at the end.
"""

from functools import partial
from types import SimpleNamespace

import mlx.core as mx


def inside(selection):
    """The same choice, with no block before the first token."""
    blocks = selection.selected_blocks
    blocks = mx.where(blocks < 0, mx.array(selection.key_len, blocks.dtype), blocks)
    return SimpleNamespace(**{**vars(selection), "selected_blocks": blocks})


def _build_mask(indexer, selection):
    return type(indexer).build_mask(indexer, inside(selection))


def guard(language_model):
    """Every sparse attention of the model builds its mask from the repaired choice."""
    for layer in language_model.model.layers:
        indexer = getattr(layer.get("self_attn"), "indexer", None)
        if indexer is not None:
            indexer.build_mask = partial(_build_mask, indexer)
