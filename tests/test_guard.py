"""The repaired mask of Qwen4's sparse attention: the library's own where that is sound, and never an index outside."""

import unittest
from types import SimpleNamespace
from unittest import mock

import mlx.core as mx
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpQSAIndexer

import tests.tiny as tiny
from openqwen import guard
from openqwen.points import Points

LIBRARY = Qwen4ExpQSAIndexer.build_mask


class GuardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = tiny.qwen4()
        Points(cls.model)

    def chosen(self, *rows, cached=False):
        """Every choice of blocks that the model makes while it reads these rows, or, with `cached`, first three quarters and then the rest."""
        kept, model, repair = [], self.model, guard.inside
        indexer = model.model.layers[2].self_attn.indexer

        def keep(selection):
            kept.append((indexer, selection))
            return repair(selection)

        model._position_ids = model._rope_deltas = None
        cache, whole = model.make_cache() if cached else None, mx.array(rows)
        cut = whole.shape[1] * 3 // 4 if cached else whole.shape[1]
        with mock.patch.object(guard, "inside", keep):
            for part in (whole[:, :cut], whole[:, cut:]):
                if part.shape[1]:
                    mx.eval(model(part, cache=cache).logits)
        return kept

    @staticmethod
    def indices(indexer, selection):
        ratio = indexer.compress_ratio
        starts = selection.left_padding[:, None, None, None] + selection.selected_blocks[..., None] * ratio
        return starts + mx.arange(ratio)

    def test_the_mask_is_the_librarys_bit_for_bit(self):
        text = (tiny.TOKENS * 9)[:200]
        rows = {"one": [text], "a batch": [text, text[::-1], text[7:] + text[:7]]}
        for name, some in rows.items():
            for length in (3, 4, 7, 9, 12, 37, 200):
                for cached in (False, True):
                    with self.subTest(name, length=length, cached=cached):
                        kept = self.chosen(*[row[:length] for row in some], cached=cached)
                        self.assertTrue(kept or cached)
                        for indexer, selection in kept:
                            if selection.key_len < 3:
                                continue
                            self.assertGreaterEqual(
                                self.indices(indexer, selection).min().item(), -(selection.key_len + 1)
                            )
                            wanted = LIBRARY(indexer, selection)
                            self.assertTrue(tiny.same(indexer.build_mask(selection), wanted))

    def test_the_library_would_write_before_a_text_of_two_tokens(self):
        """The reason for all this. The indices are worked out, nothing is written."""
        for rows in ([[5, 9]], [[5, 9], [7, 8]]):
            kept = self.chosen(*rows)
            self.assertTrue(kept)
            for indexer, selection in kept:
                self.assertEqual((selection.key_len, self.indices(indexer, selection).min().item()), (2, -4))
                self.assertEqual(indexer.build_mask(selection)[0, 0].tolist(), [[True, False], [True, True]])

    def test_every_index_is_inside(self):
        for length in range(1, 25):
            for cached in (False, True):
                for indexer, selection in self.chosen(tiny.TOKENS[:length], tiny.TOKENS[::-1][:length], cached=cached):
                    self.assertGreaterEqual(self.indices(indexer, guard.inside(selection)).min().item(), 0)

    def test_padded_rows(self):
        """Rows of different length, as a batch pads them on the left."""
        indexer = self.model.model.layers[2].self_attn.indexer
        for key_len in (3, 9, 16):
            pads = mx.array([0, 2], mx.int32)
            ends = mx.broadcast_to(mx.arange(1, key_len + 1)[None], (2, key_len))
            counts = mx.maximum(ends - pads[:, None], 0) // indexer.compress_ratio
            blocks = mx.broadcast_to(mx.arange(indexer.block_topk), (2, key_len, indexer.block_topk))
            blocks = mx.where(blocks < counts[..., None], blocks, -1)
            selection = SimpleNamespace(selected_blocks=blocks, query_ends=ends, complete_counts=counts, left_padding=pads, key_len=key_len, zero_padding=False)  # fmt: skip
            self.assertTrue(tiny.same(indexer.build_mask(selection), LIBRARY(indexer, selection)))


if __name__ == "__main__":
    unittest.main()
