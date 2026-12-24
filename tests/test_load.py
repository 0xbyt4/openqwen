"""Loading, from a tiny Qwen4 on disk in the layout that mlx-lm writes, with its n-gram tables read row by row."""

import json
import struct
import tempfile
import unittest
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_flatten

import tests.tiny as tiny
from openqwen.load import LoadError, load


def write_tokenizer(folder):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    words = {"<end>": 0, "<think>": 1, "</think>": 2, **{f"w{i}": i for i in range(3, 128)}}
    core = Tokenizer(models.WordLevel(words, unk_token="<end>"))
    core.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=core, eos_token="<end>")
    tokenizer.chat_template = "{% for m in messages %}w9 {{ m.content }} {% endfor %}w10 <think>{% if not enable_thinking %} </think>{% endif %}"
    tokenizer.save_pretrained(folder)


def write_qwen4(folder):
    """Writes the files and returns the same model, made in memory without them."""
    changes = {"ple_embed_dim": 256}
    model = tiny.qwen4(bits=4, **changes)
    weights = {}
    for path, module in model.named_modules():
        if type(module).__name__ == "Qwen4ExpRMSNorm":
            stored = (module.weight.astype(mx.float32) + 1).astype(mx.bfloat16)
            weights[f"{path}.weight"] = stored
            module.weight = (stored.astype(mx.float32) - 1).astype(mx.bfloat16)
    for name, value in tree_flatten(model.parameters()):
        if ".ple_embedding." not in name:
            weights.setdefault(name, value)
    for name in [n for n in weights if ".block_inject_weight." in n]:
        down = name.replace("block_inject_weight", "input_mix_weight_down")
        weights[down] = mx.concatenate([weights[down], weights.pop(name)])
    table = model.model.layers[1].ple.ple_embedding
    sizes = table.ngram_heads_vocab_sizes.tolist()
    width = table.ngram_embedding.dims
    heads, rows = {}, []
    for i, size in enumerate(sizes):
        packed = mx.quantize(mx.random.normal((size, width)).astype(mx.bfloat16), group_size=64, bits=4)
        heads.update({f"{i}.{part}": value for part, value in zip(("weight", "scales", "biases"), packed)})
        rows.append(mx.dequantize(*packed, group_size=64, bits=4))
    padded = sum(table.ngram_embedding.shard_sizes)
    rows = mx.concatenate([*rows, mx.zeros((padded - sum(sizes), width), rows[0].dtype)])
    for i, shard in enumerate(table.ngram_embedding.shards):
        shard.weight = rows[table.ngram_embedding.shard_offsets[i] : table.ngram_embedding.shard_offsets[i + 1]]
    mx.eval(model.parameters())

    mx.save_safetensors(str(folder / "model.safetensors"), weights)
    (folder / "tables").mkdir()
    mx.save_safetensors(str(folder / "tables" / "t.safetensors"), heads)
    raw = (folder / "tables" / "t.safetensors").read_bytes()
    length = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8 : 8 + length])

    def place(head, count):
        found = {}
        for part in ("weight", "scales", "biases"):
            info = header[f"{head}.{part}"]
            found[part] = {
                "file": "t.safetensors",
                "offset": 8 + length + info["data_offsets"][0],
                "dtype": info["dtype"],
                "shape": [count, *info["shape"][1:]],
            }
        return found

    shards, start = [], 0
    for head, count in [*enumerate(sizes), (0, padded - sum(sizes))]:
        if count:
            shards.append({"row_start": start, "row_count": count, **place(head, count)})
            start += count
    store = {
        "version": 2,
        "source_root": "tables",
        "layout": "safetensors_ranges",
        "row_width": width,
        "row_count": padded,
        "quantization": {"bits": 4, "group_size": 64, "mode": "affine"},
        "shards": shards,
    }
    (folder / "ple-store.json").write_text(json.dumps(store))
    text = dict(tiny.QWEN4, **changes, ple_storage={"manifest": "ple-store.json", "cache_rows": 0})
    config = {
        "model_type": "qwen4_moe",
        "text_config": text,
        "tie_word_embeddings": False,
        "eos_token_id": [0, 3],
        "quantization": {"group_size": 32, "bits": 4, "mode": "affine"},
    }
    (folder / "config.json").write_text(json.dumps(config))
    return model


class LoadTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name) / "tiny-qwen4"
        self.folder.mkdir()

    def test_qwen4_in_the_layout_of_mlx_lm(self):
        from mlx_vlm.models.qwen4_exp.qwen4_exp import Model

        library = Model.sanitize
        wanted = write_qwen4(self.folder)
        write_tokenizer(self.folder)
        lab = load(self.folder)
        self.assertTrue(tiny.same(tiny.forward(lab.language_model), tiny.forward(wanted)))
        self.assertEqual(lab.ends, {0, 3})
        self.assertIs(Model.sanitize, library)
        self.assertEqual(lab.check(["L2.ple", "L1-5.E0-5.N3"]), ["L2.ple", "L1-5.E0-5.N3"])
        events = []
        lab.run([{"role": "user", "content": "w5 w6"}], ["L2.ple"], {"max_tokens": 3}, events.append, None)
        self.assertEqual(events[0]["ids"], [9, 5, 6, 10, 1, 2])

    def refuse(self, says):
        with self.assertRaisesRegex(LoadError, says):
            load(self.folder)

    def test_folders_that_cannot_be_loaded(self):
        self.refuse("no readable config.json")
        self.write({"model_type": "llama"})
        self.refuse("type llama")
        self.write({"model_type": "qwen3_5", "text_config": {}})
        self.refuse("no weights")
        mx.save_safetensors(str(self.folder / "model.safetensors"), {"x": mx.zeros(1)})
        self.refuse("tiny-qwen4 could not be loaded")
        self.write({"model_type": "qwen4_moe", "text_config": {}})
        name = "model.layers.1.ple.ple_embedding.ngram_embedding.0.weight"
        (self.folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {name: "x"}}))
        self.refuse("ple-store.json")

    def write(self, config):
        (self.folder / "config.json").write_text(json.dumps(config))


if __name__ == "__main__":
    unittest.main()
