"""A Qwen4 folder as it comes from the hub, with its n-gram tables inside the weight files; and folders that are not whole."""

import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import mlx.core as mx
from mlx.utils import tree_flatten

import tests.tiny as tiny
from openqwen import memory, places
from openqwen.load import LoadError, load
from tests.test_load import write_qwen4, write_tokenizer

TABLES = "model.layers.1.ple.ple_embedding.ngram_embedding"


def as_from_the_hub(folder, index=True):
    """Turn the prepared folder of `write_qwen4` into the usual one: three weight files, tables in the first two, nothing beside them."""
    weights = mx.load(str(folder / "model.safetensors"))
    heads = {f"{TABLES}.{name}": value for name, value in mx.load(str(folder / "tables" / "t.safetensors")).items()}
    names, middle = sorted(heads), len(heads) // 2 + 1  # one table lies in two files
    some = dict(sorted(weights.items())[:20])
    parts = [
        {**some, **{n: heads[n] for n in names[:middle]}},
        {n: heads[n] for n in names[middle:]},
        {n: v for n, v in weights.items() if n not in some},
    ]
    where = {}
    for i, part in enumerate(parts, 1):
        file = f"model-0000{i}-of-00003.safetensors"
        mx.save_safetensors(str(folder / file), part)
        where.update(dict.fromkeys(part, file))
    del weights, heads, some, parts
    (folder / "model.safetensors").unlink()
    (folder / "ple-store.json").unlink()
    shutil.rmtree(folder / "tables")
    if index:
        (folder / "model.safetensors.index.json").write_text(json.dumps({"weight_map": where}))
    config = json.loads((folder / "config.json").read_text())
    del config["text_config"]["ple_storage"]
    # mlx-lm says for each table how it is packed
    bits = write_bits(folder)
    config["quantization"][f"{TABLES}.0"] = {"bits": bits, "group_size": 64, "mode": "affine"}
    (folder / "config.json").write_text(json.dumps(config))


def write_bits(folder):
    table = memory.header(folder / "model-00001-of-00003.safetensors")
    return table[f"{TABLES}.0.weight"]["shape"][1] * 32 // (table[f"{TABLES}.0.scales"]["shape"][1] * 64)


def seen(folder):
    """All that could change in a folder: names, sizes, times, contents."""
    return {
        str(p.relative_to(folder)): (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


class FromTheHub(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name) / "tiny-qwen4"
        self.folder.mkdir()

    def make(self, bits=4, index=True):
        wanted = write_qwen4(self.folder, bits)
        write_tokenizer(self.folder)
        as_from_the_hub(self.folder, index)
        return wanted

    def test_it_opens_as_it_is_and_nothing_is_written(self):
        wanted = tiny.forward(self.make())
        before = seen(self.folder)
        lab = load(self.folder)
        table = lab.language_model.model.layers[1].ple.ple_embedding.ngram_embedding
        self.assertEqual(type(table).__name__, "QuantizedMMapNGramEmbedding")
        self.assertTrue(tiny.same(tiny.forward(lab.language_model), wanted))
        self.assertGreater(table.stats.bytes_read, 0)
        self.assertEqual(seen(self.folder), before)

    def test_a_folder_that_may_not_be_written_opens_too(self):
        self.make()
        os.chmod(self.folder, 0o500)
        self.addCleanup(os.chmod, self.folder, 0o700)
        load(self.folder)

    def test_every_number_of_bits_and_no_index(self):
        for bits in (2, 3, 5, 6, 8):
            with self.subTest(bits=bits):
                shutil.rmtree(self.folder)
                self.folder.mkdir()
                wanted = tiny.forward(self.make(bits, index=False))
                self.assertTrue(tiny.same(tiny.forward(load(self.folder).language_model), wanted))

    def test_tables_in_mlx_vlms_own_layout_stay_on_the_disk_too(self):
        model = tiny.qwen4(ple_embed_dim=256)
        mx.eval(model.parameters())
        weights = {}
        for name, value in tree_flatten(model.parameters()):
            if ".ngram_embedding.shards." in name:
                base = name.removesuffix(".weight")
                packed = mx.quantize(value.astype(mx.bfloat16), group_size=32, bits=4)
                weights.update(
                    {f"language_model.{base}.{k}": v for k, v in zip(("weight", "scales", "biases"), packed)}
                )
            else:
                weights[f"language_model.{name}"] = value
        mx.save_safetensors(str(self.folder / "model.safetensors"), weights)
        text = dict(tiny.QWEN4, ple_embed_dim=256)
        quantization = {"group_size": 32, "bits": 4, "mode": "affine"}
        config = {"model_type": "qwen4_moe", "text_config": text, "tie_word_embeddings": False, "quantization": quantization}  # fmt: skip
        (self.folder / "config.json").write_text(json.dumps(config))
        write_tokenizer(self.folder)
        lab = load(self.folder)
        for i, shard in enumerate(model.model.layers[1].ple.ple_embedding.ngram_embedding.shards):
            name = f"language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.{i}"
            parts = [weights[f"{name}.{part}"] for part in ("weight", "scales", "biases")]
            shard.weight = mx.dequantize(*parts, group_size=32, bits=4)
        table = lab.language_model.model.layers[1].ple.ple_embedding.ngram_embedding
        self.assertEqual(type(table).__name__, "QuantizedMMapNGramEmbedding")
        self.assertTrue(tiny.same(tiny.forward(lab.language_model), tiny.forward(model)))

    def test_the_need_does_not_count_the_tables(self):
        write_qwen4(self.folder)
        alone = memory.weights(self.folder)
        as_from_the_hub(self.folder)
        self.assertEqual(memory.weights(self.folder), alone)

    def refuse(self, says):
        with self.assertRaisesRegex(LoadError, says):
            load(self.folder)

    def test_a_download_that_is_not_whole_says_so(self):
        self.make()
        second = self.folder / "model-00002-of-00003.safetensors"
        data = second.read_bytes()
        second.write_bytes(data[:-5])
        self.refuse("model-00002-of-00003.safetensors ends too early. Download it again")
        second.write_bytes(data[:50])
        self.refuse("is not a whole safetensors file")
        second.write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
        self.refuse("only pointers")
        second.unlink()
        self.refuse("model-00002-of-00003.safetensors is missing")
        (self.folder / "model.safetensors.index.json").unlink()
        self.refuse("model-00002-of-00003.safetensors is missing")

    def test_tables_in_another_form_are_refused_with_a_sentence(self):
        self.make()
        first = self.folder / "model-00001-of-00003.safetensors"
        weights = dict(mx.load(str(first)))
        mx.eval(weights)
        good = dict(weights)
        weights[f"{TABLES}.0.scales"] = weights[f"{TABLES}.0.scales"].astype(mx.float32)
        first.unlink()
        mx.save_safetensors(str(first), weights)
        self.refuse("in a form that openqwen cannot read")
        for part in ("weight", "scales", "biases"):
            del good[f"{TABLES}.0.{part}"]
        first.unlink()
        mx.save_safetensors(str(first), good)
        (self.folder / "model.safetensors.index.json").unlink()
        self.refuse("some of its n-gram tables are missing")


class Places(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()

    def model(self, path):
        folder = self.root / path
        folder.mkdir(parents=True)
        (folder / "config.json").write_text("{}")
        return folder

    def test_folders_of_a_hub_cache_and_of_publishers_are_found_by_their_names(self):
        self.model("plain")
        self.model("somebody/model-a")
        self.model("models--Some--Model-B/snapshots/0123456789abcdef")
        (self.root / "file.txt").write_text("x")
        (self.root / "gguf").mkdir()
        (self.root / "gguf" / "m.gguf").write_text("x")
        names = [places.name(f) for f in places.folders(self.root)][1:]
        self.assertEqual(sorted(names), ["Some/Model-B", "gguf", "model-a", "plain"])
        self.assertEqual(list(places.folders(self.root / "nowhere")), [self.root / "nowhere"])

    def test_the_usual_places_are_those_that_exist(self):
        self.model("hub/models--a--b/snapshots/1")
        with mock.patch.dict(os.environ, {"HOME": str(self.root), "HF_HUB_CACHE": str(self.root / "hub")}):
            self.assertEqual(places.usual(), [self.root / "hub"])
            shutil.rmtree(self.root / "hub")
            self.assertEqual(places.usual(), [self.root / "models"])


if __name__ == "__main__":
    unittest.main()
