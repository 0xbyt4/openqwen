"""Qwen4's n-gram tables inside a model's own weight files: where each row lies, so that it is read only when a word needs it.

The tables of the 35B model are 11.5 GB and an answer touches a few rows of them for each word. mlx-vlm can read such rows from the
disk when a file tells it where they are. Here that file is made from the headers of the weight files, for the time of a load.
"""

import json
import math
import re
import struct
import tempfile
from contextlib import contextmanager
from pathlib import Path

from openqwen import memory
from openqwen.places import name as called

# mlx-lm: ngram_embedding.0.weight, one table for each head. mlx-vlm: ngram_embedding.shards.0.weight, equal pieces. Official: shard_0.
TABLE = re.compile(
    r"\.layers\.(\d+)\.ple\.ple_embedding\.ngram_embedding\.(shards\.|shard_)?(\d+)\.(weight|scales|biases)$"
)
KINDS = {"weight": "U32", "scales": "BF16", "biases": "BF16"}
PADDED_TO = 128  # mlx-vlm's own number for a config that does not say


class TableError(ValueError):
    """The tables cannot be read from the disk. The text is a sentence for the person."""


def manifest(folder: Path, config: dict) -> dict | None:
    """What mlx-vlm calls a manifest: the place of every table. None when there is nothing for us to say."""
    text = config.get("text_config") or {}
    if text.get("ple_storage"):
        return None  # a folder that was prepared for this
    layers, tables, first = set(), {}, None
    for path in sorted(folder.glob("*.safetensors")):
        found = {name: tensor for name, tensor in memory.header(path).items() if TABLE.search(name)}
        if not found:
            continue
        with path.open("rb") as file:
            start = 8 + struct.unpack("<Q", file.read(8))[0]
        for name, tensor in found.items():
            layer, form, number, part = TABLE.search(name).groups()
            layers.add(int(layer))
            first = first or (name.rsplit(".", 2)[0], form or "")
            tables.setdefault(int(number), {})[part] = {
                "file": path.name,
                "offset": start + tensor["data_offsets"][0],
                "dtype": tensor["dtype"],
                "shape": tensor["shape"],
            }
    if not tables:
        return None
    prefix, form = first
    if all(set(table) == {"weight"} for table in tables.values()) and form:
        return None  # full precision in the official names: mlx-vlm reads these from the disk by itself
    if len(layers) > 1:
        raise TableError(
            f"{called(folder)} has n-gram tables in {len(layers)} layers. openqwen can read those of one layer."
        )
    if sorted(tables) != list(range(len(tables))):
        raise TableError(f"{called(folder)} is not complete: some of its n-gram tables are missing. Download it again.")
    if any({part: t["dtype"] for part, t in table.items()} != KINDS for table in tables.values()):
        raise TableError(f"The n-gram tables of {called(folder)} are stored in a form that openqwen cannot read. Take an MLX version of it with 4 bits.")  # fmt: skip
    given = config.get("quantization") or config.get("quantization_config") or {}
    given = given.get(f"{prefix}.0", given)
    form = {"bits": given["bits"], "group_size": given["group_size"], "mode": given.get("mode", "affine")}
    shards, rows = [], 0
    for number in range(len(tables)):
        count = tables[number]["weight"]["shape"][0]
        shards.append({"row_start": rows, "row_count": count, **tables[number]})
        rows += count
    step = text.get("make_ngram_vocab_size_divisible_by", PADDED_TO)
    padding = math.ceil(rows / step) * step - rows
    if padding:  # mlx-vlm wants the padded number of rows. No word leads to these, so they may show anything: the first table's rows
        parts = {part: {**place, "shape": [padding, *place["shape"][1:]]} for part, place in tables[0].items()}
        shards.append({"row_start": rows, "row_count": padding, **parts})
    return {
        "version": 2,
        "source_root": str(folder.resolve()),
        "layout": "safetensors_ranges",
        "row_width": tables[0]["weight"]["shape"][1] * 32 // form["bits"],
        "row_count": rows + padding,
        "quantization": form,
        "cache_rows": 0,
        "shards": shards,
    }


@contextmanager
def on_disk(folder: Path, config: dict):
    """While the block runs, mlx-vlm loads `folder` with its tables left in the weight files. The folder is only read."""
    from mlx_vlm import utils

    where = manifest(folder, config)
    if where is None:
        yield
        return
    library = utils.load_config
    with tempfile.TemporaryDirectory(prefix="openqwen-") as temporary:
        path = Path(temporary) / "ple-store.json"  # read once, while the model is built
        path.write_text(json.dumps(where))

        def load_config(*args, **rest):
            read = library(*args, **rest)
            read["text_config"]["ple_storage"] = {"manifest": str(path), "cache_rows": 0}
            return read

        utils.load_config = load_config
        try:
            yield
        finally:
            utils.load_config = library
