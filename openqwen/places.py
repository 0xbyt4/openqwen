"""Where model folders are on a Mac, what they are called, and whether one is whole."""

import json
import os
import re
import struct
from collections.abc import Iterator
from pathlib import Path

GGUF = "It is a GGUF file. openqwen reads the other form: a folder with a config.json and *.safetensors files."


def usual() -> list[Path]:
    """The places where people have models, when nobody names one. Those that exist, or the first one."""
    home = Path(os.environ.get("HF_HOME", "~/.cache/huggingface"))
    hub = Path(os.environ.get("HF_HUB_CACHE", home / "hub"))
    every = [Path(p).expanduser() for p in ("~/models", hub, "~/.lmstudio/models")]
    return [p for p in every if p.is_dir()] or every[:1]


def folders(root: Path) -> Iterator[Path]:
    """The root itself, the folders in it, and one step deeper where programs put them: PUBLISHER/MODEL, or the snapshots of a hub cache."""
    yield root
    for path in below(root):
        if holds_model(path):
            yield path
        elif path.name.startswith("models--"):
            yield from below(path / "snapshots")
        else:
            yield from (deeper for deeper in below(path) if holds_model(deeper))


def holds_model(folder: Path) -> bool:
    return (folder / "config.json").is_file() or any(folder.glob("*.gguf"))


def below(folder: Path) -> list[Path]:
    try:
        return sorted(p for p in folder.iterdir() if p.is_dir() and not p.name.startswith("."))
    except OSError:  # it is not there, or it may not be read
        return []


def name(folder: Path) -> str:
    """A folder's name for the person. In a hub cache the folder itself is called by a long number."""
    if folder.parent.name == "snapshots" and folder.parent.parent.name.startswith("models--"):
        return folder.parent.parent.name.removeprefix("models--").replace("--", "/")
    return folder.name


def broken(folder: Path) -> str | None:
    """What is missing from a folder whose download did not end well, as a sentence, or None."""
    files = sorted(folder.glob("*.safetensors"))
    index = folder / "model.safetensors.index.json"
    wanted = set(json.loads(index.read_text("utf-8")).get("weight_map", {}).values()) if index.is_file() else set()
    # "model-00001-of-00007.safetensors" says how many there are, also without an index. An index may leave one out on purpose.
    if not index.is_file():
        for path in files:
            if match := re.fullmatch(r"(.+)-\d{5}-of-(\d{5})\.safetensors", path.name):
                stem, count = match.groups()
                wanted |= {f"{stem}-{n:05}-of-{count}.safetensors" for n in range(1, int(count) + 1)}
    missing = sorted(wanted - {path.name for path in files})
    again = "Download it again: a download goes on where it stopped."
    if missing:
        rest = f" and {len(missing) - 1} more" if len(missing) > 1 else ""
        return f"{name(folder)} is not complete: {missing[0]}{rest} is missing. {again}"
    for path in files:
        with path.open("rb") as file:
            start = file.read(8)
            if start == b"version ":
                return (
                    f"{name(folder)} holds only pointers to its weights, as git leaves them without git-lfs. "
                    "Download it with the hf command."
                )
            size = struct.unpack("<Q", start)[0] if len(start) == 8 else 0
            table = file.read(size) if 0 < size < 200_000_000 else b""
        try:
            tensors = json.loads(table)
            end = 8 + size + max((t["data_offsets"][1] for k, t in tensors.items() if k != "__metadata__"), default=0)
        except (ValueError, KeyError, TypeError):
            return f"{name(folder)} cannot be read: {path.name} is not a whole safetensors file. {again}"
        if path.stat().st_size < end:
            return f"{name(folder)} is not complete: {path.name} ends too early. {again}"
    return None
