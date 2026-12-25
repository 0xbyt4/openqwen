"""Things that a person keeps: one JSON file each, in the data folder."""

import hashlib
import json
import os
import threading
import time
from pathlib import Path

KINDS = ("recipes", "chats", "oddities", "records")
NAME_LIMIT = 120


class Taken(Exception):
    """Somebody else wrote under this name since it was read. Nothing was overwritten."""


class Store:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.lock = threading.Lock()

    def _path(self, kind: str, name: str) -> Path:
        if kind not in KINDS:
            raise KeyError(kind)
        # The name can hold any character, so the file is called by its hash and the name is kept inside.
        return self.folder / kind / f"{hashlib.sha256(name.encode()).hexdigest()[:24]}.json"

    def all(self, kind: str) -> list[dict]:
        found = []
        for path in (self.folder / kind).glob("*.json"):
            try:
                item = json.loads(path.read_text("utf-8"))
                found.append({"name": str(item["name"]), "saved": float(item["saved"]), "value": item["value"]})
            except (OSError, ValueError, KeyError, TypeError):
                continue  # a file that somebody else wrote or that was cut short: the others still count
        return sorted(found, key=lambda item: -item["saved"])

    def get(self, kind: str, name: str) -> dict | None:
        path = self._path(kind, name)
        return json.loads(path.read_text("utf-8")) if path.exists() else None

    def put(self, kind: str, name: str, value: object, seen: float | None = None) -> dict:
        """`seen` is the `saved` of the item that the writer knows, 0 for a name that should be new. If another one is there by now, it stays."""
        path = self._path(kind, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock:
            if seen is not None:
                there = self.get(kind, name)
                if there and there["saved"] != seen or seen and not there:
                    raise Taken(name)
            item = {"name": name, "saved": time.time(), "value": value}
            part = path.with_suffix(f".{os.getpid()}.{time.monotonic_ns()}.part")
            part.write_text(
                json.dumps(item), "utf-8"
            )  # plain ASCII: half a letter, as a cut can leave it, has no UTF-8
            part.replace(path)
        return item

    def delete(self, kind: str, name: str) -> bool:
        path = self._path(kind, name)
        if not path.exists():
            return False
        path.unlink()
        return True
