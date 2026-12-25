"""What a model needs in memory, what is free, and who holds the rest."""

import fcntl
import json
import os
import re
import struct
import subprocess
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

GB = 1_000_000_000
WORK = 1.5 * GB  # for the run itself: caches, the values that are looked at
SPARE = 1.5 * GB  # left to the rest of the machine


def header(path: Path) -> dict:
    """The table of tensors at the start of a safetensors file. The tensors stay on disk."""
    with path.open("rb") as file:
        size = struct.unpack("<Q", file.read(8))[0]
        if size > 200_000_000:
            raise ValueError(f"{path.name} has no readable header")
        table = json.loads(file.read(size))
    table.pop("__metadata__", None)
    return table


def weights(folder: Path) -> int:
    """Bytes of the tensors that a load brings into memory: no picture part, no second head that guesses ahead (`mtp`), and no
    n-gram tables, which stay on disk."""
    total = 0
    for path in sorted(folder.glob("*.safetensors")):
        for name, tensor in header(path).items():
            if any(part in name for part in ("vision", "visual", "mtp.", ".ngram_embedding.")):
                continue
            start, end = tensor["data_offsets"]
            total += end - start
    return total


def need(folder: Path) -> int:
    return int(weights(folder) + WORK)


@contextmanager
def turn(folder: Path) -> Iterator[None]:
    """One load at a time on this machine, in whatever openqwen it runs. The memory is counted when the turn has come.

    Without it two programs that load at the same moment both see the memory as free. The system takes the lock back when its
    process ends, however it ends.
    """
    with (Path(tempfile.gettempdir()) / "openqwen-load.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        needed, free = need(folder), available()
        if needed > free:
            raise MemoryError(refusal(needed, free, biggest()))
        yield


def available() -> int:
    """Memory that a program can have now without pushing others out: empty pages and pages that only mirror files."""
    text = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10, check=True).stdout
    page = int(re.search(r"page size of (\d+)", text).group(1))
    count = {k.strip(): int(v) for k, v in re.findall(r"^(.+?):\s+(\d+)\.", text, re.MULTILINE)}
    pages = count["Pages free"] + count["Pages purgeable"] + count["File-backed pages"]
    return max(0, int(pages * page - SPARE))


def total() -> int:
    """All the memory that this Mac has."""
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def biggest(limit: int = 1) -> list[tuple[str, int]]:
    """The programs that hold the most memory, with bytes. Their graphics memory counts."""
    command = ["top", "-l", "1", "-o", "mem", "-n", str(limit), "-stats", "pid,mem,command"]
    try:
        text = subprocess.run(command, capture_output=True, text=True, timeout=15, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    unit = {"B": 1, "K": 1 << 10, "M": 1 << 20, "G": 1 << 30}
    rows = re.findall(r"^\s*\d+\s+(\d+)([BKMG])[+-]?\s+(\S.*?)\s*$", text.split("PID")[-1], re.MULTILINE)
    return [(name, int(size) * unit[u]) for size, u, name in rows[:limit]]


def gb(size: float) -> str:
    return f"{size / GB:.1f} GB" if size < 10 * GB else f"{size / GB:.0f} GB"


def refusal(needed: int, free: int, holders: list[tuple[str, int]]) -> str | None:
    """The sentence that says why a model does not fit, or None when it does."""
    if needed <= free:
        return None
    if needed > total() - SPARE:
        return (
            f"This model needs about {gb(needed)} of memory and this Mac has {gb(total())}. It cannot run here, whatever you close. "
            "Pick a smaller model."
        )
    text = f"This model needs about {gb(needed)} of memory and {gb(free)} can be had now."
    if holders:
        name, size = holders[0]
        text += f" {name} holds the most: {gb(size)}. Close it, or pick a smaller model."
    else:
        text += " Close another program, or pick a smaller model."
    return text
