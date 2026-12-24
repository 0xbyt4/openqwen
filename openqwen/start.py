"""What must be true before openqwen can start, each with a sentence that says what to do."""

import json
import platform
import subprocess
import urllib.error
import urllib.request
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version

OLDEST = (14, 0)  # the oldest macOS that MLX is built for
TRIED = {"mlx": "0.32.5", "mlx-vlm": "0.8.3", "transformers": "5.26.0"}  # as in pyproject.toml
PORT = 8484


def problem(stand_in: bool, cpu: bool) -> str | None:
    """Why it cannot start here, or None. The stand-in needs no library, only the Mac."""
    if platform.system() != "Darwin":
        return "openqwen runs on a Mac with Apple silicon only: it stands on MLX and asks macOS for the free memory."
    if stand_in:
        return None
    if platform.machine() != "arm64":
        if translated():
            return "This Python is made for Intel Macs and runs translated. Install Python 3.12 for Apple silicon and start openqwen with that."  # fmt: skip
        return "openqwen needs a Mac with Apple silicon (M1 or later). This one has an Intel processor. Only the stand-in runs here: --stand-in."  # fmt: skip
    if tuple(int(n) for n in platform.mac_ver()[0].split(".")[:2]) < OLDEST:
        return f"openqwen needs macOS {OLDEST[0]} or later. This Mac has {platform.mac_ver()[0]}. Update it in System Settings, General, Software Update."  # fmt: skip
    missing = [name for name in TRIED if not installed(name)]
    if missing:
        return f"{' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} not installed for this Python. README.md says how to start: ./openqwen.command, or uv run openqwen."  # fmt: skip
    if not cpu and not metal():
        return "macOS gives this program no graphics part (Metal). That is so in most virtual machines. Start with --cpu: slower, but it works for small models."  # fmt: skip
    return None


def warning() -> str | None:
    """Other versions than the ones it was tried with may work. openqwen reaches into mlx-vlm, so it says so."""
    other = [f"{name} {installed(name)} (tried: {good})" for name, good in TRIED.items() if installed(name) != good]
    return f"Other versions than those openqwen was tried with: {', '.join(other)}." if other else None


def installed(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def metal() -> bool:
    import mlx.core as mx

    return mx.metal.is_available()


def translated() -> bool:
    """Whether an Intel program runs on Apple silicon."""
    command = ["sysctl", "-n", "sysctl.proc_translated"]
    return subprocess.run(command, capture_output=True, text=True, check=False).stdout.strip() == "1"


def running(port: int) -> bool:
    """Whether what listens on this port is openqwen itself."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=3) as reply:
            state = json.loads(reply.read(100_000))
    except (OSError, ValueError, urllib.error.URLError):
        return False
    return isinstance(state, dict) and {"state", "available", "stand_in"} <= state.keys()


def listen(make: Callable[[int], object], wanted: int | None) -> object:
    """The server on the wanted port. With none wanted: on the usual one, or on one of the next when another program has it.

    Gives the number of the port, not a server, when openqwen itself is there already.
    """
    first = wanted or PORT
    for port in range(first, first + (1 if wanted else 10)):
        try:
            return make(port)
        except OSError as error:
            if running(port):
                return port
            last = error
    if wanted:
        raise OSError(f"Port {wanted} cannot be used ({last.strerror}). Another program has it: give another one with --port, or none.")  # fmt: skip
    raise OSError(f"The ports {first} to {first + 9} are all in use. Give another one with --port.")
