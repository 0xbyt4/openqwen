"""The process that holds the model. When it ends, all of its memory goes back to the machine."""

import os
import queue
import threading
from collections.abc import Callable
from contextlib import nullcontext
from multiprocessing.connection import Connection
from pathlib import Path

from openqwen import memory

CACHE = (
    1 << 30
)  # bytes that MLX may keep for its next arrays. Without a limit it kept more than twice what a search needed.


def run(lab, job: dict, emit: Callable[[dict], None], stop: threading.Event) -> None:
    """One answer, or the normal and the changed model's answers to the same question."""
    if job["compare"]:
        lab.compare(job["messages"], job["off"], job["settings"], emit, stop)
        return
    side = "changed" if job["off"] or job["settings"]["push"] else "normal"
    lab.run(job["messages"], job["off"], job["settings"], lambda event: emit({**event, "side": side}), stop)


def main(pipe: Connection, folder: str, stand_in: bool, cpu: bool) -> None:
    jobs: queue.Queue[dict] = queue.Queue()
    stop = threading.Event()
    sending = threading.Lock()

    def send(message: dict) -> None:
        with sending:
            pipe.send(message)

    def listen() -> None:
        while True:
            try:
                job = pipe.recv()
            except (EOFError, OSError):
                os._exit(0)  # the server is gone: nobody can use this model any more
            if job["op"] == "stop":
                stop.set()
            elif job["op"] == "quit":
                os._exit(0)
            else:
                stop.clear()
                jobs.put(job)

    threading.Thread(target=listen, daemon=True).start()
    try:
        if stand_in:
            from openqwen.fake import load, read
        else:
            import mlx.core as mx

            if cpu:
                mx.set_default_device(mx.cpu)
            mx.set_cache_limit(CACHE)
            from openqwen.anatomy import read
            from openqwen.load import load
        send({"tree": read(folder)})  # from the files' headers, long before the weights are there
        with nullcontext() if stand_in else memory.turn(Path(folder)):
            lab = load(folder)
        send({"done": True, "value": lab.anatomy()})
    except Exception as error:  # whatever went wrong, the person must be told, and the server must not wait
        send({"done": True, "error": sentence(error)})
        return
    calls = {
        "look": lambda job: lab.look(job["tokens"], job["position"], job["off"], job["push"]),
        "find": lambda job: lab.find(job["kind"], **job["about"]),
        "neuron": lambda job: lab.neuron(job["address"]),
        "gaze": lambda job: lab.gaze(job["tokens"], job["position"], **job["about"]),
        "mattered": lambda job: lab.mattered(job["tokens"], job["position"], **job["about"]),
        "habits": lambda job: lab.habits(),
    }
    streams = {
        "run": lambda job: run(lab, job, send, stop),
        "sober": lambda job: lab.sober(job["tokens"], job["start"], job["part"], send, stop),
        "damage": lambda job: lab.damage(job["messages"], job["off"], job["settings"], send, stop),
        "heal": lambda job: lab.heal(
            job["messages"], job["off"], job["settings"], send, stop, layer=job["layer"], way=job["way"]
        ),
        "transplant": lambda job: lab.transplant(
            job["giver"], job["taker"], job["settings"], send, stop, **job["about"]
        ),
        "map": lambda job: lab.map_experts(job["folder"], send, stop),
        "weigh": lambda job: lab.weigh_experts(job["folder"], job["group"], send, stop),
    }
    while True:
        job = jobs.get()
        try:
            if job["op"] in streams:
                streams[job["op"]](job)
                send({"done": True, "value": None})
            elif job["op"] == "hunt":
                lab.hunt(job["messages"], job["word"], job["off"], job["settings"], send, stop)
                send({"done": True, "value": None})
            else:
                send({"done": True, "value": calls[job["op"]](job)})
        except Exception as error:
            send({"done": True, "error": sentence(error)})


def sentence(error: Exception) -> str:
    """The core's own errors carry a sentence for the person. Any other error also says its kind."""
    text = str(error).strip()
    if (type(error).__module__.startswith("openqwen.") or isinstance(error, MemoryError)) and text:
        return text
    return f"{type(error).__name__}: {text}"[:600] if text else type(error).__name__
