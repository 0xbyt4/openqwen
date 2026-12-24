"""The process that holds the model. When it ends, all of its memory goes back to the machine."""

import os
import queue
import threading
from collections.abc import Callable
from multiprocessing.connection import Connection


def run(lab, job: dict, emit: Callable[[dict], None], stop: threading.Event) -> None:
    """One answer, or two to the same question: first the normal model, then the changed one."""
    if not job["compare"]:
        side = "changed" if job["off"] else "normal"
        lab.run(job["messages"], job["off"], job["settings"], lambda e: emit({**e, "side": side}), stop)
        return
    said: dict[str, list[int]] = {"normal": [], "changed": []}
    parted = False

    def tell(at: int) -> None:
        nonlocal parted
        parted = True
        emit({"event": "parted", "i": at})

    for side, off in (("normal", []), ("changed", job["off"])):
        if stop.is_set():
            break

        def each(event: dict, side: str = side) -> None:
            emit({**event, "side": side})
            if event["event"] != "token":
                return
            said[side].append(event["id"])
            at = len(said[side]) - 1
            if side == "changed" and not parted and (at >= len(said["normal"]) or said["normal"][at] != event["id"]):
                tell(at)

        lab.run(job["messages"], off, job["settings"], each, stop)
    if not parted and not stop.is_set() and len(said["changed"]) < len(said["normal"]):
        tell(len(said["changed"]))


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
            if cpu:
                import mlx.core as mx

                mx.set_default_device(mx.cpu)
            from openqwen.anatomy import read
            from openqwen.load import load
        send({"tree": read(folder)})  # from the files' headers, long before the weights are there
        lab = load(folder)
        send({"done": True, "value": lab.anatomy()})
    except Exception as error:  # whatever went wrong, the person must be told, and the server must not wait
        send({"done": True, "error": sentence(error)})
        return
    calls = {
        "look": lambda job: lab.look(job["tokens"], job["position"], job["off"]),
        "find": lambda job: lab.find(job["kind"], **job["about"]),
        "neuron": lambda job: lab.neuron(job["address"]),
    }
    while True:
        job = jobs.get()
        try:
            if job["op"] == "run":
                run(lab, job, send, stop)
                send({"done": True, "value": None})
            else:
                send({"done": True, "value": calls[job["op"]](job)})
        except Exception as error:
            send({"done": True, "error": sentence(error)})


def sentence(error: Exception) -> str:
    """LoadError and AddressError carry a sentence for the person. Any other error also says its kind."""
    text = str(error).strip()
    if type(error).__name__ in ("LoadError", "AddressError") and text:
        return text
    return f"{type(error).__name__}: {text}"[:600] if text else type(error).__name__
