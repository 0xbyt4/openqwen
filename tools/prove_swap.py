"""Load, ask, swap and unload through the server, as the page does: is the memory given back, and does no second model stay beside the first?

    python -m tools.prove_swap ROOT NAME [NAME ...] [--cpu] [--turns 3]

ROOT is the folder with the models, NAME the folders to load one after the other. It uses a free port and a data folder of its own.
"""

import argparse
import http.client
import json
import os
import tempfile
import threading
import time
from pathlib import Path

from openqwen import memory
from openqwen.server import App, serve


def call(port, method, path, body=None):
    link = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    link.request(
        method,
        path,
        None if body is None else json.dumps(body),
        {"Content-Type": "application/json"} if body is not None else {},
    )
    with link.getresponse() as reply:
        text = reply.read().decode()
    link.close()
    return reply.status, text


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument("root", type=Path)
    ask.add_argument("names", nargs="+")
    ask.add_argument("--cpu", action="store_true")
    ask.add_argument("--turns", type=int, default=3)
    given = ask.parse_args()
    root = given.root.expanduser().resolve()
    with tempfile.TemporaryDirectory() as data:
        app = App([root], Path(data), cpu=given.cpu)
        server = serve(app, 0)
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        pids, start = [], memory.available()
        print(f"free before the first load: {start / 1e9:.1f} GB", flush=True)
        try:
            for turn in range(given.turns):
                for name in given.names:  # each one takes the place of the one before, without an unload
                    folder = str(root / name)
                    status, text = call(port, "POST", "/api/load", {"folder": folder})
                    if status != 200:
                        raise SystemExit(f"{name}: {text}")
                    while app.model.state == "loading":
                        time.sleep(0.2)
                    if app.model.state != "ready":
                        raise SystemExit(f"{name}: {app.model.message}")
                    pids.append(app.model.process.pid)
                    body = {
                        "messages": [{"role": "user", "content": "What is the capital of France?"}],
                        "off": ["L2.attn"],
                        "compare": True,
                    }
                    _, text = call(port, "POST", "/api/run", {**body, "settings": {"max_tokens": 20}, "folder": folder})
                    others = [p for p in pids[:-1] if alive(p)]
                    print(
                        f"turn {turn + 1}, {name}: {'answered' if '"end"' in text else 'NO ANSWER'}, {memory.available() / 1e9:.1f} GB free, older processes alive: {others}",
                        flush=True,
                    )
                call(port, "POST", "/api/unload", {})
                at_once = memory.available()
                time.sleep(3)
                print(
                    f"turn {turn + 1}, unloaded: {at_once / 1e9:.1f} GB free at once, {memory.available() / 1e9:.1f} after 3 s, processes alive: {[p for p in pids if alive(p)]}",
                    flush=True,
                )
        finally:
            app.model.unload()
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    main()
