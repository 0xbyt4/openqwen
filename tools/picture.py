"""A picture of the real page for README.md, made with Google Chrome without a window.

    python -m tools.picture MODEL_FOLDER docs/page.png --off L6-12.mlp --ask "Tell me about your day in two sentences." [--cpu]

It starts openqwen on a free port with data of its own, loads the model, pulls the parts out, asks, and waits for the answer. Without
--off and --ask the picture shows what a person sees at the start.
"""

import argparse
import asyncio
import base64
import json
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

from openqwen.server import App, serve, wait_until_ready

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


class Page:
    def __init__(self, socket) -> None:
        self.socket, self.count = socket, 0

    async def call(self, method: str, **params) -> dict:
        self.count += 1
        await self.socket.send(json.dumps({"id": self.count, "method": method, "params": params}))
        while True:
            reply = json.loads(await self.socket.recv())
            if reply.get("id") == self.count:
                if "error" in reply:
                    raise RuntimeError(reply["error"]["message"])
                return reply["result"]

    async def js(self, text: str) -> object:
        result = await self.call("Runtime.evaluate", expression=text, returnByValue=True, awaitPromise=True)
        if "exceptionDetails" in result:
            raise RuntimeError(result["exceptionDetails"]["exception"]["description"])
        return result["result"].get("value")

    async def until(self, text: str, seconds: float) -> None:
        end = time.monotonic() + seconds
        while not await self.js(text):
            if time.monotonic() > end:
                raise TimeoutError(f"the page never came to: {text}")
            await asyncio.sleep(0.2)


async def shoot(port: int, args: argparse.Namespace) -> bytes:
    from websockets.asyncio.client import connect

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        command = [CHROME, "--headless=new", "--disable-gpu", "--remote-debugging-port=0", f"--user-data-dir={profile}"]
        chrome = subprocess.Popen([*command, "--no-first-run", "about:blank"], stderr=subprocess.DEVNULL)
        try:
            place = Path(profile) / "DevToolsActivePort"
            end = time.monotonic() + 30
            while not place.exists() or not place.read_text().strip():
                if time.monotonic() > end:
                    raise TimeoutError("Chrome did not start")
                await asyncio.sleep(0.1)
            debug = place.read_text().split()[0]
            with urllib.request.urlopen(f"http://127.0.0.1:{debug}/json/list") as reply:
                tab = next(t for t in json.load(reply) if t["type"] == "page")
            async with connect(tab["webSocketDebuggerUrl"], max_size=None) as socket:
                page = Page(socket)
                width, height = map(int, args.size.split("x"))
                await page.call("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=args.scale, mobile=False)  # fmt: skip
                scheme = {"name": "prefers-color-scheme", "value": "dark" if args.dark else "light"}
                await page.call("Emulation.setEmulatedMedia", features=[scheme])
                await page.call("Page.navigate", url=f"http://127.0.0.1:{port}/")
                if args.model:
                    await page.until(
                        "!document.querySelector('#tools')?.hidden && !!document.querySelector('#question')", 30
                    )
                if args.off:
                    await fill(page, "address", args.off)
                    await page.js("document.querySelector('#pull').click()")
                if args.ask:
                    await fill(page, "question", args.ask)
                    await page.js("document.querySelector('#ask').click()")
                    await asyncio.sleep(1)
                    await page.until(
                        "fetch('/api/state').then(r => r.json()).then(s => s.state === 'ready')", args.wait
                    )
                await page.js("document.activeElement?.blur()")
                await asyncio.sleep(1)
                print(await page.js("document.querySelector('#turns').innerText"))
                return base64.b64decode((await page.call("Page.captureScreenshot", format="png"))["data"])
        finally:
            chrome.terminate()
            chrome.wait(10)


async def fill(page: Page, name: str, text: str) -> None:
    await page.js(f"document.querySelector('#{name}').focus()")
    await page.call("Input.insertText", text=text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", type=Path, help="a model folder, or a folder without a model to see what is said then")
    parser.add_argument("picture", type=Path)
    parser.add_argument("--off", default="", help="addresses, with commas")
    parser.add_argument("--ask", default="")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--dark", action="store_true")
    parser.add_argument("--size", default="1280x800")
    parser.add_argument("--scale", type=float, default=1.5)
    parser.add_argument("--wait", type=float, default=300, help="seconds for the answer")
    args = parser.parse_args()
    folder = args.model.expanduser().resolve()
    has_model = (folder / "config.json").is_file()
    args.model = has_model
    with tempfile.TemporaryDirectory() as data:
        app = App([folder.parent if has_model else folder], Path(data), cpu=args.cpu)
        server = serve(app, 0)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            if has_model:
                app.load(str(folder))
                if not wait_until_ready(app, 300):
                    raise SystemExit(app.model.message)
            args.picture.write_bytes(asyncio.run(shoot(server.server_address[1], args)))
        finally:
            app.model.unload()
            server.shutdown()
            server.server_close()
    print(args.picture)


if __name__ == "__main__":
    main()
