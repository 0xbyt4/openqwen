"""The server on the loopback address: the page's files, the calls to the model, and what the person keeps."""

import json
import mimetypes
import multiprocessing
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from openqwen import atlas, memory, places, worker
from openqwen.store import KINDS, NAME_LIMIT, Store, Taken

WEB = Path(__file__).parent / "web"
BODY_LIMIT = 8_000_000
READS = (
    "neuron",
    "look",
    "gaze",
    "mattered",
    "habits",
)  # jobs that the page sends by itself while the person looks around
SHORT = (
    *READS,
    "find",
    "left",
)  # over soon: another question waits for them. "left": an answer that nobody listens to any more
TYPES = {".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".svg": "image/svg+xml"}
SAFE = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
    "img-src 'self' blob: data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Cache-Control": "no-store",
}


class Refused(Exception):
    """A request that cannot be done now, with the sentence for the person."""

    def __init__(self, text: str, status: int = 409) -> None:
        super().__init__(text)
        self.status = status


@dataclass
class Folder:
    """A model folder under one of the roots."""

    path: Path
    name: str
    kind: str
    need: int
    size: int
    problem: str | None = None


def scan(roots: list[Path]) -> list[Folder]:
    """The model folders in the places that `places.folders` knows. A link that leads out of its root is left out."""
    found: dict[Path, Folder] = {}
    for root in roots:
        root = root.expanduser().resolve()
        if not root.is_dir():
            continue
        for path in places.folders(root):
            real = path.resolve()
            if not real.is_relative_to(root) or real in found:
                continue
            if (real / "config.json").is_file() and any(real.glob("*.safetensors")):
                found[real] = describe(real)
            elif any(real.glob("*.gguf")):
                found[real] = Folder(real, places.name(real), "gguf", 0, 0, places.GGUF)
    return sorted(found.values(), key=lambda f: f.problem is not None)  # the ones that can be opened come first


def unfit(folder: Path) -> str | None:
    """What the core says against this folder from its config alone, or None."""
    from openqwen import load  # here, because the stand-in does not need it and MLX comes with it

    try:
        load._config(folder)
    except load.LoadError as error:
        return str(error)
    return None


def describe(folder: Path) -> Folder:
    try:
        config = json.loads((folder / "config.json").read_text("utf-8"))
        kind = str(config.get("model_type", "unknown"))
        size = sum(p.stat().st_size for p in folder.glob("*.safetensors"))
        problem = unfit(folder)
        return Folder(folder, places.name(folder), kind, 0 if problem else memory.need(folder), size, problem)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        return Folder(folder, places.name(folder), "unknown", 0, 0, f"Its files cannot be read: {error}")


ENDED = "The process that held the model ended. The memory may have run out."


@dataclass
class Model:
    """The process with the model, seen from the server. One job at a time."""

    stand_in: bool = False
    cpu: bool = False
    state: str = "empty"  # empty, loading, ready, running
    folder: Folder | None = None
    tree: dict | None = None
    message: str = ""
    process: multiprocessing.process.BaseProcess | None = None
    lock: threading.Condition = field(default_factory=threading.Condition)
    job: str = ""  # what is running

    def load(self, folder: Folder) -> None:
        with self.lock:
            if self.state in ("loading", "running"):
                raise Refused("The model is busy. Stop it first.")
            self.unload()
            here, there = multiprocessing.get_context("spawn").Pipe()
            self.process = multiprocessing.get_context("spawn").Process(
                target=worker.main, args=(there, str(folder.path), self.stand_in, self.cpu), daemon=True
            )
            self.process.start()
            there.close()
            self.pipe, self.folder, self.state, self.message = here, folder, "loading", ""
            threading.Thread(target=self._wait, args=(here,), daemon=True).start()

    def _wait(self, pipe: multiprocessing.connection.Connection) -> None:
        try:
            reply = pipe.recv()
            if "tree" in reply:
                with self.lock:
                    if pipe is self.pipe and self.state == "loading":
                        self.tree = reply["tree"]
                reply = pipe.recv()
        except (EOFError, OSError, TypeError):
            reply = {"error": "The process that loads the model ended before it was done. The memory may have run out."}
        with self.lock:
            if pipe is not self.pipe or self.state != "loading":
                return  # unloaded while it was loading
            if "error" in reply:
                self.unload()
                self.message = reply["error"]
            else:
                self.tree, self.state = reply["value"], "ready"

    def unload(self) -> None:
        """End the process. Its memory goes back at once, whatever it was doing."""
        with self.lock:
            process = self.process
            if process is not None:
                process.terminate()
                process.join(5)
                if process.is_alive():
                    process.kill()
                    process.join(5)
                if (
                    process.is_alive()
                ):  # it is not forgotten: another model beside it could fill the memory of the machine
                    raise Refused(
                        "The process that holds the model does not end yet. Its memory is still taken. Try again soon."
                    )
                self.pipe.close()
            self.process = None
            self.state, self.folder, self.tree, self.message = "empty", None, None, ""

    def stop(self) -> None:
        with self.lock:
            if self.state == "running":
                self.pipe.send({"op": "stop"})

    def notice(self) -> None:
        """A process that ended while nobody asked it anything holds no model any more."""
        with self.lock:
            if self.state == "ready" and self.process is not None and not self.process.is_alive():
                self.unload()
                self.message = ENDED

    def ask(self, job: dict) -> Iterator[dict | None]:
        """Send one job and give its messages as they come; None about once a second while there is nothing to tell."""
        with self.lock:
            self.lock.wait_for(lambda: self.state != "running" or self.job not in SHORT, timeout=60)
            self.notice()
            if self.state == "loading":
                raise Refused("The model is still loading.")
            if self.state == "running":
                raise Refused("The model is still at work. Stop it first.")
            if self.state == "empty":
                raise Refused(self.message or "No model is loaded.")
            pipe = self.pipe
            try:
                pipe.send(job)
            except OSError:
                self.unload()
                self.message = ENDED
                raise Refused(ENDED) from None
            self.state, self.job = "running", job["op"]
        messages = self._messages(pipe)
        next(messages)  # from here on, closing it frees the model, even when nobody ever reads a message
        return messages

    def _messages(self, pipe: multiprocessing.connection.Connection) -> Iterator[dict | None]:
        over = False
        try:
            yield None
            while not over:
                if not pipe.poll(1):
                    yield None
                    continue
                message = pipe.recv()
                over = bool(message.get("done"))
                yield message
        except (EOFError, OSError, TypeError):  # TypeError: the pipe was closed by an unload while it was read
            over = True
            with self.lock:
                if pipe is self.pipe and self.process is not None:
                    self.unload()
                    self.message = ENDED
            yield {"done": True, "error": self.message or "The model was unloaded."}
        finally:
            if not over:  # nobody listens any more: stop, and read what is still on its way
                with self.lock:
                    if pipe is self.pipe:
                        self.job = "left"
                threading.Thread(target=self._drain, args=(pipe,), daemon=True).start()
            else:
                self._free(pipe)

    def _drain(self, pipe: multiprocessing.connection.Connection) -> None:
        try:
            pipe.send({"op": "stop"})
            while not pipe.recv().get("done"):
                pass
        except (EOFError, OSError):
            pass
        self._free(pipe)

    def _free(self, pipe: multiprocessing.connection.Connection) -> None:
        with self.lock:
            if pipe is self.pipe and self.state == "running":
                self.state = "ready"
            self.lock.notify_all()

    def answer(self, job: dict) -> object:
        """A job with one answer."""
        for message in self.ask(job):
            if message and message.get("done"):
                if "error" in message:
                    raise Refused(message["error"], 400)
                return message["value"]
        raise Refused("The model gave no answer.")


class App:
    def __init__(self, roots: list[Path], data: Path, stand_in: bool = False, cpu: bool = False) -> None:
        self.roots, self.stand_in = roots, stand_in
        self.store = Store(data)
        self.model = Model(stand_in=stand_in, cpu=cpu)
        self.map: atlas.Map | None = None
        self.map_lock = threading.Lock()

    def folders(self) -> list[Folder]:
        if self.stand_in:
            from openqwen import fake

            return [Folder(Path(m["folder"]), m["name"], m["type"], 0, 0) for m in fake.MODELS]
        return scan(self.roots)

    def held(self) -> int:
        """What the loaded model gives back when another one takes its place."""
        now = self.model.folder
        return max(0, now.need - int(memory.WORK)) if now else 0

    def models(self) -> dict:
        available = memory.available()
        free = available + self.held()
        found, holders = self.folders(), None
        rows = []
        for f in found:
            problem = f.problem
            if problem is None and f.need > free:
                holders = memory.biggest() if holders is None else holders
                problem = memory.refusal(f.need, free, holders)
            rows.append(
                {
                    "folder": str(f.path),
                    "name": f.name,
                    "type": f.kind,
                    "need": f.need,
                    "size": f.size,
                    "opens": f.problem is None,
                    "problem": problem,
                }
            )
        return {
            "models": rows,
            "available": available,
            "roots": [str(r) for r in self.roots],
            "stand_in": self.stand_in,
        }

    def state(self) -> dict:
        model = self.model
        model.notice()
        with model.lock:
            folder = model.folder
            return {
                "state": model.state,
                "model": {"folder": str(folder.path), "name": folder.name, "need": folder.need} if folder else None,
                "message": model.message,
                "available": memory.available(),
                "stand_in": self.stand_in,
            }

    def map_folder(self) -> Path:
        folder = self.model.folder
        if folder is None:
            raise Refused("No model is loaded.")
        return atlas.folder_of(self.store.folder, folder.path)

    def experts(self) -> atlas.Map:
        """The map of the loaded model. It is counted here, so it can be asked while the model answers."""
        folder = self.map_folder()
        with self.map_lock:
            if self.map is None or self.map.folder != folder:
                self.map = atlas.Map(folder)
            return self.map

    def experts_overview(self) -> dict:
        left, of = len(atlas.missing(self.map_folder())), len(atlas.TEXTS)
        if left:
            return {"made": False, "read": of - left, "of": of}
        found = self.experts()
        with self.map_lock:  # two pages at once must not count the groups twice
            return {"made": True, "read": of, "of": of, **found.overview()}

    def load(self, wanted: str) -> dict:
        folder = next((f for f in self.folders() if str(f.path) == wanted), None)
        if folder is None:
            raise Refused("That folder is not one of the models under the configured folders.", 403)
        if folder.problem:
            raise Refused(folder.problem)
        with self.model.lock:  # two pages that load at the same moment: the second one finds the first one loading
            self.replace(folder)
        return self.state()

    def replace(self, folder: Folder) -> None:
        if self.model.state in ("loading", "running"):
            raise Refused("The model is busy. Stop it first.")
        for held in (
            self.held(),
            0,
        ):  # first with the loaded model still there: it must not go for one that cannot come
            free = memory.available() + held
            if folder.need > free:
                raise Refused(
                    memory.refusal(folder.need, free, memory.biggest()) or "It does not fit in the free memory."
                )
            self.model.unload()
        self.model.load(folder)


def text_of(body: dict, key: str, limit: int = 100_000) -> str:
    value = body.get(key)
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise Refused(f"'{key}' must be a text.", 400)
    return value


def addresses(body: dict) -> list[str]:
    off = body.get("off", [])
    if not isinstance(off, list) or len(off) > 20_000 or not all(isinstance(a, str) and len(a) < 200 for a in off):
        raise Refused("'off' must be a list of addresses.", 400)
    return off


def number(value: object, low: float, high: float, otherwise: float) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return otherwise
    return min(high, max(low, value))


def pushes(given: object) -> list[dict]:
    """Differences between two texts that are added at a layer. The core checks the layer and the time."""
    good = isinstance(given, list) and len(given) <= 20 and all(isinstance(p, dict) for p in given)
    if not good or not all(type(p.get("layer")) is int for p in given):
        raise Refused("'push' must be a list of pushes with a layer and two texts.", 400)
    if not all(p.get("when") is None or isinstance(p["when"], str) and len(p["when"]) < 40 for p in given):
        raise Refused("The time of a push is a text such as think or 10-20.", 400)
    return [
        {
            "layer": p["layer"],
            "from": text_of(p, "from", 4000),
            "to": text_of(p, "to", 4000),
            "strength": float(number(p.get("strength"), -1000, 1000, 1)),
            **({"when": p["when"]} if p.get("when") else {}),
        }
        for p in given
    ]


def turns_of(body: dict) -> list[dict]:
    messages = body.get("messages")
    good = isinstance(messages, list) and 0 < len(messages) <= 400
    if not good or not all(
        isinstance(m, dict) and m.get("role") in ("system", "user", "assistant") and isinstance(m.get("content"), str)
        for m in messages
    ):
        raise Refused("'messages' must be a list of turns with a role and a content.", 400)
    return [{"role": m["role"], "content": m["content"]} for m in messages]


def hunt_job(body: dict) -> dict:
    """The core checks the words and what is hunted."""
    given = body.get("settings") if isinstance(body.get("settings"), dict) else {}
    keep = given.get("keep", [])
    if not isinstance(keep, list) or len(keep) > 10 or not all(isinstance(q, str) and len(q) <= 4000 for q in keep):
        raise Refused("'keep' must be a list of up to 10 questions.", 400)
    settings = {
        "what": given.get("what", "neurons"),
        "to": text_of(given, "to", 100) if given.get("to") else None,
        "keep": [q for q in keep if q.strip()],
        "seconds": number(given.get("seconds"), 1, 3600, 180),
    }
    word = text_of(body, "word", 100)
    return {"op": "hunt", "messages": turns_of(body), "word": word, "off": addresses(body), "settings": settings}


def settings_of(body: dict) -> dict:
    given = body.get("settings") if isinstance(body.get("settings"), dict) else {}
    return {
        "max_tokens": int(number(given.get("max_tokens"), 1, 8192, 200)),
        "temperature": float(number(given.get("temperature"), 0, 2, 0)),
        "seed": int(number(given.get("seed"), 0, 2**31 - 1, 0)),
        "thinking": given.get("thinking") is True,
        "calls": given.get("calls") is True,
        "push": pushes(given.get("push", [])),
    }


def run_job(body: dict) -> dict:
    turns, settings = turns_of(body), settings_of(body)
    compare = body.get("compare") is True
    return {"op": "run", "messages": turns, "off": addresses(body), "settings": settings, "compare": compare}


def look_job(body: dict) -> dict:
    tokens, position = body.get("tokens"), body.get("position")
    if not isinstance(tokens, list) or not tokens or not all(type(t) is int and t >= 0 for t in tokens):
        raise Refused("'tokens' must be a list of token numbers.", 400)
    if type(position) is not int or not 0 < position < len(tokens):
        raise Refused("'position' must be a place after the first token.", 400)
    return {
        "op": "look",
        "tokens": tokens,
        "position": position,
        "off": addresses(body),
        "push": pushes(body.get("push", [])),
    }


def gaze_job(body: dict, op: str) -> dict:
    """What a head, a layer or all layers looked back at ("gaze"), and what their words did to the said word ("mattered")."""
    job = look_job(body)
    about: dict = {"off": job.pop("off"), "push": pushes(body.get("push", []))}
    for key in ("start", "layer", "head"):
        value = body.get(key)
        if value is not None and (type(value) is not int or value < 0):
            raise Refused(f"'{key}' must be a whole number.", 400)
        about[key] = value
    if op == "gaze":
        about["texts"] = body.get("texts") is True
    elif body.get("places") is not None:
        places = body["places"]
        if (
            not isinstance(places, list)
            or not 0 < len(places) <= 100
            or not all(type(p) is int and p >= 0 for p in places)
        ):
            raise Refused("'places' must be a list of up to 100 places.", 400)
        about["places"] = places
    return {**job, "op": op, "about": about}


def sober_job(body: dict) -> dict:
    """How much noise each layer takes before it no longer says the answer that begins at `start`."""
    job = look_job({**body, "position": body.get("start")})
    part = body.get("part", "")
    if part not in ("", ".attn", ".mlp"):
        raise Refused("'part' must be .attn, .mlp or nothing.", 400)
    return {"op": "sober", "tokens": job["tokens"], "start": job["position"], "part": part}


def damage_job(body: dict) -> dict:
    """Where the damage sits: healthy states given back at one layer after the other."""
    return {"op": "damage", "messages": turns_of(body), "off": addresses(body), "settings": settings_of(body)}


def heal_job(body: dict) -> dict:
    """The answer of the changed model with healthy states at one layer. The core checks the layer."""
    layer, way = body.get("layer"), body.get("way", "all")
    if type(layer) is not int:
        raise Refused("'layer' must be the number of a layer.", 400)
    if way not in ("all", "question", "answer", "attn", "mlp"):
        raise Refused("'way' must be all, question, answer, attn or mlp.", 400)
    return {**damage_job(body), "op": "heal", "layer": layer, "way": way}


def transplant_job(body: dict) -> dict:
    """One question's state in the answer to another. The core checks the layers and looks for the words."""
    about: dict = {"words": int(number(body.get("words"), 1, 200, 12)), "off": addresses(body)}
    take, layers, follow = body.get("take", "end"), body.get("layers"), body.get("follow")
    if isinstance(take, dict):
        take = {"from": text_of(take, "from", 200), "to": text_of(take, "to", 200)}
    elif take not in ("end", "all"):
        raise Refused("'take' must be end, all, or a word of each question.", 400)
    if layers is not None and (
        not isinstance(layers, list) or not 0 < len(layers) <= 200 or not all(type(n) is int for n in layers)
    ):
        raise Refused("'layers' must be a list of layer numbers.", 400)
    if follow is not None and type(follow) is not bool:
        raise Refused("'follow' must be true or false.", 400)
    about |= {"take": take, "layers": layers, "follow": follow}
    giver, taker = text_of(body, "giver", 4000), text_of(body, "taker", 4000)
    return {"op": "transplant", "giver": giver, "taker": taker, "settings": settings_of(body), "about": about}


def find_job(body: dict) -> dict:
    kind = body.get("kind")
    limit = int(number(body.get("limit"), 1, 500, 60))
    about: dict = {"off": addresses(body), "push": pushes(body.get("push", [])), "limit": limit}
    if kind == "text":
        about["text"] = text_of(body, "text")
    elif kind == "difference":
        about["text"], about["other"] = text_of(body, "text"), text_of(body, "other")
    elif kind == "words":
        words = body.get("words")
        if not isinstance(words, list) or not 0 < len(words) <= 20 or not all(isinstance(w, str) and w for w in words):
            raise Refused("'words' must be a list of up to 20 words.", 400)
        about["words"] = words
    else:
        raise Refused("'kind' must be text, difference or words.", 400)
    return {"op": "find", "kind": kind, "about": about}


class Handler(BaseHTTPRequestHandler):
    app: App
    protocol_version = "HTTP/1.1"
    server_version = "openqwen"
    sys_version = ""

    def log_message(self, format: str, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        self.handle_one(self.get)

    def do_POST(self) -> None:
        self.handle_one(self.post)

    def do_PUT(self) -> None:
        self.handle_one(self.put)

    def do_DELETE(self) -> None:
        self.handle_one(self.delete)

    def handle_one(self, act) -> None:
        self.started = False
        try:
            self.guard()
            act([unquote(part) for part in urlsplit(self.path).path.split("/")[1:]])
        except Refused as error:
            self.close_connection = True  # a body that was not read must not be taken for the next request
            self.reply({"error": str(error)}, error.status)
        except atlas.AtlasError as error:
            self.close_connection = True
            self.reply({"error": str(error)}, 404)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True
        except Exception as error:
            self.close_connection = True
            if not self.started:
                self.reply({"error": f"The server failed: {type(error).__name__}: {error}"}, 500)

    def guard(self) -> None:
        """Only this page may talk to the server: a site that the person has open must not reach the model."""
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if self.headers.get("Host") not in hosts:
            raise Refused("Wrong host.", 403)
        origin = self.headers.get("Origin")
        if origin is not None and origin not in {f"http://{h}" for h in hosts}:
            raise Refused("Wrong origin.", 403)
        if self.headers.get("Sec-Fetch-Site", "same-origin") not in ("same-origin", "none"):
            raise Refused("Wrong origin.", 403)
        if self.command in ("POST", "PUT") and self.headers.get_content_type() != "application/json":
            raise Refused("The body must be JSON.", 415)

    def body(self) -> object:
        try:
            size = int(self.headers.get("Content-Length", ""))
        except ValueError:
            raise Refused("The length of the body is missing.", 411) from None
        if not 0 <= size <= BODY_LIMIT:
            raise Refused("The body is too long.", 413)
        try:
            return json.loads(self.rfile.read(size) or b"{}")
        except ValueError:
            raise Refused("The body is not JSON.", 400) from None

    def fields(self) -> dict:
        body = self.body()
        if not isinstance(body, dict):
            raise Refused("The body must be a JSON object.", 400)
        return body

    def asked(self) -> dict:
        """The fields of a question to the model. A page names the model that it shows: another page may have opened a different one."""
        body = self.fields()
        self.same_model(body.get("folder"))
        return body

    def same_model(self, folder: object) -> None:
        now = self.app.model.folder
        if now and folder is not None and folder != str(now.path):
            raise Refused(f"{now.name} is open now: another page opened it. Ask again.")

    def query(self, name: str) -> str | None:
        """What stands after the question mark of the address."""
        return parse_qs(urlsplit(self.path).query).get(name, [None])[0]

    def head(self, status: int, kind: str, length: int | None) -> None:
        self.started = True
        self.send_response(status)
        self.send_header("Content-Type", kind)
        for key, value in SAFE.items():
            self.send_header(key, value)
        if length is None:
            self.send_header("Connection", "close")
            self.close_connection = True
        else:
            self.send_header("Content-Length", str(length))
        self.end_headers()

    def reply(self, value: object, status: int = 200) -> None:
        data = json.dumps(value, ensure_ascii=False).encode("utf-8", "replace")
        self.head(status, "application/json; charset=utf-8", len(data))
        self.wfile.write(data)

    def get(self, path: list[str]) -> None:
        app = self.app
        if path[:2] in (["api", "neuron"], ["api", "experts"]):  # these speak of the loaded model
            self.same_model(self.query("folder"))
        match path:
            case ["api", "state"]:
                self.reply(app.state())
            case ["api", "models"]:
                self.reply(app.models())
            case ["api", "anatomy"]:
                if app.model.tree is None:
                    raise Refused("No model is loaded.")
                self.reply(app.model.tree)
            case ["api", "neuron", address] if len(address) < 200:
                self.reply(app.model.answer({"op": "neuron", "address": address}))
            case ["api", "experts"]:
                self.reply(app.experts_overview())
            case ["api", "experts", address] if len(address) < 200:
                self.reply(app.experts().face(address))
            case ["api", kind] if kind in KINDS:
                self.reply({"items": app.store.all(kind)})
            case ["api", kind, name] if kind in KINDS:
                item = app.store.get(kind, name)
                if item is None:
                    raise Refused("There is nothing under that name.", 404)
                self.reply(item)
            case ["api", *_]:
                raise Refused("No such call.", 404)
            case _:
                self.file(path)

    def file(self, path: list[str]) -> None:
        name = "/".join(path) or "index.html"
        target = (WEB / name).resolve()
        if not target.is_relative_to(WEB.resolve()) or not target.is_file():
            raise Refused("No such page.", 404)
        kind = TYPES.get(target.suffix) or mimetypes.guess_type(target.name)[0] or "application/octet-stream"
        data = target.read_bytes()
        self.head(200, f"{kind}; charset=utf-8" if kind.startswith("text/") else kind, len(data))
        self.wfile.write(data)

    def post(self, path: list[str]) -> None:
        app = self.app
        match path:
            case ["api", "load"]:
                self.reply(app.load(text_of(self.fields(), "folder")))
            case ["api", "unload"]:
                self.body()
                app.model.unload()
                self.reply(app.state())
            case ["api", "stop"]:
                self.body()
                app.model.stop()
                self.reply(app.state())
            case ["api", "run"]:
                self.stream(run_job(self.asked()))
            case ["api", "hunt"]:
                self.stream(hunt_job(self.asked()))
            case ["api", "sober"]:
                self.stream(sober_job(self.asked()))
            case ["api", "damage"]:
                self.stream(damage_job(self.asked()))
            case ["api", "heal"]:
                self.stream(heal_job(self.asked()))
            case ["api", "transplant"]:
                self.stream(transplant_job(self.asked()))
            case ["api", "experts", "map"]:
                self.asked()
                self.stream({"op": "map", "folder": str(app.map_folder())})
            case ["api", "experts", "weigh"]:
                group = text_of(self.asked(), "group", 40)
                self.stream({"op": "weigh", "folder": str(app.map_folder()), "group": group})
            case ["api", "look"]:
                self.reply(app.model.answer(look_job(self.asked())))
            case ["api", "gaze"]:
                self.reply(app.model.answer(gaze_job(self.asked(), "gaze")))
            case ["api", "mattered"]:
                self.reply(app.model.answer(gaze_job(self.asked(), "mattered")))
            case ["api", "habits"]:
                self.asked()
                self.reply(app.model.answer({"op": "habits"}))
            case ["api", "find"]:
                self.reply(app.model.answer(find_job(self.asked())))
            case _:
                raise Refused("No such call.", 404)

    def stream(self, job: dict) -> None:
        messages = self.app.model.ask(job)
        try:
            self.head(200, "text/event-stream; charset=utf-8", None)
            for message in messages:
                if message is None:
                    line = ": still here\n\n"  # fails when the page is gone, and the run ends with it
                elif message.get("done"):
                    if "error" not in message:
                        continue
                    line = event_line({"event": "error", "text": message["error"]})
                else:
                    line = event_line(message)
                self.wfile.write(line.encode("utf-8", "replace"))
                self.wfile.flush()
        finally:
            messages.close()

    def put(self, path: list[str]) -> None:
        match path:
            case ["api", kind, name] if kind in KINDS and 0 < len(name.strip()) <= NAME_LIMIT:
                try:
                    seen = self.query("seen")
                    seen = None if seen is None else float(seen)
                except ValueError:
                    raise Refused("'seen' must be a number.", 400) from None
                try:
                    self.reply(self.app.store.put(kind, name, self.body(), seen))
                except Taken:
                    raise Refused("Another page has written here since. Nothing was overwritten.", 412) from None
            case ["api", kind, _] if kind in KINDS:
                raise Refused(f"A name has 1 to {NAME_LIMIT} characters.", 400)
            case _:
                raise Refused("No such call.", 404)

    def delete(self, path: list[str]) -> None:
        match path:
            case ["api", kind, name] if kind in KINDS:
                if not self.app.store.delete(kind, name):
                    raise Refused("There is nothing under that name.", 404)
                self.reply({"deleted": name})
            case _:
                raise Refused("No such call.", 404)


def event_line(event: dict) -> str:
    return f"data: {json.dumps(event, ensure_ascii=False)}\n\n"


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64  # the standard 5 turns away a page and its files when they come at once

    def handle_error(self, request: object, client_address: object) -> None:
        """A browser that goes away in the middle is no fault. Anything else is shown."""
        if not isinstance(sys.exception(), ConnectionError):
            super().handle_error(request, client_address)


def serve(app: App, port: int) -> Server:
    """A server bound to the loopback address. The caller runs it."""
    handler = type("BoundHandler", (Handler,), {"app": app})
    return Server(("127.0.0.1", port), handler)


def wait_until_ready(app: App, seconds: float) -> bool:
    end = time.monotonic() + seconds
    while app.model.state == "loading" and time.monotonic() < end:
        time.sleep(0.02)
    return app.model.state == "ready"
