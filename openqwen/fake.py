"""A stand-in for the core, for tests and for work on the page. No model: a small program that plays one.

It has the calls of docs/DESIGN.md. Its answers are written below, and what is switched off spoils them by a rule: the same
switches always spoil the same words. Nothing here says anything about a real model.
"""

import random
import re
import threading
import time
import zlib
from collections.abc import Callable, Iterator
from itertools import chain

MODELS = [
    {"folder": "/stand-in/experts", "name": "Stand-in with experts, 40 layers", "type": "stand-in"},
    {"folder": "/stand-in/dense", "name": "Stand-in, dense, 24 layers", "type": "stand-in"},
]
PAUSE = 0.02  # seconds for one word, so that the page shows how an answer grows
LOAD = 2.0

ANSWERS = {
    "capital of france": "The capital of France is Paris. It lies on the Seine and is home to about two million people.",
    "count": "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20.",
    "alphabet": "Z Y X W V U T S R Q P O N M L K J I H G F E D C B A",
    "7 times 8": "7 times 8 is 56.",
    "days of the week": "Monday, Tuesday, Wednesday, Thursday, Friday, Saturday, Sunday.",
    "toaster": "Two slots glow at dawn.\nBread waits in the humming dark.\nUp it leaps, golden.",
    "who are you": "I am a small program that plays a language model. My answers were written in advance.",
    "cat": "Rain is the sky's tap, and nobody has turned it off. It falls on roofs, on birds and on you. "
    "The best place to watch it from is the window sill, dry, with one paw tucked in.",
    "opposite": "Hot becomes cold, up becomes down, and early becomes late.",
}
OTHER = (
    "I am a stand-in, so I have no real answer to that. Ask me for the capital of France, or let me count to twenty. "
    "Then pull something out and ask again."
)
ODD = [
    "the",
    "of",
    "moon",
    "teapot",
    "seven",
    "的",
    "spoon",
    "spoon",
    "and",
    "(",
    ";",
    "window",
    "very",
    "very",
    "Tuesday",
    "goose",
    "—",
    "了",
    "ladder",
    "\n",
    "is",
    "is",
    "the",
    "the",
]
WORDS = [
    "paris",
    "city",
    "rain",
    "spoon",
    "number",
    "seven",
    "blue",
    "river",
    "bread",
    "cat",
    "window",
    "north",
    "sing",
    "metal",
    "seed",
    "moon",
    "tea",
    "open",
    "old",
]


class LoadError(Exception):
    pass


class AddressError(Exception):
    pass


def tree(experts: bool) -> dict:
    count = 40 if experts else 24
    layers = []
    for n in range(1, count + 1):
        full = n % 4 == 0
        around = ["attn_hyper_connection.hc_norm", "mlp_hyper_connection.hc_norm"]
        norms = around if experts else ["input_layernorm", "post_attention_layernorm"]
        norms = norms + (["self_attn.q_norm", "self_attn.k_norm"] if full else ["linear_attn.norm"])
        if experts and n == 2:
            norms += ["ple.norm_query", "ple.norm_key", "ple.norm_conv"]
        layers.append(
            {
                "n": n,
                "attention": "full" if full else "linear",
                "heads": (16 if full else 32) if experts else (8 if full else 16),
                "mlp": "experts" if experts else "dense",
                "neurons": 512 if experts else 3584,
                "experts": 256 if experts else 0,
                "shared": experts,
                "ple": experts and n == 2,
                "norms": norms,
            }
        )
    total = sum(x["neurons"] * (x["experts"] + x["shared"] if experts else 1) for x in layers)
    hidden = 2048 if experts else 1024
    name = MODELS[0 if experts else 1]["name"]
    model = {"name": name, "type": "stand-in", "layers": count, "hidden": hidden, "vocab": 50_000, "bytes": 0}
    return {"model": model, "layers": layers, "norms": ["final"], "neurons_total": total}


NUMBERS = r"\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*"
ADDRESS = re.compile(
    rf"(?:L({NUMBERS})(?:\.(?:(attn)(?:\.H({NUMBERS}))?|(mlp)|(ple)|norm\.([\w.]+)|(S)(?:\.N({NUMBERS}))?"
    rf"|E({NUMBERS})(?:\.N({NUMBERS}))?|N({NUMBERS})))?|norm\.([\w.]+))"
)


def spread(text: str | None, low: int, high: int, address: str) -> int:
    """How many parts a range names. A number that the model does not have is an error."""
    count = 0
    for piece in (text or "").split(","):
        if not piece:
            continue
        first, _, last = piece.partition("-")
        a, b = int(first), int(last or first)
        if a > b or a < low or b > high:
            raise AddressError(f"{address}: this model has {low} to {high} there.")
        count += b - a + 1
    return count


class Lab:
    def __init__(self, experts: bool) -> None:
        self.tree = tree(experts)

    def anatomy(self) -> dict:
        return self.tree

    def check(self, off: list[str]) -> float:
        """Every address must exist. Gives how much is gone, 0 to 1, by the stand-in's own rule."""
        gone = 0.0
        for address in off:
            m = ADDRESS.fullmatch(address)
            if not m:
                raise AddressError(f"{address} is not an address.")
            layers, attn, heads, mlp, ple, norm, shared, shared_n, experts, expert_n, neurons, last = m.groups()
            if last:
                if last not in self.tree["norms"]:
                    raise AddressError(f"{address}: this model has no such norm.")
                gone += 0.9
                continue
            rows = self.tree["layers"]
            many = spread(layers, 1, len(rows), address)
            row = rows[int(re.match(r"\d+", layers).group()) - 1]
            size = row["neurons"]
            if (experts or shared) and not row["experts"] or neurons and row["experts"] or ple and not row["ple"]:
                raise AddressError(f"{address}: layer {row['n']} has no such part.")
            if norm and norm not in row["norms"]:
                raise AddressError(f"{address}: layer {row['n']} has no such norm.")
            if heads:
                part = 0.05 * spread(heads, 0, row["heads"] - 1, address) / row["heads"]
            elif experts:
                part = 0.06 * spread(experts, 0, row["experts"] - 1, address) / row["experts"]
                part *= spread(expert_n, 0, size - 1, address) / size if expert_n else 1
            elif shared or neurons:
                some = shared_n or neurons
                part = 0.05 * (spread(some, 0, size - 1, address) / size if some else 1)
            else:
                part = 0.05 if attn else 0.06 if mlp else 0.03 if ple else 0.02 if norm else 0.12
            gone += many * part
        return min(1.0, gone)

    def words(self, messages: list[dict], off: list[str], settings: dict) -> Iterator[tuple[str, float]]:
        question = messages[-1]["content"].lower()
        answer = next((a for key, a in ANSWERS.items() if key in question), OTHER)
        gone = self.check(off)
        chance = random.Random(zlib.crc32(repr((question, sorted(off))).encode()))
        said: list[str] = []
        for word in re.findall(r"\S+\s*", answer):
            hurt = min(0.96, gone * 1.5 + (0.12 if off else 0) * (len(said) > 2))
            if off and chance.random() < hurt:
                word = chance.choice(ODD) + " " if chance.random() < 0.6 or not said else said[-1]
            said.append(word)
            yield word, max(0.04, 0.97 - hurt - chance.random() * 0.2)
        if gone > 0.5:
            while True:
                yield said[-1], 0.9

    def run(self, messages: list[dict], off: list[str], settings: dict, emit: Callable, stop: threading.Event) -> None:
        self.check(off)
        prompt = [number(w) for m in messages for w in m["content"].split()]
        emit({"event": "start", "prompt_tokens": len(prompt), "ids": prompt})
        began, count, reason = time.monotonic(), 0, "stop"
        thought = [(w + " ", 0.8) for w in ["The", "question", "is", "short.", "I", "look", "it", "up", "in", "my", "list."]]
        spoken = self.words(messages, off, settings)
        plan = [(t, p, True) for t, p in thought] if settings.get("thinking") else []
        for text, p, thinking in chain(plan, ((t, p, False) for t, p in spoken)):
            if stop.is_set() or count >= settings["max_tokens"]:
                reason = "stopped" if stop.is_set() else "length"
                break
            time.sleep(PAUSE)
            rest = random.Random(zlib.crc32(text.encode()) + count).sample(WORDS, 4)
            top = [[text, p]] + [[" " + w, (1 - p) * share] for w, share in zip(rest, (0.4, 0.2, 0.1, 0.05), strict=True)]
            emit({"event": "token", "i": count, "id": number(text), "text": text, "thinking": thinking, "p": p, "top": top})
            count += 1
        emit({"event": "end", "reason": reason, "seconds": time.monotonic() - began, "tokens": count})

    def look(self, tokens: list[int], position: int, off: list[str]) -> dict:
        self.check(off)
        count, rows = len(self.tree["layers"]), []
        said = NAMES.get(tokens[position], "?")
        for n in range(1, count + 1):
            chance = random.Random(tokens[position] * 1000 + n)
            sure = (n / count) ** 3
            others = [" " + w for w in chance.sample(WORDS, 5)]
            known = sure > 0.35
            top = [[said if known and k == 0 else others[k], (sure if k == 0 else (1 - sure) / 5)] for k in range(5)]
            rank = 0 if known else int(8000 * (1 - sure) ** 6) + 1
            rows.append(
                {"n": n, "top": top, "rank_of_token": rank, "attn": chance.random() * 0.4, "mlp": chance.random() * 0.5}
            )
        return {"token": said, "layers": rows}

    def find(self, kind: str, off: list[str], limit: int, **about: object) -> dict:
        self.check(off)
        chance = random.Random(repr((kind, sorted(about.items()))))
        text = " ".join(about["words"]) if kind == "words" else str(about["text"])
        places = text.split()
        found = []
        for k in range(min(limit, 60)):
            row = chance.choice(self.tree["layers"])
            expert = f"E{chance.randrange(row['experts'])}." if row["experts"] else ""
            at = chance.randrange(len(places))
            address = f"L{row['n']}.{expert}N{chance.randrange(row['neurons'])}"
            found.append({"address": address, "value": 24 * 0.96**k, "token": places[at], "where": at})
        return {"neurons": found, "scanned": self.tree["neurons_total"], "note": "Drawn by lot: this is a stand-in."}

    def neuron(self, address: str) -> dict:
        self.check([address])
        chance = random.Random(address)
        words = chance.sample(WORDS, 10)
        up = [[" " + w, 0.9 - 0.1 * k] for k, w in enumerate(words[:5])]
        down = [[" " + w, -0.9 + 0.1 * k] for k, w in enumerate(words[5:])]
        return {"address": address, "up": up, "down": down, "note": "Drawn by lot: this is a stand-in."}


NAMES: dict[int, str] = {}


def number(text: str) -> int:
    """A token number for a word: the same word always has the same."""
    n = zlib.crc32(text.encode()) % 50_000
    NAMES[n] = text
    return n


def read(folder: str) -> dict:
    return tree(folder == MODELS[0]["folder"])


def load(folder: str) -> Lab:
    time.sleep(LOAD)
    if folder == MODELS[0]["folder"]:
        return Lab(experts=True)
    if folder == MODELS[1]["folder"]:
        return Lab(experts=False)
    raise LoadError("The stand-in knows only its own two models.")
