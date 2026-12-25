"""A stand-in for the core, for tests and for work on the page. No model: a small program that plays one.

It has the calls of docs/DESIGN.md. Its answers are written below, and what is switched off spoils them by a rule: the same
switches always spoil the same words. Nothing here says anything about a real model.
"""

import os
import random
import re
import threading
import time
import zlib
from collections.abc import Callable, Iterator
from functools import cache
from itertools import islice

import numpy as np

from openqwen import atlas
from openqwen.address import NEURONS, AddressError, parse
from openqwen.when import READ, THINK, When, WhenError
from openqwen.when import parse as time_of

MODELS = [
    {"folder": "/stand-in/experts", "name": "Stand-in with experts, 40 layers", "type": "stand-in"},
    {"folder": "/stand-in/dense", "name": "Stand-in, dense, 24 layers", "type": "stand-in"},
]
PAUSE = 0.02  # seconds for one word, so that the page shows how an answer grows
LOAD = float(os.environ.get("OPENQWEN_STAND_IN_LOAD", "2"))

ANSWERS = {
    "capital of france": "The capital of France is Paris. It lies on the Seine and is home to about two million people.",
    "count": "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20.",
    "alphabet": "Z Y X W V U T S R Q P O N M L K J I H G F E D C B A",
    "7 times 8": "7 times 8 is 56.",
    "poem about the sea": "The sea keeps turning in its bed, it cannot sleep, it hums instead.",
    "boil an egg": "Put the egg into boiling water. Wait eight minutes. Cool it and peel it.",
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
THOUGHT = "The question is short. I look it up in my list. "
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
                "neurons": 257 * 512 if experts else 3584,
                "experts": 256 if experts else 0,
                "chosen": 8 if experts else 0,
                "expert_neurons": 512 if experts else 0,
                "shared": experts,
                "shared_neurons": 512 if experts else 0,
                "ple": experts and n == 2,
                "norms": norms,
            }
        )
    total = sum(x["neurons"] for x in layers)
    hidden = 2048 if experts else 1024
    name = MODELS[0 if experts else 1]["name"]
    model = {"name": name, "type": "stand-in", "layers": count, "hidden": hidden, "vocab": 50_000, "bytes": 0}
    return {"model": model, "layers": layers, "norms": ["final"], "neurons_total": total}


class Lab:
    def __init__(self, experts: bool) -> None:
        self.tree = tree(experts)

    def anatomy(self) -> dict:
        return self.tree

    def check(self, off: list[str]) -> float:
        """Every address must exist. Gives how much is gone, 0 to 1, by the stand-in's own rule."""
        return min(1.0, sum(self._gone(text) for text in off))

    def _gone(self, text: str) -> float:
        address = parse(text)
        kind, rows = address.kind, self.tree["layers"]
        if kind == "last norm":
            if address.name not in self.tree["norms"]:
                raise AddressError(f"{text}: this model has no such norm.")
            return 0.9
        if address.layers[0] < 1 or address.layers[-1] > len(rows):
            raise AddressError(f"{text}: this model has the layers 1 to {len(rows)}.")
        gone = 0.0
        for row in (rows[n - 1] for n in address.layers):
            experts, inside = row["experts"], kind in ("expert", "expert neuron", "route", "shared", "shared neuron")
            missing = kind == "norm" and address.name not in row["norms"] or kind == "ple" and not row["ple"]
            if missing or inside and not experts or kind == "neuron" and experts:
                raise AddressError(f"{text}: layer {row['n']} has no such part.")
            size = row["expert_neurons"] or row["neurons"]
            items = row["heads"] if kind == "head" else experts
            if address.items and address.items[-1] >= items or address.neurons and address.neurons[-1] >= size:
                raise AddressError(f"{text}: layer {row['n']} does not have that many.")
            part = {"layer": 0.12, "attn": 0.05, "head": 0.05, "norm": 0.02, "ple": 0.03, "shared": 0.05}.get(
                kind, 0.06
            )
            part *= len(address.items) / items if address.items else 1
            gone += part * (len(address.neurons) / size if kind in NEURONS else 1)
        if address.noise is not None:
            return gone * min(3.0, address.noise / 2)
        return gone * (min(3.0, abs(1 - address.times)) if address.hold is None else 3.0)

    def words(
        self, messages: list[dict], off: list[str], push: list[dict] = (), thinking: bool = False
    ) -> Iterator[tuple[str, float, bool, str]]:
        """The words with their chance, whether they are thought, and their own time. A word is spoiled only by what is at work on it."""
        question = messages[-1]["content"].lower()
        answer = next((a for key, a in ANSWERS.items() if key in question), OTHER)
        changes = [(text, parse(text).when, self._gone(text)) for text in off]
        try:
            changes += [
                (f"push {p['layer']} {p['to']}", time_of(p["when"]) if p.get("when") else None, 0.1) for p in push
            ]
        except WhenError as error:
            raise AddressError(f"A push: {error}") from error
        chance = random.Random(zlib.crc32(repr((question, sorted(text for text, _, _ in changes))).encode()))
        said: list[str] = []
        plan = [(THINK, k, w) for k, w in enumerate(re.findall(r"\S+\s*", THOUGHT), 1)] if thinking else []
        plan += [("answer", k, w) for k, w in enumerate(re.findall(r"\S+\s*", answer), 1)]
        gone = 0.0
        for part, k, word in plan:
            now = [size for _, when, size in changes if when is None or when.part == READ or when.covers((part, k))]
            gone = min(1.0, sum(now))
            hurt = min(0.96, gone * 1.5 + (0.12 if now else 0) * (k > 3))
            if now and chance.random() < hurt:
                word = chance.choice(ODD) + " " if chance.random() < 0.6 or not said else said[-1]
            said.append(word)
            yield word, max(0.04, 0.97 - hurt - random.Random(k).random() * 0.2), part == THINK, f"@{When(part, k, k)}"
        while gone > 0.5:
            k += 1
            yield said[-1], 0.9, False, f"@{k}"

    def run(self, messages: list[dict], off: list[str], settings: dict, emit: Callable, stop: threading.Event) -> None:
        for event in self._events(messages, off, settings, stop):
            emit(event)

    def compare(
        self, messages: list[dict], off: list[str], settings: dict, emit: Callable, stop: threading.Event
    ) -> None:
        """Both sides, one word each in turn."""
        sides = {
            "normal": self._events(messages, [], {**settings, "push": []}, stop),
            "changed": self._events(messages, off, settings, stop),
        }
        said: dict[str, list[dict]] = {"normal": [], "changed": []}
        together = True
        while sides:
            for side in list(sides):
                event = next(sides[side], None)
                if event is None:
                    del sides[side]
                    continue
                if event["event"] in ("token", "end"):
                    said[side].append(event)
                if (
                    together
                    and side == "changed"
                    and event["event"] == "token"
                    and len(said["normal"]) == len(said["changed"])
                ):
                    event["shift"] = min(1.0, abs(event["p"] - said["normal"][-1].get("p", 0)))
                emit({**event, "side": side})
            if together and said["normal"] and len(said["normal"]) == len(said["changed"]):
                a, b = said["normal"][-1], said["changed"][-1]
                if a.get("id") != b.get("id"):
                    together = False
                    words = {
                        "normal": [a.get("text", ""), a.get("p", 0.9), 0.1],
                        "changed": [b.get("text", ""), 0.02, b.get("p", 0.9)],
                    }
                    emit({"event": "parted", "i": len(said["normal"]) - 1, "said": words})

    def _events(self, messages: list[dict], off: list[str], settings: dict, stop: threading.Event) -> Iterator[dict]:
        self.check(off)
        prompt = [number(w) for m in messages for w in re.findall(r"\S+\s*", m["content"])]
        yield {"event": "start", "prompt_tokens": len(prompt), "ids": prompt}
        began, count, reason = time.monotonic(), 0, "stop"
        for text, p, thinking, when in self.words(
            messages, off, settings.get("push", []), settings.get("thinking", False)
        ):
            if stop.is_set() or count >= settings["max_tokens"]:
                reason = "stopped" if stop.is_set() else "length"
                break
            time.sleep(PAUSE)
            rest = random.Random(zlib.crc32(text.encode()) + count).sample(WORDS, 4)
            top = [[text, p]] + [
                [" " + w, (1 - p) * share] for w, share in zip(rest, (0.4, 0.2, 0.1, 0.05), strict=True)
            ]
            called = {"calls": drawn(count, "prose", [text])[0].ravel().tolist()} if settings.get("calls") else {}
            yield {
                "event": "token",
                "i": count,
                "id": number(text),
                "text": text,
                "thinking": thinking,
                "p": p,
                "top": top,
                "when": when,
                **called,
            }
            count += 1
        yield {"event": "end", "reason": reason, "seconds": time.monotonic() - began, "tokens": count}

    def look(self, tokens: list[int], position: int, off: list[str], push: list[dict]) -> dict:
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

    def find(self, kind: str, off: list[str], push: list[dict], limit: int, **about: object) -> dict:
        self.check(off)
        chance = random.Random(repr((kind, sorted(about.items()))))
        text = " ".join(about["words"]) if kind == "words" else str(about["text"])
        places = text.split()
        found = []
        for k in range(min(limit, 60)):
            row = chance.choice(self.tree["layers"])
            expert = f"E{chance.randrange(row['experts'])}." if row["experts"] else ""
            at = chance.randrange(len(places))
            address = f"L{row['n']}.{expert}N{chance.randrange(row['expert_neurons'] or row['neurons'])}"
            found.append({"address": address, "value": 24 * 0.96**k, "token": places[at], "where": at})
        return {"neurons": found, "scanned": self.tree["neurons_total"], "note": "Drawn by lot: this is a stand-in."}

    def sober(self, tokens: list[int], start: int, part: str, emit: Callable, stop: threading.Event) -> None:
        """How much noise each layer takes, drawn by lot."""
        chance, ladder = random.Random(repr((tokens, part))), [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, None]
        for row in self.tree["layers"]:
            if stop.is_set():
                break
            time.sleep(PAUSE)
            limit = ladder[min(7, max(0, round(chance.gauss(1 + row["n"] / 10, 1))))]
            emit({"event": "limit", "n": row["n"], "limit": limit, "kept": [[limit or 16.0, 0.4 if limit else 0.9]]})
        emit(
            {
                "event": "end",
                "reason": "stopped" if stop.is_set() else "stop",
                "words": len(tokens) - start,
                "normal": 1.0,
                "seconds": 1.0,
            }
        )

    def damage(
        self, messages: list[dict], off: list[str], settings: dict, emit: Callable, stop: threading.Event
    ) -> None:
        """Rows that rise at the last changed layer, with invented numbers."""
        gone, count = self.check(off), len(self.tree["layers"])
        push = settings.get("push", [])
        if not off and not push:
            raise AddressError("Nothing is changed: no damage to find.")
        rows = [n for a in off for n in parse(a).layers] + [p["layer"] for p in push]
        first, last = min(rows, default=1), max(rows, default=1)
        said = ["".join(t for t, *_ in islice(self.words(messages, a, b), 16)) for a, b in (([], ()), (off, push))]
        ways = ["all", "question", "answer", "attn", "mlp"]
        faint = (
            "This damage is small, and the rows jump about. (Invented: this is a stand-in.)" if gone < 0.06 else None
        )
        emit({"event": "start", "healthy": said[0], "broken": said[1], "moved": 0.5, "words": [], "asked": [], "question_ends": 0,
              "faint": faint, "layers": list(range(1, count + 1)), "ways": ways, "ids": []})  # fmt: skip
        for n in range(1, count + 1):
            for way in ways:
                if stop.is_set():
                    emit(
                        {"event": "end", "reason": "stopped", "seconds": 1.0, "whole_from": None, "too_late_from": None}
                    )
                    return
                time.sleep(PAUSE / 5)
                luck = random.Random(repr((off, n, way))).random() * 0.1
                done = 0.0 if n < first else 1.0 if n >= last else (n - first + 1) / (last - first + 1)
                part = {
                    "all": done,
                    "question": done * max(0.0, 1 - (n - last) / 12),
                    "answer": done * min(1.0, n / count),
                }.get(way, luck * 3)
                emit(
                    {
                        "event": "place",
                        "layer": n,
                        "way": way,
                        "recovered": part if part in (0.0, 1.0) else part - luck,
                        "right": 0,
                        "of": 16,
                    }
                )
        emit(
            {
                "event": "end",
                "reason": "done",
                "seconds": 1.0,
                "whole_from": last,
                "too_late_from": min(count, last + 11),
            }
        )

    def heal(
        self,
        messages: list[dict],
        off: list[str],
        settings: dict,
        emit: Callable,
        stop: threading.Event,
        layer: int,
        way: str,
    ) -> None:
        """Healed behind the last changed layer, spoiled before it."""
        self.check([*off, f"L{layer}"])
        late = all(parse(a).layers[-1] <= layer for a in off) and way == "all"
        self.run(
            messages, [] if late else off, {**settings, "push": [] if late else settings.get("push", [])}, emit, stop
        )

    def transplant(
        self, giver: str, taker: str, settings: dict, emit: Callable, stop: threading.Event, words: int, take: object, layers: list | None, follow: bool | None, off: list[str]
    ) -> None:  # fmt: skip
        """Early layers keep the taker's answer, late ones have the giver's, and between them both are mixed."""
        self.check(off)
        count = len(self.tree["layers"])
        layers = layers or list(range(1, count + 1))
        self.check([f"L{n}" for n in layers])
        a, b = (
            [t for t, *_ in islice(self.words([{"role": "user", "content": q}], off), words)] for q in (giver, taker)
        )
        follow = not isinstance(take, dict) if follow is None else follow
        emit(
            {
                "event": "start",
                "giver": "".join(a),
                "taker": "".join(b),
                "between": 1.0,
                "follow": follow,
                "places": [],
                "layers": layers,
            }
        )
        for n in layers:
            if stop.is_set():
                break
            time.sleep(PAUSE * 2)
            says = "taker" if n < count * 0.45 or a == b else "giver" if n > count * 0.7 else "other"
            cut = min(len(a), 2 + n % 4)
            text = "".join({"taker": b, "giver": a, "other": a[:cut] + b[cut:]}[says])
            emit(
                {
                    "event": "place",
                    "layer": n,
                    "text": text,
                    "says": says,
                    "at": 0,
                    "like_giver": n / count,
                    "like_taker": 1 - n / count,
                }
            )
        emit({"event": "end", "reason": "stopped" if stop.is_set() else "done", "seconds": 1.0})

    def hunt(
        self, messages: list[dict], word: str, off: list[str], settings: dict, emit: Callable, stop: threading.Event
    ) -> None:
        """The way of a hunt with invented numbers, so that the page has something to show."""
        self.check(off)
        said = "".join(text for text, *_ in self.words(messages, off))
        if word.lower() not in said.lower():
            raise AddressError(
                f"Asked again from the start, the model does not say {word}. There is nothing to forget."
            )
        chance, last, runs = random.Random(word), len(self.tree["layers"]), 0
        kind = {"heads": "attn.H{}", "experts": "E{}"}.get(
            settings["what"], "E7.N{}" if self.tree["layers"][0]["experts"] else "N{}"
        )
        parts = [f"L{n}." + kind.format(chance.randrange(4)) for n in sorted(chance.sample(range(1, last + 1), 3))]
        emit(
            {
                "event": "hunt",
                "step": "start",
                "runs": 0,
                "word": word,
                "to": settings["to"],
                "answer": said,
                "what": settings["what"],
            }
        )
        for count, p in [(0, 0.97), (1, 0.71), (4, 0.18), (3, 0.24)]:
            for n in range(last, 0, -1):
                if stop.is_set():
                    break
                time.sleep(PAUSE)
                emit({"event": "hunt", "step": "back", "runs": runs, "layer": n, "count": count, "careful": 0})
            runs += 40
            about = {"count": count, "set": parts[:count], "p": p, "says": "teapot", "met": p < 0.3, "careful": 0}
            emit({"event": "hunt", "step": "try", "runs": runs, **about})
        note = "This is a stand-in: nothing was hunted, and the numbers are invented."
        end = {
            "event": "hunted",
            "word": word,
            "to": settings["to"],
            "before": said,
            "runs": runs,
            "seconds": 1.0,
            "note": note,
        }
        if stop.is_set():
            emit({**end, "reason": "stopped"})
            return
        after = "".join(text for text, *_ in self.words(messages, parts))
        after = re.sub(re.escape(word), settings["to"] or "teapot", after, flags=re.IGNORECASE)
        other = {"question": "What do bees make?", "before": "Honey", "after": "Honey", "same": True, "kept": True}
        others = [
            other,
            {"question": "What is 7 plus 5?", "before": "12", "after": "teapot", "same": False, "kept": False},
        ]
        found = {
            "set": parts,
            "after": after,
            "ended": True,
            "checked": 12,
            "needed": True,
            "others": others,
            "others_read": 16,
        }
        emit({**end, "reason": "found", **found, "plain": {"places": 300, "flips": 4, "moved": 0.01}, "also": []})

    def gaze(
        self,
        tokens: list[int],
        position: int,
        off: list[str],
        layer: int | None,
        head: int | None,
        texts: bool,
        **_: object,
    ) -> dict:
        self.check(off)
        linear = layer is not None and self.tree["layers"][layer - 1]["attention"] == "linear"
        chance = random.Random(repr((tokens[position], layer, head)))
        looked = [chance.random() ** 9 * (-1 if linear and chance.random() < 0.3 else 1) for _ in range(position)]
        looked[0] += 0.4 * sum(map(abs, looked))
        whole = sum(map(abs, looked))
        words = [NAMES.get(t, "?") for t in tokens]
        full = sum(row["attention"] == "full" for row in self.tree["layers"])
        answer = {"at": position - 1, "said": words[position], "layer": layer, "head": head, "check": 0.0}
        answer |= {
            "looked": [x / whole for x in looked],
            "fetched": [chance.random() ** 6 for _ in looked],
            "note": "Drawn by lot: this is a stand-in.",
        }
        if texts:
            answer |= {"texts": words, "kinds": "f" + "".join("w" if re.search(r"\w", w) else "m" for w in words[1:])}
        if layer is None:
            return answer | {"kind": "all", "full": full, "linear": len(self.tree["layers"]) - full}
        count = self.tree["layers"][layer - 1]["heads"]
        heads = [
            {"head": h, "top": chance.randrange(position), "share": chance.random(), "part": 1 / count}
            for h in range(count)
        ]
        gone = [[position // 3, position // 2]] if position > 60 and not linear else []
        for p in range(*(gone[0] if gone else (0, 0))):
            answer["looked"][p] = answer["fetched"][p] = 0.0
        heads = [row | {"off": f"L{layer}.attn.H{row['head']}" in off} for row in heads]
        return answer | {"kind": "linear" if linear else "full", "left_out": gone, "heads": heads, "sum": 0.1}

    def mattered(
        self, tokens: list[int], position: int, off: list[str], places: list[int] | None = None, **about: object
    ) -> dict:
        self.check(off)
        chance = random.Random(tokens[position])
        places = places or chance.sample(range(position), min(12, position))
        rows = [
            {"place": p, "p": chance.random() * 0.8, "moved": chance.random() ** 3, "lot": k > 8}
            for k, p in enumerate(places)
        ]
        about = {key: about.get(key) for key in ("layer", "head")}
        return about | {
            "p": 0.8,
            "rows": rows,
            "places": position,
            "without": 0.5,
            "note": "Drawn by lot: this is a stand-in.",
        }

    def habits(self) -> dict:
        chance, names = random.Random(5), ["first", "itself", "before", "back 2", "after", "same", "marks"]
        rows = [chance.choice(self.tree["layers"]) for _ in range(24)]
        found = [
            {
                "layer": row["n"],
                "head": chance.randrange(row["heads"]),
                "habit": names[k % 7],
                "share": 0.95 - k / 50,
                "low": 0.4,
                "high": 1.0,
                "even": 0.02,
            }
            for k, row in enumerate(rows)
        ]
        return {
            "heads": found,
            "asked": sum(row["heads"] for row in self.tree["layers"]),
            "texts": 3,
            "drawn": 2,
            "note": "Drawn by lot: this is a stand-in.",
        }

    def map_experts(self, folder: str, emit: Callable, stop: threading.Event) -> None:
        """A map drawn by lot, in which some experts like one kind of text or word."""
        if not self.tree["layers"][0]["experts"]:
            raise atlas.AtlasError("This model has no experts, so there is no map of them.")
        left, of = atlas.missing(folder), len(atlas.TEXTS)
        done = of - len(left)
        for text in left:
            if stop.is_set():
                break
            time.sleep(PAUSE)
            words = re.findall(r"\s*(?:[\u4e00-\u9fff]|[^\W\u4e00-\u9fff]+|[^\w\s])", text.body)
            weights = np.tile(np.linspace(0.3, 0.05, 8), (len(words), 40, 1))
            atlas.keep(
                folder, text, words, range(1, 41), 256, drawn(len(text.key + text.body), text.kind, words), weights
            )
            done += 1
            emit({"event": "progress", "read": done, "of": of})
        emit({"event": "end", "reason": "stop" if done == of else "stopped", "read": done, "of": of})

    def weigh_experts(self, folder: str, group: str, emit: Callable, stop: threading.Event) -> None:
        """By the stand-in's own rule a text becomes harder with the share of its calls that is gone."""
        found = atlas.Map(folder)

        def loss(text: atlas.Text, off: list[str]) -> np.ndarray:
            time.sleep(PAUSE / 4)
            gone = np.isin(found.flat[found.texts.index(text)], [found.index(a.removesuffix(".route")) for a in off])
            return 2 + 4 * gone.mean(axis=(1, 2))[:-1]

        result = found.weigh(group, loss, emit, stop)
        if result is not None:
            emit({"event": "weighed", "result": result})
        emit({"event": "end", "reason": "stopped" if result is None else "stop"})

    def neuron(self, address: str) -> dict:
        self.check([address])
        chance = random.Random(address)
        words = chance.sample(WORDS, 10)
        up = [[" " + w, 0.9 - 0.1 * k] for k, w in enumerate(words[:5])]
        down = [[" " + w, -0.9 + 0.1 * k] for k, w in enumerate(words[5:])]
        return {"address": address, "up": up, "down": down, "note": "Drawn by lot: this is a stand-in."}


@cache
def likings() -> tuple[np.ndarray, np.ndarray]:
    """How much each of the stand-in's experts is asked for, and the one kind of text or word that it likes (-1: none)."""
    luck = np.random.default_rng(1)
    kinds = len(atlas.KINDS) + 2
    return luck.normal(0, 1.3, (40, 256)), np.where(
        luck.random((40, 256)) < 0.12, luck.integers(0, kinds, (40, 256)), -1
    )


def drawn(seed: int, kind: str, words: list[str]) -> np.ndarray:
    """Eight experts for each word in each layer, by lot."""
    asked, likes = likings()
    luck = np.random.default_rng(seed)
    found = []
    for word in words:
        mine = (likes == atlas.KINDS.index(kind)) | (likes == 10) & any(c.isdigit() for c in word)
        mine |= (likes == 11) & (not any(c.isalnum() for c in word))
        found.append(np.argpartition(-(asked + 3.5 * mine + luck.gumbel(size=(40, 256))), 8, axis=1)[:, :8])
    return np.array(found)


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
