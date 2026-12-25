"""Prove what the page says about heads on a real model, and measure what it costs.

    python tools/prove_gaze.py FOLDER RESULTS.jsonl [--cpu] [--lines 220]

Each part writes its result to RESULTS as soon as it is there. Started again with the same file, it goes on with the parts that are missing.

    same      an answer before and after all of this: the same words with the same chances
    weights   weights times values against each head's own output, on three questions
    habits    the heads with a habit
    copying   a row of words by lot, said three times: the chance of the right next word without the heads that look for it, and without others
    long      a long list and a question about one line: what each layer's index left out, who looks at the line, what a click costs
    sizes     do the words that a head looks at matter? The order by weight against the order by what the chances do
"""

import argparse
import json
import random
import statistics
import threading
import time
import traceback
from pathlib import Path

import mlx.core as mx
import numpy as np

QUESTIONS = [
    "Anna has a red bike and Tom has a blue car. What colour is the bike of Anna?",
    "What is the capital of France? Answer in one short sentence.",
    "Write one sentence about a cat that is afraid of a cucumber.",
]
COLOURS = [
    "red",
    "blue",
    "green",
    "yellow",
    "white",
    "black",
    "purple",
    "orange",
    "brown",
    "grey",
    "pink",
    "silver",
    "golden",
]
THINGS = [
    "kite",
    "lamp",
    "drum",
    "chair",
    "clock",
    "sail",
    "bell",
    "ladder",
    "kettle",
    "violin",
    "basket",
    "mirror",
    "helmet",
    "carpet",
    "anchor",
]


def answer(lab, question, most=24):
    events = []
    lab.run([{"role": "user", "content": question}], [], {"max_tokens": most}, events.append, threading.Event())
    words = [e for e in events if e["event"] == "token"]
    return events[0]["ids"], words


def same(lab):
    from openqwen import gaze

    prompt, words = answer(lab, QUESTIONS[1])
    ids = prompt + [w["id"] for w in words]
    gaze.gaze(lab, ids, len(ids) - 1, start=len(prompt))
    gaze.mattered(lab, ids, len(ids) - 1, start=len(prompt), layer=4, head=0)
    return {"same": answer(lab, QUESTIONS[1]) == (prompt, words), "words": "".join(w["text"] for w in words)}


def weights(lab):
    from openqwen import gaze

    miss = {"linear": [], "full": []}
    for question in QUESTIONS:
        prompt, words = answer(lab, question)
        ids = prompt + [w["id"] for w in words]
        for position in range(len(prompt), len(ids), 5):
            glance = gaze.read(lab, ids, position, start=len(prompt))
            glance.weigh(list(glance.reading.modules))
            for n, linear in glance.reading.linear.items():
                miss["linear" if linear else "full"] += glance.check(n).tolist()
    return {
        kind: {"heads": len(all_), "median": statistics.median(all_), "most": max(all_)} for kind, all_ in miss.items()
    }


def heads(lab):
    from openqwen import habits

    began = time.time()
    found = habits.habits(lab)
    return {**found, "seconds": round(time.time() - began, 1)}


def copying(lab):
    from openqwen import habits
    from openqwen.inside import inside_of

    inside, found = inside_of(lab), habits.habits(lab)["heads"]
    parts = lab.points.parts
    looking = [f"L{r['layer']}.attn.H{r['head']}" for r in found if r["habit"] == "after"]
    known = {f"L{r['layer']}.attn.H{r['head']}" for r in found}
    kind = {n: layer.is_linear for n, layer in enumerate(inside.model.model.layers, start=1)}

    def right(off):
        chances = []
        for row in habits.rows_by_lot(inside, 3):
            scores = mx.softmax(inside.forward(row, logits=True, off=off).astype(mx.float32), axis=-1)
            size = len(row) // habits.TIMES
            chances.append([scores[i, row[i + 1]].item() for i in range(size, len(row) - 1)])
        return round(float(np.mean(chances)), 4)

    lot, drawn = random.Random(1), []
    for _ in range(5):  # as many others, from the same kind of attention
        others = []
        for address in looking:
            linear = kind[int(address[1:].split(".")[0])]
            pool = [f"L{n}.attn.H{h}" for n in parts if kind[n] == linear for h in range(parts[n]["heads"])]
            others.append(lot.choice([a for a in pool if a not in known and a not in others]))
        drawn.append(right(others))
    each = {address: right([address]) for address in looking[:12]}
    return {
        "looking": looking,
        "whole": right([]),
        "without them": right(looking),
        "without others": drawn,
        "without one": each,
    }


def long(lab, lines):
    from openqwen import gaze

    lot = random.Random(4)
    things = [(100 + i, lot.choice(COLOURS), lot.choice(THINGS)) for i in range(lines)]
    room, colour, thing = things[lines // 3]
    text = "\n".join(f"Room {r} holds a {c} {t}." for r, c, t in things)
    prompt, words = answer(lab, f"{text}\n\nWhat does room {room} hold? Answer in a few words.", 16)
    ids = prompt + [w["id"] for w in words]
    said = "".join(w["text"] for w in words)
    position = next((len(prompt) + i for i, w in enumerate(words) if colour in w["text"].lower()), len(prompt))
    times = {}

    def timed(name, act):
        began = time.time()
        value = act()
        times[name] = round(time.time() - began, 2)
        return value

    whole = timed("first click", lambda: gaze.gaze(lab, ids, position, start=len(prompt), texts=True))
    timed("another word", lambda: gaze.gaze(lab, ids, position + 1, start=len(prompt)))
    timed("back", lambda: gaze.gaze(lab, ids, position, start=len(prompt)))
    joined, line = "", f"Room {room} holds a {colour} {thing}."
    starts = []
    for piece in whole["texts"]:
        starts.append(len(joined))
        joined += piece
    at = joined.index(line)
    places = [i for i, s in enumerate(starts) if at <= s < at + len(line)]
    layers, best = {}, []
    for n in lab.points.parts:
        found = timed("a layer", lambda n=n: gaze.gaze(lab, ids, position, start=len(prompt), layer=n))
        gone = [p for a, b in found["left_out"] for p in range(a, b + 1)]
        if found["kind"] == "full":
            layers[n] = {"left out": len(gone), "the line": round(sum(p not in gone for p in places) / len(places), 2)}
        glance = gaze.read(lab, ids, position, start=len(prompt))
        w = np.abs(np.array(glance.weights[n]))
        shares = w[:, places].sum(axis=1) / w.sum(axis=1)
        best += [[round(float(s), 3), f"L{n}.attn.H{h}", found["kind"]] for h, s in enumerate(shares)]
    best.sort(reverse=True)
    top = best[0][1][1:].split(".attn.H")
    tried = timed(
        "mattered, a head",
        lambda: gaze.mattered(lab, ids, position, start=len(prompt), layer=int(top[0]), head=int(top[1])),
    )
    everywhere = timed("mattered, the text", lambda: gaze.mattered(lab, ids, position, start=len(prompt)))

    def name(rows):
        return [
            [whole["texts"][r["place"]], r["place"], round(r["p"], 3), round(r["moved"], 4), r["lot"]]
            for r in sorted(rows, key=lambda r: -r["moved"])[:8]
        ]

    return {
        "tokens": len(ids), "line": line, "said": said, "at": whole["said"], "check": whole["check"], "seconds": times, "index": layers,
        "line's places": [places[0], places[-1]], "heads on the line": best[:15],
        "head": {"p": tried["p"], "without": tried["without"], "rows": name(tried["rows"])},
        "text": {"p": everywhere["p"], "rows": name(everywhere["rows"])},
    }  # fmt: skip


def sizes(lab):
    from openqwen import gaze

    first, marks, pairs = [], [], {"looked": [], "fetched": []}
    best = {"looked": [], "fetched": []}
    for question in QUESTIONS:
        prompt, words = answer(lab, question)
        ids = prompt + [w["id"] for w in words]
        for position in list(range(len(prompt), len(ids), 6))[:4]:
            whole = gaze.gaze(lab, ids, position, start=len(prompt), texts=True)
            kinds = np.array(list(whole["kinds"]))[:position]
            looked = np.array(whole["looked"])
            first.append(float(looked[0]))
            marks.append(float(looked[1:][kinds[1:] != "w"].sum()))
            for n in [n for n in lab.points.parts if lab.language_model.model.layers[n - 1].is_linear is False]:
                found = gaze.gaze(lab, ids, position, start=len(prompt), layer=n)
                tried = {
                    r["place"]: r["moved"]
                    for r in gaze.mattered(lab, ids, position, start=len(prompt), layer=n, seconds=60)["rows"]
                }
                if len(tried) < 8 or max(tried.values()) < 0.005:
                    continue  # the layer does not move the chances by more than the rounding does
                places = list(tried)
                for kind in pairs:
                    size = np.array([found[kind][p] for p in places])
                    moved = np.array([tried[p] for p in places])
                    rank = lambda a: np.argsort(np.argsort(a))  # noqa: E731
                    pairs[kind].append(float(np.corrcoef(rank(size), rank(moved))[0, 1]))
                    best[kind].append(places[int(size.argmax())] == places[int(moved.argmax())])
    return {
        "weight on the first token": round(float(np.mean(first)), 3), "on the frame and marks": round(float(np.mean(marks)), 3),
        "layers": len(pairs["looked"]),
        "order agrees": {k: round(float(np.median(v)), 2) if v else None for k, v in pairs.items()},
        "the same word on top": {k: round(float(np.mean(v)), 2) if v else None for k, v in best.items()},
    }  # fmt: skip


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder")
    parser.add_argument("results", type=Path)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--lines", type=int, default=220)
    given = parser.parse_args()
    if given.cpu:
        mx.set_default_device(mx.cpu)
    mx.set_cache_limit(1 << 30)
    done = (
        {json.loads(line)["part"] for line in given.results.read_text().splitlines()}
        if given.results.exists()
        else set()
    )
    parts = {
        "same": same,
        "weights": weights,
        "habits": heads,
        "copying": copying,
        "long": lambda lab: long(lab, given.lines),
        "sizes": sizes,
    }
    left = {name: part for name, part in parts.items() if name not in done}
    if not left:
        return
    from openqwen.load import load

    lab = load(given.folder)
    for name, part in left.items():
        began = time.time()
        try:
            with lab.lock:
                result = part(lab)
        except Exception:  # the other parts can still be measured, and this one is asked again the next time
            traceback.print_exc()
            continue
        result = {
            "part": name,
            "seconds it took": round(time.time() - began, 1),
            "peak GB": round(mx.get_peak_memory() / 1e9, 1),
            **result,
        }
        with given.results.open("a") as out:
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
        print(json.dumps(result, ensure_ascii=False)[:2500], flush=True)


if __name__ == "__main__":
    main()
