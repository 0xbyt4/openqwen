"""What the page tells about an answer, against a second way to get it: python -m tools.prove_said <model folder> [--cpu]

One line for each check, as soon as it is done. A model of 16 bits rounds differently when it reads a text at once and word by word, so
the chances may differ a little; the lines say by how much.
"""

import sys
import threading
from unittest import mock

import mlx.core as mx
import numpy as np

from openqwen import guard
from openqwen.load import load

ASK = [{"role": "user", "content": "What is the capital of France?"}]
STORY = (
    "The old harbour town woke slowly. A baker carried bread along the wet street, and two gulls fought over a crust. "
)
PUSH = [{"layer": 12, "from": "The weather is nice today.", "to": "Arr, the pirate captain drinks rum!", "strength": 1}]


def answer(lab, call, messages, off=(), **settings):
    events = []
    getattr(lab, call)(messages, list(off), {"max_tokens": 12, **settings}, events.append, threading.Event())
    return events


def words(events, side=None):
    return [e for e in events if e["event"] == "token" and e.get("side") == side]


def tell(name, good, more=""):
    print(f"{'ok   ' if good else 'WRONG'} {name}. {more}", flush=True)


def looks(lab):
    """The last layer in a look says what the answer said at that word: normal, with a switch, with a push."""
    middle = lab.anatomy()["model"]["layers"] // 2
    for name, off, push in (
        ("nothing", [], []),
        ("a switch", [f"L{middle}.mlp"], []),
        ("a push", [f"L{middle}.mlp"], PUSH),
    ):
        events = answer(lab, "run", ASK, off, push=push)
        prompt, said = events[0]["ids"], words(events)
        ids, off_by, first = prompt + [w["id"] for w in said], [], 0
        for i, word in enumerate(said[:6]):
            last = lab.look(ids, len(prompt) + i, off, push)["layers"][-1]
            off_by.append(abs(last["p_of_token"] - word["p"]))
            first += last["rank_of_token"] == 0
        text = "".join(w["text"] for w in said)
        tell(
            f"look with {name}",
            max(off_by) < 0.2,
            f"first in {first} of {len(off_by)}, chances up to {max(off_by):.3f} apart: {text!r}",
        )


def long_prompt(lab):
    """A prompt read in blocks against the same prompt read at once by the library."""
    events = answer(lab, "run", [{"role": "user", "content": STORY * 60 + "What did the baker carry?"}])
    ids, model = events[0]["ids"], lab.language_model
    model._position_ids = model._rope_deltas = None
    scores = model(mx.array([ids]), cache=model.make_cache(), logits_to_keep=1).logits[0, -1]
    chances, first = np.array(mx.softmax(scores.astype(mx.float32))), words(events)[0]
    text = "".join(w["text"] for w in words(events))
    apart = abs(float(chances[first["id"]]) - first["p"])
    tell(f"a prompt of {len(ids)} tokens", chances.argmax() == first["id"], f"first word {apart:.3f} apart: {text!r}")


def idle_expert(lab):
    """An expert that nobody called can go, or its neuron can be held: not one chance may move."""
    layer = lab.anatomy()["model"]["layers"] // 2
    count, called = lab.points.parts[layer]["experts"], set()
    if not count:
        return
    with lab.points.listening(
        (f"L{layer}.experts", lambda n, v, about: called.update(np.array(about["experts"]).ravel().tolist()))
    ):
        answer(lab, "run", ASK)
    idle, busy = min(set(range(count)) - called), min(called)
    for off, moves in (
        ([f"L{layer}.E{idle}"], False),
        ([f"L{layer}.E{idle}.N3=8"], False),
        ([f"L{layer}.E{busy}"], True),
    ):
        shifts = [w["shift"] for w in words(answer(lab, "compare", ASK, off), "changed") if "shift" in w]
        tell(
            f"{off[0]}, {'called' if moves else 'not called'}",
            (max(shifts) > 0) == moves,
            f"moved up to {max(shifts):.4f}",
        )


def same_luck(lab):
    events = answer(lab, "compare", ASK, temperature=1.0, seed=3, thinking=True)
    parted = [e for e in events if e["event"] == "parted"]
    tell(
        "two equal sides at temperature 1, thinking",
        not parted,
        repr("".join(w["text"] for w in words(events, "normal"))),
    )


def two_tokens(lab):
    """How often a mask is built for a text of two tokens, where the library's own would write before its row (see guard.py)."""
    if not any("indexer" in layer.get("self_attn", {}) for layer in lab.language_model.model.layers):
        return
    built, repair, model = [], guard.inside, lab.language_model
    with mock.patch.object(guard, "inside", lambda choice: built.append(choice.key_len) or repair(choice)):
        for name, rows in (("one text", [[5, 9]]), ("a batch", [[5, 9], [7, 8]])):
            for cache in (model.make_cache(), None):
                built.clear()
                model._position_ids = model._rope_deltas = None
                mx.eval(model(mx.array(rows), cache=cache).logits)
                print(
                    f"      two tokens, {name}, {'with' if cache else 'without'} a cache: {len(built)} masks built",
                    flush=True,
                )


def main():
    if "--cpu" in sys.argv:
        mx.set_default_device(mx.cpu)
    mx.set_cache_limit(1 << 30)
    lab = load(sys.argv[1])
    for check in (looks, long_prompt, idle_expert, same_luck, two_tokens):
        check(lab)
    print(f"most memory: {mx.get_peak_memory() / 1e9:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
