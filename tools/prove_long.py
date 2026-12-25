"""Long texts, where Qwen4's sparse attention begins to leave text out: do the points and the switches still do what they say?

    python -m tools.prove_long MODEL [--cpu] [--tokens 2600] [--out long.jsonl]

Each check writes one line to `--out` when it is done, and a second start leaves out what is there. All runs that are compared read in the same blocks.

1. idle: a listener at every point that changes nothing, against the library alone. Every score must be the same, bit for bit.
2. off: switches against the same parts made silent by hand (their last projection gives zero). Bit for bit again.
3. kept: an answer that begins from kept states and skips the layers below its change, with the experts watched, against one that reads all.
"""

import argparse
import json
from pathlib import Path

import mlx.core as mx

from openqwen import atlas
from openqwen.load import load
from openqwen.run import _prompt
from openqwen.talk import Words

STEPS = 8
SPENT = ("seconds", "read", "from_layer", "again")


def question(lab, tokens):
    """The map's own texts, as many as are needed, and a question about the first of them."""
    text, bodies = "", [t.body for t in atlas.TEXTS]
    while len(lab.tokenizer.encode(text)) < tokens:
        text += bodies[0] + "\n\n"
        bodies = [*bodies[1:], bodies[0]]
    return [{"role": "user", "content": text + "What is the first of these texts about? Answer in one sentence."}]


def scores(lab, ids, pairs=(), said=None):
    """The scores after the prompt and after each of the next words. `said`: the words to read; None: the likeliest ones."""
    model, cache, found, words = lab.language_model, lab.language_model.make_cache(), [], []
    model._position_ids = model._rope_deltas = None
    with lab.points.listening(*pairs):
        begin = 0
        for end in Words(ids).cuts:
            out = model(mx.array([ids[begin:end]]), cache=cache, logits_to_keep=1).logits
            mx.eval(out, [c.state for c in cache])
            begin = end
        for i in range(STEPS):
            found.append(out[0, -1])
            words.append(mx.argmax(out[0, -1]).item() if said is None else said[i])
            out = model(mx.array([[words[-1]]]), cache=cache, logits_to_keep=1).logits
            mx.eval(out)
    return mx.stack(found).astype(mx.float32), words


def silent(module, only=None):
    """Make a projection give zero, for one expert or for all. Returns what puts it back."""
    names = [n for n in ("scales", "biases") if n in module] or ["weight"]
    before = {n: module[n] for n in names}
    for n in names:
        keep = mx.ones(before[n].shape[:1], before[n].dtype)
        keep = keep * 0 if only is None else mx.where(mx.arange(keep.size) == only, 0, keep).astype(keep.dtype)
        module[n] = before[n] * keep.reshape(-1, *[1] * (before[n].ndim - 1))
    return lambda: [module.__setitem__(n, v) for n, v in before.items()]


def by_hand(lab):
    """Switches, each with a way to do the same without them."""
    layers = lab.language_model.model.layers
    full = [n for n, layer in enumerate(layers, 1) if not layer.is_linear]
    middle = len(layers) // 2
    mlp = layers[middle - 1].mlp
    yield f"L{full[0]}.attn", [(layers[full[0] - 1].self_attn.o_proj, None)]
    yield f"L{full[-1]}.attn", [(layers[full[-1] - 1].self_attn.o_proj, None)]
    if "switch_mlp" in mlp:
        yield f"L{middle}.mlp", [(mlp.switch_mlp.down_proj, None), (mlp.shared_expert.down_proj, None)]
        yield f"L1-{len(layers)}.E1", [(layer.mlp.switch_mlp.down_proj, 1) for layer in layers]
    else:
        yield f"L{middle}.mlp", [(mlp.down_proj, None)]


def compared(a, b):
    chances = [mx.softmax(x, axis=-1, precise=True) for x in (a, b)]
    return {
        "same_bits": bool(mx.array_equal(a, b)),
        "moved": (mx.abs(chances[0] - chances[1]).sum(axis=-1) / 2).max().item(),
    }


def prove(lab, tokens, tell, done=()):
    talk = question(lab, tokens)
    ids = _prompt(lab, talk, False)
    indexers = [
        layer.self_attn.indexer
        for layer in lab.language_model.model.layers
        if "self_attn" in layer and "indexer" in layer.self_attn
    ]
    budget = indexers[0].token_budget if indexers else None
    alone, words = scores(lab, ids)
    about = {"tokens": len(ids), "sparse_from": budget}
    if budget and len(ids) <= budget:
        raise SystemExit(f"{len(ids)} tokens are not enough: text is left out only beyond {budget}.")
    if "again" not in done:
        tell({"check": "again", **about, **compared(alone, scores(lab, ids, said=words)[0])})
    if "idle" not in done:
        idle = [(lab.points.names, lambda name, value, about: None)]
        tell({"check": "idle", **about, **compared(alone, scores(lab, ids, idle, words)[0])})
    for address, modules in by_hand(lab):
        if address in done:
            continue
        switched, _ = scores(lab, ids, lab.listeners([address]), words)
        back = [silent(*module) for module in modules]
        try:
            hand, _ = scores(lab, ids, said=words)
        finally:
            for put in back:
                put()
        tell({"check": address, **about, **compared(hand, switched), "does": compared(alone, switched)["moved"]})
    if "kept" in done:
        return
    calls = bool(lab.points.parts[1]["experts"])
    off = [f"L{len(lab.points.parts) * 3 // 4}.mlp"]

    def answer(off):
        events = []
        lab.run(talk, off, {"max_tokens": STEPS, "calls": calls}, events.append, None)
        return events

    lab.talk.clear()
    answer([])
    kept = answer(off)
    lab.talk.clear()
    fresh = answer(off)
    bare = [[{k: v for k, v in e.items() if k not in SPENT} for e in events] for events in (kept, fresh)]
    tell(
        {
            "check": "kept",
            **about,
            "same_events": bare[0] == bare[1],
            "from_layer": kept[-1]["from_layer"],
            "read": [kept[-1]["read"], fresh[-1]["read"]],
        }
    )


def main():
    ask = argparse.ArgumentParser()
    ask.add_argument("model")
    ask.add_argument("--cpu", action="store_true")
    ask.add_argument("--tokens", type=int, default=2600)
    ask.add_argument("--out", type=Path, default=Path("long.jsonl"))
    given = ask.parse_args()
    if given.cpu:
        mx.set_default_device(mx.cpu)
    done = {json.loads(line)["check"] for line in given.out.read_text().splitlines()} if given.out.exists() else set()

    def tell(row):
        with given.out.open("a") as file:
            file.write(json.dumps(row) + "\n")
        print(row, flush=True)

    prove(load(given.model), given.tokens, tell, done)
    print(f"peak {mx.get_peak_memory() / 1e9:.1f} GB")


if __name__ == "__main__":
    main()
