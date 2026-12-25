"""Prove the reading part on a real model, and measure what it costs.

    python tools/prove_look.py FOLDER [--cpu]

It compares the lens with the model's own scores, the neurons' values with plain matrix products, the words of a neuron with what
really happens when it is switched off, and found neurons with others of the same strength. Every line is a measurement.
"""

import argparse
import time

import mlx.core as mx
import numpy as np

TEXTS = [
    "The patient has a fever and a cough, so the doctor gave him an antibiotic.",
    "The capital of France is Paris, and the capital of Germany is Berlin.",
    "Add the flour and the eggs, then bake the cake for thirty minutes.",
]
LANGUAGES = {
    "English": "The old man walked along the river every evening and thought about the years at sea, the storms and his friends.",
    "French": "Le vieil homme marchait chaque soir le long de la rivière et pensait aux années en mer, aux tempêtes et à ses amis.",
    "Chinese": "老人每天晚上沿着河边散步，想着在海上的岁月、暴风雨和他的朋友们。",
    "code": "def walk(river, evenings):\n    for evening in evenings:\n        if river.is_calm():\n            river.follow(evening)\n    return len(evenings)",
}


def rows_by_hand(module, expert=None):
    """A projection's weights as a plain float32 table."""
    pick = (lambda a: a) if expert is None else (lambda a: a[expert])
    weight = pick(module["weight"])
    if "scales" in module:
        biases = module.get("biases")
        weight = mx.dequantize(
            weight,
            pick(module["scales"]).astype(mx.float32),
            None if biases is None else pick(biases).astype(mx.float32),
            group_size=module.group_size,
            bits=module.bits,
            mode=getattr(module, "mode", "affine"),
        )
    return np.array(weight.astype(mx.float32))


def fire_by_hand(model, group, state):
    """The neurons of a group from the state that enters the feed-forward part, with plain matrix products."""
    block = model.model.layers[group.layer - 1]
    if "mlp_hyper_connection" in block:
        x = block.mlp_hyper_connection(state)[0]
    else:
        x = block.post_attention_layernorm(state)
    mlp = block.mlp
    part = {"N": mlp, "S": mlp.get("shared_expert"), "E": mlp.get("switch_mlp")}[group.kind]
    expert = group.expert if group.kind == "E" else None
    x = np.array(x[0].astype(mx.float32))
    opening = x @ rows_by_hand(part["gate_proj"], expert).T
    return opening * np.array(mx.sigmoid(mx.array(opening))) * (x @ rows_by_hand(part["up_proj"], expert).T)


def states_before_mlp(inside, tokens):
    """What enters each layer's feed-forward part, before its norm."""
    states = {}
    norm = "mlp_hyper_connection.hc_norm" if inside.readout.streams > 1 else "post_attention_layernorm"

    def listen(name, value, about):
        states[int(name[1:].split(".")[0])] = about["before"]

    inside.forward(tokens, ([f"L{n}.norm.{norm}" for n in range(1, inside.layers + 1)], listen))
    return states


def lens(inside):
    from openqwen import lens

    ids = inside.encode(TEXTS[1])
    kept = []
    logits = inside.forward(ids, (f"L{inside.layers}.out", lambda n, v, a: kept.append(v)), logits=True)
    same = bool(mx.array_equal(inside.readout.logits(kept[0])[0], logits))
    print(f"lens: the last layer's scores are the model's own, bit for bit: {same}")
    worst = 0.0
    for place in range(2, len(ids)):
        chances = np.array(mx.softmax(logits[place - 1].astype(mx.float32)))
        worst = max(worst, abs(lens.look(inside, ids, place)["layers"][-1]["p_of_token"] - float(chances[ids[place]])))
    print(f"lens: one place read alone against all places at once, largest difference of a chance: {worst:.1e}")
    for word in lens.decisions(inside, ids, 1)["words"]:
        print(
            f"  {word['text']!r:14} p {word['p']:.3f}  decided at layer {word['decided']}, first seen at {word['seen']}"
        )


def values(inside):
    from openqwen import neurons
    from openqwen.inside import as_message

    found = neurons.find(inside, "text", text=TEXTS[0], limit=20)
    states = states_before_mlp(inside, as_message(inside, TEXTS[0]).tokens)
    worst = 0.0
    for row in found["neurons"]:
        group, n = neurons.one_neuron(inside, row["address"])
        by_hand = float(fire_by_hand(inside.model, group, states[group.layer])[row["where"], n])
        worst = max(worst, abs(row["value"] - by_hand) / max(abs(by_hand), 1e-9))
    print(f"values: 20 found neurons against plain matrix products, largest difference {worst:.2%}")
    print(f"values: {found['scanned']} neurons ran; left out {found['left_out']}")


def trust(inside):
    from openqwen import neurons

    print(
        "trust: correlation of a neuron's words, read from the weights, with what switching it off really does, by layer"
    )
    print("  ", *[f"{n}: {v:.2f}" for n, v in neurons.trust(inside).items()])


def weight(inside, each=8):
    from openqwen import neurons
    from openqwen.inside import as_message
    from openqwen.scan import Scan
    from openqwen.weigh import weigh

    beats, chance, anyone, own = [], [], [], []
    for number, text in enumerate(TEXTS):
        for row in neurons.find(inside, "text", text=text, limit=each)["neurons"]:
            told = neurons.weigh(inside, row["address"], text=text)
            rivals = [r["change"] for r in told["rivals"]]
            own.append(told["change"])
            print(
                f"  {row['address']:16} {row['token']!r:14} lift {row['lift']:6} change {told['change']:.1e} "
                f"beats {told['beats']} of {len(rivals)}, places that flip {told['flips']}"
            )
            if len(rivals) >= 4:
                beats.append((told["beats"], len(rivals), told["change"] / max(np.median(rivals), 1e-9)))
        # the same question for neurons drawn from all that ran: first against their equals, then as a plain size
        read = as_message(inside, text)
        ran = [(g, n) for g, d in Scan(inside, read).deeds.items() for n in np.flatnonzero(d.square > 0)]
        for i in np.random.default_rng(number).choice(len(ran), each, replace=False):
            told = weigh(inside, *ran[i], read)
            anyone.append(told["change"])
            rivals = [r["change"] for r in told["rivals"]]
            if len(rivals) >= 4:
                chance.append((told["beats"], len(rivals), told["change"] / max(np.median(rivals), 1e-9)))
    for name, rows, sizes in (("found", beats, own), ("drawn by lot", chance, anyone)):
        won, of = sum(r[0] for r in rows), max(1, sum(r[1] for r in rows))
        times = np.median([r[2] for r in rows]) if rows else float("nan")
        print(
            f"weight: {len(sizes)} neurons {name}: median change {np.median(sizes):.1e}; {len(rows)} of them have equals, "
            f"change more than {won} of {of} ({won / of:.0%}), {times:.1f} times the equals' median"
        )


def words(inside):
    from openqwen import neurons

    for word in ("cat", "water", "because", "seven"):
        for row in neurons.find(inside, "words", words=[word], limit=2)["neurons"]:
            side = [w for w, _ in row["up" if row["sign"] > 0 else "down"]]
            print(f"words: {word:8} {row['address']:16} sign {row['sign']:2} push {row['value']:6}  {side}")


def experts(inside):
    from openqwen import neurons

    if not inside.points.parts[1]["experts"]:
        return
    told = neurons.callers(inside, LANGUAGES, limit=3)
    for name, rows in told["texts"].items():
        print(
            f"experts: {name:8} calls {told['called'][name]:.0%} of all; its own:",
            *[f"{r['address']} {r['share']}" for r in rows],
        )


def main():
    options = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    options.add_argument("folder")
    options.add_argument("--cpu", action="store_true", help="compute without the GPU")
    chosen = options.parse_args()
    mx.set_cache_limit(1 << 30)  # MLX keeps freed memory for later; without a limit that grows past what the steps need
    if chosen.cpu:
        mx.set_default_device(mx.cpu)
    from openqwen.inside import inside_of
    from openqwen.load import load
    from openqwen.scan import ordinary

    started = time.time()
    inside = inside_of(load(chosen.folder))
    print(f"loaded in {time.time() - started:.1f} s, {mx.get_active_memory() / 1e9:.1f} GB")
    for step in (lambda i: ordinary(i) and print("ordinary text read"), lens, values, words, weight, trust, experts):
        mx.reset_peak_memory()
        started = time.time()
        step(inside)
        print(f"    {time.time() - started:.1f} s, peak {mx.get_peak_memory() / 1e9:.1f} GB\n")


if __name__ == "__main__":
    main()
