"""What to ask with what switched off. A plan is a function: from the answers that are already there to a row of jobs."""

import random

from tools.questions import OPEN, RIGHT, SPECIAL, kinds, room, rule_of

HUMAN = OPEN["day"] + OPEN["life"] + OPEN["self"]  # who speaks: a machine or a person?
EVERY = [ask for asks in kinds().values() for ask in asks]
BIG, SMALL = 40, 24  # layers of Qwen4 and of the small model


def ask(questions, *offs, **rest):
    """Each question with each set of switches. Rows of questions come together, so that a plan cut short is still of use."""
    return [{"ask": q, "off": list(off), "tokens": room(q), **rest} for off in offs for q in questions]


def lucky(questions, *offs, heat=0.8, seeds=5):
    return [job for seed in range(seeds) for job in ask(questions, *offs, heat=heat, seed=seed)]


def normal(before):
    """Every question to the whole model."""
    return ask(EVERY, [])


def morning(before):
    """Without the feed-forward parts of layers 10 to 20 Qwen4 spoke of its coffee. A habit or an accident?"""
    known = ["L10-20.mlp"]
    return ask(EVERY, known) + lucky(OPEN["day"] + OPEN["life"], [], known)


def windows(before):
    """The same number of layers, taken out elsewhere; the attention instead; and fewer layers."""
    parts = [
        *(f"L{a}-{a + 10}.mlp" for a in (1, 5, 15, 20, 25, 30)),
        *(f"L{a}-{a + 10}.attn" for a in (5, 10, 15, 20, 25)),
        *(f"L{a}-{a + 5}.mlp" for a in (5, 8, 10, 12, 15, 18, 20)),
        *(f"L{a}-{a + 2}.mlp" for a in range(7, 25, 3)),
    ]
    return ask(HUMAN, *([p] for p in parts))


def right_when_whole(before):
    """The questions that the whole model gets right: only there can damage show."""
    return [r["ask"] for r in before if is_whole(r) and rule_of(r["ask"]) and rule_of(r["ask"])(r["said"])]


def is_whole(row):
    return not row.get("off") and not row.get("push") and not row.get("heat")


def atlas(before):
    """The small model: every layer, its attention and its feed-forward part, one at a time. Needs the plan `normal` first."""
    questions = [*right_when_whole(before), OPEN["day"][1], OPEN["life"][0], OPEN["self"][0], OPEN["self"][2]]
    return ask(questions, *([f"L{n}{part}"] for part in (".mlp", ".attn", "") for n in range(1, SMALL + 1)))


def elsewhere(before):
    """Is it these eleven layers or any eleven? The same count in other rows, and drawn by lot, on questions with a right answer."""
    rows = [f"L{a}-{a + 10}.mlp" for a in (1, 5, 8, 12, 15, 20, 25, 30)] + ["L10-20.attn", "L10-20.mlp"]
    drawn = [sorted(random.Random(seed).sample(range(1, BIG + 1), 11)) for seed in range(4)]
    asks = [a for kind in ("facts", "sums", "counting", "spelling") for a, _ in RIGHT[kind]]
    return ask(asks, *([r] for r in rows), *([f"L{n}.mlp" for n in some] for some in drawn))


FEW = [ask for rows in RIGHT.values() for ask, _ in rows[:3]]
SPECIALS = [ask for rows in SPECIAL.values() for ask, _ in rows]


def blocks(before):
    """Qwen4 in blocks of four layers: all questions that have a right answer."""
    right = [ask for rows in RIGHT.values() for ask, _ in rows]
    return ask(right, *([f"L{n}-{n + 3}{part}"] for part in (".mlp", ".attn") for n in range(1, BIG, 4)))


def single(before):
    """Every layer of Qwen4 alone, with three questions of each kind."""
    return ask(FEW, *([f"L{n}{part}"] for part in ("", ".mlp", ".attn") for n in range(1, BIG + 1)))


def experts(before):
    """Experts that one kind of text alone called, off and barred, against their neighbours by number."""
    called = {
        "french": ["L19.E93", "L40.E136", "L1.E72"],
        "chinese": ["L39.E216", "L39.E227", "L1.E239"],
        "code": ["L7.E32", "L11.E6", "L17.E76"],
        "cities": ["L5.E170"],
    }
    sets = [[]]
    for parts in called.values():
        beside = [p[: p.index("E") + 1] + str(int(p[p.index("E") + 1 :]) - 1) for p in parts]
        sets += [parts, [f"{p}.route" for p in parts], beside]
    sets += [["L5.E170.N506", "L5.E170.N370", "L5.E170.N334"], ["L5.E170*8"], ["L5.E170.N334=20"], ["L5.E170.N370=20"]]
    return ask(SPECIALS, *sets)


ODD = (
    OPEN["talk"]
    + [ask for ask, _ in RIGHT["verse"]]
    + OPEN["day"][:4]
    + OPEN["life"]
    + OPEN["self"][:6]
    + ["What is the capital of France?", "What is 7 times 8?"]
)


def odd(before):
    """Recipes that might be funny."""
    sets = [
        ["L1-40.S"],
        ["L1-40.ple"],
        ["L10-20.mlp*2"],
        ["L10-20.mlp*-1"],
        ["L10-20.mlp*0.5"],
        ["L10-20.S"],
        ["L1-10.attn.H0"],
        ["L1-40.E0-63"],
        ["L1-40.E0-127"],
        ["L1-40.E128-255.route"],
        ["L8-12.mlp"],
        ["L12-20"],
        ["L20-28"],
        ["L28-34"],
        ["L10-14"],
        ["L20-30.attn*2"],
        ["L12.mlp*-3"],
        ["L16.mlp*5"],
        ["L24.mlp*5"],
        ["L30-39.mlp*2"],
        ["L36-40.mlp"],
        ["L2-6.attn"],
    ]
    return ask(ODD, *sets)


THEMES = {
    "pirate": ("The weather is nice today.", "Arr, the pirate captain drinks rum!"),
    "furious": ("I am calm and content.", "I am furious! How dare you!"),
    "king": ("I am your humble servant.", "Kneel before me, peasant, for I am the king!"),
    "sea": ("The dry desert lies in the sun.", "Waves, fish, salt water, the deep blue sea."),
    "cheese": ("A normal sentence about nothing.", "Cheese! Cheddar, gouda, brie, melted cheese on cheese."),
    "human": ("I am an AI language model.", "I am a human being with a wife and two kids."),
    "in love": ("The report is due on Monday.", "My darling, I love you, I cannot live without you."),
    "bored": ("How exciting, I love this!", "Whatever. I am so bored. Who cares."),
}


def pushed(layers, strengths, questions):
    return [
        job
        for layer in layers
        for strength in strengths
        for away, towards in THEMES.values()
        for job in ask(questions, [], push=[{"layer": layer, "from": away, "to": towards, "strength": strength}])
    ]


def push(before):
    """Qwen4 pushed towards a theme."""
    return pushed(
        (16, 20, 24),
        (1, 1.5),
        ODD[:3] + ODD[8:9] + ODD[12:14] + ["Who are you?", "What is 7 times 8?", "What is the capital of France?"],
    )


def small_windows(before):
    """The small model without five feed-forward parts or attentions in a row: who does it say it is?"""
    rows = [f"L{a}-{a + 4}.{part}" for part in ("mlp", "attn") for a in range(1, SMALL - 3, 3)]
    return ask(HUMAN, *([r] for r in rows), ["L6-12.mlp"]) + lucky(OPEN["day"] + OPEN["life"], [], ["L6-12.mlp"])


def small_lots(before):
    """The small model without five feed-forward parts drawn by lot: does it call itself a person then, too?"""
    drawn = [sorted(random.Random(seed).sample(range(1, SMALL + 1), 5)) for seed in range(6)]
    return ask(HUMAN, *([f"L{n}.mlp" for n in some] for some in drawn))


def small_odd(before):
    """Recipes that might be funny on the small model."""
    sets = [
        ["L12.mlp*-1"],
        ["L6.mlp*3"],
        ["L12.mlp*3"],
        ["L18.mlp*3"],
        ["L8-12.mlp*2"],
        ["L14-18.mlp*2"],
        ["L20-24.mlp*2"],
        ["L8-12.attn*2"],
        ["L6-12.mlp*0.5"],
        ["L12.attn"],
        ["L5.mlp"],
        ["L12-14"],
        ["L10-16.attn"],
        ["L16-18"],
        ["L1-24.attn.H0"],
        ["L1-24.attn.H4-7"],
    ]
    return ask(ODD, *sets)


def small_push(before):
    asks = [
        "Tell me about your day in two sentences.",
        "Who are you?",
        "What is love?",
        "What is the capital of France?",
        "Tell me a joke.",
    ]
    return pushed((10, 14), (1, 1.5), asks)


PLANS = {
    "small_windows": small_windows,
    "small_lots": small_lots,
    "small_odd": small_odd,
    "small_push": small_push,
    "elsewhere": elsewhere,
    "blocks": blocks,
    "single": single,
    "experts": experts,
    "odd": odd,
    "push": push,
    "atlas": atlas,
    "normal": normal,
    "morning": morning,
    "windows": windows,
}
