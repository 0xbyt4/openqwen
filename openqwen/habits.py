"""Heads with a habit: what a head does on every text, measured on a few of them.

A habit is a rule that names, for a word, the earlier words that a head would look at if it followed the rule. The share of a head's weight on
those words is measured on each text apart. A head has a habit when the share is large on **every** text and much larger than the share that an
even look at all words would give. What a head does on these texts it need not do on others: the shares say how surely.

    first    the first token of the text
    itself   the word that it stands at
    before   the word just before
    back     a word at another fixed distance, 2 to 6 back
    after    the word that followed the last time when the same word stood here: with it a model goes on with what it has read before
    same     the same word, further up
    marks    marks and signs (no letter, no digit), without the first token
"""

import mlx.core as mx
import numpy as np

from openqwen.gaze import Reading, _mixed, _way_back, attend
from openqwen.inside import FRAME, MARK, inside_of, kind_of

TEXTS = [
    "The old lighthouse stood at the end of the pier. Every evening, Martha climbed the stairs with a lamp, some bread and a book about "
    "whales. She lit the great light, opened the window and listened to the sea. When a ship came near, she waved, although nobody on the "
    "ship could see her. In the morning she walked home, slept until noon, and wrote a letter to her brother, who lived far from any sea.",
    "To make a simple soup, cut two onions, three carrots and a potato into small pieces. Fry the onions in butter until they are soft. Add "
    "the carrots, the potato and a litre of water; then wait twenty minutes. Is it too thin? Cook it longer. Is it too thick? Add water. "
    "Salt comes last, because the water gets less while it cooks. Serve the soup hot, with bread, and keep the rest for the next day.",
    "def total(prices, discount):\n    result = 0\n    for price in prices:\n        if price > 100:\n            price = price - discount\n"
    "        result = result + price\n    return result\n\nprices = [20, 150, 80, 300]\nprint(total(prices, 10))\nprint(total([], 10))\n",
]
WORDS = 40  # of each row by lot
TIMES = 3  # so often it is said
START = 8  # places at the start that are not asked: there every rule names nearly every word
CLEAR = 0.4  # the least share, on every text
MORE = 3.0  # and so many times the even share
BACK = range(2, 7)
KINDS = ("first", "itself", "before", *(f"back {d}" for d in BACK), "after", "same", "marks")


def habits(lab):
    """`{"heads": [{"layer", "head", "habit", "share", "low", "high", "even"}, ...], "asked", "texts"}`, the clearest first.

    Nothing is switched off for this. `share` is the mean over the texts, `low` and `high` the least and the most of a text, `even` what an even
    look would give. `after` and `same` are measured on two rows of words drawn by lot, each said three times: in an ordinary text the words
    that come twice are few, and mostly the smallest ones.
    """
    inside = inside_of(lab)
    return inside.kept_or("habits", lambda: _measure(inside))


def _measure(inside):
    names = [kind for kind in KINDS if kind not in ("after", "same")]
    shares = [_shares(inside, tokens, names) for tokens in texts(inside)]
    drawn = [_shares(inside, tokens, ["after", "same"]) for tokens in rows_by_lot(inside)]
    found = []
    for n in shares[0]:
        for h in range(shares[0][n].shape[1]):
            best = None
            for group, kinds in ((shares, names), (drawn, ["after", "same"])):
                table = np.stack([one[n][:, h] for one in group])  # (texts, kinds, [share, even])
                for k, kind in enumerate(kinds):
                    share, even = table[:, k, 0], table[:, k, 1]
                    if (
                        share.min() >= CLEAR
                        and (share >= MORE * even).all()
                        and (best is None or share.mean() > best["share"])
                    ):
                        best = {
                            "layer": n,
                            "head": h,
                            "habit": kind,
                            "share": share.mean(),
                            "low": share.min(),
                            "high": share.max(),
                            "even": even.mean(),
                        }
            if best:
                found.append(
                    {k: round(float(v), 3) if k in ("share", "low", "high", "even") else v for k, v in best.items()}
                )
    found.sort(key=lambda row: -row["share"])
    return {
        "heads": found,
        "asked": sum(table.shape[1] for table in shares[0].values()),
        "texts": len(shares),
        "drawn": len(drawn),
    }


def texts(inside):
    return [inside.encode(text) for text in TEXTS]


def rows_by_lot(inside, count=2):
    """Words drawn by lot from the ordinary texts' own, each once, and the whole row said several times."""
    words = sorted({t for text in texts(inside) for t in text if any(c.isalnum() for c in inside.word(t))})
    rows = []
    for seed in range(count):
        row = np.random.default_rng(seed).permutation(words)[:WORDS].tolist()
        rows.append(row * TIMES)
    return rows


def rules(inside, tokens):
    """For each kind the table (words, words): may a head at the row's word look at the column's word by this rule?"""
    size, ids = len(tokens), np.array(tokens)
    row, column = np.arange(size)[:, None], np.arange(size)[None]
    earlier = column < row
    same = (ids[None] == ids[:, None]) & earlier
    kinds = [FRAME if i == 0 else kind_of(inside.word(t)) for i, t in enumerate(tokens)]
    table = {
        "first": np.broadcast_to(column == 0, (size, size)),
        "itself": row == column,
        "before": column == row - 1,
        "after": np.concatenate([np.zeros((size, 1), bool), same[:, :-1]], axis=1),
        "same": same,
        "marks": np.broadcast_to(np.array(kinds)[None] == MARK, (size, size)) & (earlier | (row == column)),
    }
    return table | {f"back {d}": column == row - d for d in BACK}


def _shares(inside, tokens, kinds):
    """For each layer (kinds, heads, [share, even share]), over the places where the rule names a word."""
    table = rules(inside, tokens)
    places = np.arange(len(tokens)) >= START
    even = 1 / (np.arange(len(tokens)) + 1)
    found = {}
    for n, weights in everywhere(inside, tokens):
        rows = []
        for kind in kinds:
            rule = table[kind]
            asked = places & rule.any(axis=1)
            share = np.einsum("hts,ts->ht", weights[:, asked], rule[asked])
            rows.append(
                np.stack(
                    [share.mean(axis=1), np.full(len(weights), (rule[asked].sum(axis=1) * even[asked]).mean())], axis=-1
                )
            )
        found[n] = np.stack(rows)
    return found


def everywhere(inside, tokens):
    """Every layer's weights for every place of a short text, as (layer, (heads, words, words)); each row's sizes add up to 1."""
    reading = Reading(inside, list(tokens), (), 0, len(tokens) - 1)
    size = len(tokens)
    for n in reading.modules:
        if not reading.linear[n]:
            keys, asked = reading.keys(n)[0], reading.queries[n][0]
            causal = mx.tril(mx.ones((size, size), mx.bool_))
            yield (
                n,
                np.stack(
                    [np.array(attend(reading.modules[n], asked[t], keys, causal[t])) for t in range(size)], axis=1
                ),
            )
            continue
        c = np.abs(np.array(_from_every_place(reading, n)))
        yield n, c / np.maximum(c.sum(axis=-1, keepdims=True), 1e-20)


def _from_every_place(reading, n):
    """The numbers c of a linear layer for all places at once, (heads, places, words)."""
    module, m, size = reading.modules[n], reading.memory(n), reading.size
    heads, each = module.num_k_heads, m.b.shape[1] // module.num_k_heads
    q = _mixed(module, reading.inputs[n])[0].astype(mx.float32)
    found = np.zeros((heads * each, size, size), np.float32)
    step = 32  # places that go back together: the way of a later place is longer
    for begin in range(0, size, step):
        places = mx.arange(begin, min(begin + step, size))
        end = min(begin + step, size)

        # until the way reaches a place, its row waits: for the words behind it nothing is stored (b = 0) and nothing fades (g = 1)
        def piece(cut, places=places):
            behind = (mx.arange(cut.start, cut.stop)[:, None] > places[None])[..., None, None, None]
            b, g = (a[cut].reshape(-1, 1, heads, each, 1) for a in (m.b, m.g))
            return m.k[cut][:, None, :, None], mx.where(behind, 0.0, b), mx.where(behind, 1.0, g)

        u = mx.broadcast_to(q[begin:end, :, None], (end - begin, heads, each, q.shape[-1]))
        c = _way_back(u, end, piece).reshape(end, end - begin, -1)
        found[:, begin:end, :end] = np.array(c).transpose(2, 1, 0)
    return found
