"""The map of the experts: which of them the router called for which words of ninety short texts.

The model is not needed here. `calls.py` lets it read the texts and keeps, for every word, the experts that were called and their
weights, one file for each text. All else is counted from these files, so another question needs no new run.

A *word* is a token: a word, a piece of one, or a mark. The texts tell nine subjects in ten ways (`KINDS`), so an expert that is called
for code is not called for bread. Six subjects choose the experts of a group. The other three have no say in that, and only they
give the numbers that are shown: a choice always looks better on the texts that it was made on.

What a call does not mean: the router sent the word there. It does not say what the expert did with it, or that the word needed it. For
that there is `weigh`: it switches the group off and measures how much harder each kind of text becomes, against experts drawn by lot.
"""

import hashlib
import json
import os
import re
from collections import Counter
from functools import cached_property
from pathlib import Path

import numpy as np

KINDS = ["prose", "verse", "dialogue", "lists", "code", "sums", "french", "german", "russian", "chinese"]
TELL = ("market", "letter", "moon")  # the subjects that have no say in the choice
ENGLISH = ("prose", "verse", "dialogue", "lists")

# key: (name, what its words are called in a sentence, kinds of text, or None when it is a kind of word)
GROUPS = {
    "code": ("Code", "code", ("code",)),
    "sums": ("Sums", "sums", ("sums",)),
    "lists": ("Lists", "lists and tables", ("lists",)),
    "verse": ("Verse", "verse", ("verse",)),
    "dialogue": ("Dialogue", "dialogue", ("dialogue",)),
    "english": ("English", "English", ENGLISH),
    "french": ("French", "French", ("french",)),
    "german": ("German", "German", ("german",)),
    "russian": ("Russian", "Russian", ("russian",)),
    "chinese": ("Chinese", "Chinese", ("chinese",)),
    "numbers": ("Numbers", "numbers", None),
    "marks": ("Marks", "marks such as commas and brackets", None),
    "first": ("First words", "first words of a sentence", None),
    "quiet": ("Quiet", "any text", None),
}
TIMES = 2.0  # a group's expert is called at least so many times as often there as anywhere else
LEAST_CALLS, LEAST_TEXTS = 10, 4  # and it does not rest on fewer calls or fewer texts
SURE = 4.0  # and the calls are so many standard deviations above what the rate elsewhere would give: there are many experts to be lucky
FEW = 10  # below so many calls the page says that there is little to go by
SHUFFLES = 20
CLEAR = 0.01  # a smaller difference between two mean chances is not told as one
DRAWS = 3  # sets of experts drawn by lot, for each way of drawing
NOTE = (
    "A call says that the router sent a word to this expert. It does not say what the expert did with it, "
    "nor that the word needed it."
)


class AtlasError(ValueError):
    """There is no map, or not the part that was asked for. The text is a sentence for the person."""


class Text:
    def __init__(self, kind, subject, body):
        self.kind, self.subject, self.body = kind, subject, body
        self.tells = subject in TELL
        self.key = hashlib.sha256(f"{kind}\n{body}".encode()).hexdigest()[:16]


def _texts():
    raw = (Path(__file__).parent / "texts.txt").read_text("utf-8")
    parts = [part.split("\n", 1) for part in re.split(r"^=== ", raw, flags=re.M)[1:]]
    return [Text(*head.split(), body.strip()) for head, body in parts]


TEXTS = _texts()


def folder_of(data, model):
    """Where the map of a model is kept. The name changes when the model's files change."""
    model = Path(model)
    seen = hashlib.sha256(model.name.encode())
    if (model / "config.json").is_file():
        seen.update((model / "config.json").read_bytes())
    for path in sorted(model.glob("*.safetensors")):
        seen.update(f"{path.name} {path.stat().st_size}\n".encode())
    return Path(data) / "experts" / seen.hexdigest()[:24]


def _replace(path, write):
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    with part.open("wb") as file:
        write(file)
    part.replace(path)


def keep(folder, text, words, layers, count, experts, weights):
    """One text's calls: `experts` and `weights` are (words, layers, chosen), `count` is how many experts a layer has."""
    _replace(
        Path(folder) / f"{text.key}.npz",
        lambda file: np.savez_compressed(
            file,
            words=np.array(words),
            layers=np.array(layers, np.int16),
            count=np.array(count),
            experts=np.asarray(experts, np.uint16),
            weights=np.asarray(weights, np.float16),
        ),
    )


def missing(folder, texts=TEXTS):
    """The texts that the model has not read yet."""
    return [text for text in texts if not (Path(folder) / f"{text.key}.npz").is_file()]


def starts(words):
    """Which words begin a sentence: the first with a letter after a full stop, a question, a shout, or at the start of the text."""
    found, waiting = np.zeros(len(words), bool), True
    for i, word in enumerate(words):
        if waiting and any(c.isalpha() for c in word):
            found[i], waiting = True, False
        if re.search(r"[.!?。！？]", word):
            waiting = True
    return found


def classes(text, words):
    """Which words of a text belong to each kind of word."""
    spoken = text.kind not in ("code", "sums", "lists")  # these have no sentences
    return {
        "numbers": np.array([any(c.isdigit() for c in w) for w in words]),
        "marks": np.array([bool(w.strip()) and not any(c.isalnum() for c in w) for w in words]),
        "first": starts(words) if spoken else np.zeros(len(words), bool),
    }


class Table:
    """How often each expert was called for a group's words, and how often elsewhere.

    `rival` is the rate elsewhere: for a kind of text the highest among the other kinds. `doubt` is how unsure it is, as the variance of
    the calls that it lets one expect here.
    """

    def __init__(self, calls, words, rival, rival_kind, texts, doubt=0):
        self.calls, self.words, self.rival, self.rival_kind, self.texts = calls, words, rival, rival_kind, texts
        self.doubt = doubt
        self.rate = calls / max(words, 1)

    @property
    def leads(self):
        return (self.calls > 0) & (self.rate >= TIMES * self.rival)

    @property
    def chosen(self):
        usual = self.words * self.rival
        sure = self.calls >= usual + SURE * np.sqrt(usual + self.doubt)
        return self.leads & sure & (self.calls >= LEAST_CALLS) & (self.texts >= LEAST_TEXTS)


class Map:
    """All that was kept of one model. Experts are counted through: layer by layer, `index = place of the layer * count + expert`."""

    def __init__(self, folder, texts=TEXTS):
        self.folder, self.texts = Path(folder), texts
        if left := missing(folder, texts):
            raise AtlasError(f"The map is not made yet: {len(left)} of {len(texts)} texts are still to be read.")
        records = []
        for text in texts:
            with np.load(self.folder / f"{text.key}.npz") as file:
                records.append({name: file[name] for name in file.files})
        self.words = [record["words"].tolist() for record in records]
        self.layers = records[0]["layers"].tolist()
        self.count = int(records[0]["count"])
        self.size = len(self.layers) * self.count
        self.experts = [record["experts"] for record in records]
        self.weights = [record["weights"] for record in records]
        self.chosen = self.experts[0].shape[2]
        base = (np.arange(len(self.layers)) * self.count)[None, :, None]
        self.flat = [e.astype(np.int64) + base for e in self.experts]
        self.calls = np.stack([self._bins(flat) for flat in self.flat])  # texts by experts
        self.lengths = np.array([len(w) for w in self.words])
        self.kinds = np.array([KINDS.index(t.kind) for t in texts])
        self.tells = np.array([t.tells for t in texts])
        self.classes = [classes(t, w) for t, w in zip(texts, self.words)]

    def _bins(self, flat):
        return np.bincount(flat.ravel(), minlength=self.size)

    def address(self, index):
        layer, expert = divmod(int(index), self.count)
        return f"L{self.layers[layer]}.E{expert}"

    def index(self, address):
        found = re.fullmatch(r"L(\d+)\.E(\d+)", address)
        if not found or int(found[1]) not in self.layers or int(found[2]) >= self.count:
            raise AtlasError(f"{address} is not an expert of this model. An expert is called L12.E37.")
        return self.layers.index(int(found[1])) * self.count + int(found[2])

    # ---- groups ----

    def _by_kind(self, part, kinds):
        """Calls and words of each kind of text, among the texts in `part`."""
        calls = np.stack([self.calls[part & (kinds == k)].sum(axis=0) for k in range(len(KINDS))])
        return calls, np.array([self.lengths[part & (kinds == k)].sum() for k in range(len(KINDS))])

    def of_texts(self, key, part, kinds=None):
        kinds = self.kinds if kinds is None else kinds
        inside = [KINDS.index(k) for k in GROUPS[key][2]]
        others = [k for k in range(len(KINDS)) if k not in inside]
        calls, words = self._by_kind(part, kinds)
        rates = calls[others] / words[others][:, None]
        best = rates.argmax(axis=0)
        texts = (self.calls[part & np.isin(kinds, inside)] > 0).sum(axis=0)
        mine, rival = int(words[inside].sum()), rates.max(axis=0)
        doubt = mine**2 * rival / words[others][best]
        return Table(calls[inside].sum(axis=0), mine, rival, np.array(others)[best], texts, doubt)

    def of_words(self, key, part, luck=None):
        """A kind of word against the other words of the same texts: else the numbers would only find the sums."""
        calls, texts = np.zeros(self.size, int), np.zeros(self.size, int)
        usual, doubt, words = np.zeros(self.size), np.zeros(self.size), 0
        for i in np.flatnonzero(part):
            mask = self.classes[i][key]
            if luck is not None:
                mask = luck.permutation(mask)
            if not mask.any() or mask.all():
                continue
            mine = self._bins(self.flat[i][mask])
            calls += mine
            texts += mine > 0
            words += int(mask.sum())
            share = mask.sum() / (~mask).sum()
            usual += (self.calls[i] - mine) * share
            doubt += (self.calls[i] - mine) * share**2
        return Table(calls, words, usual / max(words, 1), None, texts, doubt)

    def table(self, key, part, **rest):
        return (self.of_texts if GROUPS[key][2] else self.of_words)(key, part, **rest)

    @cached_property
    def groups(self):
        return {key: self._group(key) for key in GROUPS}

    def _group(self, key):
        """The experts of a group, chosen on six subjects, with their numbers on the other three."""
        choose, tell = ~self.tells, self.tells
        if key == "quiet":
            members = np.flatnonzero(self.calls[choose].sum(axis=0) == 0)
            told = self.calls[tell].sum(axis=0)
            words = int(self.lengths[tell].sum())
            table = Table(told, words, np.zeros(self.size), None, (self.calls[tell] > 0).sum(axis=0))
            return {"members": members, "table": table, "holds": told == 0, "by_chance": None, "holds_by_chance": None}
        members = np.flatnonzero(self.table(key, choose).chosen)
        table = self.table(key, tell)
        luck, chosen, hold = np.random.default_rng(0), [], []
        for _ in range(SHUFFLES):
            if GROUPS[key][2]:
                mixed = self.kinds.copy()
                for part in (choose, tell):
                    mixed[part] = luck.permutation(mixed[part])
                rest = {"kinds": mixed}
            else:
                rest = {"luck": luck}
            chosen.append(self.table(key, choose, **rest).chosen.sum())
            if len(members):
                hold.append(self.table(key, tell, **rest).leads[members].mean())
        return {
            "members": members,
            "table": table,
            "holds": table.leads,
            "by_chance": float(np.mean(chosen)),
            "holds_by_chance": float(np.mean(hold)) if hold else None,
        }

    def overview(self):
        """What the page draws: for each group the calls of all experts, and who was chosen."""
        rows = []
        every = np.ones(len(self.texts), bool)
        for key, group in self.groups.items():
            table, members = group["table"], group["members"]
            whole = self.calls.sum(axis=0) if key == "quiet" else self.table(key, every).calls
            rows.append(
                {
                    "key": key,
                    "name": GROUPS[key][0],
                    "what": GROUPS[key][1],
                    "calls": whole.tolist(),
                    "words": self.words_of(key),
                    "members": members.tolist(),
                    "hold": int(group["holds"][members].sum()),
                    "told_words": table.words,
                    "told_calls": int(table.calls[members].sum()),
                    "by_chance": group["by_chance"],
                    "holds_by_chance": group["holds_by_chance"],
                    "weighed": self.weighed(key),
                }
            )
        total = self.calls.sum(axis=0)
        order = np.sort(total)[::-1]
        return {
            "texts": len(self.texts),
            "words": int(self.lengths.sum()),
            "layers": self.layers,
            "count": self.count,
            "chosen": self.chosen,
            "calls": total.tolist(),
            "never": int((total == 0).sum()),
            "busiest_tenth": float(order[: self.size // 10].sum() / max(order.sum(), 1)),
            "groups": rows,
            "note": NOTE,
        }

    def words_of(self, key):
        if key == "quiet":
            return int(self.lengths.sum())
        if GROUPS[key][2]:
            return int(self.lengths[np.isin([t.kind for t in self.texts], GROUPS[key][2])].sum())
        return int(sum(c[key].sum() for c in self.classes))

    # ---- one expert ----

    def face(self, address):
        """The words that one expert was called for, in their sentences, and how often for each kind of text."""
        index = self.index(address)
        layer, expert = divmod(index, self.count)
        moments, called, seen = [], Counter(), Counter()
        for i, words in enumerate(self.words):
            here = self.experts[i][:, layer] == expert
            seen.update(w.strip().lower() for w in words)
            for place in np.flatnonzero(here.any(axis=1)):
                called[words[place].strip().lower()] += 1
                moments.append((float(self.weights[i][place, layer][here[place]][0]), i, int(place)))
        total = len(moments)
        usual = total / int(self.lengths.sum())
        strongest, taken = [], Counter()
        for weight, i, place in sorted(moments, key=lambda m: (-m[0], m[1], m[2])):
            if taken[i] < 2 and len(strongest) < 8:
                taken[i] += 1
                words = self.words[i]
                around = [
                    "".join(words[max(0, place - 9) : place]),
                    words[place],
                    "".join(words[place + 1 : place + 8]),
                ]
                strongest.append({"kind": self.texts[i].kind, "weight": round(weight, 3), "around": around})
        # words that called it more often than its usual share would, the surest first
        lead = {w: (n - usual * seen[w]) / np.sqrt(usual * seen[w]) for w, n in called.items() if w and n >= 2}
        best = sorted((w for w in lead if lead[w] > 1), key=lambda w: (-lead[w], w))[:8]
        in_layer = self.calls.sum(axis=0).reshape(-1, self.count)[layer]
        kinds, lengths = self._by_kind(np.ones(len(self.texts), bool), self.kinds)
        return {
            "address": address,
            "calls": total,
            "words": int(self.lengths.sum()),
            "rank": int((in_layer > in_layer[expert]).sum()) + 1,
            "count": self.count,
            "few": total < FEW,
            "kinds": [
                {"kind": k, "calls": int(kinds[j, index]), "words": int(lengths[j])} for j, k in enumerate(KINDS)
            ],
            "often": [{"word": w, "calls": called[w], "seen": seen[w]} for w in best],
            "strongest": strongest,
            "groups": [self.place(key, index) for key, g in self.groups.items() if index in g["members"]],
            "note": NOTE,
        }

    def place(self, key, index):
        """One expert in one group, with the numbers of the three subjects that did not choose it."""
        table = self.groups[key]["table"]
        kind = None if table.rival_kind is None else KINDS[table.rival_kind[index]]
        return {
            "key": key,
            "name": GROUPS[key][0],
            "what": GROUPS[key][1],
            "calls": int(table.calls[index]),
            "words": table.words,
            "elsewhere": float(table.rival[index]),
            "elsewhere_kind": kind,
            "holds": bool(self.groups[key]["holds"][index]),
        }

    # ---- the proof ----

    def off(self, members):
        return [self.address(i) for i in sorted(members)]

    def drawn(self, key, how, turn):
        """As many experts of the same layers, drawn by lot outside the group, with the calls of both.

        `busy`: together called as often on the three subjects. `alike`: together called as often for the group's own words. `any`:
        without a look at the calls. A member finds its double among the four nearest, and the next pair makes up for what one lacks.
        """
        members = self.groups[key]["members"]
        calls = self.groups[key]["table"].calls if how == "alike" else self.calls[self.tells].sum(axis=0)
        luck = np.random.default_rng([turn, *f"{key} {how}".encode()])
        free = np.ones(self.size, bool)
        free[members] = False
        drawn, owed = [], 0
        for index in sorted(members, key=lambda i: (-calls[i], i)):
            layer = index // self.count
            pool = np.arange(layer * self.count, (layer + 1) * self.count)
            pool = pool[free[pool]]
            owed += calls[index]
            if not len(pool):
                continue
            near = pool if how == "any" else pool[np.argsort(np.abs(calls[pool] - owed), kind="stable")[:4]]
            pick = luck.choice(near)
            free[pick] = False
            owed -= calls[pick]
            drawn.append(int(pick))
        return drawn, int(calls[members].sum()), int(calls[drawn].sum())

    def sets(self, key):
        """The sets of switches that the proof compares, by name."""
        off = self.off(self.groups[key]["members"])
        found = {"normal": [], "off": off, "closed": [f"{a}.route" for a in off]}
        for how in ("any",) if key == "quiet" else ("busy", "alike"):
            for turn in range(DRAWS):
                found[f"{how} {turn}"] = self.off(self.drawn(key, how, turn)[0])
        return found

    def weigh(self, key, loss, emit, stop):
        """Switch a group off and measure how much harder the three subjects become. Gives None when it was stopped.

        `loss(text, off)` is the surprise (minus the logarithm of the chance) at every next word of a text that the model writes itself. What was measured once
        is kept, so a stopped proof goes on where it was.
        """
        if key not in GROUPS:
            raise AtlasError(f"There is no group {key}.")
        members = self.groups[key]["members"]
        if not len(members):
            raise AtlasError(f"No expert was chosen for {GROUPS[key][1]}, so there is nothing to switch off.")
        if self.count - np.bincount(members // self.count).max() < self.chosen:
            raise AtlasError("In one layer too few experts would be left for the router.")
        told = [t for t in self.texts if t.tells]
        sets, measured = self.sets(key), {}
        for n, (name, off) in enumerate(sets.items()):
            path = self._losses(off)
            if not path.is_file():
                rows = []
                for text in told:
                    if stop is not None and stop.is_set():
                        return None
                    rows.append(np.asarray(loss(text, off), np.float32))
                    emit({"event": "progress", "read": n * len(told) + len(rows), "of": len(sets) * len(told)})
                _replace(path, lambda file, rows=rows: np.savez_compressed(file, *rows))
            measured[name] = self._measured(path)
        result = self._result(key, measured)
        _replace(self.folder / f"proof-{key}.json", lambda file: file.write(json.dumps(result).encode()))
        return result

    def weighed(self, key):
        path = self.folder / f"proof-{key}.json"
        if not path.is_file():
            return None
        result = json.loads(path.read_text("utf-8"))
        if result["members"] != len(self.groups[key]["members"]):
            return None
        if (
            "chance" not in result["own"]
        ):  # an older proof, which told a factor that no word's chance had: its measures are kept
            paths = {name: self._losses(off) for name, off in self.sets(key).items()}
            if not all(p.is_file() for p in paths.values()):
                return None
            result = self._result(key, {name: self._measured(p) for name, p in paths.items()})
        return result

    def _losses(self, off):
        """Where the surprise at every word of the three subjects is kept, for one set of switches."""
        told = [t.key for t in self.texts if t.tells]
        mark = hashlib.sha256("\n".join(["as an answer", *told, *off]).encode()).hexdigest()[:24]
        return self.folder / "loss" / f"{mark}.npz"

    @staticmethod
    def _measured(path):
        with np.load(path) as file:
            return [file[f"arr_{i}"] for i in range(len(file.files))]

    def _result(self, key, measured):
        told = np.flatnonzero(self.tells)
        what, kinds = GROUPS[key][1:]
        if kinds:
            names = {}
            for n, i in enumerate(told):
                names.setdefault(self.texts[i].kind, []).append((n, slice(None)))
            own = list(kinds)
        elif key == "quiet":
            names, own = {what: [(n, slice(None)) for n in range(len(told))]}, [what]
        else:  # the surprise at the word after one of this kind: that is what reading it was for
            masks = [self.classes[i][key][:-1] for i in told]
            names = {what: list(enumerate(masks)), "the other words": [(n, ~m) for n, m in enumerate(masks)]}
            own = [what]

        def row(label, places):
            def mean(name):
                return float(np.concatenate([measured[name][n][where] for n, where in places]).mean())

            normal = mean("normal")
            harder = {name: round(mean(name) - normal, 4) for name in measured if name != "normal"}

            def chance(name):
                return round(
                    float(np.exp(-np.concatenate([measured[name][n][where] for n, where in places])).mean()), 4
                )

            lots = {h: [f"{h} {t}" for t in range(DRAWS)] for h in ("busy", "alike", "any") if f"{h} 0" in measured}
            chances = {name: chance(name) for name in ("normal", "off", "closed")}
            pairs = [(measured["off"][n][w], measured["normal"][n][w]) for n, w in places]
            pairs = [(a, b) for a, b in pairs if len(a)]
            return {
                "name": label,
                "own": label in own or label == what,
                "words": sum(len(b) for _, b in pairs),
                "normal": round(normal, 4),
                "off": harder["off"],
                "closed": harder["closed"],
                **{h: [harder[name] for name in names] for h, names in lots.items()},
                "chance": chances | {h: [chance(name) for name in names] for h, names in lots.items()},
                "texts": len(pairs),
                "worse_in": sum(float(a.mean()) > float(b.mean()) for a, b in pairs),
            }

        mine = row(what, [p for label in own for p in names[label]])
        others = [p for label, places in names.items() if label not in own for p in places]
        rest = row("the other texts" if kinds else "the other words", others) if others else None
        drawn = {}
        for how in ("busy", "alike"):
            if how in mine:
                pairs = [self.drawn(key, how, turn)[1:] for turn in range(DRAWS)]
                drawn[how] = {"calls": pairs[0][0], "drawn": [b for _, b in pairs]}
        count = len(self.groups[key]["members"])
        return {
            "key": key,
            "members": count,
            "rows": [row(label, places) for label, places in names.items()],
            "own": mine,
            "rest": rest,
            "calls": drawn,
            "verdict": verdict(count, mine, rest, after=not kinds and key != "quiet"),
        }


def verdict(count, own, rest, after=False):
    """What the proof says, in a person's words. A dull result is told like any other.

    It speaks of the chance that the model gives to the word that really comes, as a plain mean over the words: that is what a reader takes from
    "a chance of 14%". The mean surprise (`off` in a row) is another measure: a few words that became nearly impossible rule it. In the
    first proof for French it gave 0.05 times, while the mean chance went from 47% to 14%.

    `after`: `own` holds the words that come after one of this kind.
    """

    def percent(p):
        return f"{p:.0%}" if p >= 0.095 else f"{p:.1%}"

    def span(values):
        low, high = percent(min(values)), percent(max(values))
        return low if low == high else f"{low} to {high}"

    what, mine = own["name"], own["chance"]
    where = f"right after {what}" if after else f"on {what}"
    who = f"these {count:,} experts" if count > 1 else "this expert"
    line = f"{where[0].upper()}{where[1:]} ({own['words']:,} words) the model gives the word that really comes next a chance of "
    line += f"{percent(mine['normal'])} on average, and {percent(mine['off'])} without {who}. "
    if rest is None:
        if mine["off"] > max(mine["any"]) + CLEAR:
            first = "These are easier to do without than others."
        elif mine["off"] < min(mine["any"]) - CLEAR:
            first = "These are missed more than others."
        else:
            first = "These are missed no more and no less than others."
        return f"{first} {line}Without as many drawn by lot from the same layers: {span(mine['any'])}."
    other = rest["chance"]
    line += f"On {rest['name']} it is {percent(other['normal'])}, and {percent(other['off'])} without them. "
    line += f"Without as many others that are called as often: {span(mine['busy'])} {where}. "
    line += f"Without others that are called as often for {what}: {span(mine['alike'])}."
    if mine["off"] >= min(mine["busy"]):
        return f"This group does no more here than others: the map shows who is called, and that is all. {line}"
    if mine["off"] >= min(mine["alike"]):
        return f"What counts is how often an expert is called for {what}, not that it is called for little else. {line}"
    if mine["normal"] - mine["off"] < 2 * (other["normal"] - other["off"]):
        return f"The group matters, but not for {what} alone. {line}"
    return f"The group is real: {where} it is missed more than others, and elsewhere much less. {line}"
