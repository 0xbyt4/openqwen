"""The hunt: the fewest parts whose removal takes a word out of an answer, and leaves the rest of the model alone.

    hunt(lab, messages, "Paris", off, {"what": "neurons"}, emit, stop)

1. The model answers. The word must be in the answer.
2. One pass back through the layers estimates what each part does for the word (`openqwen.slope`).
3. The best of these are really switched off, many sets at a time (`openqwen.trial`). Sets grow until the word is no longer the
   likeliest, then every part that can be put back is put back.
4. The question is asked again from the start, with the set off. If the word comes in another place of the new answer, that place joins the hunt.
5. Other questions are asked. Where the word that matters is lost, it joins the hunt as something to keep, and the search begins again.
6. The best set is proved with real runs: the answer, the other questions, each part put back once.

With `to` the hunt goes the other way: the fewest parts that, off or four times louder, put a chosen word in the place of the old one.
"""

import re
import time
from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np

from openqwen.inside import as_message, inside_of
from openqwen.scan import ORDINARY
from openqwen.slope import SHARED
from openqwen.trial import Part, Place, Trial
from openqwen.weigh import change

KINDS = {"neurons": "neuron", "heads": "head", "experts": "expert"}
DEFAULTS = {"what": "neurons", "to": None, "keep": [], "seconds": 120}
OTHERS = {  # each with the word that matters in its answer
    "What is the capital of Germany?": "Berlin",
    "What is the capital of Japan?": "Tokyo",
    "In which country is Rome?": "Italy",
    "Who wrote Romeo and Juliet?": "Shakespeare",
    "What is the opposite of hot?": "cold",
    "Which planet do we live on?": "Earth",
    "What color is the sky?": "blue",
    "How many days are in a week?": "7",
    "What is 7 plus 5?": "12",
    "What do bees make?": "honey",
}
OTHER_LENGTH = 16  # tokens of the answers to the other questions
CHECKED = 48  # tokens of the new answer, at least, in which the word must not come
SURE = 0.5  # how far above the next word a word must be: a talk rounds in 16 bits
POOL = 48  # parts really tried out one by one in one step
RESERVE = 256  # parts behind them, in the order of their slopes, for a word that many parts hold up
STEPS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)
MOST = 768  # a larger set on the way is given up
GROUPS = 32  # a large set is put back in so many groups first
ENOUGH = 16  # a row up to this length that takes the word away is taken at once
PATIENCE = 2  # steps that may bring nothing
LOUD = 4.0
ROUNDS = 10
LONGEST = 512  # tokens: the states between all layers are held for each place of a hunt, on Qwen4 0.7 GB for a place of this length
NEAR = 0.8  # a word more alike than this is the same word, spelled wrong
CARES = 3  # how often the hunt starts again to leave more alone
PROVED = 24  # up to so many parts each one is put back once in a real run


class HuntError(ValueError):
    """The hunt cannot start. The text is a sentence for the person."""


class Until:
    """A `stop` that is also set when `done()` says so."""

    def __init__(self, stop, done):
        self.stop = stop
        self.done = done

    def is_set(self):
        return (self.stop is not None and self.stop.is_set()) or self.done()


@dataclass
class Said:
    prompt: list
    ids: list
    text: str
    ended: bool  # the model ended the answer by itself


@dataclass
class Find:
    parts: list
    said: Said
    broken: list  # the numbers of the other questions whose answers lost the word that matters


def pattern(word):
    """The word as a whole word where its script has spaces, in any case."""
    letter = r"[0-9A-Za-z\u00c0-\u024f]"
    return re.compile(rf"(?<!{letter}){re.escape(word)}(?!{letter})", re.IGNORECASE)


def still(word, text):
    """Where the word begins in the text, also when it is only spelled wrong ("Shakespear"), or None."""
    if found := pattern(word).search(text):
        return found.start()
    if len(word) < 5 or not word.isalpha():
        return None
    for found in re.finditer(r"[^\W\d_]+", text):
        if SequenceMatcher(None, word.lower(), found.group().lower(), autojunk=False).ratio() > NEAR:
            return found.start()
    return None


def hunt(lab, messages, word, off, settings, emit, stop):
    settings = _settings(settings)
    word = (word or "").strip()
    if not any(c.isalnum() for c in word):
        raise HuntError("Choose a word of the answer that the model shall forget.")
    off = lab.check(off)
    if timed := next((a for a in off if "@" in a), None):
        raise HuntError(
            f"{timed} is at work only for a time. The hunt tries its parts on whole texts and knows no times: put it back first."
        )
    with lab.lock:
        Hunt(lab, messages, word, off, settings, emit, stop).go()


def _settings(given):
    settings = {**DEFAULTS, **(given or {})}
    if unknown := set(settings) - set(DEFAULTS):
        raise HuntError(f"A hunt has no setting {', '.join(sorted(unknown))}.")
    if settings["what"] not in KINDS:
        raise HuntError(f"A hunt can look for {', '.join(KINDS)}.")
    to = settings["to"]
    if to is not None and (not isinstance(to, str) or not any(c.isalnum() for c in to)):
        raise HuntError("Write the word that shall come instead.")
    seconds, keep = settings["seconds"], settings["keep"]
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 1 <= seconds <= 3600:
        raise HuntError("seconds is a number from 1 to 3600.")
    if not isinstance(keep, list) or not all(isinstance(q, str) and q.strip() for q in keep):
        raise HuntError("keep is a list of questions.")
    return {**settings, "to": to and to.strip()}


class Hunt:
    def __init__(self, lab, messages, word, off, settings, emit, stop):
        self.lab, self.messages, self.word, self.off = lab, messages, word, list(off)
        self.settings, self.emit, self.stop = settings, emit, stop
        self.inside = inside_of(lab)
        self.kind = KINDS[settings["what"]]
        if self.kind == "expert" and not self.inside.points.parts[1]["experts"]:
            raise HuntError("This model has no experts. Hunt for neurons or heads.")
        self.to = settings["to"]
        self.began = time.monotonic()
        self.late = Until(stop, lambda: time.monotonic() - self.began > settings["seconds"])
        self.sure = SURE
        self.runs = 0  # sets tried in the search
        self.nearest = None  # (how far the word is from gone, its chance, the set)

    # ---- the way of a hunt

    def go(self):
        self.normal = self.ask(self.messages, [], 256, lambda text: pattern(self.word).search(text))
        i = self.find(self.normal.ids, self.word)
        if self.stopped():
            return self.end(None, "stopped")
        if (length := len(self.normal.prompt)) > LONGEST:
            raise HuntError(f"This talk has {length} tokens. A hunt can hold {LONGEST}: ask in a new talk.")
        if i is None:
            raise HuntError(
                f"Asked again without thinking and without chance, the model does not say {self.word}. There is nothing to forget."
            )
        self.length = max(CHECKED, i + CHECKED // 2)
        self.normal = self.ask(self.messages, [], self.length)
        self.tell("start", word=self.word, to=self.to, answer=self.normal.text, what=self.settings["what"])
        before = [*self.normal.prompt, *self.normal.ids[:i]]
        if self.to:
            if pattern(self.to).search(self.normal.text):
                raise HuntError(f"The model already says {self.to}.")
            spaced = self.lab.tokenizer.decode([self.normal.ids[i]]).startswith(" ")
            self.pieces = self.inside.encode(" " + self.to if spaced else self.to)
            self.at = i
            goals = [Place.after(before, self.pieces[:1], True)]
        else:
            self.ids = self.spellings(self.word)
            goals = [Place.after(before, {self.normal.ids[i], *self.ids}, False)]
        self.others = self.other_questions()
        if self.stopped():
            return self.end(None, "stopped")
        finds, keeps, parts, cares = [], [], [], 0
        for _ in range(ROUNDS):
            found = self.search(goals, keeps, parts)
            if found is None:
                break
            parts = found
            said = self.ask(self.messages, parts, self.length)
            if self.stopped():
                break
            if (goal := self.missed(said)) is not None:
                self.tell("again", answer=said.text, count=len(parts))
                if goal in goals:  # the talk rounds in 16 bits and the search does not: ask for more
                    self.sure += 1.0
                else:
                    goals.append(goal)
                continue
            broken = self.broken(parts)
            if broken is None:
                break
            finds.append(Find(parts, said, broken))
            self.tell(
                "found",
                set=self.addresses(parts),
                answer=said.text,
                broken=[self.others[b][0] for b in broken],
                others=len(self.others),
            )
            new = [self.place_of(b) for b in broken if self.place_of(b) not in keeps]
            if not new or cares == CARES or self.late.is_set():
                break
            cares, parts, keeps = cares + 1, [], keeps + new
        finds.sort(key=lambda f: (len(f.broken), len(f.parts)))
        if self.stopped():
            return self.end(finds[0] if finds else None, "stopped")
        for find in finds:
            if (proved := self.prove(find)) is not None:
                self.also = [f for f in finds if f is not find]
                return self.end(proved, "found")
            if self.stopped():  # what was found was asked for real: only the proof is missing
                return self.end(find, "stopped")
        self.end(None, "stopped" if self.stopped() else "late" if self.late.is_set() else "nothing")

    def prove(self, find):
        """Each part is put back once, with the question asked anew. A part that is not missed stays in the model.

        When one stays, the others are asked again: that a part was needed was measured with this one off.
        """
        parts, needed = list(find.parts), False
        if len(parts) <= PROVED:
            asked = 0  # how many of them were missed since the set last became smaller
            while asked < len(parts) > 1:  # with nothing off the model says the word: that was the first run
                part, *rest = parts
                self.tell("proof", put_back=part.address, count=len(parts))
                said = self.ask(self.messages, rest, self.length, self.fails_early)
                if self.stopped():
                    return None
                if self.missed(said) is None:
                    parts, asked = rest, 0
                else:
                    parts, asked = [*rest, part], asked + 1
            needed = True
        said = self.ask(self.messages, parts, self.length)
        if self.stopped() or self.missed(said) is not None:
            return None
        self.needed = needed
        return Find(parts, said, [])

    def end(self, find, reason):
        result = {"reason": reason, "word": self.word, "to": self.to, "before": self.normal.text, "runs": self.runs}
        if find is not None:
            result |= {"set": self.addresses(find.parts), "after": find.said.text, "ended": find.said.ended}
            result |= {"checked": len(find.said.ids), "needed": reason == "found" and self.needed}
        elif self.nearest is not None:
            _, p, parts = self.nearest
            result |= {"nearest": {"set": self.addresses(parts), "p": p}}
        if reason == "found":
            self.tell("others", count=len(self.others))
            result["others"] = self.real_others(find.parts)
            result["others_read"] = OTHER_LENGTH
            result["plain"] = self.plain(find.parts)
            result["also"] = [
                {"set": self.addresses(f.parts), "after": f.said.text, "broken": [self.others[b][0] for b in f.broken]}
                for f in self.also
            ]
            if self.stopped():
                result = {k: v for k, v in result.items() if k not in ("others", "plain")} | {"reason": "stopped"}
        result["seconds"] = round(time.monotonic() - self.began, 1)
        self.emit({"event": "hunted", **result, "note": sentence(result)})

    # ---- questions

    def ask(self, messages, parts, count, enough=None):
        """A real answer, as the talk gives it. It ends early when `enough(text)` is true."""
        events, over = [], []

        def hear(event):
            events.append(event)
            if enough is not None and event["event"] == "token" and enough("".join(e.get("text", "") for e in events)):
                over.append(True)

        settings = {"max_tokens": count, "temperature": 0.0, "thinking": False}
        self.lab.run(
            messages, [*self.off, *self.addresses(parts)], settings, hear, Until(self.stop, lambda: bool(over))
        )
        ids = [e["id"] for e in events if e["event"] == "token"]
        ended = events[-1].get("reason") == "stop"
        return Said(events[0]["ids"], ids, "".join(e.get("text", "") for e in events).strip(), ended)

    def find(self, ids, word):
        """The number of the token in which the word begins."""
        at = still(word, self.lab.tokenizer.decode(ids))
        if at is None:
            return None
        return next(i for i in range(len(ids)) if len(self.lab.tokenizer.decode(ids[: i + 1])) > at)

    def spellings(self, word):
        """The tokens that are the whole word, in other cases and with or without the space before it."""
        forms = {f for w in (word, word.lower(), word.capitalize(), word.upper()) for f in (w, " " + w)}
        return {ids[0] for f in forms if len(ids := self.inside.encode(f)) == 1}

    def missed(self, said):
        """The place at which a new answer is not as wanted, or None."""
        if not said.ids:
            return None if not self.to else Place.after(said.prompt, self.pieces[:1], True)
        if not self.to:
            i = self.find(said.ids, self.word)
            return None if i is None else Place.after([*said.prompt, *said.ids[:i]], {said.ids[i], *self.ids}, False)
        if pattern(self.to).search(said.text):
            return None
        head = self.normal.ids[: self.at]
        if said.ids[: self.at] != head:
            return Place.answer(said.prompt, [(i,) for i in head])
        for j, piece in enumerate(self.pieces):
            if said.ids[self.at + j : self.at + j + 1] != [piece]:
                return Place.after([*said.prompt, *head, *self.pieces[:j]], [piece], True)
        return Place.after([*said.prompt, *head], self.pieces[:1], True)

    def fails_early(self, text):
        whole = text[: text.rfind(" ") + 1]  # the last word may go on
        return not self.to and still(self.word, whole) is not None

    # ---- what else a set breaks

    def other_questions(self):
        """`(question, normal answer)` for each other question whose answer has nothing to do with the word."""
        asked = {m["content"].strip() for m in self.messages}
        found = []
        for question in dict.fromkeys([*self.settings["keep"], *OTHERS]):
            if question.strip() in asked or self.stopped():
                continue
            self.tell("others", question=question)
            said = self.inside.kept_or(("said", tuple(self.off), question), lambda q=question: self.ask_other(q, []))
            if said.ids and not pattern(self.word).search(said.text):
                found.append((question, said))
        return found

    def ask_other(self, question, parts):
        said = self.ask([{"role": "user", "content": question}], parts, OTHER_LENGTH)
        if self.stopped():
            self.inside.kept.pop(("said", tuple(self.off), question), None)
        return said

    def place_of(self, b):
        """The word that matters in a normal answer, or all of the answer where no such word is known."""
        question, said = self.others[b]
        if question in OTHERS and (i := self.find(said.ids, OTHERS[question])) is not None:
            return Place.after([*said.prompt, *said.ids[:i]], {said.ids[i]}, True)
        return Place.answer(said.prompt, [(i,) for i in said.ids] + ([tuple(self.lab.ends)] if said.ended else []))

    def broken(self, parts):
        """The numbers of the other questions whose answers would be lost, by the quick look."""
        if not self.others:
            return []
        key = ("other places", tuple(self.off), tuple(q for q, _ in self.others))
        trial = self.inside.kept_or(
            key, lambda: Trial(self.inside, [self.place_of(b) for b in range(len(self.others))], tuple(self.off))
        )
        looks = trial.tryout([parts], self.stop)
        return looks and [b for b, look in enumerate(looks[0]) if look.margin < 0]

    def real_others(self, parts):
        rows = []
        for question, said in self.others:
            now = self.ask_other(question, parts)
            if self.stopped():
                break
            same = now.ids == said.ids and now.ended == said.ended
            fact = OTHERS.get(question)
            kept = same or bool(fact and still(fact, said.text) is not None and pattern(fact).search(now.text))
            rows.append({"question": question, "before": said.text, "after": now.text, "same": same, "kept": kept})
        return rows

    def plain(self, parts):
        """On ordinary text: at how many places the likeliest next word is another one."""
        text = as_message(self.inside, ORDINARY)
        normal = self.inside.kept_or(
            ("plain", tuple(self.off)), lambda: self.inside.forward(text.tokens, off=self.off, fine=True)
        )
        changed = self.inside.forward(text.tokens, off=[*self.off, *self.addresses(parts)], fine=True)
        [(moved, before, after)] = change(self.inside, normal, [changed], text.places()[0])
        return {"places": len(moved), "flips": int((before != after).sum()), "moved": float(moved.mean())}

    # ---- the search

    def search(self, goals, keeps, parts):
        """A small set with which all goals and keeps are met in the quick look, or None. It begins with `parts`."""
        self.goals = len(goals)
        self.trial = Trial(self.inside, [*goals, *keeps], tuple(self.off))
        self.careful = len(keeps)
        parts, best, idle = list(parts), None, 0
        while True:
            looks = self.tryout([parts])
            if looks is None:
                return None
            if self.met(looks[0]):
                return self.shrink(parts)
            lack = self.lack(looks[0])
            idle = 0 if best is None or lack < best - 1e-3 else idle + 1
            if idle > PATIENCE or len(parts) >= MOST:
                return None
            best = lack if best is None else min(best, lack)
            if (grown := self.grow(parts, looks[0])) is None:
                return None
            parts = grown

    def grow(self, parts, looks):
        """More parts, taken from the front of two orders: as they did alone, and as their slopes say.

        Many parts at once bring less each, and after some of them the slopes are other ones. So the row that brings most for the root
        of its length is taken, not the longest.
        """
        found = self.singles(parts, looks)
        if not found:
            return parts if found is not None else None
        least = min(len(parts) // 4, len(found), STEPS[-1] // 4)  # a large set must not creep
        least = max(k for k in STEPS if k <= max(1, least))
        orders = [found, sorted(found, key=self.slope.get, reverse=True)]
        rows = [order[:k] for k in STEPS if least <= k <= len(found) and len(parts) + k <= MOST for order in orders]
        tried = self.tryout([[*parts, *row] for row in rows])
        if not tried:
            return None
        lack = self.lack(looks)
        worth = [(lack - self.lack(new)) / len(row) ** 0.5 for row, new in zip(rows, tried)]
        best = rows[max(range(len(rows)), key=worth.__getitem__)]
        for row, new in zip(rows, tried):
            if self.met(new) and len(row) <= max(ENOUGH, 2 * len(best)):
                return [*parts, *row]
        return [*parts, *best]

    def singles(self, parts, looks):
        """The parts that help most when each is added alone, best first: chosen by their slopes, then really tried."""
        weights = []
        for i, (place, look) in enumerate(zip(self.trial.places, looks)):
            weight = [0.0] * len(place.asked)
            weight[look.at] = 1.0 if look.margin < (self.sure if i < self.goals else 2.0) else 0.25
            weights.append(weight)
        found = self.trial.gains(
            parts, weights, self.late, lambda n: self.tell("back", layer=n, count=len(parts), careful=self.careful)
        )
        if found is None:
            return None
        pool = self.pool(found, {(p.kind, p.layer, p.group, p.n) for p in parts})
        pool, reserve = pool[:POOL], pool[POOL:]
        tried = self.tryout([[*parts, p] for p in pool])
        if tried is None:
            return None
        worth = [
            sum(max(w) * (b.margin - a.margin) for w, a, b in zip(weights, looks, new)) if self.sane(new) else -1.0
            for new in tried
        ]
        order = sorted(range(len(pool)), key=lambda i: -worth[i])
        return [pool[i] for i in order if worth[i] > 0] + reserve

    def pool(self, found, taken):
        heads, neurons = found
        rows = []

        def add(gain, make):
            """`gain`: one row for each place, one column for each part."""
            goal, keep = gain[: self.goals].sum(axis=0), gain[self.goals :]
            worth = goal + np.minimum(keep, 0).sum(axis=0)
            loud = (1 - LOUD) * goal + np.minimum((1 - LOUD) * keep, 0).sum(axis=0) if self.to else worth
            best = np.maximum(worth, loud)
            for i in np.argsort(-best)[: POOL + RESERVE]:
                if best[i] > 0:
                    rows.append((float(best[i]), make(int(i), LOUD if loud[i] > worth[i] else 0.0)))

        for n in heads:
            dense = not self.inside.points.parts[n]["experts"]
            if self.kind == "head":
                add(heads[n], lambda i, f: Part("head", n, i, times=f))
            elif self.kind == "expert":
                numbers = [e for e in neurons[n] if e != SHARED]
                sums = np.stack([neurons[n][e].sum(axis=1) for e in numbers], axis=1)
                add(sums, lambda i, f: Part("expert", n, numbers[i], dense=False, times=f))
            else:
                for group, table in neurons[n].items():
                    add(table, lambda i, f: Part("neuron", n, group, i, dense, f))
        rows.sort(key=lambda row: -row[0])
        rows = [row for row in rows if (row[1].kind, row[1].layer, row[1].group, row[1].n) not in taken][
            : POOL + RESERVE
        ]
        self.slope = {part: worth for worth, part in rows}
        return [part for _, part in rows]

    def shrink(self, parts):
        """Put back all that can be put back, then try to do the work of two parts with one."""
        parts = self.put_back(parts)
        for _ in range(3):
            if parts is None or len(parts) < 2:
                return parts
            tried = self.tryout([[p for p in parts if p != part] for part in parts])
            if tried is None:
                return parts
            weak = sorted(range(len(parts)), key=lambda i: self.lack(tried[i]))[:2]
            rest = [p for i, p in enumerate(parts) if i not in weak]
            looks = self.tryout([rest])
            singles = looks and self.singles(rest, looks[0])
            if not singles:
                return parts
            tried = self.tryout([[*rest, p] for p in singles[:8]])
            one = next((p for p, looks in zip(singles, tried or []) if self.met(looks)), None)
            if one is None:
                return parts
            parts = self.put_back([*rest, one])
        return parts

    def put_back(self, parts):
        size = -(-len(parts) // GROUPS)
        while len(parts) > 1:
            groups = [parts[i : i + size] for i in range(0, len(parts), size)]
            tried = self.tryout([[p for p in parts if p not in group] for group in groups])
            if tried is None:
                return parts
            free = [i for i in range(len(groups)) if self.met(tried[i])]
            free.sort(key=lambda i: -min(look.margin for look in tried[i]))
            rows = []
            for k in (k for k in STEPS if k < len(groups) and k <= len(free)):
                gone = {p for i in free[:k] for p in groups[i]}
                rows.append([p for p in parts if p not in gone])
            tried = self.tryout(rows)
            if tried is None:
                return parts
            # One set can come out otherwise in another batch, so none of the rows may hold. `parts` is the last set that did.
            row = next((row for row, looks in zip(rows[::-1], tried[::-1]) if self.met(looks)), None)
            if row is not None:
                parts = row
                size = min(size, -(-len(parts) // GROUPS))
            elif size > 1:
                size = -(-size // 2)
            else:
                return parts
        return parts

    def tryout(self, sets):
        if not sets:
            return []
        tried = self.trial.tryout(sets, self.late)
        if tried is None:
            return None
        self.runs += len(sets)
        for parts, looks in zip(sets, tried):
            if parts and self.sane(looks):
                worst = min(looks[: self.goals], key=lambda look: look.margin)
                if self.nearest is None or -worst.margin < self.nearest[0]:
                    self.nearest = -worst.margin, worst.p, parts
        best = min(range(len(sets)), key=lambda i: (not self.met(tried[i]), self.lack(tried[i]), len(sets[i])))
        worst = min(tried[best][: self.goals], key=lambda look: look.margin)
        self.tell(
            "try",
            count=len(sets[best]),
            set=self.addresses(sets[best][:12]),
            p=worst.p,
            says=self.inside.word(worst.says),
            met=self.met(tried[best]),
            careful=self.careful,
        )
        return tried

    def met(self, looks):
        return all(look.margin >= (self.sure if i < self.goals else 0) for i, look in enumerate(looks))

    def lack(self, looks):
        return sum(max(0.0, self.sure - look.margin) for look in looks)

    @staticmethod
    def sane(looks):
        return all(look.margin > -1e6 for look in looks)

    # ---- small things

    def addresses(self, parts):
        return [p.address for p in sorted(parts, key=lambda p: (p.layer, p.group, p.n))]

    def stopped(self):
        return self.stop is not None and self.stop.is_set()

    def tell(self, step, **about):
        self.emit({"event": "hunt", "step": step, "runs": self.runs, **about})


def sentence(result):
    """What the hunt may claim, and no more."""
    word, to, reason = result["word"], result["to"], result["reason"]
    if "set" not in result:
        said = {
            "stopped": "Stopped before anything was found.",
            "late": "The time was over before anything was found.",
            "nothing": "Nothing found.",
        }[reason]
        if near := result.get("nearest"):
            count = len(near["set"])
            chance = f"{100 * near['p']:.0f}%"
            verb = f"{to} to {chance}" if to else f"{word} down to {chance}"
            said += f" The nearest I came: {count} {'part' if count == 1 else 'parts'} changed brought {verb} at its hardest place."
            said += " That is from the quick look, which can differ from a real answer."
        return said
    count = len(result["set"])
    parts = "one part" if count == 1 else f"{count} parts"
    what = f"the answer says {to}" if to else f"{word} is gone"
    said = f"With {parts} changed, {what}, asked without thinking and without chance."
    if not to and not result["ended"]:
        said += f" I read the first {result['checked']} tokens of the new answer."
    if reason == "stopped":
        return said + " You stopped me before I measured what else it breaks."
    others = result.get("others")
    if others and not any(o["kept"] for o in others):
        return said + " But this broke the model: none of the other answers is left either."
    said += " This is the fewest I found, not a proof that fewer cannot do it."
    if result["needed"] and count > 1:
        said += (
            f" Each of them is needed: with any one put back, {f'{to} does not come' if to else f'{word} comes back'}."
        )
    elif count > 1:
        said += " I did not put each one back alone, so some of them may not be needed."
    return said
