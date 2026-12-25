"""Times: a switch that works only while the model reads, only while it thinks, or only on some words of the answer.

    L12.attn@read       while it reads the question
    L12.attn@think      while it thinks
    L12.attn@answer     in the answer
    L12.attn@10-        from the 10th word of the answer on; @10-20 up to the 20th, @10 on this one only
    L12.attn@think10-   the same, counted in the thought

A model takes one step for each word that it reads, and the last step of the prompt chooses the first word that it says. **A step
belongs to the word that it chooses.** So `@10-` changes how the 10th word is chosen and all that follows, and nothing before. Reading is every step
that chooses nothing: all of the prompt but its last word. `</think>` is the last word of the thought: to stop thinking is
decided while thinking. A `<think>` that the model says itself belongs to the answer, for the same reason. Words are tokens and count from 1;
the marks count too. Talk that was said earlier is part of the prompt, so it is read.

At every step the model is exactly the one with the switches of that step. Off always wins, but only in its own time.
"""

import re
from dataclasses import dataclass
from functools import partial

import numpy as np

READ, THINK, ANSWER = "read", "think", "answer"
FORM = re.compile(rf"^(?P<part>{READ}|{THINK}|{ANSWER})?(?P<first>\d+)?(?P<on>-(?P<last>\d+)?)?$")
EXAMPLES = "Times are @read, @think, @answer, @10- (from the 10th word of the answer on), @10-20 and @think10-."
KEPT = 8  # prompts that a Lab remembers, to know them again when an answer is looked at


class WhenError(ValueError):
    """A time that says nothing. The text is a sentence for the person."""


@dataclass(frozen=True)
class When:
    part: str
    first: int = 1
    last: int | None = None

    def __str__(self):
        name = "" if self.part == ANSWER else self.part
        if self.part == READ or (self.first, self.last) == (1, None):
            return self.part
        if self.first == self.last:
            return f"{name}{self.first}"
        return f"{name}{self.first}-{self.last or ''}"

    def covers(self, place):
        part, number = place
        return part == self.part and (part == READ or self.first <= number <= (self.last or number))


def parse(text):
    """The time that a text says, without its @."""
    found = FORM.match(text) if text else None
    if not found or text == "-":
        raise WhenError(f"@{text} is not a time. {EXAMPLES}")
    part, first, last = found["part"] or ANSWER, found["first"], found["last"]
    if part == READ and (first or found["on"]):
        raise WhenError(f"@{text}: reading has no word numbers. {EXAMPLES}")
    if not first and found["on"] and not last:
        raise WhenError(f"@{text} is not a time. {EXAMPLES}")
    if not first and not found["on"]:
        return When(part)
    first = int(first or 1)
    last = int(last) if last else None if found["on"] else first
    if first < 1 or last is not None and last < first:
        raise WhenError(f"@{text}: words count from 1, and the smaller number comes first.")
    return When(part, first, last)


class Story:
    """Counts the words that the model says. `place` is the one of the word that comes next."""

    def __init__(self, opened, closed, thinking):
        self.opened, self.closed = opened, closed
        self.part = THINK if thinking else ANSWER
        self.counts = {THINK: 0, ANSWER: 0}

    @property
    def place(self):
        return self.part, self.counts[self.part] + 1

    @property
    def label(self):
        """The time of the next word alone, as the ending of an address."""
        return f"@{When(self.part, *[self.place[1]] * 2)}"

    def say(self, token):
        self.counts[self.part] += 1
        if token in (self.opened, self.closed):
            self.part = THINK if token == self.opened else ANSWER


def inside_thought(ids, opened, closed):
    """Whether a prompt ends inside a thought."""
    for token in reversed(ids):
        if token in (opened, closed):
            return token == opened
    return False


class Clock:
    """Knows for each step of one run where it stands. It listens at the point `words`, before every other one.

    `prompt` are the tokens that nobody chose. Without them the text must be read in one piece, and they are found in it: a prompt that
    this Lab ran before, else all up to the last place where the chat template lets the model begin.
    """

    def __init__(self, lab, prompt=None):
        self.lab = lab
        self.told = prompt
        self.used = False  # whether some listener needs it
        self.times = []  # the times of all listeners that have one
        self.begin = self.count = 0  # the block that is being read: its first place in the text, its length
        self.places = []  # for each step of the block: (part, number of the word that it chooses)
        self.turn = 0  # changes with every block
        self.next = 0
        self.end, self.story = 0, None  # how long the prompt is; the words said after it

    def pairs(self, pairs):
        """The listeners with the clock before them, if one of them needs it."""
        if not self.used:
            return list(pairs)
        hear = partial(self.hear)
        return [("words", self.mark(hear, self.times) if self.times else hear), *pairs]

    def mark(self, listener, times):
        """Says on a listener with times what a state kept from it is good for.

        `keeps` False: the word that is an answer now is only read in the next run, so the state must not be kept. `starts`: the place of the
        first word at which it can do anything. Up to there the state is the one without it.
        """
        listener.keeps = False
        if self.told is not None and all(t and t.part != READ for t in times):
            listener.starts = len(self.told) - 1 + min(t.first for t in times) - 1
        return listener

    def hear(self, name, value, about):
        ids, begin = value[0].tolist(), about["start"]
        if begin != self.next or begin == 0:
            self._start(ids, begin)
        self.places = [self._place(begin + i, token) for i, token in enumerate(ids)]
        self.begin, self.count, self.next = begin, len(ids), begin + len(ids)
        self.turn += 1

    def _start(self, ids, begin):
        if begin > (0 if self.told is None else len(self.told)):
            raise RuntimeError("The clock did not hear the first words of this answer.")
        self.end = prompt_length(self.lab, ids) if self.told is None else len(self.told)
        opened, closed = marks(self.lab)
        prompt = ids[: self.end] if self.told is None else self.told
        self.story = Story(opened, closed, inside_thought(prompt, opened, closed))

    def _place(self, at, token):
        if at >= self.end:
            self.story.say(token)
        return self.story.place if at >= self.end - 1 else (READ, 0)

    def rows(self, name, value):
        """The place in the text of every row of a value, along its second axis.

        One norm in Qwen4's sparse attention sees blocks of words, not words. A block stands where its last word stands.
        """
        if not name.endswith("indexer.k_layernorm"):
            return np.arange(self.begin, self.begin + self.count)
        size = self.lab.language_model.args.indexer_compress_ratio
        whole = (self.begin + self.count) // size
        return np.arange(whole - value.shape[1] + 1, whole + 1) * size - 1

    def choose(self, name, value, sets, make):
        """The value as `make(set)(value)` leaves it, at each row by the set of its step. `sets` has one entry for each step."""
        return self._choose(self.rows(name, value), value, sets, make)

    def _choose(self, rows, value, sets, make):
        import mlx.core as mx  # here, because the stand-in reads addresses too and runs without it

        steps = np.maximum(rows - self.begin, 0)  # an old block that is only read now belongs to this step
        mine = [sets[i] for i in steps]
        out = None
        for one in dict.fromkeys(mine):
            new = make(one)(value)
            if out is None:
                out = new
            elif new is not out:
                mask = mx.array([m == one for m in mine]).reshape(1, -1, *[1] * (value.ndim - 2))
                out = mx.where(mask, new, out)
        return value if out is None else out

    def heard(self):
        """The places of this step. Without them a switch would silently do nothing."""
        if not self.places:
            raise RuntimeError("A switch with a time is at work on a text whose words the clock did not hear.")
        return self.places

    def only(self, when, listener):
        """The listener, at work only in its time."""
        self.used = True
        self.times.append(when)

        def timed(name, value, about):
            def make(on):
                return lambda value: _left(listener(name, value, about), value) if on else value

            return self.choose(name, value, [when.covers(place) for place in self.heard()], make)

        return self.mark(timed, [when])


class Retold(Clock):
    """The clock of an answer that was given already: any part of the text can be read again, and each word keeps the time it had.

    `gone`: the place of a word that the model does not see now. The words after it keep their places and their times.
    """

    def __init__(self, lab, tokens, prompt=None):
        super().__init__(lab, tokens[: prompt_length(lab, tokens) if prompt is None else prompt])
        self._start(tokens, 0)
        self.all = [self._place(at, token) for at, token in enumerate(tokens)]
        self.gone = None

    def hear(self, name, value, about):
        self.begin, self.count = about["start"], value.shape[1]
        self.places = [self.all[self._old(at)] for at in range(self.begin, self.begin + self.count)]
        self.turn += 1

    def stand(self, at):
        """One word alone is worked on now, without a run."""
        self.begin, self.count, self.places = at, 1, [self.all[at]]
        self.turn += 1

    def _old(self, at):
        return at if self.gone is None or at < self.gone else at + 1

    def rows(self, name, value):
        rows = super().rows(name, value)
        return rows if self.gone is None else np.where(rows < self.gone, rows, rows + 1)

    def choose(self, name, value, sets, make):
        rows = Clock.rows(self, name, value)
        return self._choose(rows, value, sets, make)


def _left(new, value):
    return value if new is None else new


class InTurn:
    """Addresses of which some have a time, as listeners. `build(addresses)` gives the listeners of a list without times."""

    def __init__(self, addresses, build, clock):
        self.addresses, self.build, self.clock = addresses, build, clock
        self.built = {}
        self.turn, self.sets = None, None
        together = [[a for a in addresses if a.when == when] for when in dict.fromkeys(a.when for a in addresses)]
        self.names = list(dict.fromkeys(name for those in together for name, _ in build(those)))
        times = [a.when for a in addresses]
        if clock is not None:
            clock.times += times
            self.pairs = [(name, clock.mark(partial(self.listen), times)) for name in self.names]
        else:
            self.pairs = []  # the addresses are only checked

    @staticmethod
    def moments(addresses):
        """A place for each stretch in which the same switches work."""
        moments = [(READ, 0)]
        for part in (THINK, ANSWER):
            times = [a.when for a in addresses if a.when and a.when.part == part]
            starts = {1, *(t.first for t in times), *(t.last + 1 for t in times if t.last)}
            moments += [(part, n) for n in sorted(starts)]
        return moments

    @staticmethod
    def working(addresses, place):
        return tuple(i for i, a in enumerate(addresses) if a.when is None or a.when.covers(place))

    def listen(self, name, value, about):
        clock = self.clock
        if self.turn != clock.turn or not clock.places:
            known = {place: self.working(self.addresses, place) for place in set(clock.heard())}
            self.turn, self.sets = clock.turn, [known[place] for place in clock.places]

        def make(which):
            def change(value):
                for listener in self._listeners(which).get(name, ()):
                    value = _left(listener(name, value, about), value)
                return value

            return change

        return clock.choose(name, value, self.sets, make)

    def _listeners(self, which):
        if which not in self.built:
            by_name = self.built[which] = {}
            for name, listener in self.build([self.addresses[i] for i in which]):
                by_name.setdefault(name, []).append(listener)
        return self.built[which]


def marks(lab):
    return tuple(lab.tokenizer.convert_tokens_to_ids(t) for t in ("<think>", "</think>"))


def remember(lab, prompt):
    """A prompt that ran, so that `prompt_length` knows it again."""
    lab.prompts = [*[p for p in lab.prompts if p != prompt][1 - KEPT :], prompt]


def prompt_length(lab, ids):
    """How many tokens of a text nobody chose: all, if the model never begins to speak in it."""
    known = [len(p) for p in lab.prompts if ids[: len(p)] == p[: len(ids)]]
    if known:  # a later prompt of the same talk can begin with all of this text: then an earlier one is its own
        return max([n for n in known if n <= len(ids)] or known)
    ends = _beginnings(lab)
    for at in range(len(ids) - 1, -1, -1):
        for end in ends:
            if end and ids[at : at + len(end)] == end:
                return at + len(end)
    return len(ids) + 1  # not even the last step chooses a word


def _beginnings(lab):
    """The last tokens of a prompt by the chat template, with a thought and without, and up to the thought. The longest comes first."""
    if lab.beginnings is None:
        ends = []
        for thinking in (True, False):
            texts = [
                lab.tokenizer.encode(
                    lab.tokenizer.apply_chat_template(
                        [{"role": "user", "content": content}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=thinking,
                    ),
                    add_special_tokens=False,
                )
                for content in ("x", "")
            ]
            same = 0
            while same < min(map(len, texts)) and texts[0][-1 - same] == texts[1][-1 - same]:
                same += 1
            ends.append(texts[0][len(texts[0]) - same :])
        opened = marks(lab)[0]
        ends += [end[: end.index(opened)] for end in ends if opened in end]
        lab.beginnings = sorted({tuple(end) for end in ends}, key=len, reverse=True)
        lab.beginnings = [list(end) for end in lab.beginnings]
    return lab.beginnings
