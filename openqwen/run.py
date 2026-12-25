"""One answer as a stream of events, and two answers side by side with the place where they part."""

import time

import mlx.core as mx

from openqwen.calls import Watch
from openqwen.push import pushes
from openqwen.switches import Switches
from openqwen.talk import FREE, NORMAL, ONCE, Reading, Said, Words
from openqwen.when import Clock, Story, inside_thought, marks, remember

LIKELIEST = 5
ENDED = ("stop", "length")  # an answer that was not broken off
DEFAULTS = {"max_tokens": 512, "temperature": 0.0, "seed": 0, "thinking": False, "push": [], "calls": False}


class RunError(ValueError):
    """The run cannot start or go on. The text is a sentence for the person."""


def run(lab, messages, off, settings, emit, stop):
    """One answer of the model with the switches in `off`. AddressError and RunError come before the first event."""
    with lab.lock:
        answer = Answer(lab, messages, off, settings)
        _tell(lab, [answer], answer.events(stop), emit)


def compare(lab, messages, off, settings, emit, stop):
    """The normal and the changed model, one word each in turn. Every event says its `side`.

    As long as both have said the same, they stand at the same place, and their next words can be compared: `shift` in the changed
    side's token events is the share of probability that the switches moved, from 0 to 1. The first difference is told once:
    `{"event": "parted", "i", "said": {"normal": [text, p in normal, p in changed], "changed": [...]}}`.
    """
    with lab.lock:
        changed = Answer(lab, messages, off, settings)
        normal = Answer(lab, messages, [], {name: changed.settings[name] for name in FREE})
        _tell(lab, [normal, changed], _in_turn(lab, normal, changed, stop), emit)


def _tell(lab, answers, events, emit):
    """Give the events on. The very same job as before is not done again: its events are told again, and the ends say so."""
    names = [answer.name for answer in answers]
    known = None if None in names else lab.talk.get("job", *names)
    if known is not None:
        for event in known:
            again = {"seconds": 0.0, "read": 0, "again": True} if event["event"] == "end" else {}
            emit({**event, **again})
        return
    told = []
    for event in events:
        told.append(dict(event))
        emit(event)
    if None not in names and [e["reason"] in ENDED for e in told if e["event"] == "end"] == [True] * len(answers):
        lab.talk.put(told, "job", *names)


def _in_turn(lab, normal, changed, stop):
    sides = {"normal": normal, "changed": changed}
    streams = {side: answer.events(stop) for side, answer in sides.items()}
    together = True
    while streams:
        for side in list(streams):
            event = next(streams[side], None)
            if event is None:
                del streams[side]
                continue
            if together and side == "changed" and changed.place == normal.place and event["event"] == "token":
                event["shift"] = _shift(normal, changed)
            yield {**event, "side": side}
        if together and normal.place == changed.place and normal.said != changed.said:
            together = False
            said = {
                side: [lab.tokenizer.decode([a.said]), normal.chance(a.said), changed.chance(a.said)]
                for side, a in sides.items()
            }
            yield {"event": "parted", "i": normal.place, "said": said}


def _shift(normal, changed):
    return (mx.abs(normal.chances - changed.chances).sum() / 2).item()


class Answer:
    """One answer. What was read before by the same model with the same words is not read again: see talk.py."""

    def __init__(self, lab, messages, off, settings):
        self.lab = lab
        self.settings = _settings(settings)
        self.words = Words(_prompt(lab, messages, self.settings["thinking"]))
        # Whatever makes a listener comes from `off` or from `changes`, and so it is in the key. There is no `seed` to be had here.
        changes = {name: value for name, value in self.settings.items() if name not in FREE}
        clock = Clock(lab, self.words.ids)
        switches = Switches(off, lab.points, clock)
        self.pairs = clock.pairs(switches.pairs + pushes(lab, changes["push"], clock))
        rest = {name: value for name, value in changes.items() if value != DEFAULTS[name]}
        self.key = lab.talk.key(switches.texts, rest, self.pairs)
        heat = self.settings["temperature"]
        self.luck = (heat, self.settings["seed"] if heat else 0)
        self.name = (
            None
            if self.key in (None, ONCE)
            else (self.key, self.words.packed, self.luck, self.settings["max_tokens"], self.settings["calls"])
        )
        self.watch = Watch(lab.points)  # it only reads, so it is not in the key
        self.watching = self.watch.pairs if self.settings["calls"] else []
        self.cache = None
        self.places = (None, None)  # what the library's model remembers between two calls: it belongs to one answer
        self.place = -1  # the number of the newest word
        self.said = None  # its id
        self._chances = None  # the chances that it was taken from
        self.known = None  # the same answer, from an earlier run

    @property
    def chances(self):
        if self._chances is None:
            self._chances = mx.softmax(self.known.scores(self.lab.language_model, self.place).astype(mx.float32))
        return self._chances

    def chance(self, token):
        return self.chances[token].item()

    def events(self, stop):
        yield {"event": "start", "prompt_tokens": len(self.words.ids), "ids": self.words.ids}
        remember(self.lab, self.words.ids)
        known = self.lab.talk.get("said", self.words.packed, self.luck) if self.key == NORMAL else None
        if known is not None and self.watching and known.events and "calls" not in known.events[-1]:
            known = None
        if known is not None and (known.reason == "stop" or self.settings["max_tokens"] <= len(known.events)):
            yield from self._again(known, stop)
        else:
            yield from self._anew(stop)

    def _again(self, known, stop):
        """The words of an answer that is known. The model does not run; only `chances` asks it for its last step."""
        start = time.perf_counter()
        self.known = known
        reason, count = "stop" if self.settings["max_tokens"] > len(known.events) else "length", 0
        for event in known.events[: self.settings["max_tokens"]]:
            if stop is not None and stop.is_set():
                reason = "stopped"
                break
            self.place, self.said, self._chances = count, event["id"], None
            yield {name: value for name, value in event.items() if name != "calls" or self.settings["calls"]}
            count += 1
        if reason == "stop":
            self.place, self.said, self._chances = count, known.end, None
        yield self._end(reason, time.perf_counter() - start, count, None)

    def _end(self, reason, seconds, count, reading):
        return {
            "event": "end",
            "reason": reason,
            "seconds": round(seconds, 3),
            "tokens": count,
            "read": len(self.words.ids) - reading.kept if reading else 0,  # tokens of the prompt that had to be read
            "from_layer": reading.from_layer
            if reading
            else 1,  # the first layer that had to be computed for most of them
            "again": self.known is not None,
        }

    def _anew(self, stop):
        start = time.perf_counter()
        spent = 0.0  # without the time of the other side
        text = Text(self.lab.tokenizer)
        opened, closed = marks(self.lab)
        thinking = inside_thought(self.words.ids, opened, closed)
        story = Story(opened, closed, thinking)
        key = mx.random.key(self.settings["seed"])
        reason, count = "length", 0
        reading = Reading(self.lab.talk, self.key, self.words, self.pairs, self.watching)
        events, first, hidden = [], None, []
        while count < self.settings["max_tokens"]:
            began = time.perf_counter()
            scores, state = self._read(reading, stop) if count == 0 else self._step(stop)
            if scores is None:
                reason = "stopped"
                break
            if count == 0:
                first = scores
            else:
                hidden.append(state)
            key, luck = mx.random.split(key)
            token, likeliest = self._choose(scores.astype(mx.float32), luck)
            spent += time.perf_counter() - began
            if token is None:
                yield {
                    "event": "error",
                    "text": "The numbers inside the model grew too large to count with, so it cannot say a word. "
                    "Switch something back on.",
                }
                return
            self.place, self.said = count, token
            if token in self.lab.ends:
                reason = "stop"
                break
            if token in (opened, closed):
                thinking = token == opened
            event = {
                "event": "token",
                "i": count,
                "id": token,
                "text": "" if token in (opened, closed) else text.add(token),
                "thinking": thinking,
                "p": self.chance(token),
                "top": likeliest,
                "when": story.label,
                **self.watch.take(),  # who was called for the word before this one, the newest that was read
            }
            events.append(event)
            yield dict(event)
            story.say(token)
            count += 1
        if reason in ENDED and self.key == NORMAL:
            self.lab.talk.put(Said(events, reason, self.said, first, hidden), "said", self.words.packed, self.luck)
        yield self._end(reason, spent if spent else time.perf_counter() - start, count, reading)

    def _read(self, reading, stop):
        """Read the prompt. Gives the scores of the first word; None when the person stopped."""
        out = None
        for begin, end in reading.blocks():
            if stop is not None and stop.is_set():
                return None, None
            out = reading.read(begin, end)
        self.cache, self.places = reading.caches, reading.places
        return out[0, -1], None

    def _step(self, stop):
        """Read the newest word. Gives the scores of the next one, and for the normal model the state before its last step."""
        if stop is not None and stop.is_set():
            return None, None
        model, normal = self.lab.language_model, self.key == NORMAL
        model._position_ids, model._rope_deltas = self.places
        with self.lab.points.listening(*self.pairs, *self.watching):
            out = model(mx.array([[self.said]]), cache=self.cache, logits_to_keep=1, return_hidden=normal)
            state = out.hidden_states[-1] if normal else None
            mx.eval(out.logits, [c.state for c in self.cache], [] if state is None else state)
        self.places = model._position_ids, model._rope_deltas
        return out.logits[0, -1], state

    def _choose(self, scores, luck):
        self._chances = mx.softmax(scores)
        heat = self.settings["temperature"]
        token = mx.argmax(scores) if heat == 0 else mx.random.categorical(scores / heat, key=luck)
        best = mx.argpartition(-scores, LIKELIEST)[:LIKELIEST]
        p = self.chances[best]
        sane = mx.isfinite(self.chances.sum())
        mx.eval(token, best, p, sane, self.chances)
        if not sane.item():
            return None, None
        order = sorted(zip(best.tolist(), p.tolist()), key=lambda pair: (-pair[1], pair[0]))
        return token.item(), [[self.lab.tokenizer.decode([i]), chance] for i, chance in order]


class Text:
    """Token ids to text, piece by piece. A letter that takes several tokens comes with the last of them."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.ids = []
        self.given = 0  # so many ids are out as text
        self.known = 0  # the ids from here on give the context for the next piece

    def add(self, token):
        self.ids.append(token)
        before = self.tokenizer.decode(self.ids[self.known : self.given])
        now = self.tokenizer.decode(self.ids[self.known :])
        if now.endswith("\ufffd") and len(self.ids) - self.given < 4:
            return ""
        self.known, self.given = self.given, len(self.ids)
        return now[len(before) :]


def _prompt(lab, messages, thinking):
    if not messages:
        raise RunError("There is no question yet.")
    try:
        text = lab.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
        )
    except Exception as error:  # jinja's errors and whatever a template does with a message that it did not expect
        raise RunError(f"The model's chat template refuses this conversation: {error}") from error
    return lab.tokenizer.encode(text, add_special_tokens=False)


def _settings(given):
    settings = {**DEFAULTS, **(given or {})}
    unknown = set(settings) - set(DEFAULTS)
    if unknown:
        raise RunError(f"There is no setting {', '.join(sorted(unknown))}.")
    count, heat, seed = settings["max_tokens"], settings["temperature"], settings["seed"]
    if type(count) is not int or count < 1:
        raise RunError("max_tokens is a whole number from 1 on.")
    if isinstance(heat, bool) or not isinstance(heat, (int, float)) or not 0 <= heat <= 10:
        raise RunError("temperature is a number from 0 to 10.")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise RunError("seed is a whole number from 0 on.")
    for name in ("thinking", "calls"):
        if type(settings[name]) is not bool:
            raise RunError(f"{name} is true or false.")
    return settings
