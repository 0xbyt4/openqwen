"""One answer as a stream of events, and two answers side by side with the place where they part."""

import time

import mlx.core as mx

from openqwen.calls import Watch
from openqwen.push import pushes
from openqwen.switches import Switches

BLOCK = 512  # tokens of the prompt between two looks at `stop`
LIKELIEST = 5
DEFAULTS = {"max_tokens": 512, "temperature": 0.0, "seed": 0, "thinking": False, "push": [], "calls": False}


class RunError(ValueError):
    """The run cannot start or go on. The text is a sentence for the person."""


def run(lab, messages, off, settings, emit, stop):
    """One answer of the model with the switches in `off`. AddressError and RunError come before the first event."""
    with lab.lock:
        answer = Answer(lab, messages, off, settings)
        for event in answer.events(stop):
            emit(event)


def compare(lab, messages, off, settings, emit, stop):
    """The normal and the changed model, one word each in turn. Every event says its `side`.

    As long as both have said the same, they stand at the same place, and their next words can be compared: `shift` in the changed
    side's token events is the share of probability that the switches moved, from 0 to 1. The first difference is told once:
    `{"event": "parted", "i", "said": {"normal": [text, p in normal, p in changed], "changed": [...]}}`.
    """
    with lab.lock:
        sides = {
            "normal": Answer(lab, messages, [], {**(settings or {}), "push": []}),
            "changed": Answer(lab, messages, off, settings),
        }
        normal, changed = sides.values()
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
                emit({**event, "side": side})
            if together and normal.place == changed.place and normal.said != changed.said:
                together = False
                said = {
                    side: [lab.tokenizer.decode([a.said]), normal.chance(a.said), changed.chance(a.said)]
                    for side, a in sides.items()
                }
                emit({"event": "parted", "i": normal.place, "said": said})


def _shift(normal, changed):
    return (mx.abs(normal.chances - changed.chances).sum() / 2).item()


class Answer:
    """One answer, with a cache of its own from the first word of the prompt on. No other answer's cache is ever used."""

    def __init__(self, lab, messages, off, settings):
        self.lab = lab
        self.settings = _settings(settings)
        self.prompt = _prompt(lab, messages, self.settings["thinking"])
        self.pairs = Switches(off, lab.points).pairs + pushes(lab, self.settings["push"])
        self.watch = Watch(lab.points)
        self.pairs += self.watch.pairs if self.settings["calls"] else []
        self.cache = lab.language_model.make_cache()
        self.places = (None, None)  # what the library's model remembers between two calls: it belongs to one answer
        self.place = -1  # the number of the newest word
        self.said = None  # its id
        self.chances = None  # the chances that it was taken from

    def chance(self, token):
        return self.chances[token].item()

    def events(self, stop):
        start = time.perf_counter()
        spent = 0.0  # without the time of the other side
        yield {"event": "start", "prompt_tokens": len(self.prompt), "ids": self.prompt}
        text = Text(self.lab.tokenizer)
        opened, closed = (self.lab.tokenizer.convert_tokens_to_ids(t) for t in ("<think>", "</think>"))
        thinking = _inside(self.prompt, opened, closed)
        key = mx.random.key(self.settings["seed"])
        reason, count, ids = "length", 0, self.prompt
        while count < self.settings["max_tokens"]:
            began = time.perf_counter()
            scores = self._forward(ids, stop)
            if scores is None:
                reason = "stopped"
                break
            key, luck = mx.random.split(key)
            token, likeliest = self._choose(scores, luck)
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
            yield {
                "event": "token",
                "i": count,
                "id": token,
                "text": "" if token in (opened, closed) else text.add(token),
                "thinking": thinking,
                "p": self.chance(token),
                "top": likeliest,
                **self.watch.take(),  # who was called for the word before this one, the newest that was read
            }
            count, ids = count + 1, [token]
        yield {
            "event": "end",
            "reason": reason,
            "seconds": round(spent, 3) if spent else round(time.perf_counter() - start, 3),
            "tokens": count,
        }

    def _forward(self, ids, stop):
        """The scores of the next word; None when the person stopped."""
        model = self.lab.language_model
        out = None
        model._position_ids, model._rope_deltas = self.places
        with self.lab.points.listening(*self.pairs):
            for begin in range(0, len(ids), BLOCK):
                if stop is not None and stop.is_set():
                    return None
                block = mx.array([ids[begin : begin + BLOCK]])
                out = model(block, cache=self.cache, logits_to_keep=1).logits
                # Also the caches of layers whose work was thrown away: else their unfinished sums pile up.
                mx.eval(out, [c.state for c in self.cache])
        self.places = model._position_ids, model._rope_deltas
        return out[0, -1].astype(mx.float32)

    def _choose(self, scores, luck):
        self.chances = mx.softmax(scores)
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


def _inside(ids, opened, closed):
    """Whether the prompt ends inside a thought."""
    for token in reversed(ids):
        if token in (opened, closed):
            return token == opened
    return False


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
