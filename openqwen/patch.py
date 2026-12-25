"""States taken out of one run and put into another: find the damage, and transplant a thought.

Both are a listener that keeps what it sees at a point in one run (the giver), and a listener that hands it out at the same point in
another run (the taker). What a state is, which word's state goes to which word, and what still leaks past the place: docs/DESIGN.md.
"""

import copy
import time

import mlx.core as mx

from openqwen.inside import inside_of
from openqwen.push import pushes
from openqwen.run import RunError, Text, _prompt, _settings
from openqwen.switches import Switches
from openqwen.talk import Words
from openqwen.when import Clock

LONGEST = 512  # tokens: the states of every layer are held at once, on Qwen4 up to 1 GB
WAYS = ("all", "question", "answer", "attn", "mlp")
CHANGES_NOTHING = 0.05  # moved chances, summed over the words of the answer: below this there is no damage to find
FAINT = 1.0  # below this the rows are mostly the noise of runs that mix two states


class PatchError(RunError):
    """What was asked for cannot be done. The text is a sentence for the person."""


# --- find the damage


def damage(lab, messages, off, settings, emit, stop, ways=WAYS, layers=None, words=16):
    """Give the broken model healthy states back, one place at a time, and measure how far the answer comes back.

    The words of the healthy answer are the yardstick: every run reads the question and these words, and its chances for the next word
    are compared with the healthy model's at each of them. `recovered` is 1 for the healthy chances and 0 for the broken model's.

    `ways`: "all" words, the words of the "question", the places of the "answer" (from the question's end mark on), the output of "attn" or
    "mlp" on all words, or one word by its number in the prompt. `ways="words"` tries each word alone.
    """
    with lab.lock:
        start = time.perf_counter()
        scan = Scan(lab, messages, off, settings, words, stop)
        layers = _layers(lab, layers)
        ways = list(range(len(scan.prompt))) if ways == "words" else _ways(ways, len(scan.prompt))
        if stop is not None and stop.is_set():
            emit({"event": "end", "reason": "stopped", "seconds": round(time.perf_counter() - start, 3)})
            return
        emit(
            {
                "event": "start",
                "ids": scan.prompt,
                "healthy": scan.said["healthy"],
                "broken": scan.said["broken"],
                "moved": scan.moved,
                "words": [[scan.word(t), moved] for t, moved in zip(scan.answer, scan.moved_at)],
                "asked": [scan.word(t) for t in scan.prompt],
                "question_ends": scan.edge,
                "faint": scan.faint,
                "layers": layers,
                "ways": list(ways),
            }
        )
        found = {}
        reason = "done"
        for n in layers:
            for way in ways:
                if stop is not None and stop.is_set():
                    reason = "stopped"
                    break
                found[n, way] = row = scan.give_back(n, way)
                emit({"event": "place", "layer": n, "way": way, **row})
            if reason == "stopped":
                break
        seconds = round(time.perf_counter() - start, 3)
        emit({"event": "end", "reason": reason, "seconds": seconds, **_sum_up(found, layers)})


def _sum_up(found, layers):
    """Two places in words of layers, None where the rows do not show one.

    `whole_from`: from here on every word's healthy state brings the healthy answer back in full: no damage is done later.
    `too_late_from`: from here on healing the question's words brings back less than a tenth: what they carried has been read already.
    """

    def first(holds):
        good = None
        for n in reversed(layers):
            if not holds(n):
                break
            good = n
        return good

    whole = first(lambda n: found.get((n, "all"), {}).get("recovered", 0) > 0.999)
    late = first(lambda n: found.get((n, "question"), {}).get("recovered", 1) < 0.1)
    return {"whole_from": whole, "too_late_from": None if whole is None or late is None else max(whole, late)}


class Scan:
    """The healthy and the broken run over one text, with the state after every layer, and the runs in between."""

    def __init__(self, lab, messages, off, settings, words, stop):
        settings = _settings(settings)
        if type(words) is not int or not 1 <= words <= 64:
            raise PatchError("The number of words to measure is a whole number from 1 to 64.")
        self.inside = inside_of(lab)
        self.word = self.inside.word
        self.prompt, self.edge = _question(lab, messages, settings["thinking"])
        self.off = _changes(lab, off, settings["push"], self.prompt)
        self.answer = _say(lab, self.prompt, [], words, stop)
        self.said = {
            "healthy": lab.tokenizer.decode([t for t in self.answer if t not in lab.ends]),
            "broken": lab.tokenizer.decode(
                [t for t in _say(lab, self.prompt, self.off, words, stop) if t not in lab.ends]
            ),
        }
        if stop is not None and stop.is_set():
            return
        self.tokens = self.prompt + self.answer[:-1]
        self.healthy_states, self.broken_states = {}, {}
        parts = [f"L{n}.{part}" for n in range(1, self.inside.layers + 1) for part in ("attn.out", "mlp.out")]
        outs = [f"L{n}.out" for n in range(1, self.inside.layers + 1)]
        self.healthy = self.chances([], (outs + parts, _take(self.healthy_states)))
        self.broken = self.chances(self.off, (outs, _take(self.broken_states)))
        if not mx.isfinite(self.broken.sum()).item():
            raise PatchError(
                "The numbers inside the broken model grew too large to count with. Switch something back on."
            )
        self.moved = self.far(self.broken)
        self.moved_at = (mx.abs(self.broken - self.healthy).sum(axis=-1) / 2).tolist()
        if sum(self.moved_at) < CHANGES_NOTHING:
            raise PatchError(
                f"What is switched off moves at most {max(self.moved_at):.1%} of the chances of a word here: no damage to find. "
                "Ask something that it breaks, or switch off more."
            )

    @property
    def faint(self):
        total = sum(self.moved_at)
        if total >= FAINT:
            return None
        return f"This damage is small: it moves {total:.2f} of one word's chances in all. Trust only rows of 100%, the others jump about."

    def chances(self, *pairs):
        """The chances of the next word at every place of the answer. The runs that are compared all have this one shape."""
        off, *listeners = pairs
        end = self.inside.forward(self.tokens, *off, *listeners)
        scores = self.inside.readout.scores(end[None, -len(self.answer) :])[0]
        chances = mx.softmax(scores.astype(mx.float32), axis=-1, precise=True)
        mx.eval(chances, [value for _, listener in listeners for value in getattr(listener, "store", {}).values()])
        return chances

    def far(self, chances):
        """The share of the chances that sits on other words than in the healthy model, 0 to 1: the mean over the answer."""
        return (mx.abs(chances - self.healthy).sum(axis=-1) / 2).mean().item()

    def give_back(self, n, way):
        """The broken model with healthy states at layer `n`. The layers before that place are not computed again: their
        result is known, and MLX computes only what is asked for."""
        point = f"L{n}.{way}.out" if way in ("attn", "mlp") else f"L{n}.out"
        pairs = []
        if way in ("attn", "mlp"):
            if n > 1:
                pairs.append(_known(f"L{n - 1}.out", self.broken_states))
        else:
            pairs.append(_known(point, self.broken_states))
        chosen = [True] * len(self.tokens)
        if way == "question":
            chosen = [i < self.edge for i in range(len(self.tokens))]
        elif way == "answer":
            chosen = [i >= self.edge for i in range(len(self.tokens))]
        elif type(way) is int:
            chosen = [i == way for i in range(len(self.tokens))]
        mask = mx.array(chosen)[None, :, None]
        given = self.healthy_states[point]
        pairs.append((point, lambda name, value, about: mx.where(mask, given, value)))
        chances = self.chances(self.off, *pairs)
        right = (mx.argmax(chances, axis=-1) == mx.array(self.answer)).sum().item()
        return {"recovered": 1 - self.far(chances) / self.moved, "right": right, "of": len(self.answer)}


def heal(lab, messages, off, settings, emit, stop, layer, way="all"):
    """A free answer of the broken model while a healthy one reads along and gives its states at one place, word after word."""
    with lab.lock:
        settings = _settings(settings)
        layers = _layers(lab, layer if isinstance(layer, list) else [layer])
        (way,) = _ways([way])
        prompt, edge = _question(lab, messages, settings["thinking"])
        points = [f"L{n}.{way}.out" if way in ("attn", "mlp") else f"L{n}.out" for n in layers]
        places = [
            i if way in ("all", "attn", "mlp") or (i < edge) == (way == "question") else None
            for i in range(len(prompt))
        ]
        giver = Reader(lab, [])
        states = giver.keep(points, prompt, stop)
        pairs = _changes(lab, off, settings["push"], prompt)
        _tell(
            lab,
            Graft(lab, giver, states, prompt, pairs, points, places, way != "question"),
            settings["max_tokens"],
            emit,
            stop,
        )


# --- transplant a thought


def transplant(
    lab, giver, taker, settings, emit, stop, layers=None, take="end", words=12, share=1.0, follow=None, off=()
):
    """Answer the question `taker` with the inner state of the question `giver` at one layer, for each layer in turn.

    `take` says which words: "end" (from the end mark of the question on, the same tokens in both), "all" (counted from the
    end), or `{"from": "Paris", "to": "Rome"}`. `share` mixes: 0.5 is half of each. With `follow` the giver reads
    along and gives its state at each new word too: the default, but not for a word.
    """
    with lab.lock:
        start = time.perf_counter()
        settings = _settings(settings)
        if type(words) is not int or not 1 <= words <= 512:
            raise PatchError("The number of words is a whole number from 1 to 512.")
        if isinstance(share, bool) or not isinstance(share, (int, float)) or not -10 <= share <= 10:
            raise PatchError("The share is a number from -10 to 10: 0 takes nothing, 1 takes all.")
        layers = _layers(lab, layers)
        follow = not isinstance(take, dict) if follow is None else bool(follow)
        a, edge_a = _question(lab, giver, settings["thinking"])
        b, edge_b = _question(lab, taker, settings["thinking"])
        places = _match(lab, a, edge_a, b, edge_b, take)
        points = [f"L{n}.out" for n in layers]
        pairs = _changes(lab, off, settings["push"], b)
        source = Reader(lab, _changes(lab, off, settings["push"], a))
        states = source.keep(points, a, stop)
        if states is None:
            emit({"event": "end", "reason": "stopped", "seconds": round(time.perf_counter() - start, 3)})
            return
        own = {"giver": _hear(lab, a, source.pairs, words, stop), "taker": _hear(lab, b, pairs, words, stop)}
        pieces = [
            [lab.tokenizer.decode([a[i]]), lab.tokenizer.decode([b[j]])] for j, i in enumerate(places) if i is not None
        ]
        emit(
            {
                "event": "start",
                "giver": own["giver"].text,
                "taker": own["taker"].text,
                "between": own["giver"].far(own["taker"], own["giver"].parts(own["taker"])),
                "follow": follow,
                "places": pieces,
                "layers": layers,
            }
        )
        reason = "done"
        for n, point in zip(layers, points):
            graft = Graft(lab, source, states, b, pairs, [point], places, follow, share)
            heard = Heard(lab, graft.words(words, stop))
            if stop is not None and stop.is_set():
                reason = "stopped"
                break
            says = next((side for side in ("taker", "giver") if heard.said == own[side].said), "other")
            at = min(own["giver"].parts(own["taker"]), heard.parts(own["giver"]), heard.parts(own["taker"]))
            emit(
                {
                    "event": "place",
                    "layer": n,
                    "text": heard.text,
                    "says": says,
                    "at": at,
                    "like_giver": 1 - heard.far(own["giver"], at),
                    "like_taker": 1 - heard.far(own["taker"], at),
                }
            )
        emit({"event": "end", "reason": reason, "seconds": round(time.perf_counter() - start, 3)})


def _match(lab, a, edge_a, b, edge_b, take):
    """For every token of the taker: the giver's token whose state it gets, or None.

    Counted from the end, always: what a name or a question means is gathered at its last token, and the frame after the question is the
    same in both.
    """
    if take == "end":
        from_a, to_b = range(edge_a, len(a)), range(edge_b, len(b))
    elif take == "all":
        from_a, to_b = range(len(a)), range(len(b))
    elif isinstance(take, dict) and set(take) == {"from", "to"}:
        from_a, to_b = _places_of(lab, a, edge_a, take["from"]), _places_of(lab, b, edge_b, take["to"])
    else:
        raise PatchError('What is taken is "end", "all", or a word of each question: {"from": ..., "to": ...}.')
    places = [None] * len(b)
    for i, j in zip(reversed(from_a), reversed(to_b)):
        places[j] = i
    return places


def _places_of(lab, ids, edge, word):
    """The tokens of the last place in the question where `word` stands."""
    if not isinstance(word, str) or not word.strip():
        raise PatchError("Name a word of each question.")
    word = word.strip()
    ends = [len(lab.tokenizer.decode(ids[: i + 1])) for i in range(edge)]
    text = lab.tokenizer.decode(ids[:edge])
    begin = text.rfind(word)
    if begin < 0:
        raise PatchError(f'"{word}" does not stand in the question.')
    first = next(i for i, end in enumerate(ends) if end > begin)
    last = next(i for i, end in enumerate(ends) if end >= begin + len(word))
    return range(first, last + 1)


# --- one run that takes, one that gives


class Reader:
    """The model with its changes, reading a text and then one word after the other, with a cache of its own."""

    def __init__(self, lab, pairs):
        self.lab = lab
        self.pairs = pairs
        self.cache = lab.language_model.make_cache()
        self.places = (None, None)
        self.length = 0  # tokens read before the block that is being read

    def branch(self):
        """Another reading that goes on from here by itself."""
        other = copy.copy(self)
        other.cache = copy.deepcopy(self.cache)
        return other

    def read(self, ids, stop=None, pairs=()):
        """The scores of the next word; None when the person stopped. A prompt is read in the blocks of a run."""
        model, out = self.lab.language_model, None
        model._position_ids, model._rope_deltas = self.places
        with self.lab.points.listening(*self.pairs, *pairs):
            begin = 0
            for end in Words(ids).cuts if self.length == 0 else [len(ids)]:
                if stop is not None and stop.is_set():
                    return None
                out = model(mx.array([ids[begin:end]]), cache=self.cache, logits_to_keep=1).logits
                stores = [v for _, listener in pairs for v in getattr(listener, "store", {}).values()]
                mx.eval(out, [c.state for c in self.cache], stores)
                self.length += end - begin
                begin = end
        self.places = model._position_ids, model._rope_deltas
        return out[0, -1].astype(mx.float32)

    def keep(self, points, ids, stop=None):
        """Read, and return the values at the points for the tokens read."""
        states = {}
        return states if self.read(ids, stop, [(points, _take(states))]) is not None else None


class Graft:
    """A taker that reads its prompt with a giver's states at some places, and then speaks."""

    def __init__(self, lab, giver, states, prompt, pairs, points, places, follow, share=1.0):
        self.lab, self.states, self.prompt = lab, states, prompt
        self.giver = giver.branch() if follow else None
        self.taker = Reader(lab, pairs)
        self.points, self.places, self.share = points, places, share

    def words(self, count, stop):
        """Pairs of a token and the chances that it was the likeliest of. The last one can be a token that ends the answer."""
        ids, places, states = self.prompt, self.places, self.states
        for _ in range(count):
            scores = self.taker.read(ids, stop, [(self.points, self._put(places, states))])
            if scores is None:
                return
            chances = mx.softmax(scores)
            if not mx.isfinite(chances.sum()).item():
                raise PatchError("The numbers inside the model grew too large to count with, so it cannot say a word.")
            token = mx.argmax(scores).item()
            yield token, chances
            if token in self.lab.ends:
                return
            ids, places, states = [token], [None], self.states
            if self.giver is not None:
                states = self.giver.keep(self.points, ids, stop)
                if states is None:
                    return
                places = [0]

    def _put(self, places, states):
        begin = self.taker.length

        def listener(name, value, about):
            here = self.taker.length - begin
            row = places[here : here + value.shape[1]]
            mask = mx.array([p is not None for p in row])[None, :, None]
            given = states[name][:, mx.array([p or 0 for p in row])]
            if self.share != 1:
                mine = value.astype(mx.float32)
                given = (mine + (given.astype(mx.float32) - mine) * self.share).astype(value.dtype)
            return mx.where(mask, given, value)

        return listener


def _take(store):
    """A listener that keeps what it sees in `store`, block after block."""

    def listener(name, value, about):
        store[name] = value if name not in store else mx.concatenate([store[name], value], axis=1)

    listener.store = store
    return listener


def _known(point, states):
    return point, lambda name, value, about: states[point]


# --- the talk around it


def _question(lab, messages, thinking):
    """The prompt, and where the question ends: from there on stand the end mark and the frame of the answer."""
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    prompt = _prompt(lab, messages, thinking)
    if len(prompt) > LONGEST:
        raise PatchError(
            f"This talk has {len(prompt)} tokens. At most {LONGEST} can be held at every layer: ask in a new talk."
        )
    marks = [i for i, t in enumerate(prompt) if t == lab.tokenizer.eos_token_id]
    if marks:
        return prompt, marks[-1]
    asked = lab.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return prompt, min(len(lab.tokenizer.encode(asked, add_special_tokens=False)), len(prompt) - 1)


def _changes(lab, off, push, prompt):
    """The switches and pushes for one run, with a clock that knows where the prompt ends."""
    clock = Clock(lab, prompt)
    return clock.pairs(Switches(off, lab.points, clock).pairs + pushes(lab, push, clock))


def _layers(lab, layers):
    count = len(lab.points.parts)
    if layers is None:
        return list(range(1, count + 1))
    if not isinstance(layers, list) or not layers or any(type(n) is not int or not 1 <= n <= count for n in layers):
        raise PatchError(f"The layers are a list of numbers from 1 to {count}.")
    return sorted(set(layers))


def _ways(ways, words=0):
    known = [w for w in ways if w in WAYS or type(w) is int and 0 <= w < words]
    if len(known) < len(ways) or not ways:
        raise PatchError(f"What is given back is one of {', '.join(WAYS)}, or the number of a word.")
    return tuple(ways)


def _say(lab, prompt, pairs, count, stop):
    """The first tokens of an answer, always the likeliest word. An end counts as one."""
    reading, ids, said = Reader(lab, pairs), prompt, []
    while len(said) < count:
        scores = reading.read(ids, stop)
        if scores is None:
            break
        said.append(mx.argmax(scores).item())
        if said[-1] in lab.ends:
            break
        ids = said[-1:]
    return said


def _hear(lab, prompt, pairs, count, stop):
    """An answer without any transplant."""
    return Heard(lab, Graft(lab, None, {}, prompt, pairs, [], [None] * len(prompt), False).words(count, stop))


class Heard:
    """An answer, and the chances that each of its words was taken from."""

    def __init__(self, lab, words):
        heard = list(words)
        self.said = [token for token, _ in heard]
        self.chances = [chances for _, chances in heard]
        self.text = lab.tokenizer.decode([t for t in self.said if t not in lab.ends])

    def parts(self, other):
        """The first place where the two say different words; the last place if there is none."""
        both = min(len(self.said), len(other.said))
        return next((i for i in range(both) if self.said[i] != other.said[i]), max(both - 1, 0))

    def far(self, other, at):
        if at >= min(len(self.chances), len(other.chances)):  # a person stopped before the first word
            return 1.0
        return (mx.abs(self.chances[at] - other.chances[at]).sum() / 2).item()


def _tell(lab, graft, count, emit, stop):
    """The events of a run."""
    start = time.perf_counter()
    emit({"event": "start", "prompt_tokens": len(graft.prompt), "ids": graft.prompt})
    text, said, reason = Text(lab.tokenizer), 0, "length"
    for token, chances in graft.words(count, stop):
        if token in lab.ends:
            reason = "stop"
            break
        emit({"event": "token", "i": said, "id": token, "text": text.add(token), "p": chances[token].item()})
        said += 1
    if stop is not None and stop.is_set():
        reason = "stopped"
    emit({"event": "end", "reason": reason, "seconds": round(time.perf_counter() - start, 3), "tokens": said})
