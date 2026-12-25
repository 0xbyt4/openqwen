"""What was already read and said, kept so that a long talk does not get slow.

Reading is cut into blocks in a way that only the words decide. So a prompt that begins like an earlier one is cut in the same
places, and going on from a kept state gives the same bits as reading all of it again. Three things are kept:

- **States**: the model's caches at a cut. One before the newest question and one after it. A state belongs to the words up to
  there and to everything that was changed in the model. A state cannot be taken back to an earlier word, because linear attention only
  carries a running sum. So the last answer is read again, as the chat template writes it, and not taken from its making.
- **Rooms**: what entered a few layers while the normal model read. A changed model whose first change is in layer 20 does in layers 1 to
  19 what the normal one did. It takes their caches from there and begins at the nearest room below its change.
- **Answers** that ran to their end. The same words, the same changes and the same luck give the same answer.

What is changed in the model is known by what was asked for: the addresses, and all settings but those in FREE. A new setting is part
of it without a line here. A listener can say two things about itself: `keeps = False` (what is computed with it is of no use to a later
run), and `starts = place` (before that place in the text it does nothing, so up to there the state is the normal model's).
"""

import json
from collections import OrderedDict
from contextlib import contextmanager

import mlx.core as mx
import numpy as np
from mlx_vlm.models.qwen4_exp.language import Qwen4ExpBatchInvariantForward

BLOCK = 512  # the most tokens that are read at once, between two looks at `stop`
SHORT = 64  # a turn that begins sooner than this after a cut makes no cut: small blocks read slowly
LIMIT = 1_000_000_000  # bytes for all that is kept. A load counts 1.5 GB for work: this, and two answers on their way
FREE = (
    "max_tokens",
    "temperature",
    "seed",
    "thinking",
    "calls",
)  # three choose words, one is seen in the prompt's words, one only reads
EVENT = 1500  # about the bytes of one event of an answer
NORMAL = "normal"
ONCE = "once"  # a run of which nothing is kept, but that can begin where the normal model was


class Words:
    """The tokens of a prompt, and where they are cut."""

    def __init__(self, ids):
        self.ids = ids
        self.packed = np.array(ids, np.int32).tobytes()
        self.cuts = []  # the ends of the blocks. A cut depends on the words up to it and the one after it, never on later ones
        begin, turns = 0, [0]
        for i in range(1, len(ids)):
            turn = ids[i] == ids[0]  # the mark that opens a turn
            if turn:
                turns.append(i)
            if i - begin == BLOCK or (turn and i - begin >= SHORT):
                self.cuts.append(i)
                begin = i
        before = [end for end in self.cuts if len(turns) > 1 and end <= turns[-2]]
        self.moments = {
            *self.cuts[-1:],
            *before[-1:],
        }  # worth keeping: the last cut, and the last one before the newest question
        self.cuts.append(len(ids))

    def upto(self, end):
        return self.packed[: 4 * end]


class State:
    """The caches of a model after some words. Restoring gives new caches; the kept arrays are never written to."""

    def __init__(self, caches, places, rooms):
        self.layers = [[mx.contiguous(v) if isinstance(v, mx.array) else v for v in c.state] for c in caches]
        self.places = places
        self.rooms = rooms  # for each block from the first word on: {layer: what entered it}. Or None
        mx.eval(self.layers, places)

    def restore(self, model, count=None):
        """New caches for the first `count` layers, or for all."""
        caches = model.make_cache()[:count]
        for cache, values in zip(caches, self.layers):
            cache.state = list(values)
        return caches

    def arrays(self):
        yield from (v for layer in self.layers for v in layer if isinstance(v, mx.array))
        yield from (v for v in self.places if v is not None)
        yield from (v for block in self.rooms or () for v in block.values())


class Said:
    """An answer of the normal model that ran to its end, and what is needed to know the chances at each word again."""

    def __init__(self, events, reason, end, first, hidden):
        self.events = events
        self.reason = reason
        self.end = end  # the word that was drawn last: the one that ends an answer is in no event
        self.first = first  # the scores of the first word
        self.hidden = (
            hidden  # for each word after it, the state before the model's last step: far smaller than the scores
        )

    def scores(self, model, place):
        return self.first if place == 0 else scores_after(model, self.hidden[place - 1])

    def arrays(self):
        return [self.first, *self.hidden]


class Talk:
    """All that is kept for one loaded model, within `limit` bytes. What was not used for the longest time goes first."""

    def __init__(self, language_model, points, limit=LIMIT):
        self.model = language_model
        self.points = points
        self.limit = limit
        self.items = OrderedDict()
        count = len(points.parts)
        self.rooms = sorted({count * i // 5 + 1 for i in range(1, 5)} - {1})  # four layers, evenly spread

    def key(self, off, rest, pairs):
        """What the state of a run depends on besides its words: `rest` is every setting that is not in FREE and not at its default.

        None: keep nothing and use nothing. Then somebody listens from outside, or a setting cannot be written down.
        """
        if self.points.listeners:
            return None
        try:
            key = (tuple(off), json.dumps(rest, sort_keys=True)) if off or rest else NORMAL
        except TypeError:
            return None
        return key if all(getattr(listener, "keeps", True) for _, listener in pairs) else ONCE

    def get(self, *name):
        if name in self.items:
            self.items.move_to_end(name)
        return self.items.get(name)

    def put(self, item, *name):
        self.items[name] = item
        self.items.move_to_end(name)
        while self.bytes() > self.limit:
            self.items.popitem(last=False)

    def once(self, name, make):
        """An array that is worked out the first time and kept."""
        found = self.get(*name)
        if found is None:
            found = make()
            mx.eval(found)
            self.put(found, *name)
        return found

    def bytes(self):
        arrays, events = {}, 0
        for item in self.items.values():
            if isinstance(item, mx.array):
                arrays[id(item)] = item.nbytes
                continue
            if isinstance(item, list):  # a whole job: only its events
                events += len(item)
                continue
            events += len(item.events) if isinstance(item, Said) else 0
            arrays.update((id(a), a.nbytes) for a in item.arrays())  # states share rooms: each array counts once
        return sum(arrays.values()) + events * EVENT

    def clear(self):
        """Forget all. Whoever changes the model's weights by hand calls this."""
        self.items.clear()

    def newest(self, key, words, last=None):
        """The longest kept beginning of the words, up to `last`: `(place, state)`, or `(0, None)`."""
        for end in reversed(words.cuts[:-1]):
            if last is None or end <= last:
                state = self.get("state", key, words.upto(end))
                if state is not None:
                    return end, state
        return 0, None


class Reading:
    """The way of one model through one prompt: from the best kept state to the last word."""

    def __init__(self, talk, key, words, pairs, watching=()):
        """`watching`: listeners that only read, and only the last block, where every layer is computed."""
        self.talk, self.key, self.words, self.pairs, self.watching = talk, key, words, pairs, watching
        self.model = talk.model
        self.caches, self.places = self.model.make_cache(), (None, None)
        self.kept = 0  # so many words need no reading
        self.rooms = [] if key == NORMAL else None
        self.shared = None  # a normal state that goes further, for the layers below the first change
        self.from_layer = 1
        count = len(talk.points.parts)
        layers = [
            int(name[1:].split(".")[0]) if name.startswith("L") else count + 1
            for names, _ in pairs
            for name in ([names] if isinstance(names, str) else names)
        ]
        change = min(layers, default=1)
        # Up to this place the caches are the normal model's: nothing is changed, or not yet, or only after the last layer.
        self.normal_until = 0
        if key == NORMAL or (pairs and change > count):
            self.normal_until = len(words.ids)
        elif pairs:
            self.normal_until = min(getattr(listener, "starts", 0) for _, listener in pairs)
        if key is None:
            return
        own, normal = talk.newest(key, words), talk.newest(NORMAL, words, self.normal_until)
        self.kept, state = own if own[0] >= normal[0] else normal
        if state is not None:
            self.caches, self.places = state.restore(self.model), state.places
            self.rooms = state.rooms if key == NORMAL else None
        if key == NORMAL:
            return
        end, state = talk.newest(NORMAL, words)
        if end > self.kept and state.rooms:
            below = [n for n in state.rooms[-1] if n <= change]
            if below:
                self.shared, self.from_layer = (end, state), max(below)

    def blocks(self):
        """`(begin, end)` of every block that is still to read, each to be given to `read` before the next is asked for."""
        begin = self.kept
        for end in self.words.cuts:
            if end <= begin:
                continue
            yield begin, end
            key = NORMAL if self.key and end <= self.normal_until else self.key
            if key not in (None, ONCE) and end in self.words.moments:
                name = "state", key, self.words.upto(end)
                if self.talk.get(*name) is None:
                    self.talk.put(State(self.caches, self.places, self.rooms), *name)
            begin = end

    def read(self, begin, end):
        """Read one block. Gives the scores after it if it is the last one."""
        model, last = self.model, end == len(self.words.ids)
        lower = self.from_layer - 1 if self.shared and end <= self.shared[0] else 0
        model._position_ids, model._rope_deltas = self.places
        for cache in self.caches[
            :lower
        ]:  # they are not filled, but the model reads its place in the text from one of them
            if hasattr(cache, "offset"):
                cache.offset = begin
        watching = self.watching if last and not lower else ()
        with self._rooms(begin, lower) as seen, self.talk.points.listening(*self.pairs, *watching):
            rest = {"logits_to_keep": 1} if last else {"skip_logits": True}
            out = model(mx.array([self.words.ids[begin:end]]), cache=self.caches, **rest).logits
            # Also the caches of layers whose work was thrown away: else their unfinished sums pile up.
            mx.eval([] if out is None else out, [c.state for c in self.caches[lower:]], seen)
        self.places = model._position_ids, model._rope_deltas
        if seen:
            self._leave(seen)
        if lower and end == self.shared[0]:
            self.caches[:lower] = self.shared[1].restore(model, lower)
        return out

    @contextmanager
    def _rooms(self, begin, lower):
        """The normal model leaves its rooms: what enters a few of its layers. A changed one that shares starts in a room and skips the layers
        below it."""
        seen, listeners = {}, []
        if lower:
            room = self.shared[1].rooms[[0, *self.words.cuts].index(begin)][self.from_layer]
            listeners = [
                (f"L{self.from_layer}.in", lambda name, value, about: room),
                ([f"L{n}.in" for n in range(1, lower + 1)], lambda name, value, about: None),
            ]
        elif self.rooms is not None:

            def leave(name, value, about):
                seen[int(name[1:].split(".")[0])] = value

            layers = self.rooms[-1] if self.rooms else self.talk.rooms
            listeners = [([f"L{n}.in" for n in layers], leave)]
        self.talk.points.skipped = lower
        try:
            with self.talk.points.listening(*listeners):
                yield seen
        finally:
            self.talk.points.skipped = 0

    def _leave(self, seen):
        """Rooms grow with the talk. They get a third of the limit; then the lowest goes, which saves the least."""
        rooms = [*self.rooms, seen]
        while rooms[0] and sum(a.nbytes for block in rooms for a in block.values()) > self.talk.limit / 3:
            lowest = min(rooms[0])
            rooms = [{n: a for n, a in block.items() if n != lowest} for block in rooms]
        self.rooms = rooms if rooms[0] else None


def scores_after(model, hidden):
    """The scores of the next word, from the `hidden_states` that the model gives while it reads one word: its own last step."""
    tied = model.args.tie_word_embeddings
    head = model.model.embed_tokens if tied else model.lm_head
    if not hasattr(model.model, "hyper_connection_mixer"):
        return (head.as_linear if tied else head)(hidden)[0, -1]
    if not model._supports_batch_invariant_decode():
        return (head.as_linear if tied else head)(model.model.hyper_connection_mixer(hidden))[0, -1]
    way = Qwen4ExpBatchInvariantForward()
    hidden = way._hyper_connection(model.model.hyper_connection_mixer, hidden)
    return (way._embedding_as_linear if tied else way._linear)(head, hidden)[0, -1]
