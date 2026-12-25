"""One loaded model as the reading part needs it, and texts cut into the tokens that it reads."""

from dataclasses import dataclass, field

import mlx.core as mx

from openqwen.readout import Readout

LONGEST = 1024  # tokens read at once: more would need more memory than a look is worth


class ReadError(ValueError):
    """A look that cannot be made. The text is a sentence for the person."""


TOO_LARGE = "The numbers inside the changed model grew too large to count with, so there is nothing to read. Switch something back on."


@dataclass
class Inside:
    """`changes(off)` gives the listeners that switch parts off, as pairs for `Points.listening`."""

    model: object  # mlx-vlm's LanguageModel
    points: object
    tokenizer: object
    changes: object = lambda off: ()
    kept: dict = field(default_factory=dict)  # what was measured once and stays true for this model

    def __post_init__(self):
        self.readout = Readout(self.model)
        self.layers = len(self.model.model.layers)

    def word(self, token):
        return self.tokenizer.decode([int(token)])

    def encode(self, text):
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def forward(self, tokens, *listeners, off=(), logits=False, fine=False):
        """One pass over the tokens, no cache: the scores after each token, or without `logits` the hidden state at the end.

        Nothing is evaluated here. What a listener evaluates costs the layers up to its point and no more.

        The changes are made first, so the listeners read the changed model. `fine` carries the state in float32 instead of the
        model's 16 bits: what one neuron does is often smaller than the rounding of 16 bits, and would drown in it.
        """
        model = self.model
        places = (
            model._position_ids,
            model._rope_deltas,
        )  # the model remembers these from a talk; a look must not disturb it
        model._position_ids = model._rope_deltas = None
        try:
            end = []  # the hidden state in the form that the output layer reads, one stream in every model
            keep = ("final", lambda name, value, about: end.append(value))
            with self.points.listening(*self.changes(off), *listeners, keep):
                row = mx.array([[int(t) for t in tokens]])
                start = model.model.embed_tokens(row).astype(mx.float32) if fine else None
                out = model(row, inputs_embeds=start, skip_logits=not logits)
                return (out.logits if logits else end[0])[0]
        finally:
            model._position_ids, model._rope_deltas = places

    def kept_or(self, name, make):
        if name not in self.kept:
            self.kept[name] = make()
        return self.kept[name]


WORD, MARK, FRAME = "word", "mark", "frame"


@dataclass
class Text:
    """Tokens, and for each one what it is: a word, a mark (no letter and no digit) or part of the frame around the text."""

    tokens: list
    kinds: list
    cut: int = 0  # tokens left out at the end

    def places(self, kind=WORD):
        return [i for i, k in enumerate(self.kinds) if k == kind]


def as_message(inside, text):
    """A text as a person's message. The frame before it takes the place of the first token, where many neurons fire on anything."""
    special = getattr(inside.tokenizer, "all_special_tokens", None) or []
    if "<|im_start|>" in special:
        before, after = "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n"
    else:
        before, after = "\n", "\n"
    before, body, after = inside.encode(before), inside.encode(text), inside.encode(after)
    room = LONGEST - len(before) - len(after)
    cut = max(0, len(body) - room)
    body = body[:room]
    kinds = [FRAME] * len(before) + [kind_of(inside.word(t)) for t in body] + [FRAME] * len(after)
    return Text(before + body + after, kinds, cut)


def as_tokens(inside, tokens):
    """Tokens that are there already, such as a talk so far. The first one and the model's own signs count as frame."""
    special = set(getattr(inside.tokenizer, "all_special_ids", None) or [])
    tokens = [int(t) for t in tokens]
    cut = max(0, len(tokens) - LONGEST)
    tokens = tokens[:LONGEST]
    kinds = [FRAME if i == 0 or t in special else kind_of(inside.word(t)) for i, t in enumerate(tokens)]
    return Text(tokens, kinds, cut)


def kind_of(word):
    return WORD if any(c.isalnum() for c in word) else MARK


def inside_of(lab):
    """The reading side of a loaded model, made once for each `Lab`."""
    if isinstance(lab, Inside):
        return lab
    if getattr(lab, "_inside", None) is None:
        lab._inside = Inside(lab.language_model, lab.points, lab.tokenizer, lab.listeners)
    return lab._inside
