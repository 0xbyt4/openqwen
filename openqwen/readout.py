"""From a hidden state to words: the last steps of the model, used on any layer's state."""

import mlx.core as mx


class Readout:
    """The model's own way from the state after the last layer to the scores of the next word.

    A model with one stream ends in a norm and the output layer. Qwen4 carries four streams side by side; its last step
    is a mixer that norms each stream, weighs it entry by entry and takes the mean. Both are the model's own modules here,
    so on the last layer's state the result is the model's own.
    """

    def __init__(self, language_model):
        self.model = language_model.model
        args = language_model.args
        self.hidden = args.hidden_size
        self.vocab = args.vocab_size
        self.streams = getattr(args, "hc_count", 1)
        self.head = (
            self.model.embed_tokens
            if args.tie_word_embeddings
            else language_model.lm_head
        )
        self.tied = args.tie_word_embeddings

    def settle(self, state):
        """The state after a layer, brought to the form that the output layer reads."""
        if self.streams > 1:
            return self.model.hyper_connection_mixer(state)
        return self.model.norm(state)

    def scores(self, settled):
        """The score of every word of the vocabulary."""
        return self.head.as_linear(settled) if self.tied else self.head(settled)

    def logits(self, state):
        return self.scores(self.settle(state))

    def word_rows(self, ids):
        """The output layer's rows of some words, in float32."""
        ids = mx.array(ids)
        head = self.head
        if "scales" in head:
            rows = mx.dequantize(
                head["weight"][ids],
                head["scales"][ids].astype(mx.float32),
                head["biases"][ids].astype(mx.float32) if head.get("biases") is not None else None,
                group_size=head.group_size,
                bits=head.bits,
                mode=getattr(head, "mode", "affine"),
            )
        else:
            rows = head["weight"][ids]
        return rows.astype(mx.float32)

    def mean_row(self):
        """The mean of all rows: what every word gets alike, and so what changes no choice."""
        if not hasattr(self, "_mean_row"):
            total = mx.zeros((self.hidden,))
            for start in range(0, self.vocab, 16384):
                stop = min(start + 16384, self.vocab)
                total = total + self.word_rows(list(range(start, stop))).sum(axis=0)
                mx.eval(total)
            self._mean_row = total / self.vocab
        return self._mean_row

    def pull(self, states):
        """How much an addition to each stream counts at the end, entry by entry: `(T, streams, hidden)` for T states.

        The last step is not linear. This is its slope when the norm's scale and the mixer's weights are held at the values
        that they have for each state.
        """
        states = states.astype(mx.float32).reshape(-1, self.streams, self.hidden)
        square = mx.mean(mx.square(states), axis=-1, keepdims=True)
        if self.streams == 1:
            norm = self.model.norm
            return norm.weight.astype(mx.float32) * mx.rsqrt(square + norm.eps)
        mixer = self.model.hyper_connection_mixer
        gain = (1.0 + mixer.hc_norm.weight.astype(mx.float32)).reshape(self.streams, self.hidden)
        gain = gain * mx.rsqrt(square + mixer.hc_norm.eps)
        low = mixer.input_mix_weight_down((states * gain).flatten(1)) / self.streams
        weights = mx.sigmoid(mixer.input_mix_weight_up(low * mx.sigmoid(low)))
        return gain * weights.reshape(gain.shape) / self.streams
