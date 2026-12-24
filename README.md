# openqwen

See inside an open language model while you talk to it. Load a model, look at its layers in order, switch off a layer, a
norm, an attention head, an expert or a single neuron, and compare what it says with what it says when nothing is off.

The model's files are never changed: a switch acts in memory, on the run that uses it.

## Start

```sh
python -m openqwen --models FOLDER     # the folder that holds your model folders; then the page opens by itself
python -m openqwen --stand-in          # no model: a small program plays one, to try the page
```

It needs Python 3.12 or later with `mlx-vlm` and `transformers`, on a Mac with Apple silicon. The server listens on 127.0.0.1 only. Talks,
recipes and oddities are kept in `~/.openqwen` (`--data`). `--cpu` leaves the graphics part alone.

## Tests

```sh
python -m unittest
node --test 'tests/web/*.test.mjs'
```

The project is new. [docs/DESIGN.md](docs/DESIGN.md) says what it does and how the parts fit.
