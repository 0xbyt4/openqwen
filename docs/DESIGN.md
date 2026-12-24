# Design

One program on one Mac, for one person: a Python core on MLX, a small server on the loopback address, and a page of plain
web files. The talk is on the left, the inside of the model on the right.

## What a person can do

1. **Load** a model folder from disk and see its layers in order, each with its parts.
2. **Switch off** any part. The talk goes on with the changed model. Nothing on disk changes.
3. **Compare**: the same question to the normal and to the changed model, side by side, with the place where the two part.
4. **Look**: for any word of an answer, what the model would have said after each layer.
5. **Find neurons**: by address, by a text that makes them fire, by the difference between two texts, or by the words
   that they push towards. Then switch them off and see what changes.
6. **Keep** a set of switches under a name (a recipe) and load it again.

## Addresses

Layers count from 1 on the page and in addresses, experts, heads and neurons from 0.

| Address | Part |
|---|---|
| `L12` | the whole layer: what comes in goes out unchanged |
| `L12.attn` | its attention, linear or full: adds nothing |
| `L12.attn.H3` | one head |
| `L12.mlp` | its feed-forward part, dense or experts: adds nothing |
| `L12.E37` | one expert: it adds nothing. The router does not know, so it can still choose it |
| `L12.E37.route` | the same expert, as a choice of the router: it cannot be chosen, the next best takes its place |
| `L12.E37.N401` | one neuron of an expert |
| `L12.S`, `L12.S.N44` | the shared expert, one neuron of it |
| `L12.N401` | one neuron of a dense feed-forward part |
| `L12.ple` | the n-gram part of a layer that has one |
| `L12.norm.<name>` | one norm: its input goes on without it. The name is its path in the model: `self_attn.q_norm` |
| `norm.<name>` | a norm after the last layer |

A neuron is one value between the activation function and `down_proj`. Ranges are allowed where a number stands:
`L10-14.attn`, `L1-40.E0-255.N3`. A range stays a range everywhere, it is never written out. An address that the loaded model does
not have is an error that names it.

**What an expert's switch means.** `L12.E37` alone means "adds nothing", because that is what off means for every other part, and
because it is the same as an expert whose weights are zero: only this one thing changes. The price is that its share of the
answer is missing whenever the router chooses it. `L12.E37.route` asks another question: how does the model do without this expert?
There the shares of the other experts change too. Both are worth having; at least one expert of a layer must stay for the router.

**More than off.** An address can have an ending. Alone it means off.

| Ending | Meaning |
|---|---|
| `L12.mlp*2`, `L12.attn*-1`, `L12.N401*10` | what the part adds, times a number: stronger, weaker, turned round. `*0` is off |
| `L12.N401=8` | the neuron holds this value on every word (neurons only) |

For a layer and a norm the number stretches the step from what comes in to what goes out. Factors on one part multiply. Off always wins.

A **recipe** is JSON: `{"version": 1, "model": {"type", "layers", "hidden"}, "name", "note", "off": ["L12.attn", ...], "push": [...]}`.
`push` may be missing.

A **push** is the difference between two texts, added to every word: `{"layer": 12, "from": "The weather is nice today.", "to": "Arr, the
pirate captain drinks rum!", "strength": 1.5}`. The model reads both texts; the mean hidden state after the layer for `to`, minus the one
for `from`, is added to what leaves that layer. Nothing is learned and nothing in the model changes.

## The one place where the inside is touched: points

`openqwen/points.py`. The forward pass is mlx-vlm's own. While somebody listens at a named point, the modules at that point (and no
others) are tapped: they ask `at(name, value, **about)`. Afterwards they are set back. With nobody listening not a line of ours runs.
A listener reads the value or returns another one. Switches are listeners that return zero (or
the input, for a norm or a layer); everything that looks is a listener that reads. No second way into the model.

| Point | Value |
|---|---|
| `L12.in`, `L12.out` | the hidden state before and after the layer, in the model's own form (Qwen4 has four streams) |
| `L12.attn.heads` | each head's output before the last projection |
| `L12.attn.out`, `L12.mlp.out`, `L12.ple.out` | what the part adds, before it is added |
| `L12.route` | the router's scores before the choice of experts |
| `L12.experts` | the neurons of the chosen experts, with `experts=` their numbers |
| `L12.shared`, `L12.neurons` | the neurons of the shared expert; of a dense part |
| `L12.norm.<name>`, `norm.<name>` | a norm's output, with `before=` its input |
| `final` | the hidden state before the output layer |

With no listener the logits are the ones of the untouched library model, bit for bit. That is the first test.

## The core, as the server sees it

```python
lab = load(folder)                         # Lab; raises LoadError with a sentence for the person
lab.anatomy()                              # the tree below
lab.check(off)                             # the addresses in their normal form, ranges kept; AddressError names a bad one
lab.run(messages, off, settings, emit, stop)   # one answer; emit gets the events below; stop is a threading.Event
lab.compare(messages, off, settings, emit, stop)   # the normal and the changed model, one word each in turn
lab.look(tokens, position, off)            # what each layer would have said at that place
lab.find(kind, ...)                        # neurons: kind "text", "difference", "words"
lab.neuron(address)                        # what is known of one neuron: the words that it pushes up and down
```

- `anatomy()`: `{"model": {"name", "type", "layers", "hidden", "vocab", "bytes"}, "layers": [{"n": 12, "attention":
  "linear" | "full", "heads", "mlp": "dense" | "experts", "neurons", "experts", "shared": bool, "ple": bool, "norms":
  [...]}], "norms": [...], "neurons_total"}`.
- `settings`: `{"max_tokens", "temperature", "seed", "thinking", "push"}`. Temperature 0 is the default, so that a difference
  comes from the switch and not from chance. Above 0 both sides of a comparison draw with the same luck.
- Events of a run: `{"event": "start", "prompt_tokens", "ids"}`, `{"event": "token", "i", "id", "text", "thinking": bool, "p",
  "top": [[text, p], ...]}` (the five likeliest), `{"event": "end", "reason": "stop" | "length" | "stopped", "seconds",
  "tokens"}`, `{"event": "error", "text"}`. The marks `<think>` and `</think>` are tokens with an empty text.
- Events of a comparison are the same with `"side"`. While both sides have said the same words, the changed side's tokens carry `"shift"`:
  the share of probability that the switches moved, from 0 to 1, so that one sees them work before a word differs. Then once
  `{"event": "parted", "i", "said": {"normal": [text, p in the normal model, p in the changed one], "changed": [...]}}`.
- What cannot run (a bad address, setting or push, a conversation that the chat template refuses) raises before the first event.
- `look`: `{"token", "layers": [{"n", "top": [[text, p], ...], "rank_of_token", "attn", "mlp"}]}`: `attn` and `mlp` say how much
  each part changed the hidden state there (a norm ratio).
- `find`: `{"neurons": [{"address", "value", "token", "where"}], "scanned", "note"}`, strongest first.

## HTTP

Loopback only, `Host` and `Origin` checked. JSON; a run is a server-sent event stream.

| Request | Answer |
|---|---|
| `GET /api/state` | nothing loaded, loading, ready or running; memory free and needed |
| `GET /api/models` | the model folders under the configured roots: `need` in bytes, `opens` (the core knows the type), `problem` (a sentence, or null) |
| `POST /api/load {folder}`, `POST /api/unload` | state |
| `GET /api/anatomy` | `anatomy()`; there from the first second of a load, read from `config.json` alone |
| `POST /api/run {messages, off, settings, compare}` | the events; with `compare` those of `lab.compare` |
| `POST /api/stop` | |
| `POST /api/look`, `POST /api/find`, `GET /api/neuron/{address}` | as above |
| `GET/PUT/DELETE /api/recipes[/{name}]`, `GET/PUT/DELETE /api/chats[/{id}]` | kept in the data folder |
| the same for `/api/oddities` and `/api/records` | a kept oddity (question, both answers, what was changed, the shape of the model); the best score of a dare |

The model lives in a process of its own, so that unload gives all its memory back. Before a load the server compares the need with what is
free and refuses with a sentence when it does not fit: another program can hold a big model.

One job at a time: a second one is refused with 409. Only a look at a neuron or at a word, which the page asks for by itself, lets the next
job wait for it. When the page goes away in the middle of an answer, the answer stops.

## Honest words

The page says what was measured, not what it means: "fired most on this word", not "this is the neuron for cats".
Where a number is an approximation (a word list of one neuron in a model with several streams), the page says so.
