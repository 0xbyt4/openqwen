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
| `L12.attn.in` | what goes into the attention |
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
- `look`: `{"token", "decided", "layers": [{"n", "top": [[text, p], ...], "rank_of_token", "p_of_token", "attn", "mlp"}]}`.
  `position` is the place of the said word in `tokens`; the state read is the one before it. `attn` and `mlp` say how much each
  part changed the hidden state there (a norm ratio). `decided` is the first layer from which the final favourite stays first.
- `find(kind, limit, off, ...)`: `{"neurons": [{"address", "value", "token", "where", ...}], "scanned", "left_out", "note"}`, best
  first. Kinds: `text` (`text`, or `tokens`; `at`: only these places), `difference` (`text`, `other`), `words` (`words`), `like`
  (`address`: neurons that write the same or the opposite), `single` (`layer`, `experts`: neurons that push hardest to one word).
- `neuron(address)`: `{"address", "up", "down", "fired": [{"value", "around"}], "above_zero", "ran", "usual", "trust", "note"}`.

More that reads, as functions that take the `Lab` (hold `lab.lock`):

| Call | Answer |
|---|---|
| `lens.decisions(lab, tokens, start, off)` | for every word: the layer where the model made up its mind, and the first that saw the word coming |
| `neurons.trace(lab, address, text or tokens, off)` | one neuron's value on every token, to colour a text |
| `neurons.weigh(lab, address, text or tokens, off)` | what switching it off changes, against others of the same strength |
| `neurons.trust(lab)` | layer by layer, how far words read from the weights can be believed |
| `lab.gaze(tokens, position, off, push, start, layer, head, texts)` | for each token before `position`: `looked` and `fetched`; `check`, `left_out`, and for a layer its `heads`. One reading serves every word from `start` on |
| `lab.mattered(tokens, position, ..., places)` | `p`, and for each hidden word `{"place", "p", "moved", "lot"}`; `without`: the head or the attention gone |
| `lab.habits()` | the heads that do the same on every text: `{"heads": [{"layer", "head", "habit", "share", "low", "high", "even"}], "asked"}` |
| `neurons.callers(lab, {name: text, ...})` | the experts that one text calls and the others do not |

## What the reading means

**After this layer** (the lens). The state after the layer goes straight through the model's own last steps. With one stream these are
the last norm and the output layer. Qwen4 has four streams, and no single one is "the" state: its last step is a mixer that
norms each stream, weighs it entry by entry and takes the mean. The lens uses that mixer for every layer. At the last layer the
result is the model's own, bit for bit. Before that it is a question that the model never asks itself: the mixer was trained
for the last layer only, so early layers can look like nonsense and still carry what later layers use.

A chance in the lens can differ from the one shown in the talk. The model computes in 16 bits, where scores near 20 go in steps of
0.125, and it rounds differently when it reads a text at once and word by word. On the small model the same place
differed by up to 0.10 between the model's own two ways.

**Pushes towards a word.** A neuron writes its value times a fixed column. In Qwen4 four gates, different for each token, spread that
over the streams. The push of a neuron on a word is what one unit of it adds to the word's score on the straight way to the
output, less the mean over all words, in standard deviations over the vocabulary. The approximations:
1. The layers in between read the neuron too. That is left out, and it is the large error in early layers.
2. With four streams the gates and the mixer's weights depend on the token. The mean over an ordinary text stands for them.
3. A value can be below zero. Then the two lists of words change places; `sign` says which side is meant.

`trust` measures the whole error: it switches strong neurons off and correlates the real change of all scores with the push. On the
small model it is 1.00 in layer 24, 0.72 in layer 20, 0.46 in layer 16 and about 0.1 up to layer 10.

**Fired on a text.** The *strength* of a neuron is the size of what it adds: value, times the length of its column, times its expert's
weight. `lift` is its largest strength on a word of the text, over its usual strength on ordinary text and the layer's level.
Marks and the chat frame are never the place of a find. `left_out` counts what a plain list of the strongest would have shown
instead: neurons that peak on the frame or on marks, or are strong on anything.

A scan reads one layer at a time and keeps seven numbers for a neuron that ran (28 bytes and a little more), whatever the length of the text:
at most 0.2 GB if every one of Qwen4's 5,263,360 neurons ran. A text is read up to 1,024 tokens.

**Does it matter?** `weigh` switches the neuron off and measures how far the chances of the next words move (Kullback-Leibler, mean over
the places). It does the same with up to eight neurons drawn from those of the same layer that were about as strong on the same
text. This runs in float32: in 16 bits the rounding alone moves the chances by about 0.0003, more than most neurons do. On the
small model a neuron drawn from all moved them by 0.000007 (median) and a found one by 0.0025, but the found one beat only 35 of 52
neurons of its own strength. So a find is strong and special to the text; it is often not more important than another strong one.

**What a head looked at** (`gaze.py`). The person clicks a word; the model stood at the word before it and looked back from there. The library's
fast attention does not hand out its weights. So the untouched model reads the text once more, the page's numbers are worked out beside it from
the same keys and values, and they are checked each time: weights times values must give the head's own output. The page shows the largest miss.
In the model's 16 bits it is up to 2.4% for the worst head of the small model (median 0.3%), on tiny models in 32 bits below 0.01%.

- *Full attention*: the weights of the softmax. Qwen4's index leaves words out once a text is longer than its budget (2,048 tokens); the
  library's own index says which, for each layer. They have the weight 0 and stand faint in the talk.
- *Linear attention* keeps a table S and no words: S = g S, then S = S + b (v - S k) k', and the answer is S q. This is linear in v, so the answer is
  a sum over all earlier words after all, with one exact number for each: from the newest word back, c = b (k · u) and u = g (u - c k), beginning with
  u = q. So this layer has a picture too. Three things differ: a number can be below zero, they do not add up to 1 (the page shows shares), and
  what is stored "at a word" is made from this word and the three before it.

Three measures, each with its line on the page. None of them is another one:

| | What it is | What it is not |
|---|---|---|
| Looked at | the weights. For a layer the mean over its heads, for all layers the mean over the heads of full attention | an influence: much weight goes to the first token, to signs and to marks |
| Fetched | the length, in the hidden state, of what was carried over from the word | a direction: it does not say what for |
| Mattered | the word is hidden and the chance of the said word measured again. Hidden from one head or one layer, for this one step; for all layers it is taken out of the text | the whole truth: words that can stand in for each other each seem to matter little |

`mattered` tries the 16 words that fetched most (for all layers: that were looked at most, and no signs of the chat), and up to four drawn by lot: what
those move is the size below which a number says nothing. It takes about 8 seconds and tries fewer words when the model is slow; the page says how
many. The last product is made in 32 bits, so the chance can differ a little from the one in the talk.

**Heads with a habit** (`habits.py`). Eleven rules, each names the words that a head would look at if it followed the rule. A head has the habit when
at least 40% of its look falls on them on every one of three ordinary texts, and three times what an even look would give. The two rules about words that
come again are measured on rows of words drawn by lot, said three times. Nothing is said about texts of another kind.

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
| `POST /api/gaze`, `POST /api/mattered`, `POST /api/habits` | `lab.gaze`, `lab.mattered`, `lab.habits` |
| `GET/PUT/DELETE /api/recipes[/{name}]`, `GET/PUT/DELETE /api/chats[/{id}]` | kept in the data folder |
| the same for `/api/oddities` and `/api/records` | a kept oddity (question, both answers, what was changed, the shape of the model); the best score of a dare |

The model lives in a process of its own, so that unload gives all its memory back. Before a load the server compares the need with what is
free and refuses with a sentence when it does not fit: another program can hold a big model.

One job at a time: a second one is refused with 409. Only what the page asks for while the person looks around (a neuron, a word, a look back) lets the next
job wait for it. When the page goes away in the middle of an answer, the answer stops.

## Honest words

The page says what was measured, not what it means: "fired most on this word", not "this is the neuron for cats".
Where a number is an approximation (a word list of one neuron in a model with several streams), the page says so.
