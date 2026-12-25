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
6. **Hunt**: press a word of an answer, and the program looks for the fewest parts whose removal takes it away.
7. **Meet the experts**: a map of all of them lights up while an answer is written; pull out all that are called for code.
8. **Pour it a drink**, or change a part only for a time: while it thinks, on the words 12 to 20, from a pressed word on.
9. **Find the damage** of a changed answer, layer by layer, and **transplant** one question's thought into the answer to another.
10. **Keep** a set of switches under a name (a recipe) and load it again.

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
| `L12~0.5`, `L12.attn~1`, `L12~0.5#7` | noise, 0.5 or 1 times as large as the thing itself, drawn with the seed 7 (no number: 0) |

For a layer and a norm the number stretches the step from what comes in to what goes out. Factors on one part multiply. Off always wins.
Noise comes after factors and held values: a neuron that holds 8 trembles round 8.

**Only for a time.** After all of this an address can say when. Without a time it is always at work.

| Time | At work |
|---|---|
| `L12.attn@read` | while the model reads the prompt |
| `L12.attn@think` | while it thinks |
| `L12.attn@answer` | in the answer |
| `L12.attn@10-` | from the 10th word of the answer on |
| `L12.attn@10-20`, `L12.attn@10` | on the words 10 to 20; on the 10th alone |
| `L12.attn@think10-` | the same, counted in the thought |

Two times are two addresses: `["L12@read", "L12@30-"]`. On each word the model is exactly the one with the switches of that word: factors multiply, and off
wins, where their times meet.

The whole grammar:

```
address = where [ "*" number | "=" number | "~" size [ "#" seed ] ] [ "@" time ]
time    = "read" | "think" | "answer" | [ "think" | "answer" ] words
words   = n | n "-" | n "-" m | "-" m           n, m from 1 on, n <= m
seed    = up to 9 digits                        size = a number from 0 on
```

`check` gives one normal form: numbers as short as they are (`0.50` is `0.5`, six digits at most), no `#0`, no word `answer` before numbers (`@answer10-` is
`@10-`), `@1-` is `@answer`, `@think1-` is `@think`, `@-20` is `@1-20`, `@7-7` is `@7`. Only `*0` is written as off. A route can be off or
have noise, nothing else.

**Which word a border belongs to.** The model takes one step for each token that it reads, and each step after the prompt's last token chooses a
word. **A step belongs to the word that it chooses.**
- The first word of the answer is chosen by the step that reads the prompt's last token. So that step belongs to the answer (or to the thought, if the
  prompt ends inside one), and `@read` is all of the prompt but its last token.
- `</think>` is the last word of the thought: that the model stops thinking is decided while it thinks. The first word after it is
  word 1 of the answer. A `<think>` that the model says in its answer is a word of the answer.
- Words are tokens, blank ones and marks too. A token event has `"when": "@5"` or `"@think17"`, so nobody has to count.
- What was said earlier in the talk is part of the prompt, so it is read.
- A prompt is read in blocks. A border inside a block cuts it by a mask, not by reading it in two: nothing is rounded otherwise before the border.
- Qwen4's sparse attention sums up four tokens at a time. Its norm `self_attn.indexer.k_layernorm` works on such a sum in the step that makes it.
- The n-gram part keeps its last few outputs. Off from word n on, it adds nothing from word n on; what it kept is not used.

A later look at an answer gets the tokens alone. The borders are found again: the prompt is one that ran before, or it ends where the chat
template lets the model begin for the last time.

**What noise is.** Normal numbers, times the size, times the root mean square of the thing itself on that word. So `~0.5` is the same share
of a small state and a large one, in every layer and both families. The thing is what the address names: the row that leaves a layer or a part; one head's
output; one expert's neurons; one neuron's own value; for a `route` the spread of the router's scores, which sends words to other experts while
the experts stay sober. A range means each member by itself. In Qwen4 each of the four streams gets a draw of its own times its own
size: its streams point different ways (cosine 0.18 to 0.32 from layer 4 to 37), and 0.5 on each came out behind the model's last mixer as 0.45 to
0.60 up to layer 28 and 0.33 to 0.41 after it; one draw for all four as 0.69 to 0.81 and 0.55 to 0.68.

How much is much: one layer alone takes a lot (half of an answer's words were lost at 2 to 4 on Qwen4, at 1 to 2 on the small model), all layers together
little, and about the same in both models. Over the whole model 0.15 leaves nearly every answer in good sense, 0.2 brings slips, loops and odd claims, at 0.25
few sentences hold, at 0.3 none did.

A draw depends on the seed, the part and the token's place in the text, nothing else. So a recipe gives the same answer again, blocks do not matter,
and the seed of `settings` (the luck of the words) has no part in it. The library itself rounds differently in other blocks.

A **recipe** is JSON: `{"version": 1, "model": {"type", "layers", "hidden"}, "name", "note", "off": ["L12.attn", ...], "push": [...]}`.
`push` may be missing.

A **push** is the difference between two texts, added to every word: `{"layer": 12, "from": "The weather is nice today.", "to": "Arr, the
pirate captain drinks rum!", "strength": 1.5}`. The model reads both texts; the mean hidden state after the layer for `to`, minus the one
for `from`, is added to what leaves that layer. Nothing is learned and nothing in the model changes. With `"when": "think"` or `"10-"` (a time
as above, without the `@`) it pushes only then.

## The one place where the inside is touched: points

`openqwen/points.py`. The forward pass is mlx-vlm's own. While somebody listens at a named point, the modules at that point (and no
others) are tapped: they ask `at(name, value, **about)`. Afterwards they are set back. With nobody listening not a line of ours runs,
but for one repair: `openqwen/guard.py` keeps the library's mask for Qwen4's sparse attention inside its own memory in a text of two tokens.
A listener reads the value or returns another one. Switches are listeners that return zero (or
the input, for a norm or a layer); everything that looks is a listener that reads. No second way into the model.

| Point | Value |
|---|---|
| `words` | the tokens of this step, only to read, with `start=` the number of tokens before them; asked before all others |
| `L12.in`, `L12.out` | the hidden state before and after the layer, in the model's own form (Qwen4 has four streams) |
| `L12.attn.in` | what goes into the attention |
| `L12.attn.heads` | each head's output before the last projection |
| `L12.attn.out`, `L12.mlp.out`, `L12.ple.out` | what the part adds, before it is added |
| `L12.route` | the router's scores before the choice of experts |
| `L12.chosen` | the numbers of the experts that the router calls; for reading only |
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
lab.look(tokens, position, off, push)      # what each layer would have said at that place, in the changed model
lab.find(kind, off=, push=, ...)           # neurons: kind "text", "difference", "words"
lab.damage(messages, off, settings, emit, stop, ways, layers, words)   # where the damage sits, row by row
lab.heal(messages, off, settings, emit, stop, layer, way)              # one answer with healthy states at a place
lab.transplant(giver, taker, settings, emit, stop, layers, take, ...)  # the state of one question in another's answer
lab.neuron(address)                        # what is known of one neuron: the words that it pushes up and down
```

- `hunt(messages, word, off, settings, emit, stop)`: see "The hunt". `settings`: `{"what": "neurons" | "heads" | "experts", "to": word or
  null, "keep": [questions], "seconds"}`. Events: `{"event": "hunt", "step", "runs", ...}` with the steps `start` (`answer`), `others`
  (`question`), `back` (`layer`), `try` (`count`, `set`, `p`, `says`, `met`), `again` (`answer`), `found` (`set`, `answer`, `broken`, `others`), `proof`
  (`put_back`); the last one is `{"event": "hunted", "reason": "found" | "nothing" | "late" | "stopped", "set", "before", "after", "needed",
  "others": [{"question", "before", "after", "same", "kept"}], "plain": {"places", "flips", "moved"}, "also", "nearest", "note"}`.
- `anatomy()`: `{"model": {"name", "type", "layers", "hidden", "vocab", "bytes"}, "layers": [{"n": 12, "attention":
  "linear" | "full", "heads", "mlp": "dense" | "experts", "neurons", "experts", "shared": bool, "ple": bool, "norms":
  [...]}], "norms": [...], "neurons_total"}`.
- `settings`: `{"max_tokens", "temperature", "seed", "thinking", "push", "calls"}`. Temperature 0 is the default, so that a difference
  comes from the switch and not from chance. Above 0 both sides of a comparison draw with the same luck.
- Events of a run: `{"event": "start", "prompt_tokens", "ids"}`, `{"event": "token", "i", "id", "text", "thinking": bool, "p",
  "top": [[text, p], ...], "when"}` (the five likeliest; the word's own time, `"@5"`), `{"event": "end", "reason": "stop" | "length" | "stopped", "seconds",
  "tokens", "read", "from_layer", "again"}`, `{"event": "error", "text"}`. The marks `<think>` and `</think>` are tokens with an empty text.
- With `calls` a token event also has `"calls"`: the experts of all layers in one row that were called for the word *before* it, which is
  the newest that the model has read. It changes no word and no chance.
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
| `sober.limits(lab, tokens, start, part, seed, tell)` | for each layer the noise at which fewer than half of an answer's words stay the first choice |
| `lab.sober(tokens, start, part, emit, stop)` | the same as events, layer by layer: `{"event": "limit", "n", "limit", "kept": [[noise, share], ...]}`, then `end` with `words`, `normal`, `seconds` |
| `lab.gaze(tokens, position, off, push, start, layer, head, texts)` | for each token before `position`: `looked` and `fetched`; `check`, `left_out`, and for a layer its `heads`. One reading serves every word from `start` on |
| `lab.mattered(tokens, position, ..., places)` | `p`, and for each hidden word `{"place", "p", "moved", "lot"}`; `without`: the head or the attention gone |
| `lab.habits()` | the heads that do the same on every text: `{"heads": [{"layer", "head", "habit", "share", "low", "high", "even"}], "asked"}` |
| `neurons.callers(lab, {name: text, ...})` | the experts that one text calls and the others do not |

## What is kept between two questions

`openqwen/talk.py`. Without it every question reads the whole talk again, for both models, and writes the normal answer anew.

**Reading.** The prompt is cut into blocks by its own words: at a mark that opens a turn, if the block has 64 tokens or more, else after 512. A cut
depends on nothing that comes later, so a talk that goes on, or whose last question is edited, is cut in the same places as before. The
caches are kept at two cuts: before the newest question and after it. A run begins at the longest kept beginning of its prompt. That gives the same
bits as reading all of it, because the same blocks go through the same steps. An answer is read again in the next turn, as the chat template
writes it: its thoughts are gone there, and linear attention has only a running sum that cannot go back to the word before them.

**A state belongs to a changed model.** Its key is every address and every setting, except `max_tokens`, `temperature`, `seed`, `thinking` and `calls`. Listeners
are made from a copy of the settings without these five, so a new kind of switch cannot lean on something that is not in the key. A listener
with a time says `keeps = False` (nothing of its own is kept) and `starts` (up to that place the normal model's state is right).

**The layers below a change.** A model that is changed from layer 20 on does the same as the normal one in layers 1 to 19. So the normal model leaves
what entered four of its layers, and the changed one starts at the nearest of them below its first change. This needs no second way
through the model: the value is put in at the point `L17.in`, and the taps of the layers below hand their input on without computing.

**Answers.** The normal answer to the same words with the same luck is told again, not computed. For the comparison only the last
step of the model runs, from the kept state before it. A whole job that is asked for once more is told again too. The `end` event says what was done:
`read` (tokens of the prompt that had to be read), `from_layer` (where that began), `again` (the answer was known).

**Memory.** At most 1 GB, inside the 1.5 GB that a load counts for work. What was not used for the longest time goes first. What entered the
layers may take a third of it; in a very long talk the lowest of the four layers goes, which saves the least. A stop in the middle leaves
only states that were complete. Whoever changes weights by hand calls `lab.talk.clear()`. MLX itself holds back at most 1 GiB of freed memory.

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
small model 24 found neurons moved them by 0.002 (median), 24 drawn by lot from all that ran by 0.000006. Against neurons of
their own strength the found ones moved more in 84 of 135 pairs, the ones drawn by lot in 108 of 192. That is 62% and 56%, too close
to tell apart. So a find is strong and special to its text, and strength is what counts: another neuron as strong does about as much.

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
many. The last product is made in 32 bits, so the chance can differ a little from the one in the talk. Switches with a time and pushes are at work as
they were in the answer (`when.Retold`); a word that is taken out does not move the times of the others.

**Heads with a habit** (`habits.py`). Eleven rules, each names the words that a head would look at if it followed the rule. A head has the habit when
at least 40% of its look falls on them on every one of three ordinary texts, and three times what an even look would give. The two rules about words that
come again are measured on rows of words drawn by lot, said three times. Nothing is said about texts of another kind.

**Called for a word** (the map of the experts, `atlas.py`). The model reads ninety short texts once: nine subjects, each told as prose, verse,
dialogue, lists, code, sums, and in French, German, Russian and Chinese. For every word the called experts and their weights are kept, one
file for each text, in the data folder under a name made from the model's files. A stopped run goes on where it was. Everything else is counted
from these files without the model, so the map can be read while the model answers.
- *The choice and its test use different texts.* On six subjects an expert is chosen for code when it is called at least twice as often there as on
  any other kind of text, at least 10 times and in 4 texts, and 4 standard deviations above what the rate elsewhere lets one expect. Every number
  that the page shows for the choice comes from the other three subjects. The choice is also made with the kinds mixed up at random.
- Numbers, marks and first words of a sentence are compared with the other words of the same texts.
- *Quiet* experts are those that no word of the six subjects called. Another language or trade may call them.
- *What a call does not mean*: it does not say what the expert did with the word, or that the word needed it. So `weigh_experts` switches a
  group off and measures the surprise (minus the logarithm of the chance) at every next word of the three subjects, with each text
  in the place of the model's own answer. (In the place of a person's message the chances of a chat model mean little.) It does the same with
  three draws of as many experts of the same layers that are together called as often on all words (`busy`), and three that are called as often on
  the group's own words (`alike`). Only a group that does more harm than both, and far more on its own kind than elsewhere, is called real.
- *The proof speaks of the mean chance* of the word that really comes, before and without the group. The factor that the mean surprise gives is another
  number: a few words that became nearly impossible rule it, and no reader takes it for that. Both are in the result (`chance`, and `off` ...).
- *Measured on Qwen4* (4 bits), one run: without the 72 French experts the next word in French has a chance of 14% on average instead of 47% (surprise: 0.05
  times); without the 772 for code 43% instead of 79%; without the 329 Chinese 18% instead of 32%. The one expert that is called for nearly every French word
  can go alone: French stays. Watching the calls costs an answer 0.8 ms a word (3.5%).

## The hunt

`openqwen/hunt.py`. The question: which are the fewest parts whose removal takes a word out of an answer, and what else goes with them?

1. **Estimate** (`slope.py`). One pass forward and one back give, for every neuron and head, its value times the slope of the word's log odds:
   the first term of what switching it off would do. The way back goes layer by layer and computes each layer again, so it needs the memory
   of one layer. Weights in four bits do not matter, only the states have slopes. The choice of experts and the blocks that Qwen4's full
   attention reads are held as they are. Tested against small real steps on random models of every form: equal within 5%.
2. **Try** (`trial.py`). The best parts are really switched off, many sets in one batch, from the first changed layer on. The set grows, and the
   slopes are taken again after each growth, because other parts take over the work. When the word is no longer the likeliest, every part
   that can be put back is put back.
3. **Ask again**. The question is asked anew with the set off. A model can come to the same word another way ("Paris" becomes "The capital
   of France is Paris"); that place then joins the hunt.
4. **Look around**. Ten other questions, and those that the person asked before, are answered too. If the word that matters is lost in some (Berlin, 12, blue), these places join the hunt
   as things to keep, and the search starts again, at most three times. The set that loses fewest other answers wins, then the smaller one.
5. **Prove**. All that the page claims comes from real runs at temperature 0: the new answer, each part put back once (a part that is not missed stays
   in the model), the other questions. Only the number about plain text comes from one pass over the ordinary text.

"The fewest I found" is all that can be said: to prove that no smaller set exists one would have to try all of them. What is shown, for sets
of up to 24 parts, is that no single part can be put back; the note under a larger set says that this was not tried. An answer counts as "still there" when the word that matters is in it, also in
other words; for a question of the person's own only the same text counts. A word that is only spelled wrong ("Shakespear") does not count as gone.

The quick look and the talk are not the same run: the talk rounds in 16 bits, and on Qwen4 a set can give another result among others in a batch than
alone. `tools/prove_batch.py` found why. The same run twice is the same to the last bit, and all rows of a batch are alike, but in every layer eight rows
round differently from one (up to 0.003 of the state). That calls other experts for a few words, and the result jumps by up to 0.2. Moving the first state by
a millionth of itself does as much. So the quick look only chooses, and a set that fails in the talk goes back into the search.

A set may hold what each part does only while the others are off. So when the proof puts one back for good, it asks for all the others again. The other
questions are read up to 16 tokens (`others_read`): "the same" is said of these. A hunt refuses a switch with a time, because its quick look reads
whole texts, and a talk of more than 512 tokens, because it holds the states between all layers for every place.

The hunt asks without thinking and at temperature 0. It ends when the time is over, when nothing helps any more, or when it is stopped, and
then says how near it came.
## States of one run in another

`openqwen/patch.py`. One run gives: a listener keeps the value at a point for each word. Another run takes: a listener at the same point hands
the kept value out in the place of its own. Nothing else is touched.

**The state after a layer** is the value at `L12.out`: all that this word hands to the next layer. In Qwen3.5 it is one vector, in Qwen4 four, side by
side (8,192 numbers a word). All four go over together: each part reads a mixture of them, and the mixture's weights are computed from the
four themselves, so one stream alone would be a state that no run ever had. A part's output (`L12.attn.out`, `L12.mlp.out`) is one vector; what spreads
it over the streams (the gates) stays the taker's.

**What still leaks past a replaced place.** The state after a layer is all that later layers know of *this word*. It is not all that they know:
1. *Other words.* In every later layer a word reads the words before it: full attention through their keys and values, linear attention through its running
   sum and the last three words that it holds. All of that is made from the states after the place, so where a word was not replaced its own state is read.
2. *Later words of the answer.* A new word runs through the layers up to the place too, and reads there what the taker kept. It is the taker's
   text up to the place and a mixture after it. That is why a transplanted answer can begin with one question and go on with the other.
3. *The n-gram part* reads the last three words themselves, not a state, and hands on its last nine words through a short filter. It sits in Qwen4's
   layer 2. A place at layer 2 or later is behind it; at layer 1 the taker's own words come in once more.
Only when every word, those of the answer too, gets the giver's state is nothing of the taker left but the layers after the place.

### Find the damage

The yardstick is the healthy answer: its first 16 words, and its end if it is shorter. The healthy, the broken and each healed model read the question and
these words in one pass of the same shape. At each of them stands the row of chances for the next word.

`recovered = 1 - far(healed) / far(broken)`, where `far` is the share of the chances that sits on other words than in the healthy model (as `shift` in a
comparison), averaged over these words. 1 is the healthy run bit for bit, 0 the broken one, below 0 is worse than broken. The chance of one word alone is
not enough: it can rise above the healthy one, it can stay while all others change, and the damage often shows at a later word. What the measure does not show:
- Each word is judged with the *healthy* words before it. A free answer that went wrong at its first word stays wrong; `heal` lets the model speak.
- `far` ends at 1. Of two answers that are both quite wrong it does not say which is nearer.
- `moved` in the first event says how large the damage is. **A small damage gives rows that mean nothing.** A run in which healthy and broken states
  meet is a run that never was, and that alone moves some chances where two words are nearly even. On Qwen4 a damage that moved 0.06 of one word's
  chances gave rows between -969% and 100%; one that moved 1.6 gave a clean picture. So under one word's worth in all, `faint` is a sentence that says so.
- Below 0 can also be true: with four layers off, healing up to the third can be worse than healing none, because the fourth alone does more harm.

A switch or a push with a time works in its time here too: the healthy states are those of a run without it, and the answer begins where the prompt ends.

| `way` | What gets its healthy state back | What it says |
|---|---|---|
| `all` | every word, after layer n | 1 from the last damaged layer on: what is missing is done by later layers |
| `question` | the words of the question | falls when the damage has been read out of them: from there on it is too late to heal them |
| `answer` | from the question's end mark on | rises as the damage gathers where the answer is made; 1 after the last layer |
| `attn`, `mlp` | what this one part adds, on every word | which part does the damage, and which later ones pass it on |
| a number | one word | which word carries the damage at that depth (`ways="words"`: each in turn) |

Rows do not add up to 1: parts read each other. Before the first damaged layer the healthy and the broken state are the same, so every row is 0.
`whole_from` and `too_late_from` (under a tenth) in the last event name the two layers in words.

A row costs less than one reading of the text: what lies before the place is known from the broken run, and MLX computes only what is asked for.
Two states a layer are held for each word, so a talk may have 512 tokens.

Events: `{"event": "start", "ids", "asked": [text, ...], "question_ends", "healthy", "broken", "moved", "words": [[text, moved], ...], "faint", "layers", "ways"}`,
then for each row `{"event": "place", "layer", "way", "recovered", "right", "of"}` (`right`: how many of the words are the likeliest again), then
`{"event": "end", "reason": "done" | "stopped", "seconds", "whole_from", "too_late_from"}`. `heal` has the events of a run.

### Transplant a thought

Question A gives, question B takes. **Which word's state goes to which word** is counted from the end, because the lengths differ and the ends mean the same:
- `take="end"`: from the question's end mark on. These tokens are the template's, the same in both, so each goes to its twin. Here the model
  has read the question and not yet said a word.
- `take={"from": "France", "to": "Japan"}`: a word of A into a word of B, last token to last token, as far as both reach. The last token of a name has read the
  whole name. The last place where the word stands counts.
- `take="all"`: every word, from the end. Where B is longer its first words stay its own.
A word's place in the text is not in its state (it is added when words are compared), so the shift does no harm by itself.

`share` mixes both states; 0.5 is the middle. With `follow` the giver reads each new word too and gives its state again. This is the default, but not for
a word: a word is given once. Without it the first words can come from A and the rest is read out of B again.

Events: `{"event": "start", "giver", "taker" (both own answers), "between" (how far their chances are apart where they part), "follow", "places": [[text of A, text of B], ...], "layers"}`, for each layer
`{"event": "place", "layer", "text", "says": "giver" | "taker" | "other", "at", "like_giver", "like_taker"}`, then `end`. `like_giver` and `like_taker`
compare the chances at one place, `at`: where the two own answers part, or where the new answer leaves both, if that comes first. Up to there all three have
said the same words. (At the first word they often say the same: "The capital of ...") 1 is the same chances, 0 nothing in common. The two do not
add up to 1: a word that is neither's has both near 0. `says` compares whole texts.

## HTTP

Loopback only, `Host` and `Origin` checked. JSON; a run is a server-sent event stream.

| Request | Answer |
|---|---|
| `GET /api/state` | nothing loaded, loading, ready or running; memory free and needed |
| `GET /api/models` | the model folders under the configured roots: `need` in bytes, `opens` (the core knows the type), `problem` (a sentence, or null) |
| `POST /api/load {folder}`, `POST /api/unload` | state |
| `GET /api/anatomy` | `anatomy()`; there from the first second of a load, read from `config.json` alone |
| `POST /api/run {messages, off, settings, compare}` | the events; with `compare` those of `lab.compare` |
| `POST /api/hunt {messages, word, off, settings}` | the events of a hunt |
| `POST /api/stop` | |
| `POST /api/look`, `POST /api/find`, `GET /api/neuron/{address}` | as above. A question that names a `folder` (in a GET after `?`) is refused when another model is open |
| `POST /api/gaze`, `POST /api/mattered`, `POST /api/habits` | `lab.gaze`, `lab.mattered`, `lab.habits` |
| `POST /api/sober {tokens, start, part}` | the events of `lab.sober`; `part` is empty, `.attn` or `.mlp` |
| `POST /api/damage {messages, off, settings}`, `POST /api/heal {..., layer, way}` | the events of `lab.damage` and `lab.heal` |
| `POST /api/transplant {giver, taker, settings, take, words, layers, follow, off}` | the events of `lab.transplant`; `words` up to 200 |
| `GET /api/experts`, `GET /api/experts/{address}` | the map: calls, groups, proofs; one expert with the words that it was called for |
| `POST /api/experts/map`, `POST /api/experts/weigh {group}` | make the map, prove a group: events `progress` (`read`, `of`), `weighed` (`result`), `end` |
| `GET/PUT/DELETE /api/recipes[/{name}]`, `GET/PUT/DELETE /api/chats[/{id}]` | kept in the data folder. `PUT ...?seen=` with the `saved` that the page knows (0: a new name) writes only if nobody wrote since; else 412 |
| the same for `/api/oddities` and `/api/records` | a kept oddity (question, both answers, what was changed, the shape of the model); the best score of a dare |

The model lives in a process of its own, so that unload gives all its memory back. Before a load the server compares the need with what is
free and refuses with a sentence when it does not fit: another program can hold a big model.

One job at a time: a second one is refused with 409. Only what the page asks for while the person looks around (a neuron, a word, a look back) lets the next
job wait for it. When the page goes away in the middle of an answer, the answer stops.

## Model folders

Looked for in `~/models`, the Hugging Face cache and LM Studio's folder, or where `--models` says (`places.py`). A folder is opened as it comes from the
hub; nothing is written into it or copied from it. Qwen4's n-gram tables (11.5 GB of the 35B model) stay in its weight files: `tables.py` finds
from the files' headers where each table lies and tells mlx-vlm, which then reads the few rows that a word needs. A folder that
was prepared for this beforehand (`ple_storage` in its config) opens as before. What is not whole, too large or of another kind
is refused with a sentence that says what to do.

## Honest words

The page says what was measured, not what it means: "fired most on this word", not "this is the neuron for cats".
Where a number is an approximation (a word list of one neuron in a model with several streams), the page says so.
