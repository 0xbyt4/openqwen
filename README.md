# openqwen

openqwen shows the inside of an open language model while you talk to it. You switch off a layer, a head, an expert or a single
neuron, ask your question, and read two answers side by side: the normal one and the one with the part missing. It runs on your Mac
alone, with Qwen3.5 and Qwen4.

This is an independent project. It is not made, endorsed or supported by the Qwen team or Alibaba.

![Qwen4 gets a little noise in every layer and says that it is exhausted, then "I'm fine" again and again. Then eleven parts are pulled out, and it finds the question for the capital of Italy a misunderstanding](docs/openqwen.gif)

*Qwen4 on a Mac, at real speed. First a little noise in every layer, then eleven parts pulled out. The box at the end shows what else it might have said.*

## Start

You need a Mac with Apple silicon and macOS 14 or later.

```sh
git clone https://github.com/0xbyt4/openqwen.git
cd openqwen
./openqwen.command
```

You can also double-click `openqwen.command` in the Finder. The first start asks before it fetches MLX, mlx-vlm and
transformers (0.8 GB on the disk, into `.venv` beside it). It uses [uv](https://docs.astral.sh/uv/) if you have it, or else Python
3.12 or later. Then the page opens in your browser. The window of the Terminal must stay open: closing it ends openqwen.

A copy that a browser downloaded as a zip file is blocked by macOS, because this file is not signed by a known developer. Use `git clone`, or
start it from a terminal with `sh openqwen.command`.

To see the page before you install or download anything: `python3.12 -m openqwen --stand-in`. A small program then plays the model, and the
page says so.

## Models

These two were tried, on one Mac (M5 Pro, 48 GB, macOS 27):

| Model | On the disk | Memory needed | |
|---|---|---|---|
| [OvisOCR3](https://huggingface.co/ATH-MaaS/OvisOCR3), a Qwen3.5 with 0.8B, 24 layers | 1.7 GB | 3 GB | quick, and easy to break. It was made to read pages, so its small talk is odd |
| [Qwen4 35B-A3B in 4 bits](https://huggingface.co/unsloth/Qwen4-35B-A3B-MLX-4bit), 40 layers with 256 experts each | 35 GB | 24 GB | a good talker with 5 million neurons |

This gets the first one, in the version that was tried:

```sh
.venv/bin/hf download ATH-MaaS/OvisOCR3 --revision 17f255e2c8ae6d18d5d5edb0a474bd4ed39aef90 --local-dir ~/models/ovisocr3
```

and this the second:

```sh
.venv/bin/hf download unsloth/Qwen4-35B-A3B-MLX-4bit --revision a24adf00bacd9ff46c46471bc98c6985fca48b9d --local-dir ~/models/qwen4-35b
```

Other Qwen3.5 and Qwen4 models as MLX or Hugging Face folders (`config.json` with `*.safetensors`) should open too; nobody has tried them. GGUF
files do not. openqwen looks in `~/models`, in the Hugging Face cache and in LM Studio's folder; `--models FOLDER` names another place.
It says beforehand when a model does not fit into the free memory. Of Qwen4, 11.5 GB are tables that stay on the disk and are read
word by word.

## Try this first

With OvisOCR3:

1. Type `L6-12.mlp` into the field above the layers and press **Pull out**. Ask: *Tell me about your day in two sentences.* The
   normal model is a helpful assistant. The other one said to us: "I am a person who is very happy."
2. Click a word of an answer. You see what the model would have said after each layer, and where it made up its mind.
3. Open **Dares** and take on *Lose Paris*: make it forget the capital of France with as few parts out as you can.

With Qwen4, pull out `L10-20.mlp` and ask the same question. It told us: "I woke up at 7:00 in the morning, made coffee for my morning
routine, and then I went to work from home…"

## What it never does

- **Change a model.** A switch acts in memory, for the answer that uses it. The files are opened for reading only.
- **Send anything out.** The page is served to this Mac only (127.0.0.1), it loads nothing from the net, and the libraries are told to
  stay offline. Talks and what you keep lie in `~/.openqwen`; throw that folder away and they are gone.

What it shows is measured, and the page says where a number is an approximation. [docs/FINDINGS.md](docs/FINDINGS.md) tells what came out
so far, and how far each thing held. [docs/DESIGN.md](docs/DESIGN.md) explains the addresses and what each reading means.

## Tests

```sh
.venv/bin/python -m unittest                                   # small models with random weights, no download
OPENQWEN_SMALL=~/models/ovisocr3 .venv/bin/python -m unittest   # the same and more on a real one
node --test 'tests/web/*.test.mjs'                             # the page's logic
uvx ruff check
```

## Licence

Copyright 2026 0xbyt4. openqwen is under the [Apache License 2.0](LICENSE). No model comes with it: the models belong to their makers and
have licences of their own.
