"""Loading a model folder: mlx-vlm's language model, without the part for pictures, and its tokenizer."""

import json
import threading
from contextlib import contextmanager
from pathlib import Path

import mlx.core as mx

from openqwen import places, tables
from openqwen.points import Points
from openqwen.push import Changed, pushes
from openqwen.switches import Switches
from openqwen.talk import Talk
from openqwen.when import Clock

FREED = (
    1 << 30
)  # bytes of freed memory that MLX may hold back for its next step. Without a limit it holds back many gigabytes
TYPES = ("qwen3_5", "qwen3_5_moe", "qwen4_exp", "qwen4_moe")
BUFFERS = ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes")


class LoadError(ValueError):
    """The folder cannot be loaded. The text is a sentence for the person."""


class Lab:
    """One loaded model and all that can be done with it. One thing at a time: `lock` is held while the model computes."""

    def __init__(self, folder, language_model, tokenizer, ends):
        self.folder = Path(folder)
        self.language_model = language_model
        self.tokenizer = tokenizer
        self.ends = ends  # the ids that end an answer
        self.points = Points(language_model)
        self.talk = Talk(language_model, self.points)  # what was read and said, so that it is not done twice
        self.lock = threading.RLock()
        self.prompts = []  # the last ones that ran (when.py)
        self.beginnings = None  # how the chat template lets the model begin, found when it is first needed

    def anatomy(self):
        from openqwen import anatomy

        return anatomy.read(self.folder)

    def check(self, off):
        """The addresses in their normal form; AddressError names one that is wrong. Ranges stay ranges."""
        return Switches(off, self.points).texts

    def listeners(self, off, clock=None):
        """The switches, or a `Changed` with pushes too, as pairs for `points.listening(*pairs)`.

        `clock`: for whoever does not read the text once from its beginning.
        """
        off, push = off if isinstance(off, Changed) else (off, [])
        clock = clock or Clock(self)
        return clock.pairs(Switches(off, self.points, clock).pairs + pushes(self, push, clock))

    def run(self, messages, off, settings, emit, stop):
        from openqwen import run

        run.run(self, messages, off, settings, emit, stop)

    def compare(self, messages, off, settings, emit, stop):
        """The normal and the changed model answer at once, word by word in turn."""
        from openqwen import run

        run.compare(self, messages, off, settings, emit, stop)

    def damage(self, messages, off, settings, emit, stop, **what):
        """Where the damage sits: healthy states given back to the changed model, one place after the other."""
        from openqwen import patch

        patch.damage(self, messages, off, settings, emit, stop, **what)

    def heal(self, messages, off, settings, emit, stop, **where):
        """A free answer of the changed model with healthy states at one place."""
        from openqwen import patch

        patch.heal(self, messages, off, settings, emit, stop, **where)

    def transplant(self, giver, taker, settings, emit, stop, **what):
        """The answer to one question with the inner state of another, layer after layer."""
        from openqwen import patch

        patch.transplant(self, giver, taker, settings, emit, stop, **what)

    def look(self, tokens, position, off, push=()):
        from openqwen import lens

        with self.lock:
            return lens.look(self, tokens, position, Changed(off, list(push)))

    def find(self, kind, off=(), push=(), **rest):
        from openqwen import neurons

        with self.lock:
            return neurons.find(self, kind, off=Changed(off, list(push)), **rest)

    def hunt(self, messages, word, off, settings, emit, stop):
        """The fewest parts whose removal takes a word out of the answer: see openqwen.hunt."""
        from openqwen import hunt

        hunt.hunt(self, messages, word, off, settings, emit, stop)

    def map_experts(self, folder, emit, stop):
        """Read the texts of the map of the experts and keep the calls in `folder`: see atlas.py."""
        from openqwen import calls

        with self.lock:
            calls.make(self, folder, emit, stop)

    def weigh_experts(self, folder, group, emit, stop):
        """What becomes harder without one group of the map, against experts drawn by lot."""
        from openqwen import calls

        with self.lock:
            calls.weigh(self, folder, group, emit, stop)

    def neuron(self, address):
        from openqwen import neurons

        with self.lock:
            return neurons.describe(self, address)

    def gaze(self, tokens, position, **rest):
        from openqwen import gaze

        with self.lock:
            return gaze.gaze(self, tokens, position, **rest)

    def mattered(self, tokens, position, **rest):
        from openqwen import gaze

        with self.lock:
            return gaze.mattered(self, tokens, position, **rest)

    def sober(self, tokens, start, part, emit, stop):
        """How much noise each layer takes before an answer is lost. See sober.py."""
        from openqwen import sober

        sober.watch(self, tokens, start, part, emit, stop)

    def habits(self):
        from openqwen import habits

        with self.lock:
            return habits.habits(self)


def load(folder):
    """Load the model in `folder` onto MLX's default device."""
    from mlx_vlm.utils import load_model
    from transformers import AutoTokenizer

    folder = Path(folder).expanduser()
    config = _config(folder)
    try:
        with _mlx_lm_layout(), tables.on_disk(folder, config):
            whole = load_model(folder, lazy=True)
        tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, trust_remote_code=False)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        raise LoadError(f"{places.name(folder)} could not be loaded: {str(error).strip().split(chr(10))[0]}") from error
    if not tokenizer.chat_template:
        raise LoadError(f"{places.name(folder)} has no chat template, so it cannot hold a conversation.")
    model = whole.language_model
    mx.set_cache_limit(FREED)
    if mx.default_device() == mx.gpu:  # as mlx-vlm does while it answers: the weights stay where the GPU reaches them
        mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    mx.eval(model.parameters())  # the picture part was never read from the disk and goes away with `whole`
    return Lab(folder, model, tokenizer, _ends(folder, config, tokenizer))


def _config(folder):
    try:
        config = json.loads((folder / "config.json").read_text())
    except (OSError, ValueError) as error:
        raise LoadError(f"{places.name(folder)} is not a model folder: it has no readable config.json.") from error
    kind = config.get("model_type")
    if kind not in TYPES:
        raise LoadError(
            f"openqwen cannot open a model of the type {kind}. It opens Qwen3.5 and Qwen4 ({', '.join(TYPES)})."
        )
    if not any(folder.glob("*.safetensors")):
        raise LoadError(f"{places.name(folder)} has a config.json but no weights (*.safetensors).")
    if problem := places.broken(folder):
        raise LoadError(problem)
    try:
        tables.manifest(folder, config)
    except tables.TableError as error:
        raise LoadError(str(error)) from error
    return config


def _ends(folder, config, tokenizer):
    ends = {tokenizer.eos_token_id}
    sources = [config, config.get("text_config") or {}]
    generation = folder / "generation_config.json"
    if generation.exists():
        sources.append(json.loads(generation.read_text()))
    for source in sources:
        ids = source.get("eos_token_id")
        ends.update(ids if isinstance(ids, list) else [ids])
    return ends - {None}


@contextmanager
def _mlx_lm_layout():
    """While the block runs, mlx-vlm's Qwen4 also loads weights that mlx-lm wrote.

    mlx-lm names the tensors otherwise, stores the zero-centred norms plus one, leaves out three tables of numbers that the model
    computes itself, and keeps `block_inject_weight` as the last rows of `input_mix_weight_down`. Weights in mlx-vlm's own
    layout go through untouched.
    """
    from mlx_vlm.models.qwen4_exp import ple_storage
    from mlx_vlm.models.qwen4_exp.qwen4_exp import Model

    for bits in (2, 3, 4, 5, 6, 8):  # mlx-lm's groups of 64: the library's reader can do them, its list names only 32
        ple_storage._QUANTIZATION_LAYOUTS.setdefault((bits, 64, "affine"), ple_storage._AFFINE_TENSORS)
    library = Model.sanitize

    def sanitize(model, weights):
        if not any(name.startswith("model.layers.") for name in weights):
            return library(model, weights)
        return _center_norms(model, library(model, _rename(model, weights)))

    def aliases(model, path):
        if not path.endswith(".block_inject_weight"):
            return ()
        fused = path.removesuffix("block_inject_weight") + "input_mix_weight_down"
        return (fused, fused.removeprefix("language_model."))

    Model.sanitize, Model.quantization_path_aliases = sanitize, aliases
    try:
        yield
    finally:
        Model.sanitize = library
        del Model.quantization_path_aliases


def _rename(model, weights):
    weights = {
        "model.language_model." + name[len("model.") :] if name.startswith("model.") else name: value
        for name, value in weights.items()
    }
    text = model.config.text_config
    for i, layer in enumerate(model.language_model.model.layers):
        prefix = f"model.language_model.layers.{i}."
        if "ple" in layer:
            for name in BUFFERS:
                weights.setdefault(f"{prefix}ple.ple_embedding.{name}", layer.ple.ple_embedding[name])
        for mixer in ("attn_hyper_connection", "mlp_hyper_connection"):
            if f"{prefix}{mixer}.block_inject_weight.weight" in weights:
                continue
            for part in ("weight", "scales", "biases"):
                rows = weights.get(f"{prefix}{mixer}.input_mix_weight_down.{part}")
                if rows is None:
                    continue
                if rows.shape[0] != text.hc_lowrank + text.hc_count:
                    raise ValueError(
                        f"{prefix}{mixer} has {rows.shape[0]} rows, expected {text.hc_lowrank + text.hc_count}"
                    )
                weights[f"{prefix}{mixer}.input_mix_weight_down.{part}"] = rows[: text.hc_lowrank]
                weights[f"{prefix}{mixer}.block_inject_weight.{part}"] = rows[text.hc_lowrank :]
    return weights


def _center_norms(model, weights):
    from mlx_vlm.models.qwen4_exp.language import Qwen4ExpRMSNorm

    for path, module in model.language_model.named_modules():
        name = f"language_model.{path}.weight"
        if isinstance(module, Qwen4ExpRMSNorm) and name in weights:
            stored = weights[name]
            weights[name] = (stored.astype(mx.float32) - 1.0).astype(stored.dtype)
    return weights
