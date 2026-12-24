"""The tree of a model's parts. It comes from the model's own modules, so it names what can really be switched off."""

import json
from pathlib import Path

from openqwen.points import Points


def anatomy(points, name="", type_="", size=0):
    """The tree of a model. `points` may be the ones of a skeleton without weights (see `read`)."""
    model = points.model
    args = model.args
    layers = [_layer(n, layer, points.norms.get(n, [])) for n, layer in enumerate(model.model.layers, start=1)]
    return {
        "model": {
            "name": name,
            "type": type_ or args.model_type,
            "layers": len(layers),
            "hidden": args.hidden_size,
            "vocab": args.vocab_size,
            "bytes": size,
            "streams": getattr(args, "hc_count", 1),
        },
        "layers": layers,
        "norms": points.norms[None],
        "neurons_total": sum(layer["neurons"] for layer in layers),
    }


def _layer(n, layer, norms):
    mlp = layer.mlp
    mixed = "switch_mlp" in mlp
    attention = layer.linear_attn.num_v_heads if layer.is_linear else layer.self_attn.num_attention_heads
    experts = mlp.num_experts if mixed else 0
    each = width(mlp.switch_mlp.down_proj) if mixed else 0
    shared = width(mlp.shared_expert.down_proj) if mixed else 0
    return {
        "n": n,
        "attention": "linear" if layer.is_linear else "full",
        "heads": attention,
        "mlp": "experts" if mixed else "dense",
        "neurons": experts * each + shared if mixed else width(mlp.down_proj),
        "experts": experts,
        "chosen": mlp.top_k if mixed else 0,
        "expert_neurons": each,
        "shared": mixed,
        "shared_neurons": shared,
        "ple": "ple" in layer,
        "norms": norms,
    }


def width(down):
    """The number of neurons in front of a `down_proj`, quantized or not."""
    if "scales" in down:
        return down["scales"].shape[-1] * down.group_size
    return down["weight"].shape[-1]


def read(folder):
    """The tree from a folder's config.json alone, before a weight is read.

    The model's classes are built and never evaluated: MLX makes an array only when somebody asks for its numbers.
    """
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text())
    size = sum(f.stat().st_size for f in folder.glob("*.safetensors"))
    return anatomy(Points(skeleton(config)), folder.name, config["model_type"], size)


def skeleton(config):
    """The language model of a config, without weights. Its arrays must not be evaluated."""
    from importlib import import_module

    from mlx_vlm.utils import MODEL_REMAPPING

    kind = MODEL_REMAPPING.get(config["model_type"], config["model_type"])
    module = import_module(f"mlx_vlm.models.{kind}")
    text = {k: v for k, v in config["text_config"].items() if k != "ple_storage"}
    text["tie_word_embeddings"] = config.get("tie_word_embeddings", text.get("tie_word_embeddings", False))
    return module.LanguageModel(module.TextConfig.from_dict(text), None)
