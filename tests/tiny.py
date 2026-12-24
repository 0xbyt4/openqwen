"""Small models with random weights, of the classes that openqwen runs. No file is read."""

from types import SimpleNamespace

import mlx.core as mx

mx.set_default_device(mx.cpu)

import mlx.nn as nn  # noqa: E402
from mlx.utils import tree_map_with_path  # noqa: E402

ROPE = {
    "type": "default",
    "mrope_section": [2, 1, 1],
    "rope_theta": 10_000_000,
    "partial_rotary_factor": 0.5,
}
COMMON = dict(
    hidden_size=64,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=16,
    linear_num_value_heads=4,
    linear_num_key_heads=2,
    linear_key_head_dim=8,
    linear_value_head_dim=8,
    linear_conv_kernel_dim=4,
    rms_norm_eps=1e-6,
    vocab_size=128,
    max_position_embeddings=4096,
    tie_word_embeddings=False,
    rope_parameters=ROPE,
)
EXPERTS = dict(num_experts=6, num_experts_per_tok=3, moe_intermediate_size=64, shared_expert_intermediate_size=64)
QWEN4 = dict(
    COMMON,
    **EXPERTS,
    model_type="qwen4_moe_text",
    num_hidden_layers=5,
    layer_types=["linear_attention", "linear_attention", "full_attention", "linear_attention", "full_attention"],
    full_attention_interval=3,
    hc_count=4,
    hc_lowrank=32,
    ple_layer_ids=[2],
    ple_embed_dim=64,
    heads_per_ngram=2,
    ngram_vocab_size_base=50,
    make_ngram_vocab_size_divisible_by=8,
    split_ngram_parts=2,
    indexer_n_heads=2,
    indexer_head_dim=16,
    indexer_budget=8,
    indexer_compress_ratio=4,
    eos_token_id=0,
    output_gate_type="sigmoid",
)


# What the text model asks of the whole model's config: the numbers of the picture tokens, which no test uses.
WHOLE = SimpleNamespace(
    vision_config=SimpleNamespace(spatial_merge_size=2),
    image_token_id=1001,
    video_token_id=1002,
    vision_start_token_id=1003,
)


def shake(model, seed=7, dtype=mx.float32, bits=None):
    """Give every floating weight random values that are large enough for every part to matter.

    The CPU has no `gather_mm` for bfloat16, so a model with experts is float32, or quantized (`bits`), then in bfloat16.
    """
    dtype = mx.bfloat16 if bits else dtype
    mx.random.seed(seed)

    def one(path, value):
        if not mx.issubdtype(value.dtype, mx.floating):
            return value
        noise = mx.random.normal(value.shape)
        if "norm" in path:
            noise = 0.3 * noise + value.astype(mx.float32)
        elif path.endswith("A_log"):  # the library draws it when the model is built, before the seed is set
            return mx.log(mx.random.uniform(1, 16, value.shape))
        elif path.endswith("dt_bias"):
            return value
        else:
            noise = noise * (3.0 if "mlp.gate" in path else 0.3)
        return noise.astype(dtype)

    model.update(tree_map_with_path(one, model.parameters()))
    if bits:
        nn.quantize(
            model,
            group_size=32,
            bits=bits,
            class_predicate=lambda path, m: "ngram" not in path and hasattr(m, "to_quantized"),
        )
    mx.eval(model.parameters())
    model.eval()
    return model


def qwen4(bits=None, **changes):
    """Four streams, experts, an n-gram part in layer 2, sparse attention in layers 3 and 5 that bites after 8 tokens."""
    from mlx_vlm.models.qwen4_moe import LanguageModel, TextConfig

    return shake(LanguageModel(TextConfig(**dict(QWEN4, **changes)), WHOLE), bits=bits)


def qwen35(dtype=mx.float32):
    from mlx_vlm.models.qwen3_5.config import TextConfig
    from mlx_vlm.models.qwen3_5.language import LanguageModel

    config = TextConfig(
        **COMMON, model_type="qwen3_5_text", num_hidden_layers=6, full_attention_interval=3, intermediate_size=96
    )
    return shake(LanguageModel(config, WHOLE), dtype=dtype)


def qwen35_experts(bits=None):
    from mlx_vlm.models.qwen3_5_moe.config import TextConfig
    from mlx_vlm.models.qwen3_5_moe.language import LanguageModel

    config = TextConfig(
        **COMMON, **EXPERTS, model_type="qwen3_5_moe_text", num_hidden_layers=4, full_attention_interval=2
    )
    return shake(LanguageModel(config, WHOLE), bits=bits)


TOKENS = [5, 9, 77, 3, 41, 100, 8, 8, 23, 64, 2, 90, 11, 70, 31, 6, 55, 19, 88, 101, 4, 17, 33, 120]


def forward(model, prompt=16, block=None):
    """The scores at every place: first a prompt (in blocks), then the rest token by token with the cache."""
    model._position_ids = model._rope_deltas = None
    cache = model.make_cache()
    parts = []
    block = block or prompt
    cuts = [(i, min(i + block, prompt)) for i in range(0, prompt, block)]
    cuts += [(i, i + 1) for i in range(prompt, len(TOKENS))]
    for start, stop in cuts:
        out = model(mx.array([TOKENS[start:stop]]), cache=cache).logits
        mx.eval(out)
        parts.append(out)
    return mx.concatenate(parts, axis=1)


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and bool(mx.array_equal(a, b, equal_nan=True))
