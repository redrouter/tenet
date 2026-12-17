"""Offline test fixtures: tiny random-weight models with a Qwen-style tokenizer.

``tiny_loaded()`` builds a fresh model per call (milliseconds) from a fixed seed, so
weights are identical across calls and a leftover hook cannot leak between tests.
"""

from __future__ import annotations

import torch

from .engine.families import get_adapter
from .engine.load import Loaded
from .engine.models import ModelSpec

SPECIAL = ("<|endoftext|>", "<|im_start|>", "<|im_end|>")
# Qwen3.5's vision placeholders, so tiny image-text prompts can carry an image.
VISION = ("<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>")
MARKERS = ("<think>", "</think>", "<tool_call>", "</tool_call>")

# A small template with the same markers and thinking switch as Qwen3's.
CHAT_TEMPLATE = (
    "{%- for m in messages %}{{- '<|im_start|>' + m['role'] + '\\n' + m['content'] + "
    "'<|im_end|>\\n' }}{%- endfor %}{%- if add_generation_prompt %}"
    "{{- '<|im_start|>assistant\\n' }}"
    "{%- if enable_thinking is defined and enable_thinking is false %}"
    "{{- '<think>\\n\\n</think>\\n\\n' }}{%- endif %}{%- endif %}"
)

D_MODEL = 64
VOCAB = 272  # 256 byte tokens + 11 added tokens, rounded up


def tiny_tokenizer():
    """A byte-level tokenizer (no merges) that round-trips any text."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    core = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    core.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    core.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=core, eos_token="<|im_end|>", pad_token="<|endoftext|>",
        additional_special_tokens=[*SPECIAL, *VISION], chat_template=CHAT_TEMPLATE,
    )
    tok.add_tokens(list(MARKERS))
    if len(tok) > VOCAB:
        raise AssertionError("tiny tokenizer outgrew the tiny vocabulary")
    return tok


_TEXT = dict(
    vocab_size=VOCAB, hidden_size=D_MODEL, intermediate_size=128, num_attention_heads=4,
    num_key_value_heads=2, head_dim=16, max_position_embeddings=512, initializer_range=0.2,
)


def _spec(name: str, family: str, n_layers: int, **extra) -> ModelSpec:
    return ModelSpec(
        name, f"local/{name}", None, family, family, n_layers, D_MODEL, 4, 2, 16, VOCAB,
        thinking=True, validated=True, real_weight_validated=True, **extra,
    )


def _tiny_qwen3(n_layers: int, tok):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    config = Qwen3Config(**_TEXT, num_hidden_layers=n_layers, tie_word_embeddings=True)
    return Qwen3ForCausalLM(config), _spec("tiny-qwen3", "qwen3", n_layers, vision=False)


def _tiny_qwen3_5(n_layers: int, tok):
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    types = ["linear_attention" if i % 2 == 0 else "full_attention" for i in range(n_layers)]
    config = Qwen3_5Config(
        text_config=dict(
            **_TEXT, num_hidden_layers=n_layers, layer_types=types, linear_key_head_dim=16,
            linear_value_head_dim=16, linear_num_key_heads=2, linear_num_value_heads=4,
        ),
        vision_config=dict(
            depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=D_MODEL,
            patch_size=4, num_position_embeddings=64,
        ),
        **{f"{k}_token_id": tok.convert_tokens_to_ids(f"<|{k}|>") for k in ("vision_start", "vision_end")},
        image_token_id=tok.convert_tokens_to_ids("<|image_pad|>"),
        video_token_id=tok.convert_tokens_to_ids("<|video_pad|>"),
    )
    attention = tuple(i for i, t in enumerate(types) if t == "full_attention")
    spec = _spec("tiny-qwen3.5", "qwen3_5", n_layers, vision=True, attention_layers=attention)
    return Qwen3_5ForConditionalGeneration(config), spec


_BUILDERS = {"qwen3": _tiny_qwen3, "qwen3_5": _tiny_qwen3_5}


def tiny_loaded(family: str = "qwen3", n_layers: int = 3, seed: int = 0) -> Loaded:
    """A random-weight model of ``family`` (fp32, CPU, eval mode) with the tiny tokenizer.

    ``qwen3`` is the default dense stack. ``qwen3_5`` alternates Gated DeltaNet
    and softmax attention and carries a one-block vision tower, for testing the
    hybrid and image-text paths.
    """
    if family not in _BUILDERS:
        raise KeyError(f"no tiny model for {family!r}; choose from {sorted(_BUILDERS)}")
    if not 2 <= n_layers <= 4:
        raise ValueError("tiny models have 2 to 4 layers")
    tok = tiny_tokenizer()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model, spec = _BUILDERS[family](n_layers, tok)
    model = model.to(torch.float32).eval()
    return Loaded(model=model, tokenizer=tok, adapter=get_adapter(family), spec=spec)


def tiny_image_inputs(loaded: Loaded, text: str = "describe", grid=(1, 4, 4), seed: int = 0):
    """Model kwargs for one random image in a tiny ``qwen3_5`` prompt, laid out as the
    Qwen3.5 processor lays them out (``input_ids``, ``mm_token_type_ids``,
    ``pixel_values``, ``image_grid_thw``)."""
    vision = loaded.model.config.vision_config
    t, h, w = grid
    n_image = t * h * w // vision.spatial_merge_size**2
    patch = vision.in_channels * vision.temporal_patch_size * vision.patch_size**2
    content = f"<|vision_start|>{'<|image_pad|>' * n_image}<|vision_end|>{text}"
    chat = loaded.adapter.chat_text(loaded.tokenizer, content)
    ids = torch.tensor([loaded.tokenizer.encode(chat, add_special_tokens=False)])
    gen = torch.Generator().manual_seed(seed)
    pixels = torch.randn(t * h * w, patch, generator=gen)
    types = (ids == loaded.model.config.image_token_id).int()
    return dict(input_ids=ids, mm_token_type_ids=types, pixel_values=pixels,
                image_grid_thw=torch.tensor([list(grid)]))
