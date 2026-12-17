"""Tiny random-weight stand-ins for Ministral 3 3B, built from its pinned config and template.

The config (1.6 KB) and chat template (14.5 KB) are copies of the pinned revision's files; the
tokenizer is a byte-level stand-in with Mistral's special tokens. No weights are downloaded.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import torch
import transformers as tf

from tenet.engine.families import get_adapter
from tenet.engine.load import Loaded
from tenet.engine.models import MODELS

DATA = Path(__file__).parent / "data"
SPEC = MODELS["ministral-3-3b"]
CONFIG = json.loads((DATA / "ministral-3-3b-instruct-2512-bf16.config.json").read_text())
TEMPLATE = (DATA / "ministral-3-3b-instruct-2512-bf16.chat_template.jinja").read_text()
SPECIAL = ("<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
           "[TOOL_CALLS]", "[ARGS]", "[IMG]", "<pad>")
TINY = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4,
            num_key_value_heads=2, head_dim=16, vocab_size=272)


def config(**text) -> tf.Mistral3Config:
    """The pinned config; with ``text`` overrides, a tiny model of the same layout."""
    raw = json.loads(json.dumps(CONFIG))
    raw["text_config"].update(text)
    if text:
        raw["vision_config"].update(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                    num_attention_heads=2, head_dim=16, image_size=56)
    return tf.Mistral3Config(**{k: v for k, v in raw.items() if k not in ("architectures", "model_type")})


def tiny_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    core = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(alphabet)}, merges=[]))
    core.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    core.decoder = decoders.ByteLevel()
    return tf.PreTrainedTokenizerFast(
        tokenizer_object=core, bos_token="<s>", eos_token="</s>", unk_token="<unk>",
        pad_token="<pad>", additional_special_tokens=list(SPECIAL), chat_template=TEMPLATE)


def tiny_loaded(seed: int = 0) -> Loaded:
    """A three-block random Mistral3ForConditionalGeneration in fp32 on CPU."""
    tok = tiny_tokenizer()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = tf.Mistral3ForConditionalGeneration(config(**TINY)).eval()
    spec = dataclasses.replace(SPEC, name="tiny-ministral", hf_repo="local/tiny-ministral", revision=None,
                               n_layers=3, d_model=64, n_heads=4, n_kv_heads=2, head_dim=16, vocab_size=272,
                               chat_template_digest=None)
    return Loaded(model=model, tokenizer=tok, adapter=get_adapter("mistral3"), spec=spec)
