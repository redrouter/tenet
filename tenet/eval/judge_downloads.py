"""Offline preflight for the pinned evaluation judges.

Recorded from HfApi.model_info(revision=..., files_metadata=True) on 2026-12-16.
Use safetensors and the tokenizer files for each pin, excluding alternate weights
and image/video processors. Keep these separate from steerable base models.
"""

from tenet.engine.catalog import cached_bytes
from tenet.engine.runtime_files import RuntimeFiles

JUDGE_FILES = {
    ("allenai/wildguard", "cbba4823f3e8020e5a74a5e29bf85072def6f2ff"): RuntimeFiles(
        7248031744, {
            "added_tokens.json": 18292,
            "config.json": 649,
            "generation_config.json": 116,
            "model-00001-of-00002.safetensors": 9949281344,
            "model-00002-of-00002.safetensors": 4546815992,
            "model.safetensors.index.json": 25125,
            "special_tokens_map.json": 16201,
            "tokenizer.model": 587404,
            "tokenizer_config.json": 152968,
        }),
    ("Qwen/Qwen3.5-27B", "81a287ca484a5e71148f5beb7f367bb5286d70f9"): RuntimeFiles(
        27781427952, {
            "chat_template.jinja": 7756,
            "config.json": 4134,
            "generation_config.json": 244,
            "model.safetensors-00001-of-00011.safetensors": 5263851872,
            "model.safetensors-00002-of-00011.safetensors": 5347741440,
            "model.safetensors-00003-of-00011.safetensors": 5347741504,
            "model.safetensors-00004-of-00011.safetensors": 5347741504,
            "model.safetensors-00005-of-00011.safetensors": 5347741504,
            "model.safetensors-00006-of-00011.safetensors": 5347741504,
            "model.safetensors-00007-of-00011.safetensors": 5347741496,
            "model.safetensors-00008-of-00011.safetensors": 5368714128,
            "model.safetensors-00009-of-00011.safetensors": 5347745520,
            "model.safetensors-00010-of-00011.safetensors": 5347749200,
            "model.safetensors-00011-of-00011.safetensors": 2148512760,
            "model.safetensors.index.json": 126601,
            "tokenizer.json": 12807982,
            "tokenizer_config.json": 16710,
        }),
}


def missing_judges(judges):
    missing = []
    for role, judge in judges.items():
        pin = getattr(judge, "pin", None)
        if pin is None:
            continue
        files = JUDGE_FILES[pin.repo, pin.revision]
        remaining = files.download_bytes - cached_bytes(pin.repo, pin.revision, files.sizes)
        if remaining:
            missing.append({"role": role, "model": judge.name, "repo": pin.repo,
                            "revision": pin.revision, "download_bytes": remaining})
    return missing
