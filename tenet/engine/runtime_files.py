"""Runtime files for the immutable revisions in models.py.

Recorded from HfApi.model_info(revision=..., files_metadata=True) on 2026-12-16.
Sizes are sibling.size in bytes. Parameter counts are safetensors.total across
all stored dtypes, excluding file headers. Recheck both when changing a pin.

Transformers 5.27 loads tokenizer.json and tokenizer_config.json for all four.
The Qwen3 templates are embedded, the other two use chat_template.jinja.
load_model uses AutoTokenizer, so separate image/video processors, alternate
vocabularies and legacy special-token maps are unnecessary.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class RuntimeFiles:
    parameters: int
    sizes: dict[str, int]

    @property
    def download_bytes(self) -> int:
        return sum(self.sizes.values())

    @property
    def weights_bytes(self) -> int:
        return sum(size for name, size in self.sizes.items() if name.endswith(".safetensors"))


RUNTIME_FILES = {
    ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"): RuntimeFiles(
        parameters=4_659_865_088,
        sizes={
            "chat_template.jinja": 7_756,
            "config.json": 3_161,
            "model.safetensors-00001-of-00002.safetensors": 5_329_398_688,
            "model.safetensors-00002-of-00002.safetensors": 3_990_429_408,
            "model.safetensors.index.json": 76_196,
            "tokenizer.json": 12_807_982,
            "tokenizer_config.json": 16_710,
        },
    ),
    ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"): RuntimeFiles(
        parameters=2_031_739_904,
        sizes={
            "config.json": 726,
            "generation_config.json": 239,
            "model-00001-of-00002.safetensors": 3_441_185_608,
            "model-00002-of-00002.safetensors": 622_329_984,
            "model.safetensors.index.json": 25_605,
            "tokenizer.json": 11_422_654,
            "tokenizer_config.json": 9_732,
        },
    ),
    ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"): RuntimeFiles(
        parameters=751_632_384,
        sizes={
            "config.json": 726,
            "generation_config.json": 239,
            "model.safetensors": 1_503_300_328,
            "tokenizer.json": 11_422_654,
            "tokenizer_config.json": 9_732,
        },
    ),
    ("mistralai/Ministral-3-3B-Instruct-2512-BF16", "ef287ce8b4b5f858eaf679e9d6402265beb8624f"): RuntimeFiles(
        parameters=3_849_090_048,
        sizes={
            "chat_template.jinja": 14_529,
            "config.json": 1_579,
            "generation_config.json": 131,
            "model-00001-of-00002.safetensors": 4_967_581_832,
            "model-00002-of-00002.safetensors": 2_730_659_224,
            "model.safetensors.index.json": 45_577,
            "tokenizer.json": 17_078_128,
            "tokenizer_config.json": 198_834,
        },
    ),
}
