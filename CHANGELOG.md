# Changelog

## 0.1.0 (alpha)

Tenet is a platform for changing and measuring how a language model behaves.
The draft `*.tenet.safetensors` format stores changes in a steering file.
You can switch or combine files for each request while sharing the same base
weights.

- Extract a steering file from examples or recover a change from edited weights.
- Inspect which layers change and tune the strength of the effect.
- Evaluate the result against the original model and a system prompt. Compare
  behavior, capability and unwanted changes on the same prompts.
- Export files for other runtimes or convert supported edits to a LoRA adapter
  or a merged checkpoint.
- Serve chat through an OpenAI-compatible API.
- Browse the model catalog with `tenet models list` and download a base with `tenet models pull NAME`.
- Use the [command line](docs/cli.md), Python SDK or [local web app](docs/install.md#web-app).
  The redesigned app groups work into Compute, Create, Try and Library.
  Load, switch or unload a model and try new workspace files without restarting.

The [release package](docs/install.md#building-a-distribution) includes the
browser interface and synthetic examples. Model weights are separate.
The repository includes one [preset](docs/presets.md#shipped-files), `concise`,
which shortens Qwen3.5-4B replies. It includes no refusal-removal preset.
