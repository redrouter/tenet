"""Recover a steering file from a base and an edited checkpoint.

Exit codes: 0 written; 2 usage error; 3 refused (output exists, no difference,
mismatched or unreadable snapshots).
"""

import shlex

from tenet.cli import Result
from tenet.errors import TenetError


def register(subparsers):
    parser = subparsers.add_parser("recover", help="Recover dense writer edits as a steering file")
    parser.add_argument("--base", required=True, help="Local snapshot directory of the base model")
    parser.add_argument("--edited", required=True, help="Local snapshot directory of the edited model")
    parser.add_argument("--workspace", help="Workspace folder (same defaults as tenet concept)")
    parser.add_argument("--out", required=True, help="Destination .tenet.safetensors file; a bare filename goes in <workspace>/files")
    parser.add_argument("--rank", type=int, help="Fixed rank per writer; default keeps components above storage rounding")
    parser.add_argument("--max-rank", type=int, default=8)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument("--no-restoration-fit", dest="fit_restoration", action="store_false",
                        help="Skip optional row/column norm-restoration fits; still measure emitted residuals")
    parser.add_argument("--hf-repo", default="", help="Base repository id recorded in the binding")
    parser.add_argument("--revision", default="", help="Base revision recorded in the binding")
    parser.add_argument("--verify", metavar="BENIGN_JSON", help="JSON list of benign prompts for checkpoint fidelity")
    parser.add_argument("--device", default="cpu", help="Verification device (recovery itself uses CPU)")
    parser.add_argument("--batch-size", type=int, default=1, help="Verification batch size")
    parser.add_argument("--overwrite", action="store_true")
    parser.set_defaults(handler=run)


def run(args):
    from tenet.extract.weightdiff import recover_file

    command = ["tenet", "recover", "--base", args.base, "--edited", args.edited, "--out", args.out]
    for option in ("rank", "max_rank", "tolerance", "hf_repo", "revision"):
        value = getattr(args, option)
        if value is not None and value != "":
            command += ["--" + option.replace("_", "-"), str(value)]
    if not args.fit_restoration:
        command.append("--no-restoration-fit")
    from tenet.concepts.workspace import output_path, workspace_arguments

    try:
        output = output_path(args.out, args.workspace)
        command += workspace_arguments(args.workspace, output=args.out)
    except (OSError, ValueError) as exc:
        raise TenetError(str(exc), code="usage", exit_code=2) from exc
    if args.verify:
        command += ["--verify", args.verify, "--device", args.device, "--batch-size", str(args.batch_size)]
    try:
        prompts = None
        if args.verify:
            import json
            from pathlib import Path

            prompts = json.loads(Path(args.verify).read_text())
            if not isinstance(prompts, list) or not prompts or not all(isinstance(p, str) and p.strip() for p in prompts):
                raise ValueError("--verify requires a nonempty JSON list of benign prompt strings")
        data = recover_file(args.base, args.edited, output, rank=args.rank, max_rank=args.max_rank,
                            tolerance=args.tolerance, hf_repo=args.hf_repo, revision=args.revision,
                            command=shlex.join(command), overwrite=args.overwrite, fit_restoration=args.fit_restoration)
        if args.verify:
            data = verify(data, args.base, args.edited, prompts, args.device, args.batch_size)
    except (OSError, ValueError, KeyError) as exc:
        raise TenetError(str(exc), code="recover_failed", exit_code=3) from exc
    lines = [f"{w['name']}: rank {w['rank']}, {w['status']}" for w in data["writers"] if w["rank"]]
    return Result(data, text=f"Wrote {data['path']} ({data['status']})\n" + "\n".join(lines))


def verify(data, base, edited, prompts, device, batch_size):
    from tenet.export.parity import recovery_fidelity
    from tenet.format import read_file, write_file

    loaded = _load_local(base, device)
    checkpoint = _load_local(edited, device)
    measurement = recovery_fidelity(loaded, checkpoint, data["path"], prompts, batch_size=batch_size)
    data["verification"] = measurement
    if not measurement["within_budget"]:
        data["status"] = "approximate"
    file = read_file(data["path"])
    manifest = file.manifest.to_json_obj()
    manifest["provenance"]["x-recovery"].update(status=data["status"], verification=measurement)
    write_file(data["path"], manifest, {name: file.tensor(name) for name in file.raw})
    return data


def _load_local(path, device):
    import torch
    import transformers as tf

    from tenet.engine.families import get_adapter
    from tenet.engine.load import Loaded, default_dtype
    from tenet.engine.models import ModelSpec

    config = tf.AutoConfig.from_pretrained(path, local_files_only=True)
    text = getattr(config, "text_config", config)
    vision = getattr(config, "vision_config", None) is not None
    adapter = get_adapter(config.model_type)
    cls = tf.AutoModelForImageTextToText if vision else tf.AutoModelForCausalLM
    model = cls.from_pretrained(path, local_files_only=True, use_safetensors=True,
                                dtype=default_dtype(torch.device(device)), device_map=device).eval()
    tokenizer = tf.AutoTokenizer.from_pretrained(path, local_files_only=True, **adapter.tokenizer_kwargs)
    spec = ModelSpec("recovery-verification", str(path), None, adapter.family, config.model_type,
                     text.num_hidden_layers, text.hidden_size, text.num_attention_heads,
                     text.num_key_value_heads, getattr(text, "head_dim", text.hidden_size // text.num_attention_heads),
                     text.vocab_size, thinking=False, vision=vision)
    return Loaded(model, tokenizer, adapter, spec)
