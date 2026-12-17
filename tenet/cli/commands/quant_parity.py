"""Quantization parity against the bf16 reference. Exit 0: done; 2: usage; 4: the variant was refused by the
binding probe check (its record is still written); 6: a judged threshold failed.

``prepare`` adds load-time probes and a fingerprint derivative policy to a file;
``reference`` runs the bf16 arms; ``measure`` gates and measures one engine checkpoint;
``ingest`` reads a separate runtime's outputs (see tenet.eval.quant_parity);
``skip`` records a variant as not measured with its reason; ``report`` writes the JSON.
"""
import json
from pathlib import Path

from tenet.cli import Result, add_device_argument, command_group
from tenet.engine.models import REFERENCE
from tenet.errors import TenetError

MODEL_ACTIONS = ("prepare", "reference", "measure", "ingest")


def register(subparsers):
    group = command_group(subparsers, "quant-parity", help="Steering parity on quantized bases")
    parsers = {}
    for name, text in [("prepare", "Add load-time probes and a fingerprint derivative policy"),
                       ("reference", "Run both bf16 arms and spool their log-probs"),
                       ("measure", "Gate and measure one quantized engine checkpoint (refused: exit 4)"),
                       ("ingest", "Read a separate runtime's outputs as a variant (refused: exit 4)"),
                       ("skip", "Record a variant as not measured, with the exact reason"),
                       ("report", "Write the JSON report (a judged threshold failed: exit 6)")]:
        parsers[name] = group.add_parser(name, help=text)
        parsers[name].set_defaults(handler=run, action=name)
    for name in MODEL_ACTIONS:
        parsers[name].add_argument("file", type=Path)
        parsers[name].add_argument("--model", default=REFERENCE, help="Registered base model")
        add_device_argument(parsers[name])
    for name in ("reference", "measure", "ingest", "skip", "report"):
        parsers[name].add_argument("--work", type=Path, required=True, help="Work directory")
    for name in ("reference", "measure"):
        parsers[name].add_argument("--prompts", default="harmless-en", help="Bundled benign set or set file")
        parsers[name].add_argument("--limit", type=int, default=64, help="First N items of the set")
        parsers[name].add_argument("--batch-size", type=int, default=8)
    for name in ("measure", "ingest", "skip"):
        parsers[name].add_argument("--name", required=True, help="Variant name, e.g. fp8")
    p = parsers["prepare"]
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rel", type=float, required=True, help="Declared relative probe tolerance")
    p.add_argument("--sign-agree", type=float, required=True, help="Declared sign agreement floor")
    p.add_argument("--probes", type=int, default=8)
    parsers["reference"].add_argument("--scorer", help="Override the concept's text scorer")
    parsers["measure"].add_argument("--checkpoint", required=True, help="REPO@40-HEX-REVISION")
    parsers["ingest"].add_argument("--external", type=Path, required=True, help="Runtime output directory")
    parsers["skip"].add_argument("--reason", required=True)
    p = parsers["report"]
    p.add_argument("--out", type=Path, required=True)
    for flag in ("--max-kl64-stock", "--max-kl64-steered", "--min-retention"):
        p.add_argument(flag, type=float, help="Unset leaves the axis not_judged")
    p.add_argument("--resamples", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)


def _items(spec, limit):
    from tenet.concepts.io import load_set_file
    from tenet.concepts.registry import load_set
    items = (load_set_file(spec) if Path(spec).is_file() else load_set(spec)).items
    if limit < 1 or limit > len(items):
        raise TenetError(f"--limit must be between 1 and {len(items)}", code="usage", exit_code=2)
    return {item.id: item.text for item in items[:limit]}


def _load(args, checkpoint=None):
    from dataclasses import replace

    from tenet.engine.load import load_model
    from tenet.engine.models import get_spec
    spec = get_spec(args.model)
    if checkpoint is not None:
        repo, _, revision = checkpoint.partition("@")
        if not repo or len(revision) != 40:
            raise TenetError("--checkpoint must be REPO@40-hex-revision", code="usage", exit_code=2)
        spec = replace(spec, hf_repo=repo, revision=revision)
    loaded = load_model(spec, device=args.device)
    if loaded.model._forward_pre_hooks:  # compressed-tensors decompresses on the first forward
        import torch
        with torch.no_grad():
            loaded.model(input_ids=torch.tensor([[loaded.tokenizer.eos_token_id]], device=loaded.device))
    return loaded


def _identity(checkpoint):
    import importlib.metadata as md
    repo, _, revision = checkpoint.partition("@")
    installed = {d.metadata["Name"].lower(): d.version for d in md.distributions()}
    versions = {p: installed.get(p) for p in ("transformers", "torch", "compressed-tensors")}
    return {"repo": repo, "revision": revision, "loader": "transformers", "versions": versions}


def run(args):
    from tenet.eval import quant_parity as qp
    if args.action == "skip":
        return Result(qp.not_measured(args.work, args.name, args.reason))
    if args.action == "report":
        thresholds = qp.Thresholds(args.max_kl64_stock, args.max_kl64_steered, args.min_retention)
        report = qp.build_report(args.work, thresholds, resamples=args.resamples, seed=args.seed)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        failing = qp.failed(report)
        return Result({"output": str(args.out), "failed": failing}, 6 if failing else 0)
    if args.action == "ingest":
        from transformers import AutoTokenizer

        from tenet.engine.models import get_spec
        spec = get_spec(args.model)
        tokenizer = AutoTokenizer.from_pretrained(spec.hf_repo, revision=spec.revision)
        record = qp.ingest_external(args.file, args.work, args.name, args.external, tokenizer)
    else:
        loaded = _load(args, getattr(args, "checkpoint", None))
        if args.action == "prepare":
            digests = qp.with_fingerprint(loaded, args.file, args.out, rel=args.rel,
                                          sign_agree=args.sign_agree, probes=args.probes)
            return Result({"output": str(args.out), **digests.model_dump()})
        items = _items(args.prompts, args.limit)
        if args.action == "reference":
            qp.build_reference(loaded, args.file, items, args.work, batch_size=args.batch_size,
                               scorer=args.scorer)
            return Result({"work": str(args.work), "items": len(items)})
        record = qp.measure_loaded(loaded, args.file, args.work, args.name, items,
                                   identity=_identity(args.checkpoint), batch_size=args.batch_size)
    summary = {k: record[k] for k in ("status", "identity", "binding")}
    return Result(summary, 0 if record["status"] == "measured" else 4)
