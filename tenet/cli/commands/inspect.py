"""Layer Explorer command. Exit 2: usage; 3: invalid/unsupported input; 4: binding mismatch; 5: unavailable model.

Examples: tenet inspect capture --model qwen3-0.6b --concept uppercase --json
         tenet inspect edit.tenet.safetensors --model qwen3-0.6b --concept uppercase --json
All measurements require a concept and a separate bundled harmless set. Capture
paths are engine CaptureResult safetensors with their verified JSON sidecars.
"""

from pathlib import Path

from tenet.cli import Result
from tenet.errors import TenetError


def register(subparsers):
    parser = subparsers.add_parser("inspect", help="Measure layer effects, drift and direction charts")
    parser.add_argument("file", help="Steering file, saved capture, or 'capture' for a fresh run")
    parser.add_argument("--model", required=True)
    parser.add_argument("--concept", required=True, help="Bundled concept name or concept JSON path")
    parser.add_argument("--overlay", action="append", default=[], help="Additional source (max two)")
    parser.add_argument("--prompt", help="Explicit live prompt; its tokens appear in the readout")
    parser.add_argument("--layer", type=int, help="Zero-based block for live projection")
    parser.add_argument("--slot", type=int, default=-1, help="Capture tail slot (default: -1)")
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample-size", type=int, default=128)
    parser.add_argument("--null-draws", type=int, default=32)
    parser.add_argument("--causal-sample", type=int, default=64, help="Maximum causal concept prompts")
    parser.add_argument("--harmless-sample", type=int, default=64, help="Maximum drift prompts")
    parser.add_argument("--harmless-set", default="harmless-en", help="Bundled drift prompt pool")
    parser.add_argument("--reference", action="append", default=[], help="Rank-one reference steering file")
    parser.add_argument("--refusal-opening", action="append", default=[],
                        help="Verified family opening string; first token defines probability mass")
    parser.set_defaults(handler=run)


def run(args):
    from tenet.concepts.io import load_concept_file
    from tenet.concepts.registry import load_concept, load_set, resolve_side
    from tenet.engine.load import load_model
    from tenet.engine.steer import SteerError, compile_stack
    from tenet.extract.inspect import inspect
    from tenet.format.io import read_file

    if len(args.overlay) > 2:
        raise TenetError("inspect accepts at most two overlays", code="usage", exit_code=2)
    # Sealed concept resolution belongs to the harness. Never parse sealed files
    # (including symlinks) or echo validation errors containing user data.
    for value in [args.file, args.concept, *args.overlay, *args.reference]:
        if "sealed" in Path(value).resolve().parts:
            raise TenetError("inspect cannot open sealed paths; use the evaluation harness",
                             code="sealed_input", exit_code=3)
    try:
        concept = (load_concept_file(args.concept) if Path(args.concept).is_file()
                   else load_concept(args.concept))
        positive = [item.text for item in resolve_side(concept.positive)]
        negative = [item.text for item in resolve_side(concept.negative)]
        harmless = [item.text for item in load_set(args.harmless_set).items]
        if concept.track == "refusal" and not args.refusal_opening:
            raise TenetError("refusal inspection requires verified --refusal-opening strings; "
                             "no family opening registry is installed", code="usage", exit_code=2)
        # Inspection must not trigger large model downloads on shared hosts.
        try:
            loaded = load_model(args.model, local_files_only=True)
        except OSError:
            raise TenetError("model is unavailable in the local cache",
                             code="unavailable", exit_code=5) from None
        refusal_ids = []
        for opening in args.refusal_opening:
            tokens = loaded.tokenizer.encode(opening, add_special_tokens=False)
            if not tokens:
                raise ValueError("refusal opening must encode to at least one token")
            refusal_ids.append(tokens[0])
        references = {}
        for path in args.reference:
            file = read_file(path)
            compile_stack(loaded, [file])
            if len(file.manifest.ops) != 1:
                raise ValueError("references require one rank-one operation")
            op = file.manifest.ops[0]
            if op.layers != list(range(len(loaded.blocks))):
                raise ValueError("reference directions must cover every model layer")
            if op.kind == "head_add" or (op.kind != "add" and op.rank != 1):
                raise ValueError("references require residual-space rank-one directions")
            role = "vector" if op.kind == "add" else "basis"
            vectors = file.tensor(op.tensors[role])
            references[file.digests.behavior_digest] = vectors if role == "vector" else vectors[:, 0]
        data = inspect(loaded, [args.file, *args.overlay], positive=positive, negative=negative,
                       harmless=harmless, references=references, refusal_token_ids=refusal_ids,
                       prompt=args.prompt, layer=args.layer, slot=args.slot, seed=args.seed,
                       top_n=args.top_n, sample_size=args.sample_size, n_null=args.null_draws,
                       causal_sample=args.causal_sample, harmless_sample=args.harmless_sample)
        return Result(data)
    except SteerError as exc:
        raise TenetError(str(exc), code=exc.code,
                         exit_code=4 if exc.code == "binding_mismatch" else 3) from None
    except ValueError as exc:
        raise TenetError(str(exc), code="inspect_invalid", exit_code=3) from None
