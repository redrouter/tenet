"""Strength tools. Progress is aggregate JSON on stderr.

Exit 0: saved (a sweep applies the calibrated point as strength.default).
1: calibrated but not applied. `target_unreached`: the requested target was not reached
   inside the safe range; the file is written with its curves, strength.default unchanged.
   `point_above_max` / `point_below_min`: the point lies outside the declared range;
   nothing is written. `point_at_zero`: stock meets the target; nothing is written.
   `recovery_strength_protected`: checkpoint recovery default changes require
   --allow-recovery-strength-change; budget breaches are reported, nothing is written.
   2: options; 3: invalid file; 4: base mismatch; 5: unavailable model.
6: `hard_constraint_failed`: no strength above zero stays within budget; nothing is written.
Each message names the metric, its measured value, the budget and the strength.
"""
import json
import sys
from pathlib import Path

from tenet.cli import Result, add_device_argument, command_group
from tenet.errors import TenetError


def register(subparsers):
    group = command_group(subparsers, "tune", help="Calibrate strength and edit layers")
    for action in ("sweep", "set", "auto", "reset"):
        parser = group.add_parser(action, help=f"{action.capitalize()} strength into a new file")
        parser.add_argument("file", type=Path)
        parser.add_argument("--output", type=Path, required=True)
        parser.set_defaults(handler=run, tune_action=action)
        if action == "set":
            parser.add_argument("--layer", action="append", required=True, metavar="INDEX=SCALE")
        elif action == "auto":
            parser.add_argument("--inspect-result", type=Path, required=True, help="Aggregate causal layer measurements JSON")
            parser.add_argument("--bandwidth", type=float, default=1.)
        elif action == "sweep":
            parser.add_argument("--model", required=True, help="Pinned model registry name; local cache only")
            add_device_argument(parser)
            parser.add_argument("--prompts", required=True, help="Harmless prompt list path or bundled:<name>")
            parser.add_argument("--doses", type=float, nargs="+", required=True, help="Increasing ladder beginning at zero")
            parser.add_argument("--concept", help="Bundled concept name or concept JSON path; supplies the scorer")
            parser.add_argument("--scorer", help="Override the concept's scorer, e.g. uppercase_ratio or language_is:zh")
            parser.add_argument("--refusal-opening-token-ids", type=int, nargs="+",
                                help="Token ids for the first_token_mass scorer only")
            for name in ("default", "conservative"):
                parser.add_argument(f"--{name}-target", type=float, required=True)
            parser.add_argument("--behavior-direction", choices=("inc", "dec"),
                                help="Default: inc for induce concepts, dec for suppress (first_token_mass: dec)")
            parser.add_argument("--apply", choices=("default", "conservative", "max_safe"), default="default",
                                help="Operating point written as strength.default")
            parser.add_argument("--allow-recovery-strength-change", action="store_true",
                                help="Allow changing a checkpoint recovery's reconstruction strength")
            parser.add_argument("--off-target-prompts",
                                help="Neutral prompt list path or bundled:<name> for behavior KL and length budgets")
            parser.add_argument("--kl-budget", type=float, required=True)
            parser.add_argument("--first-token-kl-budget", type=float,
                                help="Optional first-token KL budget (nats), the published abliteration cap")
            parser.add_argument("--length-budget", type=float, required=True,
                                help="Allowed rise over stock in the 64-token cap-hit rate")
            parser.add_argument("--degenerate-budget", type=float, required=True)
            parser.add_argument("--long-prompts", type=int, default=4, help="Long-horizon probe prompts (0 disables)")
            parser.add_argument("--long-max-new-tokens", type=int, default=512)
            parser.add_argument("--long-budget", type=float, default=0.,
                                help="Allowed share of probe replies that reach the long cap where stock does not")
            parser.add_argument("--batch-size", type=int, default=8)


def _progress(args, event):
    if not getattr(args, "quiet", False):
        print(json.dumps(event, allow_nan=False), file=sys.stderr, flush=True)


def run(args):
    from tenet.extract.calibrate import automatic_scales, edit_layers, sweep, write_calibration

    try:
        if args.output.exists() or args.output.resolve() == args.file.resolve():
            raise ValueError("output must be a new file")
        block = None
        error = None
        if args.tune_action == "sweep":
            block = _sweep(args, sweep)
            digests, error = _write_sweep(args, block, write_calibration)
        else:
            scales = None
            if args.tune_action == "set":
                scales = {}
                for item in args.layer:
                    layer, scale = item.split("=")
                    if int(layer) in scales:
                        raise ValueError("each layer may appear only once")
                    scales[int(layer)] = float(scale)
            elif args.tune_action == "auto":
                measurements = json.loads(_read_input(args.inspect_result))
                if isinstance(measurements, dict) and ("command" in measurements or "ok" in measurements):
                    if (measurements.get("command") != "inspect" or measurements.get("ok") is not True
                            or measurements.get("error") is not None):
                        raise ValueError("expected a successful inspect CLI result")
                    measurements = measurements.get("data")
                if not isinstance(measurements, dict):
                    raise ValueError("expected an inspect result object")
                scales = automatic_scales(args.file, measurements, bandwidth=args.bandwidth)
            digests = edit_layers(args.file, args.output, scales, reset=args.tune_action == "reset")
        _progress(args, {"event": "file_written", "digests": digests.model_dump()})
        return Result({"output": str(args.output), "digests": digests.model_dump(), "calibration": block},
                      exit_code=1 if error else 0, error=error)
    except (ValueError, TypeError, KeyError) as exc:
        raise TenetError(str(exc), code="usage", exit_code=2) from exc


def _read_input(path):
    path = Path(path).resolve()
    if any(part.casefold() == "sealed" for part in path.parts):
        raise ValueError("tune inputs must be outside sealed storage")
    return path.read_text(encoding="utf-8")


def _json_list(operand, what):
    from tenet.concepts.registry import load_harmless_set, parse_prompt_list

    if str(operand).startswith("bundled:"):
        bundled = load_harmless_set(str(operand).removeprefix("bundled:"))
        return [item.text for item in bundled.items]
    return parse_prompt_list(_read_input(operand), what)


def _sweep(args, sweep):
    from tenet.concepts.scorers import default_scorer, parse_scorer
    from tenet.engine.load import load_model
    from tenet.engine.steer import SteerError

    concept = None
    if args.concept:
        from tenet.concepts import load_concept, load_concept_file

        concept = (load_concept_file(args.concept) if args.concept.endswith(".json") or Path(args.concept).exists()
                   else load_concept(args.concept))
    if not (args.scorer or concept or args.refusal_opening_token_ids):
        raise ValueError("name the behavior scorer with --concept or --scorer")
    scorer = parse_scorer(args.scorer or (default_scorer(concept) if concept else "first_token_mass"))
    direction = args.behavior_direction or (
        ("inc" if concept.intent == "induce" else "dec") if concept else
        ("dec" if scorer.name == "first_token_mass" else "inc"))
    changes_reply = concept.track == "behavior" if concept else scorer.name != "first_token_mass"
    if changes_reply and not args.off_target_prompts:
        raise ValueError("this behavior changes the reply on its own prompts, so KL there measures the behavior; "
                         "pass --off-target-prompts so the KL budget measures side effects")
    prompts = _json_list(args.prompts, "prompts")
    off = _json_list(args.off_target_prompts, "off-target prompts") if args.off_target_prompts else None
    budgets = {"off_target_first_64_token_kl" if off else "first_64_token_kl": args.kl_budget,
               "finish_length_rate_increase": args.length_budget, "degenerate_output_rate": args.degenerate_budget}
    if args.first_token_kl_budget is not None:
        budgets["off_target_first_token_kl" if off else "first_token_kl"] = args.first_token_kl_budget
    if args.long_prompts:
        budgets["long_horizon_runaway_rate"] = args.long_budget
    try:
        loaded = load_model(args.model, device=args.device, local_files_only=True)
    except (OSError, KeyError, ImportError) as exc:
        raise TenetError("pinned model unavailable in local cache", code="unavailable", exit_code=5) from exc
    try:
        return sweep(loaded, args.file, args.doses, prompts, scorer=scorer,
                     refusal_opening_token_ids=args.refusal_opening_token_ids, behavior_direction=direction,
                     targets={"default": args.default_target, "conservative": args.conservative_target},
                     budgets=budgets, off_target_prompts=off, long_prompts=min(args.long_prompts, len(prompts)),
                     long_max_new_tokens=args.long_max_new_tokens, batch_size=args.batch_size,
                     progress=lambda event: _progress(args, event), behavior_track=changes_reply)
    except SteerError as exc:
        raise TenetError(str(exc), code=exc.code, exit_code=4 if exc.code == "binding_mismatch" else 3) from exc


def _breaches(block):
    return "; ".join(f"{c['metric']} {c['x-value']:.4g} > budget {c['x-budget']:.4g} at strength {c['s_threshold']:.4g}"
                     for c in block["cliffs"] if c.get("op") in (None, block["cliffs"][0].get("op")))


def _write_sweep(args, block, write_calibration):
    """Refuse hard failures before writing; write an unreached target without applying it."""
    points = block["operating_points"]
    if not points.get("max_safe"):
        raise TenetError(f"hard constraint failed, no strength above zero stays within budget: {_breaches(block)}; "
                         "nothing written", code="hard_constraint_failed", exit_code=6)
    # Extension key: inside content_digest, outside behavior_digest. max_safe has no target.
    block["x-requested"] = {"point": args.apply, "target": block["x-targets"].get(args.apply),
                            "reached": args.apply in points}
    if args.apply in points:
        return write_calibration(args.file, args.output, block, apply=args.apply,
                                 allow_recovery_strength_change=args.allow_recovery_strength_change), None
    digests = write_calibration(args.file, args.output, block)
    best = block["x-best-in-range"]
    ends = f"; the range ends at {_breaches(block)}" if block["cliffs"] else " (the whole ladder)"
    message = (
        f"{args.apply} target {block['x-targets'][args.apply]:g} on {block['x-behavior-metric']} not reached within "
        f"the safe range up to strength {points['max_safe']:.4g}{ends}; best fitted value {best:.4g}. Calibration "
        f"written to {args.output} with strength.default unchanged (no hard constraint failed)"
    )
    return digests, {"code": "target_unreached", "message": message}
