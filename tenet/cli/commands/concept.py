"""Concept commands. Exit 0: valid; 3: invalid or refused; 2: usage; 1: I/O or writer failure; 5: unavailable.

`generate` writes a draft pack for review; `accept` marks pairs reviewed and turns a fully reviewed pack into
a concept. `import pairs|transcripts PATH` validates, dedupes and reports counts. List and show never resolve
external sets. Validation reports carry structured metadata only, so uploaded text cannot appear in CLI logs
or job events.
"""

from pathlib import Path

from tenet.cli import Result, add_device_argument, command_group


def register(subparsers):
    group = command_group(subparsers, "concept", help="List, inspect, import and generate concepts")
    for action in ("list", "show", "validate", "import"):
        parser = group.add_parser(action, help=f"{action.capitalize()} concepts (invalid: exit 3)")
        parser.add_argument("--workspace", type=Path, help="Workspace folder (default: ./workspace; container: persistent runs/workspace)")
        parser.set_defaults(handler=run, concept_action=action)
        if action == "show":
            parser.add_argument("name")
        if action in {"validate", "import"}:
            parser.add_argument("form", nargs="?", choices=("pairs", "transcripts"),
                                help="Import with deduplication and counts (pairs, transcripts)")
            parser.add_argument("path", type=Path)
            parser.add_argument("--name", required=action == "import")
            parser.add_argument("--title", required=action == "import")
            parser.add_argument("--kind", choices=("pairs", "transcripts"), default=None)
            parser.add_argument("--language", default="en")
            parser.add_argument("--licence", default="user-provided")
    parser = group.add_parser("generate", help="Draft contrastive pairs from a sentence, for review")
    parser.add_argument("description", help="One sentence describing a benign behavior")
    parser.add_argument("--pairs", type=int, default=32, help="Number of pairs to draft (default 32)")
    parser.add_argument("--out", type=Path, required=True, help="Draft pack path (.json)")
    parser.add_argument("--writer", choices=("local", "openai"), required=True,
                        help="local: the base model via the engine; openai: an OpenAI-compatible endpoint")
    parser.add_argument("--model", help="local: tenet model name; openai: the endpoint's model id")
    parser.add_argument("--base-url", help="OpenAI-compatible endpoint, for example http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key-env", default="OPENAI_API_KEY", help="Environment variable holding the key")
    add_device_argument(parser)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--name", help="Concept name (default: from --out)")
    parser.add_argument("--title")
    parser.add_argument("--intent", choices=("induce", "suppress"), default="induce")
    parser.add_argument("--overwrite", action="store_true")
    parser.set_defaults(handler=run_generate)
    parser = group.add_parser("accept", help="Mark draft pairs reviewed (all or by id)")
    parser.add_argument("path", type=Path, help="Draft pack written by `concept generate`")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--all", action="store_true", help="Accept every pair not rejected")
    choice.add_argument("--id", action="append", dest="ids", help="Accept one pair id (repeatable)")
    parser.add_argument("--reject", action="append", default=[], help="Drop one pair id (repeatable)")
    parser.set_defaults(handler=run_accept)


def _failure(exc, *, invalid_only=False):
    """Structured report only; `invalid_only` maps every non-I/O failure to exit 3."""
    from tenet.app.workspace import validation_report

    report, status = validation_report(exc), 3 if invalid_only else getattr(exc, "exit_code", 3)
    return Result(report, exit_code=1 if report["code"] == "not_found" else status if status in (1, 2, 3, 5) else 3)


def run_generate(args):
    import tenet.concepts.generate as gen
    from tenet.concepts.schema import ConceptError

    try:
        gen.check_description(args.description)  # Before any model load or network call.
        if args.out.suffix != ".json":
            raise ConceptError("--out must end in .json", code="invalid_path", exit_code=2)
        if args.out.exists() and not args.overwrite:
            raise ConceptError("--out exists; pass --overwrite", code="already_exists", exit_code=2)
        if args.writer == "openai":
            writer = gen.OpenAIWriter(args.base_url, args.model, api_key_env=args.api_key_env)
        elif not args.model:
            raise ConceptError("--writer local needs --model", code="writer_unavailable", exit_code=2)
        else:
            from tenet.cli.commands.extract import _load

            writer = gen.LocalWriter(_load(args.model, args.device), seed=args.seed)
        name = args.name or args.out.name.removesuffix(".json").lower()
        pack, report = gen.generate_pack(args.description, args.pairs, writer, name=name, title=args.title, intent=args.intent)
        args.out.write_text(gen.dumps_draft(pack), encoding="utf-8")
    except (ConceptError, OSError) as exc:
        return _failure(exc)
    data = {"path": str(args.out), "status": "draft", "name": pack.name, **report,
            "generator": pack.generator.model_dump(mode="json"),
            "next": f"tenet concept accept {args.out} --all"}
    return Result(data, text=f"Wrote draft {args.out}: {report['generated']} of {report['requested']} pairs; "
                  f"review them, then run: {data['next']}")


def run_accept(args):
    from tenet.concepts.generate import accept, dumps_draft, load_draft
    from tenet.concepts.io import dumps
    from tenet.concepts.schema import ConceptError

    try:
        result, report = accept(load_draft(args.path), None if args.all else args.ids, args.reject)
        args.path.write_text(dumps(result) if report["status"] == "accepted" else dumps_draft(result),
                             encoding="utf-8")
    except (ConceptError, OSError) as exc:
        return _failure(exc)
    return Result({"path": str(args.path), **report})


def run_import(args):
    from tenet.app.workspace import Workspace, concept_document
    from tenet.concepts import list_concepts
    from tenet.concepts.importers import import_pairs, import_transcripts
    from tenet.concepts.io import dumps
    from tenet.concepts.schema import ConceptError

    try:
        workspace = Workspace(args.workspace)
        name = args.name or args.path.stem
        if name in list_concepts():
            raise ConceptError("Bundled name collision", code="bundled_name_conflict", exit_code=3)
        importer = import_pairs if args.form == "pairs" else import_transcripts
        concept, report = importer(args.path, name=name, title=args.title or name,
                                   language=args.language, licence=args.licence)
        if args.concept_action == "import":
            workspace.save("concepts", concept.name + ".json", dumps(concept).encode())
    except (ConceptError, ValueError, OSError) as exc:
        return _failure(exc, invalid_only=True)
    return Result({"valid": True, "report": report, "concept": concept_document(concept),
                   "saved": args.concept_action == "import"})


def run(args):
    from tenet.app.workspace import (
        Workspace,
        check_input_counts,
        concept_document,
        validation_report,
    )
    from tenet.concepts import ConceptError, list_concepts, load_concept_file

    if getattr(args, "form", None):
        if args.kind is not None:
            return Result({"code": "invalid_arguments", "message": "--kind cannot be used with an import form"}, exit_code=2)
        return run_import(args)
    try:
        workspace = Workspace(args.workspace)
        action = args.concept_action
        if action == "list":
            return Result({"concepts": workspace.concepts()})
        if action == "show":
            return Result(workspace.document(args.name, include_items=True))
        if action == "validate" and args.kind is None:
            check_input_counts(args.path, "concept")
            concept = load_concept_file(args.path)
            if concept.name in list_concepts():
                raise ConceptError("Bundled name collision", code="bundled_name_conflict")
            data = concept_document(concept)
            return Result({"valid": True, "concept": data, "required_per_side": 8,
                           "recommended_per_side": 32})
        return Result(workspace.import_concept(args.path, kind=args.kind or "pairs", dry_run=action == "validate",
                      name=args.name or args.path.stem, title=args.title or args.path.stem,
                      language=args.language, licence=args.licence))
    except (ConceptError, ValueError, OSError) as exc:
        report = validation_report(exc)
        return Result(report, exit_code=1 if report["code"] == "not_found" else 3)
