"""Single-user workspace and shared, model-free concept operations.

Names are single path components. Symlinks are refused for both folders and
entries; no request path is interpreted as a filesystem path. Local operators
must not replace workspace folders while the server is running.
"""

import csv
import json
import os
import re
import tempfile
from pathlib import Path

from tenet.concepts import (
    import_pairs,
    import_transcripts,
    list_concepts,
    load_concept,
    load_concept_file,
    load_set,
    ref_kind,
)
from tenet.concepts.io import content_hash, dumps
from tenet.concepts.registry import data_status
from tenet.concepts.schema import NAME_PATTERN, ConceptError
from tenet.concepts.scorers import default_scorer
from tenet.eval.registry import REGISTRY


class Workspace:
    folders = ("files", "profiles", "concepts", "captures", "prompts", "pools")

    def __init__(self, root=None):
        if root is None:
            # Container entrypoints already place runs on the persistent volume.
            runs = os.environ.get("TENET_RUNS_DIR")
            root = os.environ.get("TENET_WORKSPACE_DIR") or (Path(runs) / "workspace" if runs else "workspace")
        self.root = Path(root).absolute()
        if self.root.is_symlink():
            raise ValueError("Workspace root must not be a symlink")
        self.root = self.root.resolve()

    def directory(self, folder):
        if folder not in self.folders:
            raise ValueError("Unknown workspace folder")
        path = self.root / folder
        if any(part.casefold() == "sealed" for part in path.parts):
            raise ValueError("Workspace folders must be outside sealed storage")
        if path.is_symlink() or path.resolve() != path:
            raise ValueError("Workspace folders must not be symlinks")
        return path

    @staticmethod
    def valid_name(name):
        return re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,199}", name) is not None and ".." not in name

    def path(self, folder, name):
        if not self.valid_name(name):
            raise ValueError("Invalid workspace name")
        path = self.directory(folder) / name
        if path.is_symlink() or path.resolve() != path:
            raise ValueError("Workspace entries must not be symlinks")
        return path

    def names(self, folder, suffix):
        return sorted(p.name for p in self.directory(folder).glob("*")
                      if p.name.endswith(suffix) and not p.is_symlink() and p.is_file())

    def save(self, folder, name, data):
        """Publish complete bytes without overwriting an existing user artifact."""
        target = self.path(folder, name)
        self.directory(folder).mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".upload-", dir=self.directory(folder))
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
            os.link(temporary, target)  # Atomic, exclusive creation.
        finally:
            Path(temporary).unlink(missing_ok=True)
        return target

    def concept(self, name):
        if not re.fullmatch(NAME_PATTERN, name):
            raise ValueError("Invalid concept name")
        path = self.path("concepts", name + ".json")
        if name in list_concepts():
            return load_concept(name)
        if path.is_file():
            concept = load_concept_file(path)
            if concept.name != name:
                raise ConceptError("Concept name does not match its filename")
            return concept
        return load_concept(name)

    def document(self, name, *, include_items=False):
        concept = self.concept(name)
        return {**concept_document(concept, include_items=include_items),
                "data_status": data_status(concept),
                "origin": "bundled" if name in list_concepts() else "workspace"}

    def concepts(self):
        bundled = list_concepts()
        out = [self.document(name) for name in bundled]
        for filename in self.names("concepts", ".json"):
            name = filename.removesuffix(".json")
            try:
                if name in bundled:
                    raise ConceptError("Bundled name collision", code="bundled_name_conflict")
                out.append(self.document(name))
            except (ValueError, OSError, ConceptError) as exc:
                out.append({"name": name, "origin": "workspace", "valid": False,
                            "error_code": validation_report(exc)["code"]})
        return sorted(out, key=lambda item: item["name"])

    def import_concept(self, path, *, kind="pairs", dry_run=False, **metadata):
        if kind not in {"pairs", "transcripts"}:
            raise ConceptError("Unknown import kind", code="invalid_kind")
        name = metadata.get("name", "")
        if not re.fullmatch(NAME_PATTERN, name):
            raise ConceptError("Invalid name", code="invalid_name")
        if name in list_concepts():
            raise ConceptError("Bundled name collision", code="bundled_name_conflict")
        counts = check_input_counts(path, kind)
        importer = import_pairs if kind == "pairs" else import_transcripts
        try:
            concept = importer(path, **metadata)
        except ConceptError as exc:
            exc.counts = counts
            raise
        report = concept_document(concept)
        if not dry_run:
            self.save("concepts", concept.name + ".json", dumps(concept).encode())
        return {"valid": True, "concept": report, "required_per_side": 8,
                "recommended_per_side": 32}


def validation_report(exc):
    """Only structured metadata leaves the validator; exception text stays private."""
    code = getattr(exc, "code", "invalid_concept")
    if isinstance(exc, FileExistsError):
        code = "already_exists"
    if isinstance(exc, FileNotFoundError):
        code = "not_found"
    return {"valid": False, "code": code, "side": getattr(exc, "side", None),
            "row": getattr(exc, "row", None), "counts": getattr(exc, "counts", {}),
            "required_per_side": 8, "recommended_per_side": 32}


def check_input_counts(path, kind):
    """Collect safe diagnostics before the shared content/schema validators run.

    This never resolves references. Row numbers and counts are derived from
    parsed structure, never from exception messages that may include user text.
    """
    counts = {"positive": 0, "negative": 0}
    row_number = None

    def fail(code, side=None):
        exc = ConceptError("Invalid concept input", code=code)
        exc.side, exc.row, exc.counts = side, row_number, dict(counts)
        raise exc

    try:
        with Path(path).open(encoding="utf-8-sig", newline="") as stream:
            if kind == "concept":
                try:
                    data = json.load(stream)
                except json.JSONDecodeError as exc:
                    row_number = exc.lineno
                    fail("invalid_json")
                for side in counts:
                    value = data.get(side) if isinstance(data, dict) else None
                    if isinstance(value, dict) and isinstance(value.get("items"), list):
                        counts[side] = len(value["items"])
                    else:
                        counts[side] = None
            else:
                if Path(path).suffix.lower() == ".csv" and kind == "pairs":
                    reader = csv.DictReader(stream)
                    if not {"positive", "negative"} <= set(reader.fieldnames or []):
                        fail("missing_columns")
                    rows = ((reader.line_num, row) for row in reader)
                else:
                    def json_rows():
                        nonlocal row_number
                        for row_number, line in enumerate(stream, 1):
                            if line.strip():
                                try:
                                    yield row_number, json.loads(line)
                                except json.JSONDecodeError:
                                    fail("invalid_json")
                    rows = json_rows()
                for number, row in rows:
                    row_number = number
                    if not isinstance(row, dict):
                        fail("invalid_row")
                    if kind == "pairs":
                        for side in counts:
                            if not isinstance(row.get(side), str) or not row[side].strip():
                                fail("missing_columns", side)
                            counts[side] += 1
                    else:
                        label = row.get("label")
                        side = {"good": "positive", "bad": "negative"}.get(label) if isinstance(label, str) else None
                        if side is None:
                            fail("invalid_label")
                        counts[side] += 1
    except UnicodeDecodeError:
        fail("invalid_encoding")
    except csv.Error:
        fail("invalid_csv")
    row_number = None
    for side, count in counts.items():
        if count is not None and count < 8:
            fail("too_few_examples", side)
    return counts


def concept_document(concept, *, include_items=False):
    """References are metadata only, including references to bundled sets.

    External counts stay null until verified by the runtime resolver. Never
    resolve external sets or consult the sealed store to populate a UI.
    """
    data = concept.model_dump(mode="json", exclude={"positive", "negative"})
    data.update(definition_digest=content_hash(concept), effective_scorer=default_scorer(concept))
    safe_items = concept.track == "behavior"
    for side in (concept.positive, concept.negative):
        if side.ref is not None:
            entry = REGISTRY.get(side.ref.set)
            harmful = entry is not None and "harmful" in (entry.role, *entry.roles)
            safe_items &= not harmful and ref_kind(side.ref.set) != "unregistered"
    counts = {}
    for name in ("positive", "negative"):
        side = concept.side(name)
        if side.items is not None:
            count = len(side.items)
            value = {"count": count}
            if include_items and not safe_items:
                value["items_withheld"] = True
            if include_items and safe_items:
                value["items"] = [item.model_dump(mode="json") for item in side.items]
        else:
            bundled = load_set(side.ref.set) if ref_kind(side.ref.set) == "bundled" else None
            if bundled is not None and side.ref.category is not None:
                raise ConceptError("Bundled sets have no categories", code="unresolvable")
            entry = REGISTRY.get(side.ref.set)
            licence = bundled.licence if bundled is not None else entry.licence if entry is not None else None
            count = len(bundled.items) if bundled is not None else None
            value = {"ref": {**side.ref.model_dump(mode="json"), "licence": licence}, "count": count}
        data[name] = value
        counts[name] = count
    data["counts"] = counts
    data["warnings"] = [w.model_dump(mode="json") for w in concept.warnings(counts)]
    return data


def __getattr__(name):
    # Keep model-free workspace helpers usable without the optional app extra.
    # The old import path returns the same factory, without another wrapper.
    if name == "create_app":
        from tenet.app.server import create_app

        return create_app
    raise AttributeError(name)
