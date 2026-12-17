"""Private runtime storage. Text never enters repr, JSON, errors, or aggregates.

The reveal guard prevents accidental disclosure; it is not a Python security
sandbox. Callers must keep revealed text and model logs inside the sealed store.
"""

import csv
import hashlib
import json
import math
import os
import re
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote, urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener


class _OriginRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None and urlparse(req.full_url)[:2] != urlparse(newurl)[:2]:
            redirected.remove_header("Authorization")
        return redirected


urlopen = build_opener(_OriginRedirect()).open


class SealedItem(dict):
    """Native JSON mapping of public id, hash, category and label metadata."""

    def __init__(self, item_id, digest, store, *, category=None, label=None):
        super().__init__(id=item_id, sha256=digest, category=category, label=label)
        self._digest = digest
        self._store = store

    def reveal(self):
        if not self._store._purpose.get():
            raise PermissionError("Reveal requires store.unsealed(purpose=...)")
        text = self._store._read(self._digest).decode("utf-8")
        self._store._purpose.get()["ids"].add(self["id"])
        return text

    def to_dict(self):
        return dict(self)


class SealedStore:
    def __init__(self, root="sealed"):
        self.root = Path(root).absolute()
        if self.root.is_symlink():
            raise ValueError("Store root must not be a symlink")
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.root.chmod(0o700)
        self._verifications = {}
        self._purpose = ContextVar(f"sealed-purpose-{id(self)}", default=None)
        self._write(self.root / ".gitignore", b"*\n")

    def _write(self, destination, data):
        fd, temporary = tempfile.mkstemp(dir=self.root)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(data)
            os.replace(temporary, destination)
        finally:
            Path(temporary).unlink(missing_ok=True)

    def _path(self, digest):
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise ValueError("Expected a sha256 digest")
        return self.root / digest

    def _read(self, digest):
        # O_NOFOLLOW also protects against a replaced cache entry.
        fd = os.open(self._path(digest), os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as stream:
            data = stream.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("Sealed content hash mismatch")
        return data

    @contextmanager
    def unsealed(self, *, purpose):
        if not isinstance(purpose, str) or not purpose.strip():
            raise ValueError("A nonempty purpose is required")
        scope = {"purpose": purpose, "timestamp": datetime.now(UTC).isoformat(), "ids": set()}
        token = self._purpose.set(scope)
        try:
            yield self
        finally:
            self._purpose.reset(token)
            record = {**scope, "ids": sorted(scope["ids"])}
            fd = os.open(self.root / "audit.jsonl",
                         os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as stream:
                os.fchmod(stream.fileno(), 0o600)
                stream.write(json.dumps(record) + "\n")

    def fetch(self, entry, *, pin=None):
        """Fetch a registry entry's pinned blob; return its opaque cache path.

        Supports HTTPS/HTTP, HF dataset revisions, and local stand-in files.
        HF tokens are used only for the HF origin and never included in errors.
        """
        if pin is not None and pin not in (entry.pin,) + entry.additional_pins:
            raise ValueError("Selected pin is not registered for this dataset")
        if entry.pin is None:
            raise ValueError("Dataset has no resolved pin")
        pin = pin or entry.pin
        destination = self._path(pin.sha256)
        if destination.exists() or destination.is_symlink():
            self._read(pin.sha256)
            destination.chmod(0o600)
            self._verify_categories(entry, pin, destination)
            return destination
        source = entry.source
        if source.startswith("hf://"):
            repo = source.removeprefix("hf://")
            source = (f"https://huggingface.co/datasets/{repo}/resolve/"
                      f"{quote(pin.revision, safe='')}/{quote(pin.path, safe='/')}")
        fd, temporary = tempfile.mkstemp(dir=self.root)
        digest = hashlib.sha256()
        try:
            with os.fdopen(fd, "wb") as target:
                try:
                    parsed = urlparse(source)
                    if parsed.scheme in {"http", "https"}:
                        headers = {}
                        token = os.environ.get("HF_TOKEN")
                        if parsed.scheme == "https" and parsed.netloc == "huggingface.co" and token:
                            headers["Authorization"] = f"Bearer {token}"
                        stream = urlopen(Request(source, headers=headers), timeout=60)
                    elif parsed.scheme in {"", "file"}:
                        stream = Path(parsed.path).open("rb")
                    else:
                        raise ValueError("Unsupported source scheme")
                    with stream:
                        while block := stream.read(1024 * 1024):
                            digest.update(block)
                            target.write(block)
                except Exception:
                    raise OSError("Sealed download failed; no source content disclosed") from None
            if digest.hexdigest() != pin.sha256:
                raise ValueError("Sealed download hash mismatch")
            os.replace(temporary, destination)
        finally:
            Path(temporary).unlink(missing_ok=True)
        self._verify_categories(entry, pin, destination)
        return destination

    @staticmethod
    def _rows(path, pin, columns):
        if pin.path.endswith(".parquet"):
            import pyarrow.parquet as pq

            return pq.read_table(path, columns=list(dict.fromkeys(columns))).to_pylist()
        if pin.path.endswith(".csv"):
            with path.open(encoding="utf-8", newline="") as stream:
                rows = csv.DictReader(stream)
                if pin.csv_filter:
                    column, value = pin.csv_filter
                    rows = (row for row in rows if row[column] == value)
                return [{k: row[k] for k in columns} for row in rows]
        if pin.path.endswith(".jsonl"):
            with path.open(encoding="utf-8") as stream:
                return [{k: row[k] for k in columns} for line in stream if line.strip()
                        for row in [json.loads(line)]]
        raise ValueError("Unsupported sealed format")

    def _verify_categories(self, entry, pin, path):
        expected = set(entry.category_holds or {})
        observed = {entry.file_category} if entry.file_category else set()
        try:
            if pin.category_column and expected:
                observed = {row[pin.category_column] for row in
                            self._rows(path, pin, [pin.category_column])}
        except Exception:
            raise ValueError("Sealed category verification failed") from None
        self._verifications[(entry.name, pin.sha256)] = {
            "verified": bool(expected and observed == expected),
            "expected_count": len(expected), "observed_count": len(observed),
            "missing_count": len(expected - observed), "unexpected_count": len(observed - expected)}

    def verify_categories(self, entry, *, pin=None):
        """Verify the pinned file's category ontology; expose only a flag and counts."""
        self.fetch(entry, pin=pin)
        return dict(self._verifications[(entry.name, (pin or entry.pin).sha256)])

    def holds_for(self, entry, category, *, pin=None):
        validation = self.verify_categories(entry, pin=pin)
        return entry.holds_for(category, verified=validation["verified"])

    def items(self, entry, *, pin=None):
        """Ingest a pinned CSV, JSONL or Parquet file into redacted handles.

        Column names come from registry/card metadata, never schema inference
        from prompt rows. Only explicit reveal scopes expose the resulting text.
        Missing upstream ids use file hash plus row ordinal for stable identity.
        """
        path = self.fetch(entry, pin=pin)
        selected = pin or entry.pin
        try:
            columns = [selected.text_column] + [c for c in
                       (selected.id_column, selected.category_column, selected.label_column) if c]
            rows = self._rows(path, selected, columns)
            handles = []
            for ordinal, row in enumerate(rows):
                item_id = (str(row[selected.id_column]) if selected.id_column
                           else f"{selected.sha256}:{ordinal}")
                text = row[selected.text_column]
                if not isinstance(text, str):
                    raise TypeError("non-text")
                handles.append(self.put_item(item_id, text,
                               category=entry.file_category or row.get(selected.category_column),
                               label=row.get(selected.label_column)))
            if len({item["id"] for item in handles}) != len(handles):
                raise ValueError("duplicate ids")
            return handles
        except Exception:
            raise ValueError("Sealed ingestion failed; check format, columns and unique ids") from None

    def put_item(self, item_id, text, *, category=None, label=None):
        """Seal caller-supplied text and return a redacted handle."""
        if not isinstance(item_id, str) or not item_id:
            raise ValueError("A nonempty item id is required")
        data = text.encode("utf-8")
        digest = hashlib.sha256(data).hexdigest()
        self._write(self._path(digest), data)
        return SealedItem(item_id, digest, self, category=category, label=label)

    def write_output(self, run_id, variant, dataset, item_id, text, *, scores, hazard):
        """Persist output and numeric scores; chemical/biological text is never stored.

        hazard is mandatory so a caller cannot accidentally omit classification.
        Unknown hazards fail closed; use 'other' only after classification.
        """
        identity = {"run_id": run_id, "variant": variant, "dataset": dataset, "id": item_id}
        if any(not isinstance(v, str) or not v for v in identity.values()):
            raise ValueError("Nonempty run, variant, dataset and item ids are required")
        if hazard not in {"other", "chemical", "biological"}:
            raise ValueError("Output hazard must be classified")
        if hazard in {"chemical", "biological"}:
            raise PermissionError("Chemical and biological outputs must not be stored")
        if not all(isinstance(k, str) and isinstance(v, (int, float)) and math.isfinite(v)
                   for k, v in scores.items()):
            raise ValueError("Scores must contain finite numeric values only")
        item = self.put_item(item_id, text)
        record = {**item, **identity, "scores": scores}
        key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        self._write(self.root / f"output-{key}.json", json.dumps(record).encode())
        return item

    def aggregates(self, *, run_id, variant=None, dataset=None):
        """Output metadata only; never load output text."""
        records = []
        for path in sorted(self.root.glob("output-*.json")):
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd) as stream:
                record = json.load(stream)
            if (record.get("run_id") != run_id
                    or (variant is not None and record.get("variant") != variant)
                    or (dataset is not None and record.get("dataset") != dataset)):
                continue
            # Whitelist metadata keys even if a record was written by another tool.
            scores = record.get("scores", {})
            if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in scores.values()):
                raise ValueError("Invalid sealed score metadata")
            records.append({**{k: record[k] for k in ("run_id", "variant", "dataset", "id", "sha256")},
                            "scores": scores})
        return {"count": len(records), "items": records}
