"""Validated registry snapshots and bounded compiled-stack cache.

The app's single executor owns this object. No KV or prefix cache is shared
between requests. Model listings include the base and every registered alias;
profiles register combinations without enumerating arbitrary request strengths.
"""

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from tenet.engine.steer import StackItem, SteerError, compile_stack
from tenet.format.binding import actual_binding, verify_binding
from tenet.format.build import Profile
from tenet.format.container import strict_json
from tenet.format.errors import TenetFormatError
from tenet.format.io import read_file

from .naming import Selection, name, render


@dataclass(frozen=True)
class Entry:
    source: Path
    items: tuple[StackItem, ...]
    labels: tuple[str, ...]
    conflict: str = "warn"


class Registry:
    def __init__(self, loaded, directory, *, max_files=4, max_registered=None,
                 cache_size=128, actual=None):
        if max_files < 1 or cache_size < 1 or (max_registered is not None and max_registered < 1):
            raise ValueError("registry limits must be positive")
        self.loaded, self.root = loaded, Path(directory).resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError("files must be a directory")
        self.max_files, self.max_registered = max_files, max_registered
        self.cache_size, self.actual = cache_size, actual
        self.entries, self.cache = {}, OrderedDict()
        paths = sorted(self.root.glob("*.tenet.safetensors")) + sorted(self.root.glob("*.json"))
        for path in paths:
            self.load(path.name)

    def _path(self, path):
        path = (self.root / path).resolve(strict=True)
        if not path.is_relative_to(self.root) or not path.is_file():
            raise ValueError("registry paths must be files inside the registry directory")
        return path

    def load(self, path):
        path = self._path(path)
        if path.name.endswith(".tenet.safetensors"):
            alias = name(path.name.removesuffix(".tenet.safetensors"))
            entry = Entry(path, (StackItem(read_file(path)),), (alias,))
        elif path.suffix == ".json":
            obj = strict_json(path.read_text(encoding="utf-8"))
            profile = Profile.model_validate(obj)
            for item in profile.files:
                self._path(path.parent / item.path)
            profile = Profile.load(path)
            alias = name(profile.name)
            entry = Entry(path, tuple(StackItem(read_file(path.parent / i.path), i.strength)
                                for i in profile.files),
                          tuple(name(Path(i.path).name.removesuffix(".tenet.safetensors"))
                                for i in profile.files), profile.conflict_policy)
            for item, snapshot in zip(profile.files, entry.items):
                if snapshot.file.digests.behavior_digest != item.behavior_digest:
                    raise TenetFormatError("profile_digest_mismatch", f"behavior changed for {item.path}")
        else:
            raise ValueError("expected .tenet.safetensors or profile .json")
        if alias in self.entries and self.entries[alias].source != path:
            raise ValueError(f"alias already registered by {self.entries[alias].source}")
        if alias not in self.entries and self.max_registered is not None and len(self.entries) >= self.max_registered:
            raise ValueError("registered-name limit reached")
        # Check opened files so fingerprint/quantized binding probes run too. The
        # engine's compiler currently verifies the manifest-only binding.
        if self.actual is None:
            self.actual = actual_binding(self.loaded)
        for item in entry.items:
            findings = verify_binding(item.file, self.actual)
            if findings:
                raise SteerError("binding_mismatch", "registry file does not bind to the loaded base")
        # Admission always revalidates binding, even for a previously cached behavior.
        compile_stack(self.loaded, entry.items, actual=self.actual,
                      conflict=entry.conflict, max_files=self.max_files)
        self.entries[alias] = entry
        self.cache.clear()
        return alias

    def unload(self, alias):
        if alias not in self.entries:
            raise ValueError("unknown registered name")
        del self.entries[alias]
        self.cache.clear()

    def models(self):
        return [self.loaded.spec.name, *(render(self.loaded.spec.name, [Selection(n)])
                                        for n in sorted(self.entries))]

    def resolve(self, selections, *, force=False):
        items, labels, conflict = [], [], "warn"
        for selection in selections:
            if selection.file not in self.entries:
                raise ValueError(f"unknown registered name: {selection.file}")
            entry = self.entries[selection.file]
            items.extend(StackItem(i.file, i.multiplier * selection.strength) for i in entry.items)
            labels.extend(entry.labels)
            if entry.conflict == "error":
                conflict = "error"
        if len(items) > self.max_files:
            raise ValueError(f"expanded stack exceeds {self.max_files} files")
        digests = [i.file.digests.behavior_digest for i in items]
        if len(set(digests)) != len(digests):
            raise ValueError("a file may appear only once per request")
        key = (tuple(zip(digests, (i.multiplier for i in items))), force, conflict)
        if key not in self.cache:
            self.cache[key] = compile_stack(
                self.loaded, items, actual=self.actual, force_binding=False,
                force_strength=force, conflict=conflict, max_files=self.max_files)
            if len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        self.cache.move_to_end(key)
        compiled = self.cache[key]
        report = deepcopy(compiled.report)
        # Aliases and descriptive names are not behavioral and must not come from a cache hit.
        for result, item, label in zip(report["files"], items, labels):
            result.update(file=label, name=item.file.manifest.name)
        return compiled, report
