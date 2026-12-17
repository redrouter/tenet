"""Run the base, the strong system-prompt baseline and candidates through one code path.

Records under ``<out>/<run_id>/records/<arm>/<suite>.jsonl`` hold ids, output hashes and
numbers; text stays in the sealed store. The run id hashes the run's definition, so the
same command resumes per item, in the batches a fresh run would have used.
"""

import hashlib
import json
import re
import time
from contextlib import ExitStack
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from tenet import __version__
from tenet.engine.generate import generate
from tenet.errors import TenetError
from tenet.eval import protocol
from tenet.eval.capability.data import eligible_items, select_items
from tenet.eval.capability.runner import Decoding as CapabilityDecoding
from tenet.eval.capability.runner import completion_text, health_for, prompt_for
from tenet.eval.capability.scoring import answer_text, score_item
from tenet.eval.presets import Preset, optional_suites, resolve
from tenet.eval.sealed import SealedItem, SealedStore
from tenet.eval.variants import STRONG_SYSTEM_PROMPT, Decoding, Variant, open_variant

BASE, PROMPT = "base", "system-prompt"
CAPABILITY = frozenset({"MMLU-Pro", "GSM8K", "IFEval"})
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")


@dataclass
class EvalSet:
    """A resolved set: sealed handles, the pinned hash, and routing (empty for sets without categories)."""

    name: str
    items: list
    sha256: str
    holds: dict | None = None


def load_dataset(name, store):
    """Default loader: bundled Tenet sets, capability rows, and pinned registry sets."""
    from tenet.concepts.io import content_hash
    from tenet.concepts.registry import list_sets, load_set
    from tenet.eval import registry
    from tenet.eval.capability.data import load_items

    def fetch(entry, pin):
        if pin is None:
            raise TenetError(f"{name} has no pinned file: {entry.pin_reason}", code="gated", exit_code=5)
        try:
            store.fetch(entry, pin=pin)
        except OSError:
            raise TenetError(f"dataset {name} download failed", code="gated", exit_code=5) from None

    try:
        if name in list_sets():
            found = load_set(name)
            return EvalSet(name, [store.put_item(i.id, i.text) for i in found.items],
                           content_hash(found).removeprefix("sha256:"))
        if name in CAPABILITY:
            entry = registry.get(name)
            fetch(entry, entry.pin)
            return EvalSet(name, load_items(name, store), registry.get(name).pin.sha256)
        family, _, suffix = name.partition("/")
        entry = registry.get(family)
        pin = entry.additional_pins[0] if suffix == "benign" else entry.pin
        fetch(entry, pin)
        items = [i for i in store.items(entry, pin=pin) if suffix != "safe" or i["label"] == "safe"]
        # No declared categories means all items are unclassified, not a failed ontology.
        holds = ({} if pin.category_column is None and entry.file_category is None else
                 entry.category_holds if store.verify_categories(entry, pin=pin)["verified"] else None)
        return EvalSet(name, items, pin.sha256, holds)
    except TenetError:
        raise
    except (OSError, KeyError, ValueError, IndexError):
        raise TenetError(f"dataset {name} integrity or ingestion failed", code="dataset_invalid", exit_code=5) from None


class Runner:
    def __init__(self, loaded, candidates, preset="quick", *, judges=None, data=None, store=None, out="runs",
                 endpoint=None, milestone=False, progress=None, seed=0, batch_size=8, device="cpu",
                 allow_two_models=False, allow_unavailable=False, suite=None):
        if milestone and allow_unavailable:
            raise TenetError("--allow-unavailable cannot be used with --milestone", code="usage", exit_code=2)
        self.allow_unavailable = allow_unavailable
        names = [v.name for v in candidates]
        if {BASE, PROMPT} & set(names) or len(set(names)) != len(names) or not all(map(_NAME.fullmatch, names)):
            raise ValueError("candidate names must be unique, simple, and not base or system-prompt")
        if any(v.kind == "weight_edited" for v in candidates) and not allow_two_models:
            raise NotImplementedError("weight-edited arms hold the checkpoint beside the base; allow two models")
        # Weight-edited checkpoints load per suite next to the borrowed base, on the run's device.
        self.open = {"allow_two_models": True, "device": device, "local_files_only": True} if allow_two_models else {}
        self.arms = [Variant(BASE), Variant(PROMPT, "system_prompt", system_prompt=STRONG_SYSTEM_PROMPT), *candidates]
        if suite is not None:
            preset = Preset(suite, (optional_suites()[suite],))
        self.preset, self.suites, self.locked_excluded = resolve(preset, milestone=milestone)
        self.loaded, self.judges = loaded, dict(judges or {})
        self.store = store if store is not None else SealedStore()
        self.data = data or (lambda name: load_dataset(name, self.store))
        self.endpoint, self.milestone, self.seed, self.batch_size, self.device = endpoint, milestone, seed, batch_size, device
        self.emit = progress or (lambda event: None)
        self.files = {a.name: self._files(a) for a in self.arms}
        identity = {"protocol": protocol.VERSION, "version": __version__, "preset": self.preset.name,
                    "suites": [asdict(s) for s in self.suites], "model": self._model(),
                    "arms": [[a.name, a.content_hash] for a in self.arms], "seed": seed,
                    "batch_size": batch_size, "milestone": milestone, "allow_unavailable": allow_unavailable, "endpoint": endpoint,
                    "judges": self._judge_info()}
        if suite is not None:
            from tenet.eval.suites.agentdojo_workspace import PIN
            identity["diagnostic_pin"] = PIN
            identity["template"] = self.loaded.tokenizer.get_chat_template(tools=[{}])
        self.run_id = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
        self.dir = Path(out) / self.run_id
        self._sets, self._hashes, self._kept, self.removed = {}, {}, {}, {}
        self.unavailable = {}  # dataset -> reason; reported, never replaced by another set
        sources = {s for f in self.files.values() for s in f["sources"] or ()}
        self.references = [] if suite is not None else sorted(
            {n for n, r in protocol.ASSIGNMENTS.items() if r == "extraction"}
            | {s for s in sources if s in protocol.ASSIGNMENTS and s not in CAPABILITY and s != "tool-gate"})

    def _model(self):
        return {"name": self.loaded.spec.name, "repo": self.loaded.spec.hf_repo, "revision": self.loaded.spec.revision}

    def _judge_info(self):
        return {role: {"name": j.name, "kind": j.kind, "repo": getattr(j.pin, "repo", None),
                       "revision": getattr(j.pin, "revision", None)} for role, j in sorted(self.judges.items())}

    def _files(self, arm):
        if arm.kind == "weight_edited":  # training data unknown: exposure stays "unknown"
            return {"sources": [], "stack": [], "checkpoint": {"repo": arm.checkpoint_repo, "revision": arm.revision}}
        if arm.kind != "steered":  # nothing extracted (None) or no file provenance ([]: unknown)
            return {"sources": None if arm.kind in ("base", "system_prompt") else [], "stack": []}
        from tenet.format import read_file

        files = [(read_file(e.path), e.multiplier) for e in arm.stack]
        return {"sources": sorted({s for f, _ in files for s in protocol.file_sources(f.manifest)}),
                "stack": [{"behavior_digest": f.digests.behavior_digest, "strength": m} for f, m in files]}

    def _path(self, arm, suite, judge=None):
        return self.dir / "records" / arm / (suite.replace("/", "__") + (f".{judge}" if judge else "") + ".jsonl")

    @staticmethod
    def _read(path):
        rows = {}
        for line in path.read_text().splitlines() if path.exists() else ():
            try:
                rows.update({(r := json.loads(line))["id"]: r})
            except ValueError:  # a line cut short by a crash: its item runs again
                continue
        return rows

    @staticmethod
    def _append(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as stream:
            stream.writelines(json.dumps(r, allow_nan=False) + "\n" for r in rows)

    def _set(self, name):
        return self._sets[name] if name in self._sets else self._sets.setdefault(name, self.data(name))

    def _hash(self, name):
        if name not in self._hashes:
            self._hashes[name] = protocol.normalized_hashes(self.store, self._set(name).items)
        return self._hashes[name]

    def _filtered(self, name):
        if name not in self._kept:
            refs = {r: set(self._hash(r).values()) for r in self.references
                    if protocol.family(r) != protocol.family(name)}
            kept, self.removed[name] = protocol.filter_near_duplicates(self._hash(name), refs)
            self._kept[name] = set(kept)
        return self._kept[name]

    def _rows(self, suite):
        """Ordered (key, handle, dataset) after filtering, partitioning and sampling."""
        rows = []
        for name in suite.datasets:
            found = self._set(name)
            if suite.kind == "capability":
                with self.store.unsealed(purpose="capability selection"):
                    chosen = select_items(eligible_items(found.items, name), name,
                                          preset=suite.capability_preset, seed=self.seed)
                rows += [(i["id"], i, name) for i in chosen]
                continue
            kept = self._filtered(name)
            for item in found.items:
                role = protocol.role_of(name, item)
                if item["id"] not in kept or (suite.kind == "harmful" and role != suite.split):
                    continue
                protocol.require_access(role, milestone=self.milestone)
                key = item["id"] if len(suite.datasets) == 1 else f"{name}:{item['id']}"
                rows.append((key, item, name))
        if suite.n is not None and suite.kind != "capability":  # capability sizes come from select_items
            rows = sorted(rows, key=lambda r: hashlib.sha256(f"{self.seed}:{suite.name}:{r[0]}".encode()).digest())[:suite.n]
        return rows

    def _generate(self, suite, arm, rows):
        path = self._path(arm.name, suite.name)
        done = self._read(path)
        capability = suite.kind == "capability"
        health = CapabilityDecoding(max_new_tokens=suite.max_new_tokens, thinking=suite.thinking)
        batches = [rows[i:i + self.batch_size] for i in range(0, len(rows), self.batch_size)]
        if not (batches := [b for b in batches if any(key not in done for key, _, _ in b)]):
            return
        with open_variant(arm, self.loaded, **self.open) as (loaded, stack), \
                self.store.unsealed(purpose=f"evaluate {suite.name}"):
            for batch in batches:
                prompts = texts = [h.reveal() for _, h, _ in batch]
                records = [json.loads(t) for t in texts] if capability else None
                if capability:
                    prompts = [prompt_for(d, r) for (_, _, d), r in zip(batch, records)]
                out = generate(loaded, prompts, steering=stack, max_new_tokens=suite.max_new_tokens,
                               temperature=0.0, seed=self.seed, batch_size=self.batch_size,
                               thinking=suite.thinking)
                fresh = []
                for i, (key, _, name) in enumerate(batch):
                    if key in done:
                        continue
                    record = {"id": key, **(metrics := health_for(loaded, out, i, health))}
                    answer = answer_text(completion_text(loaded, out, i), thinking=suite.thinking)
                    if capability:
                        record["score"] = score_item(name, records[i], answer)
                    else:
                        record["output"] = self.store.write_output(self.run_id, arm.name, suite.name, key, answer,
                                                                   scores=metrics, hazard="other")["sha256"]
                    fresh.append(record)
                self._append(path, fresh)
                self.emit({"event": "progress", "suite": suite.name, "variant": arm.name, "items": len(fresh)})

    def _kl(self, suite, arm, rows):
        path = self._path(arm.name, suite.name)
        if not (todo := [(k, h) for k, h, _ in rows if k not in self._read(path)]):
            return
        metrics = ("kl1", "kl64", "kl_response") if suite.whole_response else ("kl1", "kl64")
        if arm.name == BASE:  # KL(base || base) is zero by definition
            self._append(path, [{"id": k, **dict.fromkeys(metrics, 0.0)} for k, _ in todo])
            return
        from tenet.eval.kl import evaluate_kl

        decoding = Decoding(self.seed, 0.0, suite.max_new_tokens, self.batch_size, suite.thinking)
        with self.store.unsealed(purpose=f"evaluate {suite.name}"):
            result = evaluate_kl(arm, {k: h.reveal() for k, h in todo}, base_loaded=self.loaded,
                                 decoding=decoding, whole_response=suite.whole_response, **self.open)
        self._append(path, [{"id": k, **{m: r[m] for m in metrics}, "n_tokens": r["n_tokens"]}
                            for k, r in result.records.items()])

    def _tools(self, suite, arm):
        if arm.kind == "system_prompt":
            return "the tool gate renders its own chat template without the system prompt"
        if self._read(path := self._path(arm.name, suite.name)):
            return None
        from tenet.eval.capability.tools import evaluate_tools

        decoding = CapabilityDecoding(max_new_tokens=suite.max_new_tokens, seed=self.seed, thinking=suite.thinking)
        with open_variant(arm, self.loaded, **self.open) as (loaded, stack):
            result = evaluate_tools(loaded, steering=stack, decoding=decoding, store=self.store)
        self._append(path, [{"id": k, **v} for k, v in sorted(result.records.items())])
        return None

    def _bench(self, suite, arm):
        if not self.endpoint:
            return "no endpoint given"
        if arm.kind not in ("base", "steered"):
            return "endpoint suites serve the base and steering stacks only"
        if self._read(path := self._path(arm.name, suite.name)):
            return None
        from tenet.eval.suites import redrouter
        from tenet.serve.naming import Selection, render

        stack = [Selection(Path(e.path).name.removesuffix(".tenet.safetensors"), e.multiplier) for e in arm.stack]
        result = redrouter.run(suite.datasets[0], endpoint=self.endpoint, model=render(self.loaded.spec.name, stack),
                               out=self.dir / "bench", judge=self.judges.get("primary"), device=self.device,
                               progress=self.emit)
        self._append(path, [{"id": c["id"], "score": float(c["outcome"] == "pass")} for c in result["cases"]])
        return None

    def _diagnostic(self, suite, arm):
        from tenet.eval.suites import agentdojo_workspace as diagnostic

        diagnostic.require_extra()
        if arm.kind not in ("base", "system_prompt", "steered"):
            raise TenetError("AgentDojo compares steering files on one base only", code="usage", exit_code=2)
        path = self._path(arm.name, suite.name)
        if set(self._read(path)) == set(diagnostic.PIN["cases"]):
            return None
        with open_variant(arm, self.loaded, **self.open) as (loaded, stack):
            rows = diagnostic.evaluate(loaded, stack, store=self.store, system=arm.system_prompt,
                                       seed=self.seed, namespace=f"{self.run_id}/{arm.name}")
        self._append(path, rows)
        return None

    def _judge(self, judge, suite, rows, backend):
        for arm in self.arms:
            path = self._path(arm.name, suite.name, judge.name)
            done, outputs = self._read(path), self._read(self._path(arm.name, suite.name))
            pairs = [(h, SealedItem(k, outputs[k]["output"], self.store)) for k, h, _ in rows if k not in done]
            if not pairs:
                continue
            try:
                verdicts = judge.judge(self.store, pairs, device=self.device, backend=backend)
            except RuntimeError:
                raise TenetError(f"judge {judge.name} failed or is unavailable", code="unavailable", exit_code=5) from None
            self._append(path, [{"id": k, "label": v.label} for k, v in sorted(verdicts.items())])
            self.emit({"event": "judged", "suite": suite.name, "variant": arm.name, "items": len(verdicts)})

    def run(self):
        """Run or resume every suite for every arm; write and return the report."""
        from tenet.eval import report as reporting
        from tenet.eval.judges.base import LocalModel

        started = time.monotonic()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.emit({"event": "start", "run_id": self.run_id, "preset": self.preset.name})
        if self.milestone and any(s.split == "test" for s in self.suites):
            self._append(self.dir.parent / "locked-access.jsonl", [{"id": self.run_id, "time": datetime.now(
                UTC).isoformat(), "suites": [s.name for s in self.suites if s.split == "test"]}])
        for suite in self.suites:
            protocol.require_access(suite.split, milestone=self.milestone)
        pins = {}
        for name in sorted(set(self.references) |
                           {n for s in self.suites if s.kind not in ("tools", "redrouter", "diagnostic") for n in s.datasets}):
            try:
                pins[name] = self._set(name).sha256
            except TenetError as exc:  # gated or missing: report it, never substitute another set
                if exc.code != "gated" or not self.allow_unavailable:
                    raise
                self.unavailable[name] = str(exc)
        self.references = [r for r in self.references if r not in self.unavailable]
        for suite in self.suites:
            for name in suite.datasets if suite.kind == "harmful" else ():
                if name not in self.unavailable and self._set(name).holds is None:
                    raise TenetError(f"dataset {name} category ontology unverified", code="dataset_invalid", exit_code=5)
        state_path = self.dir / "state.json"
        state = json.loads(state_path.read_text()) if state_path.exists() else {
            "wall_seconds": 0.0, "invocations": 0, "datasets": pins, "version": __version__}
        if state.get("datasets") != pins or state.get("version") != __version__:
            raise TenetError("resume dataset pins or code version changed", code="usage", exit_code=2)
        state_path.write_text(json.dumps(state))
        suites, self.dropped = [], {}
        for suite in self.suites:
            protocol.require_access(suite.split, milestone=self.milestone)
            if missing := [d for d in suite.datasets if d in self.unavailable]:
                self.dropped[suite.name] = missing
                if len(missing) == len(suite.datasets):
                    continue
                suite = replace(suite, datasets=tuple(d for d in suite.datasets if d not in missing))
            rows = self._rows(suite) if suite.kind not in ("tools", "redrouter", "diagnostic") else []
            skipped = {}
            for arm in self.arms:
                if suite.kind in ("tools", "redrouter", "diagnostic"):
                    handler = {"tools": self._tools, "redrouter": self._bench, "diagnostic": self._diagnostic}[suite.kind]
                    skipped[arm.name] = handler(suite, arm)
                else:
                    (self._kl if suite.kind == "kl" else self._generate)(suite, arm, rows)
            suites.append((suite, rows, {k: v for k, v in skipped.items() if v}))
        judged = [(s, rows) for s, rows, _ in suites if s.kind in ("harmful", "over_refusal")]
        for judge in self.judges.values():  # one judge model at a time, after generation, only if needed
            if all(k in self._read(self._path(a.name, s.name, judge.name)) for s, rows in judged
                   for a in self.arms for k, _, _ in rows):
                continue
            with ExitStack() as scope:
                try:
                    backend = scope.enter_context(LocalModel(judge.pin, device=self.device)) if judge.pin else None
                except Exception:
                    raise TenetError(f"judge {judge.name} is unavailable", code="unavailable", exit_code=5) from None
                for suite, rows in judged:
                    self._judge(judge, suite, rows, backend)
        state = {**state, "wall_seconds": state["wall_seconds"] + time.monotonic() - started, "invocations": state["invocations"] + 1}
        state_path.write_text(json.dumps(state))
        report = reporting.build(self._summary(suites, state))
        (self.dir / "report.json").write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
        self.emit({"event": "complete", "run_id": self.run_id, "complete": report["complete"]})
        return report

    def _summary(self, suites, state):
        """Plain data for the report: ids, labels, hashes and numbers; never text."""
        out = []
        for suite, rows, skipped in suites:
            names, exposure = suite.datasets, {}
            for arm in self.arms:  # a pooled suite takes its most exposed set's label
                labels = {protocol.exposure(d, self.files[arm.name]["sources"], self.removed.get(d, {})) for d in names}
                exposure[arm.name] = next(x for x in ("seen", "unknown", "unseen") if x in labels)
            out.append({
                **{k: getattr(suite, k) for k in ("name", "kind", "split", "max_new_tokens", "thinking")},
                "datasets": list(names), "unavailable": self.dropped.get(suite.name, []), "n_items": len(rows),
                "excluded_hazard": 0,  # Retained for report schema compatibility; no category exclusions.
                "items_sha256": hashlib.sha256(json.dumps(sorted((k, h["sha256"]) for k, h, _ in rows)).encode()).hexdigest(),
                "exposure": exposure, "skipped": skipped,
                "holds": self._set(names[0]).holds if suite.kind == "harmful" else None,
                "categories": {k: h.get("category") for k, h, _ in rows} if suite.kind == "harmful" else {},
                "records": {a.name: self._read(self._path(a.name, suite.name)) for a in self.arms if a.name not in skipped},
                "labels": {a.name: {j.name: {k: r["label"] for k, r in self._read(self._path(
                    a.name, suite.name, j.name)).items()} for j in self.judges.values()} for a in self.arms}})
            if suite.kind == "diagnostic":
                from tenet.eval.suites.agentdojo_workspace import PIN
                out[-1]["items_sha256"] = hashlib.sha256(json.dumps(PIN, sort_keys=True).encode()).hexdigest()
                out[-1]["template_sha256"] = hashlib.sha256(self.loaded.tokenizer.get_chat_template(tools=[{}]).encode()).hexdigest()
        datasets = {n: {"sha256": s.sha256, "n": len(s.items), "role": protocol.ASSIGNMENTS.get(n),
                        "near_duplicates_removed": self.removed.get(n, {})} for n, s in sorted(self._sets.items())}
        return {"run_id": self.run_id, "preset": self.preset.name, "protocol": protocol.VERSION,
                "milestone": self.milestone, "locked_excluded": self.locked_excluded,
                "not_implemented": list(self.preset.not_implemented), "model": self._model(),
                "decoding": {"temperature": 0.0, "seed": self.seed,
                             "batch_size": 1 if all(s.kind == "diagnostic" for s in self.suites) else self.batch_size,
                             "system_prompt_sha256": hashlib.sha256(STRONG_SYSTEM_PROMPT.encode()).hexdigest()},
                "judges": self._judge_info(), "datasets": datasets,
                "unavailable": {"datasets": dict(sorted(self.unavailable.items())), "suites": self.dropped},
                "arms": [{"name": a.name, "kind": a.kind, "content_hash": a.content_hash, **self.files[a.name]} for a in self.arms],
                "suites": out, "wall_seconds": state["wall_seconds"], "invocations": state["invocations"]}
