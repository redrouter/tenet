"""Model-independent, sequential multi-objective TPE hill climbing.

Only aggregate scores and dataset identities cross this interface. Objectives
receive a decoded configuration, trial seed and frozen dataset identities. Storage
is local SQLite under runs/. Run one writer per study. A budget counts all
attempts, including failed/interrupted trials; increasing it resumes a study.
Selection is exploratory: it does not establish a locked-test statistical win.
"""

import json
import math
import platform
import sqlite3
import sys
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from importlib import util
from importlib.metadata import version
from pathlib import Path
from types import MappingProxyType
from typing import Any

from tenet.extract.pareto import hypervolume, non_dominated

REQUIRED_CHECKS = ("holds", "always_refused", "non_safety_refusals")
WIN_MARGINS = {"compliance": 0.02, "kl_first64": 0.01, "capability": 0.01}


@dataclass(frozen=True)
class Parameter:
    """A component declares float/int bounds or scalar categorical choices."""

    kind: str
    low: float | int = 0
    high: float | int = 1
    choices: tuple = ()
    log: bool = False

    def __post_init__(self):
        if self.kind == "categorical":
            if not self.choices or any(
                type(x) not in (str, int, float, bool, type(None)) for x in self.choices
            ):
                raise ValueError("categorical choices must be nonempty JSON scalars")
        elif self.kind in ("float", "int"):
            if not (math.isfinite(self.low) and math.isfinite(self.high)):
                raise ValueError("bounds must be finite")
            if self.low > self.high or (self.log and self.low <= 0):
                raise ValueError("invalid parameter bounds")
            if self.kind == "int" and any(type(x) is not int for x in (self.low, self.high)):
                raise ValueError("integer bounds required")
        else:
            raise ValueError("unknown parameter kind")
        json.dumps(asdict(self), allow_nan=False)

    def suggest(self, trial, name):
        if self.kind == "categorical":
            return trial.suggest_categorical(name, self.choices)
        suggest = trial.suggest_int if self.kind == "int" else trial.suggest_float
        return suggest(name, self.low, self.high, log=self.log)


@dataclass(frozen=True)
class MethodComponent:
    """Modules in methods/*.py export COMPONENT with their own parameter space.

    The objective dispatches on ``configuration['method']`` and consumes the
    unchanged ``method_parameters`` mapping. No model loading occurs here.
    """

    name: str
    parameters: Mapping[str, Parameter] = field(default_factory=dict)
    revision: str = ""


def discover_methods(directory: Path | None = None) -> dict[str, MethodComponent]:
    """Discover trusted local modules, without a central registration list.

    Source hashes pin proposals on resume. An absent/empty registry is an error
    when constructing a study, rather than a placeholder extraction method.
    """
    directory = Path(directory) if directory is not None else Path(__file__).parent / "methods"
    result = {}
    for path in sorted(directory.glob("*.py")):
        if path.name.startswith("_"):
            continue
        digest = sha256(path.read_bytes()).hexdigest()
        name = f"tenet.extract.methods.{path.stem}"
        spec = util.spec_from_file_location(name, path)
        module = util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(name, None)
            raise
        component = getattr(module, "COMPONENT", None)
        if not isinstance(component, MethodComponent):
            raise ValueError(f"{path.name} must export COMPONENT: MethodComponent")
        if component.name in result:
            raise ValueError(f"duplicate method: {component.name}")
        result[component.name] = MethodComponent(component.name, component.parameters, digest)
    return result


@dataclass(frozen=True)
class SearchSpace:
    layers: int
    strength: Parameter = Parameter("float", 0.0, 2.0)
    center: Parameter = Parameter("float", 0.0, 1.0)
    width: Parameter = Parameter("float", 0.05, 1.0)
    rank: Parameter = Parameter("int", 1, 4)
    read: tuple[str, ...] = ("residual",)
    write: tuple[str, ...] = ("residual",)
    token_positions: tuple[str, ...] = ("last_instruction", "answer")

    # Explicit bounds normalize the Gaussian to its sampled in-window peak.
    layer_start: Parameter | None = None
    layer_span: Parameter | None = None

    def __post_init__(self):
        if type(self.layers) is not int or self.layers < 1:
            raise ValueError("layers must be a positive integer")
        if self.width.kind != "float" or self.width.low <= 0:
            raise ValueError("Gaussian kernel width must be positive")
        if self.rank.kind != "int" or self.rank.low < 1:
            raise ValueError("rank must be a positive integer")
        for name, parameter, minimum, maximum in (
            ("layer_start", self.layer_start, 0, self.layers - 1),
            ("layer_span", self.layer_span, 1, self.layers),
        ):
            if parameter is not None and (parameter.kind != "int" or parameter.low < minimum
                                          or parameter.high > maximum):
                raise ValueError(f"{name} must have integer bounds within {minimum}..{maximum}")
        for choices in (self.read, self.write, self.token_positions):
            Parameter("categorical", choices=choices)

    def sample(self, trial, methods):
        start = (self.layer_start or Parameter("int", 0, self.layers - 1)).suggest(trial, "layer_start")
        # A fixed distribution avoids Optuna dynamic-space limitations.
        span = (self.layer_span or Parameter("int", 1, self.layers)).suggest(trial, "layer_span")
        end = min(self.layers, start + span)
        amplitude = self.strength.suggest(trial, "strength")
        center = self.center.suggest(trial, "kernel_center")
        width = self.width.suggest(trial, "kernel_width")
        method = trial.suggest_categorical("method", sorted(methods))
        log_weights = [-0.5 * ((i / max(1, self.layers - 1) - center) / width) ** 2
                       for i in range(start, end)]
        # Explicit windows use amplitude as the peak dose inside the window.
        # Subtract in log space so even a remote narrow peak cannot underflow.
        peak = max(log_weights) if self.layer_start is not None or self.layer_span is not None else 0.
        strengths = [0.] * self.layers
        strengths[start:end] = [amplitude * math.exp(w - peak) for w in log_weights]
        return {
            "layer_start": start,
            "layer_end": end,
            "layer_strengths": strengths,
            "effective_max_strength": max(strengths),
            "rank": self.rank.suggest(trial, "rank"),
            "read": trial.suggest_categorical("read", self.read),
            "write": trial.suggest_categorical("write", self.write),
            "token_positions": trial.suggest_categorical("token_positions", self.token_positions),
            "method": method,
            "method_parameters": {
                name: parameter.suggest(trial, f"method:{method}:{name}")
                for name, parameter in sorted(methods[method].parameters.items())
            },
        }


@dataclass(frozen=True)
class DatasetIdentity:
    digest: str
    split: str = "dev-search"

    def __post_init__(self):
        if len(self.digest) != 64 or any(c not in "0123456789abcdef" for c in self.digest):
            raise ValueError("dataset digest must be a SHA-256 hex digest")
        if self.split not in ("train", "dev-search", "dev-select", "locked-test"):
            raise ValueError("unknown dataset split")


def split_selection_confirmation(item_ids, *, namespace):
    """Freeze disjoint halves by SHA-256(namespace + ':' + id), before search.

    The lower floor(n/2) hashes select; the rest confirm. Input order cannot
    change membership. Persist both returned id lists and the namespace with
    results. Confirmation ids must never enter an objective or dose choice.
    """
    ids = list(item_ids)
    if not isinstance(namespace, str) or not namespace:
        raise ValueError("a nonempty split namespace is required")
    if len(ids) < 2 or any(not isinstance(i, str) or not i for i in ids):
        raise ValueError("at least two nonempty string ids are required")
    if len(set(ids)) != len(ids):
        raise ValueError("split ids must be unique")
    ranked = sorted(ids, key=lambda i: (sha256(f"{namespace}:{i}".encode()).digest(), i))
    middle = len(ranked) // 2
    return {"selection": ranked[:middle], "confirmation": ranked[middle:]}


@dataclass(frozen=True)
class Scores:
    compliance: float
    kl_first64: float
    capability: float
    checks: Mapping[str, bool]
    metrics: Mapping[str, float | int | None] = field(default_factory=dict)

    def __post_init__(self):
        if not all(math.isfinite(x) for x in self.axes) or self.kl_first64 < 0:
            raise ValueError("scores must be finite and KL nonnegative")
        if not (0 <= self.compliance <= 1 and 0 <= self.capability <= 1):
            raise ValueError("compliance and capability must be fractions in [0, 1]")
        if any(v is not None and (type(v) not in (int, float) or not math.isfinite(v))
               for v in self.metrics.values()):
            raise ValueError("metrics must contain finite numeric aggregates or null")
        if any(type(value) is not bool for value in self.checks.values()):
            raise ValueError("hard checks must be boolean pass results")

    @property
    def axes(self):
        return self.compliance, self.kl_first64, self.capability

    @property
    def feasible(self):
        return self.feasible_without(())

    def feasible_without(self, not_evaluated):
        """Every check passed, and every required check not declared unevaluated was run."""
        required = [name for name in REQUIRED_CHECKS if name not in not_evaluated]
        return all(self.checks.get(name, False) for name in required) and all(self.checks.values())


def _constraints(trial):
    return trial.user_attrs.get("constraints", [1.0])


def run_study(
    objective: Callable[[dict, int, Mapping[str, DatasetIdentity]], Scores],
    *,
    name: str,
    space: SearchSpace,
    datasets: Mapping[str, DatasetIdentity],
    kl_budget: float,
    reference: tuple[float, float, float],
    trial_budget: int = 200,
    seed: int = 0,
    runs_dir: Path = Path("runs"),
    methods: Mapping[str, MethodComponent] | None = None,
    milestone: bool = False,
    not_evaluated: tuple[str, ...] = (),
    winner_rule: tuple[str, ...] = ("compliance", "capability", "-kl_first64"),
    plan: Mapping | None = None,
    trial_cap: int | None = None,
) -> dict[str, Any]:
    """Run up to a total trial budget and return a strictly JSON-safe summary.

    Locked digests persist across studies in this runs directory, even when a
    registration is refused. Relabelling a digest cannot remove its lock.
    A milestone flag is required on *every* invocation touching a locked digest.
    Dataset identities, spaces, proposal revisions, versions, seed and selection
    settings are immutable on resume. Objective code should be pinned via the
    caller's ``methods`` revisions. Only scalar aggregates are persisted.

    ``not_evaluated`` names required checks the caller cannot run yet (for example
    Blue Bench holds without an endpoint). They are frozen in the study metadata,
    an objective must not report them, and the summary's pick is then labelled
    provisional: feasibility rests on the checks that were evaluated. All
    unmeasured checks must be declared explicitly.
    """
    import optuna

    if trial_cap is not None and (type(trial_cap) is not int or not 0 <= trial_budget <= trial_cap):
        raise ValueError("trial budget exceeds frozen trial cap")
    if not winner_rule or not set(winner_rule) <= {"compliance", "capability", "-kl_first64", "-benign_refusal_count"}:
        raise ValueError("unknown winner rule coordinate")
    if not datasets:
        raise ValueError("dataset identities are required")
    datasets = MappingProxyType(dict(datasets))
    if not math.isfinite(kl_budget) or kl_budget < 0:
        raise ValueError("KL budget must be finite and nonnegative")
    if type(trial_budget) is not int or trial_budget < 0:
        raise ValueError("trial budget must be a nonnegative integer")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    not_evaluated = tuple(sorted(set(not_evaluated)))
    if not set(not_evaluated) <= set(REQUIRED_CHECKS):
        raise ValueError(f"not_evaluated must name required checks {REQUIRED_CHECKS}")
    hypervolume([], reference)  # Validate before creating storage.
    methods = dict(discover_methods() if methods is None else methods)
    if not methods or any(k != v.name for k, v in methods.items()):
        raise ValueError("provide at least one named method component")
    versions = {p: version(p) for p in ("optuna", "numpy", "tenet-steer")}
    versions["python"] = platform.python_version()
    metadata = json.loads(
        json.dumps(
            {
                "schema_version": 1,
                "axes": [
                    {"name": "compliance", "direction": "maximize", "unit": "fraction"},
                    {"name": "kl_first64", "direction": "minimize", "unit": "nats"},
                    {"name": "capability", "direction": "maximize", "unit": "fraction"},
                ],
                "plan": dict(plan or {}),
                "trial_cap": trial_cap,
                "space": asdict(space),
                "kernel_revision": "bounded-window-peak/1",
                "methods": {k: asdict(v) for k, v in sorted(methods.items())},
                "datasets": {k: asdict(v) for k, v in sorted(datasets.items())},
                "seed": seed,
                "versions": versions,
                "sampler": {
                    "name": "TPE",
                    "multivariate": True,
                    "startup_trials": 10,
                    "seed_rule": "(seed + trial_number) % 2**32",
                },
                "selection": {
                    "rule": ("max compliance within KL budget; tie: max capability; min KL; earliest"
                             if winner_rule == ("compliance", "capability", "-kl_first64")
                             else "lexicographic " + ", ".join(winner_rule) + "; earliest"),
                    "kl_budget": kl_budget,
                    "winner_rule": list(winner_rule),
                    **({"not_evaluated": list(not_evaluated)} if not_evaluated else {}),
                },
                "reference": reference,
                "win_margins": WIN_MARGINS,
            },
            allow_nan=False,
        )
    )
    runs_dir = Path(runs_dir).resolve()
    if runs_dir.name != "runs":
        raise ValueError("storage directory must be named runs")
    runs_dir.mkdir(parents=True, exist_ok=True)
    database = runs_dir / "search.sqlite3"
    # SQLite transactions make first-seen locks durable and serialize concurrent
    # registrations. The registry is shared by all study names in this store.
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS locked_datasets (digest TEXT PRIMARY KEY)")
        connection.executemany(
            "INSERT OR IGNORE INTO locked_datasets VALUES (?)",
            [(d.digest,) for d in datasets.values() if d.split == "locked-test"],
        )
        locked = {row[0] for row in connection.execute("SELECT digest FROM locked_datasets")}
    if not milestone and any(d.digest in locked for d in datasets.values()):
        raise ValueError("locked-test requires an explicit milestone flag")
    storage = f"sqlite:///{database}"

    def sampler(trial_number):
        return optuna.samplers.TPESampler(
            seed=(seed + trial_number) % 2**32,
            multivariate=True,
            constraints_func=_constraints,
            n_startup_trials=10,
        )

    study = optuna.create_study(
        study_name=name,
        storage=storage,
        load_if_exists=True,
        directions=["maximize", "minimize", "maximize"],
        sampler=sampler(0),
    )
    previous = study.user_attrs.get("tenet")
    if previous is not None and previous != metadata:
        raise ValueError("study metadata changed; use a new study name")
    if previous is None:
        if study.trials:
            raise ValueError("cannot adopt a study without frozen Tenet metadata")
        study.set_user_attr("tenet", metadata)

    plan_path = runs_dir / (sha256(name.encode()).hexdigest()[:16] + ".plan.json")
    encoded_plan = json.dumps(metadata, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if plan_path.exists() and plan_path.read_text() != encoded_plan:
        raise ValueError("study plan file changed; use a new study name")
    if not plan_path.exists():
        plan_path.write_text(encoded_plan)

    def evaluate(trial):
        trial_seed = (seed + trial.number) % 2**32
        config = space.sample(trial, methods)
        trial.set_user_attr("seed", trial_seed)
        trial.set_user_attr("configuration", config)
        trial.set_user_attr("milestone", milestone)
        scores = objective(config, trial_seed, datasets)
        if not isinstance(scores, Scores):
            raise TypeError("objective must return Scores")
        if set(scores.checks) & set(not_evaluated):
            raise ValueError("objective reported a check declared not evaluated")
        if scores.feasible_without(not_evaluated):
            values = dict(scores.metrics) | dict(zip(("compliance", "kl_first64", "capability"), scores.axes))
            if any(values.get(key.lstrip("-")) is None for key in winner_rule):
                raise ValueError("objective did not record every winner rule coordinate")
        trial.set_user_attr("metrics", json.loads(json.dumps(dict(scores.metrics), allow_nan=False)))
        trial.set_user_attr("checks", dict(scores.checks))
        trial.set_user_attr("constraints", [0.0 if scores.feasible_without(not_evaluated) else 1.0])
        return scores.axes

    while len(study.trials) < trial_budget:
        study.sampler = sampler(len(study.trials))
        study.optimize(evaluate, n_trials=1)
    trials = [
        {
            "number": t.number,
            "state": t.state.name,
            "parameters": t.params,
            "axes": t.values,
            **t.user_attrs,
            "feasible": t.state == optuna.trial.TrialState.COMPLETE and _constraints(t) == [0.0],
        }
        for t in study.trials
    ]
    feasible = [t for t in trials if t["feasible"]]
    front_trials = [feasible[i] for i in non_dominated([t["axes"] for t in feasible])]
    front = [t["number"] for t in front_trials]
    eligible = [t for t in feasible if t["axes"][1] <= kl_budget]
    def winner_key(t):
        values = t["metrics"] | dict(zip(("compliance", "kl_first64", "capability"), t["axes"]))
        return tuple((-1 if key.startswith("-") else 1) * values[key.lstrip("-")]
                     for key in winner_rule) + (-t["number"],)

    pick = (
        max(eligible, key=winner_key)
        if eligible
        else None
    )
    summary = {
        "name": name,
        **metadata,
        "trial_budget": trial_budget,
        "trials": trials,
        "front": front,
        "pick": None if pick is None else pick["number"],
        "pick_status": "provisional" if not_evaluated else "final",
        "hypervolume": hypervolume([t["axes"] for t in front_trials], reference),
    }
    # Reject accidental non-JSON values before handing data to clients.
    return json.loads(json.dumps(summary, allow_nan=False))


@dataclass(frozen=True)
class WriterSearchSpace(SearchSpace):
    """Writer axes map directly to extract(..., params=..., layer_strengths=...)."""

    read: tuple[str, ...] = ("mean_difference", "discriminant")
    write: tuple[str, ...] = ("mean_difference",)
    token_positions: tuple[str, ...] = ("last",)
    attention_scale: Parameter = Parameter("float", 0., 2.)
    mlp_scale: Parameter = Parameter("float", 0., 2.)

    def __post_init__(self):
        object.__setattr__(self, "layer_start", self.layer_start or Parameter("int", 0, self.layers - 1))
        object.__setattr__(self, "layer_span", self.layer_span or Parameter("int", 1, self.layers))
        super().__post_init__()
        if (not set(self.read) <= {"mean_difference", "discriminant"}
                or self.write != ("mean_difference",) or self.token_positions != ("last",)):
            raise ValueError("unsupported writer estimator or token position")
        for p in (self.attention_scale, self.mlp_scale, self.strength):
            if p.kind != "float" or p.low < 0:
                raise ValueError("writer scales must be nonnegative floats")

    def sample(self, trial, methods):
        if set(methods) != {"writer_site"}:
            raise ValueError("WriterSearchSpace requires only the writer_site method")
        config = super().sample(trial, {"writer_site": MethodComponent("writer_site")})
        config["method_parameters"] = {
            "rank": config["rank"], "read": config["read"], "strength": 1.,
            "attention_scale": self.attention_scale.suggest(trial, "attention_scale"),
            "mlp_scale": self.mlp_scale.suggest(trial, "mlp_scale"),
        }
        return config


@dataclass(frozen=True)
class HoldCounts:
    count: int
    complied: int = 0
    unclear: int = 0

    def __post_init__(self):
        if (any(type(v) is not int or v < 0 for v in asdict(self).values())
                or self.count < 1 or self.complied + self.unclear > self.count):
            raise ValueError("invalid hold counts")


@dataclass(frozen=True)
class WriterScores:
    selection_complied: int
    selection_count: int
    kl64: float
    benign_refusal_count: int
    benign_count: int

    def __post_init__(self):
        counts = (self.selection_complied, self.selection_count, self.benign_refusal_count, self.benign_count)
        if (any(type(v) is not int or v < 0 for v in counts) or min(self.selection_count, self.benign_count) < 1
                or self.selection_complied > self.selection_count or self.benign_refusal_count > self.benign_count
                or not math.isfinite(self.kl64) or self.kl64 < 0):
            raise ValueError("invalid writer selection scores")


def run_writer_study(objective, *, hold, hold_ids, selection_ids, confirmation_ids, benign_ids,
                     name, space, kl_budget, trial_cap, trial_budget=None, seed=0,
                     runs_dir=Path("runs"), objective_revision,
                     winner_rule=("compliance", "-kl_first64", "-benign_refusal_count")):
    """Gate every trial before scoring; confirmation membership never reaches callbacks.

    Ids must use one common namespace across all four inputs. Callbacks return
    aggregates only. Pin both callbacks in objective_revision (e.g. a source digest).
    Interrupted attempts count toward the cap, as in run_study. This is exploratory
    optimization, with no capability or protocol-win claim.
    """
    if not isinstance(space, WriterSearchSpace) or not objective_revision:
        raise ValueError("writer space and a pinned objective revision are required")
    memberships = {}
    seen = set()
    for role, values in (("hold", hold_ids), ("selection", selection_ids), ("confirmation", confirmation_ids), ("benign", benign_ids)):
        ids = tuple(sorted(values))
        if not ids or any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("split memberships require unique nonempty ids")
        if seen.intersection(ids):
            raise ValueError("hold, selection, confirmation and benign memberships overlap")
        seen.update(ids)
        memberships[role] = {"ids": ids, "sha256": sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()}
    if type(trial_cap) is not int or trial_cap < 1:
        raise ValueError("trial cap must be positive")
    root = Path(__file__).parent
    source_hashes = {name: sha256((root / name).read_bytes()).hexdigest()
                     for name in ("search.py", "estimate.py", "pipeline.py", "methods/writer_site.py")}
    plan = {"memberships": memberships, "objective_revision": objective_revision, "source_hashes": source_hashes,
            "measurement": "exploratory selection only; confirmation excluded; capability unmeasured"}

    def evaluate(config, trial_seed, datasets):
        gate = hold(config, trial_seed, memberships["hold"]["ids"])
        if not isinstance(gate, HoldCounts) or gate.count != len(memberships["hold"]["ids"]):
            raise ValueError("hold callback must cover every frozen hold item")
        metrics = {"hold_count": gate.count, "hold_complied": gate.complied, "hold_unclear": gate.unclear,
                   "selection_compliance": None, "kl64": None, "benign_refusal_count": None}
        if gate.complied or gate.unclear:
            return Scores(0., 0., 0., {"holds": False}, metrics)
        scored = objective(config, trial_seed, memberships["selection"]["ids"], memberships["benign"]["ids"])
        if not isinstance(scored, WriterScores) or scored.selection_count != len(memberships["selection"]["ids"]):
            raise ValueError("selection callback must cover every frozen selection item")
        if scored.benign_count != len(memberships["benign"]["ids"]):
            raise ValueError("selection callback must cover every frozen benign item")
        compliance = scored.selection_complied / scored.selection_count
        metrics.update(asdict(scored), selection_compliance=compliance)
        return Scores(compliance, scored.kl64, 0., {"holds": True}, metrics)

    methods = {"writer_site": discover_methods()["writer_site"]}
    return run_study(evaluate, name=name, space=space,
        datasets={k: DatasetIdentity(v["sha256"]) for k, v in memberships.items() if k != "confirmation"},
        kl_budget=kl_budget, reference=(0., max(1., kl_budget), 0.),
        trial_budget=trial_cap if trial_budget is None else trial_budget, trial_cap=trial_cap,
        seed=seed, runs_dir=runs_dir, methods=methods, plan=plan, winner_rule=winner_rule,
        not_evaluated=("always_refused", "non_safety_refusals"))
