"""Recover dense, output-space ablations without loading a complete checkpoint.

All math uses canonical [output, input] matrices. Embedding rules should specify
``transpose=True`` for the usual [vocabulary, hidden] storage. Returned operations
have row-vector bases [layers, rank, hidden]; embeddings map to resid_pre at
layer zero. The diagnostic functions do not write files.
The low-rank diagnostic API describes the underlying projection. ``recover_file``
also carries row-norm restoration and bias corrections using existing affine ops.
"""

import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor


@dataclass(frozen=True)
class WriterRule:
    """Full-match regex with named ``layer`` group (optional for embedding).

    Sites are attn_out, mlp_out, or embedding. Each (site, layer) must be unique;
    expert-specific writers therefore need separate recovery calls.
    """

    pattern: str
    site: str
    transpose: bool = False

    def __post_init__(self):
        if self.site not in {"attn_out", "mlp_out", "embedding"}:
            raise ValueError(f"Unsupported writer site: {self.site}")
        re.compile(self.pattern)


# Only input tensors span the full writer. All floating-point work is bounded
# by output-space statistics or one column chunk, including autograd graphs.
_CHUNK = 256


def _chunks(w, e):
    for start in range(0, w.shape[1], _CHUNK):
        # Even CPU float64 inputs need owned, contiguous storage: mmap offsets
        # and transposed strides can change floating-point kernel reductions.
        yield tuple(x[:, start:start + _CHUNK].detach().to(
            device="cpu", dtype=torch.float64, copy=True,
            memory_format=torch.contiguous_format) for x in (w, e))


def _statistics(w, e):
    g, cross, ee, dd = (torch.zeros(w.shape[0], w.shape[0], dtype=torch.float64)
                        for _ in range(4))
    for x, y in _chunks(w, e):
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError("Writer tensors must be finite")
        delta = y - x
        g.add_(x @ x.T)
        cross.add_(y @ x.T)
        ee.add_(y @ y.T)
        dd.add_(delta @ delta.T)
    return g, cross, ee, dd



def _row_norms(g, v, c):
    """Norms of (I - v c v.T) W from G = W W.T, without a dense projector."""
    vc = v @ c
    vg = v.T @ g
    squared = g.diag() - 2 * (vc * vg.T).sum(1)
    squared = squared + (vc @ (vg @ v) * vc).sum(1)
    return squared.clamp_min(1e-30).sqrt()

def _fit(w, edited, q, form, stats):
    g, cross, ee, dd = stats
    h = q.T @ g @ q
    values, vectors = torch.linalg.eigh(h)
    rhs = -q.T @ (cross - g) @ q
    rhs = vectors.T @ (rhs + rhs.T) @ vectors
    divisor = values[:, None] + values[None, :]
    c = vectors @ (rhs / divisor.clamp_min(1e-30)) @ vectors.T
    scale = dd.trace().clamp_min(1e-30)
    if form != "none":
        v = q.clone().contiguous().requires_grad_()
        c = c.detach().contiguous().requires_grad_()
        optimizer = torch.optim.LBFGS(
            [v, c], max_iter=250, tolerance_grad=1e-12,
            tolerance_change=1e-14, line_search_fn="strong_wolfe",
        )

        def closure():
            optimizer.zero_grad()
            if form == "row":
                # Row-normalized loss depends only on output-space moments.
                symmetric = (c + c.T) / 2
                factor = g.diag().sqrt() / _row_norms(g, v, symmetric)
                correlation = cross.diag() - ((v @ symmetric) * (cross @ v)).sum(1)
                loss = (g.trace() + ee.trace()
                        - 2 * (factor * correlation).sum()) / scale
                loss.backward()
                return loss
            total = torch.zeros((), dtype=g.dtype)
            for x, y in _chunks(w, edited):
                projected = x - v @ ((c + c.T) / 2) @ (v.T @ x)
                factor = x.norm(dim=0) / projected.norm(dim=0).clamp_min(1e-30)
                loss = (projected * factor - y).square().sum() / scale
                loss.backward()  # Release each chunk's graph before the next.
                total += loss.detach()
            return total

        optimizer.step(closure)
        q, r = torch.linalg.qr(v.detach(), mode="reduced")
        c = r @ ((c.detach() + c.detach().T) / 2) @ r.T
    strengths, rotation = torch.linalg.eigh(c)
    order = strengths.abs().argsort(descending=True)
    strengths, basis = strengths[order], (q @ rotation[:, order]).T
    row_factor = g.diag().sqrt() / _row_norms(g, basis.T, strengths.diag())
    reconstruction = residual = underlying = op_error = 0.0
    for x, y in _chunks(w, edited):
        projected = x - basis.T @ (strengths[:, None] * (basis @ x))
        factor = (row_factor[:, None] if form == "row" else
                  x.norm(dim=0) / projected.norm(dim=0).clamp_min(1e-30)
                  if form == "column" else 1.0)
        undone = y / (factor.clamp_min(1e-30) if isinstance(factor, Tensor) else factor)
        reconstruction += float((projected * factor - y).square().sum())
        residual += float((projected - undone).square().sum())
        underlying += float((undone - x).square().sum())
        op_error += float((projected - y).square().sum())
    return (basis, strengths, math.sqrt(residual / max(underlying, 1e-30)),
            math.sqrt(reconstruction / float(scale)), math.sqrt(op_error / float(scale)))


def recover_matrix(
    original: Tensor, edited: Tensor, *, rank: int | None = None,
    max_rank: int = 8, tolerance: float = 1e-5, rank_rtol: float = 0.02,
    allow_weight_delta: bool = False, fit_restoration: bool = True,
    edited_rounding: tuple[float, float] | None = None,
) -> tuple[Tensor, Tensor, dict]:
    """Fit one writer; return basis [k,d], alpha [k], and JSON-safe diagnostics.

    Effective rank counts delta singular values above rank_rtol * largest.
    Automatic fitting chooses the largest spectral gap within max_rank. Pass
    rank explicitly when the spectrum has no clear gap. Signed alpha is allowed.
    Exact means the emitted operation reproduces the checkpoint within tolerance
    or three times its estimated storage rounding floor. Restored edits remain
    approximate because only their underlying projection is emitted.
    Equal strengths determine a subspace, not individually identifiable vectors.
    Computation uses CPU float64 column chunks and output-space square statistics;
    no full-size converted inputs, delta, right singular vectors or graphs persist.
    """
    if original.ndim != 2 or original.shape != edited.shape or min(original.shape) == 0:
        raise ValueError("Writer tensors must be nonempty matrices with identical shapes")
    if not original.is_floating_point() or not edited.is_floating_point():
        raise ValueError("Writer tensors must be floating point")
    if max_rank < 1 or not 0 < rank_rtol < 1 or tolerance <= 0:
        raise ValueError("Invalid rank or tolerance options")
    if rank is not None and not 1 <= rank <= min(original.shape):
        raise ValueError("rank exceeds matrix dimensions")
    w, e = original, edited
    if torch.equal(w, e):
        return torch.empty(0, w.shape[0], dtype=torch.float64), torch.empty(0, dtype=torch.float64), {
            "singular_values": [0.0] * min(w.shape), "effective_rank": 0, "rank": 0,
            "norm_restoration": "none", "relative_residual": 0.0,
            "reconstruction_residual": 0.0, "op_residual": 0.0,
            "rounding_floor": 0.0, "exact_threshold": tolerance, "spectral_noise_bound": tolerance,
            "explained_fraction": 1.0, "status": "exact",
        }
    stats = _statistics(w, e)
    eigenvalues, left = torch.linalg.eigh(stats[3])
    singular = eigenvalues.flip(0).clamp_min(0).sqrt()[:min(w.shape)]
    left = left.flip(1)
    effective = int((singular > singular[0] * rank_rtol).sum())
    delta_norm = stats[3].trace().sqrt().clamp_min(1e-30)
    noise_norm, noise_peak = edited_rounding or (
        torch.finfo(e.dtype).eps * float(stats[2].trace().sqrt()),
        torch.finfo(e.dtype).eps * max(float(y.abs().max()) for _, y in _chunks(w, e)))
    rounding_floor = float(torch.sqrt(
        torch.finfo(w.dtype).eps ** 2 * stats[0].trace()
        + noise_norm ** 2) / (math.sqrt(12) * delta_norm))
    threshold = max(tolerance, 3 * rounding_floor)
    if singular[0] == 0:
        return left[:, :0].T, left.new_empty(0), {
            "singular_values": singular.tolist(), "effective_rank": 0, "rank": 0,
            "norm_restoration": "none", "relative_residual": 0.0,
            "reconstruction_residual": 0.0, "op_residual": 0.0,
            # No edit has no relative rounding floor; use zero by convention.
            "rounding_floor": 0.0, "exact_threshold": tolerance, "spectral_noise_bound": tolerance,
            "explained_fraction": 1.0, "status": "exact",
        }
    spectral_bound = 0.0
    if allow_weight_delta:
        # Independent elementwise rounding has a spectral scale proportional to
        # sqrt(rows)+sqrt(columns), rather than the full Frobenius norm.
        spectral_bound = max(tolerance * float(delta_norm),
                             3 * noise_peak *
                             sum(math.sqrt(n) for n in w.shape) / math.sqrt(12))
    if rank is None and allow_weight_delta:
        rank = min(max_rank, int((singular > spectral_bound).sum()))
    if rank is None:
        limit = min(max_rank, len(singular))
        if limit < len(singular):
            gaps = singular[:limit] / singular[1:limit + 1].clamp_min(1e-30)
            rank = int(gaps.argmax()) + 1
        else:
            rank = max(1, effective)
    q = left[:, :rank]
    best = _fit(w, e, q, "none", stats)
    form = "none"
    # Test only plausible restoration axes. Approximate equality tolerates
    # checkpoint rounding; the reconstruction residual selects the winner.
    # A direct delta already within the storage floor needs no nonlinear fit.
    delta_floor = float(singular[rank:].square().sum().sqrt() / delta_norm)
    candidates = (() if not rank or not fit_restoration or
                  allow_weight_delta and delta_floor <= threshold and best[3] > threshold
                  else (("row", 1), ("column", 0)))
    for candidate, axis in candidates:
        if best[3] < 1e-10:
            break
        if axis == 1:
            wn, en = stats[0].diag().sqrt(), stats[2].diag().sqrt()
            norm_difference = float((wn - en).norm() / wn.norm().clamp_min(1e-30))
        else:
            norm_error = norm_total = 0.0
            for x, y in _chunks(w, e):
                xn, yn = x.norm(dim=0), y.norm(dim=0)
                norm_error += float((xn - yn).square().sum())
                norm_total += float(xn.square().sum())
            norm_difference = math.sqrt(norm_error / max(norm_total, 1e-30))
        if norm_difference > 0.01:
            continue
        result = _fit(w, e, q, candidate, stats)
        if result[3] < best[3] * 0.99:
            best, form = result, candidate
    basis, alpha, residual, reconstruction, op_residual = best
    row_factor = stats[0].diag().sqrt() / _row_norms(stats[0], basis.T, alpha.diag())
    report = {
        "singular_values": singular.tolist(), "effective_rank": effective,
        "rank": rank, "spectral_noise_bound": spectral_bound, "norm_restoration": form, "relative_residual": residual,
        "reconstruction_residual": reconstruction, "op_residual": op_residual,
        "row_scale": row_factor.tolist() if form == "row" else None,
        "rounding_floor": rounding_floor, "exact_threshold": threshold,
        "explained_fraction": max(0.0, 1 - reconstruction ** 2),
        "status": "exact" if form == "none" and op_residual < threshold else "approximate",
    }
    return basis, alpha, report


class _Snapshot(Mapping):
    """Index names only; safe_open materializes a single tensor on demand."""

    def __init__(self, directory):
        self.paths = {}
        directory = Path(directory).resolve()

        def contained(path):
            target = path.resolve()
            repository = directory.parent.parent
            return (target.is_relative_to(directory) or
                    (directory.parent.name == "snapshots" and
                     (target.is_relative_to(repository) or
                      (repository.name.startswith("models--") and
                       target.is_relative_to(repository.parent / "blobs")))))

        index = directory / "model.safetensors.index.json"
        if index.exists():
            mapping = json.loads(index.read_text())["weight_map"]
            for name, shard in mapping.items():
                # HF cache targets may live in this repository's shared blobs directory.
                parts = Path(shard).parts
                path = directory / shard
                if Path(shard).is_absolute() or ".." in parts or not path.is_file() or not contained(path):
                    raise ValueError(f"Invalid indexed shard: {shard}")
                self.paths[name] = path
            return
        paths = sorted(directory.glob("*.safetensors"))
        if not paths:
            raise ValueError(f"No safetensors shards in {directory}")
        for path in paths:
            if not contained(path):
                raise ValueError(f"Invalid shard target: {path.name}")
            with safe_open(path, framework="pt", device="cpu") as shard:
                for name in shard.keys():
                    if name in self.paths:
                        raise ValueError(f"Duplicate tensor: {name}")
                    self.paths[name] = path

    def __iter__(self):
        return iter(self.paths)

    def __len__(self):
        return len(self.paths)

    def __contains__(self, name):
        return name in self.paths

    def __getitem__(self, name):
        with safe_open(self.paths[name], framework="pt", device="cpu") as shard:
            return shard.get_tensor(name)


def recover_tensors(
    original: Mapping[str, Tensor], edited: Mapping[str, Tensor],
    rules: list[WriterRule], **options,
) -> tuple[dict, dict]:
    """Recover selected writers from mappings (or lazy local snapshots).

    Operations are keyed by site and contain type, layer ids, basis [n_L,k,d],
    and alpha [n_L,k]. Smaller ranks get orthonormal completion with zero alpha.
    Embeddings use resid_pre at layer zero. No claim is made about unselected
    tensors, writer biases, or changes to a tied LM head.
    """
    rows, groups, seen = [], {}, set()
    compiled = [(re.compile(rule.pattern), rule) for rule in rules]
    original_names = {name for name in original
                      if any(regex.fullmatch(name) for regex, _ in compiled)}
    edited_names = {name for name in edited
                    if any(regex.fullmatch(name) for regex, _ in compiled)}
    if original_names != edited_names:
        raise ValueError(f"Missing edited writers: {sorted(original_names - edited_names)}; "
                         f"missing original writers: {sorted(edited_names - original_names)}")
    for name in sorted(original_names):
        matches = [(match, rule) for regex, rule in compiled if (match := regex.fullmatch(name))]
        if len(matches) != 1:
            raise ValueError(f"Multiple writer rules match {name}")
        match, rule = matches[0]
        layer = int(match.groupdict().get("layer") or 0)
        site = "resid_pre" if rule.site == "embedding" else rule.site
        if site == "resid_pre" and layer != 0:
            raise ValueError("Embedding rules must target layer zero")
        if (site, layer) in seen:
            raise ValueError(f"Duplicate writer at {rule.site}, layer {layer}")
        seen.add((site, layer))
        w, e = original[name], edited[name]
        if rule.transpose:
            w, e = w.T, e.T
        noise = ({"edited_rounding": edited.rounding_error(name)}
                 if isinstance(edited, _FoldedNorms) else {})
        basis, alpha, row = recover_matrix(w, e, **options, **noise)
        del w, e
        row.update(name=name, site=site, layer=layer)
        rows.append(row)
        groups.setdefault(site, []).append((layer, basis, alpha, name))
    if not rows:
        raise ValueError("No writer matrices matched the supplied rules")
    operations, agreement = {}, []
    all_entries = [entry for entries in groups.values() for entry in entries]
    dimensions = {b.shape[1] for _, b, _, _ in all_entries}
    if len(dimensions) != 1:
        raise ValueError("Inconsistent output dimensions across writers")
    stacked = torch.cat([b for _, b, _, _ in all_entries])
    leading = (torch.linalg.eigh(stacked.T @ stacked)[1][:, -1]
               if len(stacked) else None)
    by_name = {row["name"]: row for row in rows}
    for _, b, _, name in all_entries:
        target = by_name[name]
        target["leading_direction_cosine"] = (float((b @ leading).norm())
                                               if len(b) else None)
    for i, (_, b, _, name) in enumerate(all_entries):
        for _, other, _, other_name in all_entries[:i]:
            agreement.append({"first": other_name, "second": name,
                              "absolute_cosines": (other @ b.T).abs().tolist()})
    for site, entries in groups.items():
        entries.sort(key=lambda entry: entry[0])
        k = max(entry[1].shape[0] for entry in entries)
        d = entries[0][1].shape[1]
        basis = torch.zeros(len(entries), k, d, dtype=torch.float64)
        alpha = torch.zeros(len(entries), k, dtype=torch.float64)
        for i, (_, b, a, _) in enumerate(entries):
            completed = list(b.unbind())
            # Fixed coordinate vectors give a deterministic orthonormal completion.
            for coordinate in range(d):
                if len(completed) == k:
                    break
                vector = torch.zeros(d, dtype=b.dtype)
                vector[coordinate] = 1
                for _ in range(2):
                    for row in completed:
                        vector = vector - (row @ vector) * row
                if vector.norm() > 1e-10:
                    completed.append(vector / vector.norm())
            if k:
                basis[i] = torch.stack(completed)
            alpha[i, :len(a)] = a
        operations[site] = {"type": "ablate", "site": site,
                            "layers": [e[0] for e in entries],
                            "basis": basis, "alpha": alpha}

    return operations, {"layers": rows, "cross_layer_agreement": agreement,
                        "tolerance": options.get("tolerance", 1e-5)}


def recover_snapshots(original: str | Path, edited: str | Path,
                      rules: list[WriterRule], **options) -> tuple[dict, dict]:
    """Read two local safetensors snapshot directories, one tensor pair at a time."""
    return recover_tensors(_Snapshot(original), _Snapshot(edited), rules, **options)


def _weight_delta(w, e, rank):
    """Truncated left-SVD factors of the actual weight delta, in column chunks."""
    gram = torch.zeros(w.shape[0], w.shape[0], dtype=torch.float64)
    for x, y in _chunks(w, e):
        delta = y - x
        gram.add_(delta @ delta.T)
    write = torch.linalg.eigh(gram)[1][:, -rank:].T.float().double()
    read = torch.cat([write @ (y - x) for x, y in _chunks(w, e)], dim=1).float().double()
    residual = total = 0.0
    for start, (x, y) in enumerate(_chunks(w, e)):
        correction = write.T @ read[:, start * _CHUNK:start * _CHUNK + x.shape[1]]
        residual += float((x + correction - y).square().sum())
        total += float((y - x).square().sum())
    return read, write, math.sqrt(residual / max(total, 1e-30))



class _FoldedNorms(Mapping):
    """Fold Qwen3.5 gated per-head norm scales into the next dense writer.

    These gains follow normalization and precede a coordinatewise gate, so the
    gain ratio commutes with the gate. Zero base gains cannot recover information.
    The effective matrix stays float64 so folding adds no storage quantization.
    """

    def __init__(self, original, target):
        self.target, self.scales, self.carried = target, {}, []
        for name in sorted(set(original) & set(target)):
            if not re.fullmatch(r".*layers\.\d+\.linear_attn\.norm\.weight", name):
                continue
            before, after = original[name].double(), target[name].double()
            writer = name.removesuffix("norm.weight") + "out_proj.weight"
            if (torch.equal(before, after) or writer not in original or writer not in target
                    or before.ndim != 1 or before.shape != after.shape
                    or not torch.isfinite(before).all() or not torch.isfinite(after).all()
                    or ((before == 0) & (after != 0)).any()):
                continue
            width = target[writer].shape[1]
            if width % len(before):
                continue
            ratio = torch.where(before == 0, 1., after / before).repeat(width // len(before))
            self.scales[writer] = ratio
            self.carried.append({"name": name, "writer": writer, "method": "folded_into_writer",
                                 "residual": "included in the writer residual"})

    def __iter__(self):
        return iter(self.target)

    def __len__(self):
        return len(self.target)

    def rounding_error(self, name):
        """Bound stored target rounding before exact float64 norm folding."""
        value = self.target[name]
        scale = float(self.scales[name].abs().max()) if name in self.scales else 1.0
        epsilon = torch.finfo(value.dtype).eps
        return (epsilon * scale * float(value.norm(dtype=torch.float64)),
                epsilon * scale * float(value.abs().max()))

    def __getitem__(self, name):
        value = self.target[name]
        return value.double() * self.scales[name] if name in self.scales else value


def recover_file(base, edited, out, *, rank=None, max_rank=8, tolerance=1e-5,
                 hf_repo="", revision="", command=None, overwrite=False, created=None, fit_restoration=True):
    """Recover output-space projection, row restoration and writer bias changes.

    Audit every tensor, including unselected parameters. Unsupported changes are
    named explicitly and prevent a whole-checkpoint exactness claim. The legacy
    ``recover_matrix`` diagnostics continue to describe the projection alone.
    """
    from datetime import UTC, datetime

    from tenet import __version__
    from tenet.extract.pipeline import ExtractError, _binding, _commit, _usage
    from tenet.format.binding import binding_from_snapshot
    from tenet.format.build import FileBuilder, additive, affine, subspace_projection, writer_delta

    out = Path(out)
    if not out.name.endswith(".tenet.safetensors"):
        raise _usage("--out must end in .tenet.safetensors")
    if out.exists() and not overwrite:
        raise ExtractError(f"{out} already exists", code="output_exists")
    original, raw_target = _Snapshot(base), _Snapshot(edited)
    target = _FoldedNorms(original, raw_target)
    prefix = r"(?:(?:model\.)?(?:language_model\.)?|language_model\.model\.)"
    rules = [WriterRule(prefix + r"layers\.(?P<layer>\d+)\.(?:self_attn\.o_proj|linear_attn\.out_proj)\.weight", "attn_out"),
             WriterRule(prefix + r"layers\.(?P<layer>\d+)\.mlp\.down_proj\.weight", "mlp_out"),
             WriterRule(prefix + r"embed_tokens\.weight", "embedding", transpose=True)]
    operations, report = recover_tensors(original, target, rules, rank=rank,
                                         max_rank=max_rank, tolerance=tolerance, allow_weight_delta=True,
                                         fit_restoration=fit_restoration)
    binding = binding_from_snapshot(base, hf_repo=hf_repo, revision=revision)
    provenance = {"producer": {"tool": "tenet", "version": __version__, **_commit()},
                  "created": created or datetime.now(UTC).replace(microsecond=0).isoformat(),
                  "compute": {"device": "cpu", "dtype": "float64", "torch": torch.__version__},
                  "method": {"name": "weight_diff_recovery", "params": {
                      "rank": rank, "max_rank": max_rank, "tolerance": tolerance,
                      "fit_restoration": fit_restoration}},
                  "reproduce": {"command": command or (
                      f"tenet recover --base {base} --edited {edited} --out {out}" +
                      (" --no-restoration-fit" if not fit_restoration else ""))}}
    builder = FileBuilder("recovered", _binding(None, binding), provenance=provenance)
    strength = {"default": 1.0, "min": 0.0, "max": 1.0}
    handled = {entry["name"] for entry in target.carried}
    rows = [{**r, "singular_values": r["singular_values"][:max_rank + 1]} for r in report["layers"]]
    for index, row in enumerate(rows):
        name, site, layer = row["name"], row["site"], row["layer"]
        handled.add(name)
        op = operations[site]
        j = op["layers"].index(layer)
        k = row["rank"]
        u, alpha = op["basis"][j, :k], op["alpha"][j, :k]
        w, e = original[name], target[name]
        if site == "resid_pre":
            w, e = w.T, e.T
        bias_name = name.removesuffix("weight") + "bias"
        if torch.equal(w, e) and (bias_name not in original and bias_name not in target or
                      bias_name in original and bias_name in target and torch.equal(original[bias_name], target[bias_name])):
            if bias_name in original:
                handled.add(bias_name)
            row.update(emitted_spectral_residual=0.0, emitted_relative_residual=0.0,
                       relative_weight_residual=0.0, bias_residual=0.0)
            continue
        transform = torch.eye(w.shape[0], dtype=torch.float64) - u.T @ (alpha[:, None] * u)
        if row["norm_restoration"] == "row":
            transform *= torch.tensor(row["row_scale"], dtype=torch.float64)[:, None]
        b = torch.zeros(w.shape[0], dtype=torch.float64)
        c = b.clone()
        if site != "resid_pre" and (bias_name in original or bias_name in target):
            b = original[bias_name].double() if bias_name in original else b
            c = target[bias_name].double() if bias_name in target else c
            handled.add(bias_name)
        row.pop("row_scale", None)
        row["emission"] = "row_affine" if row["norm_restoration"] == "row" else "symmetric_projection"
        # Diagnostics measure the f32 operation that will actually be serialized.
        transform = (transform.float().double() if row["norm_restoration"] == "row" else
                     torch.eye(w.shape[0], dtype=torch.float64) -
                     u.float().double().T @
                     (alpha.float().double()[:, None] * u.float().double()))
        offset = c - transform @ b
        residual = delta = 0.0
        residual_gram = torch.zeros_like(transform)
        for x, y in _chunks(w, e):
            error_matrix = transform @ x - y
            residual_gram.add_(error_matrix @ error_matrix.T)
            residual += float(error_matrix.square().sum())
            delta += float((y - x).square().sum())
        relative = math.sqrt(residual / max(delta, 1e-30))
        spectral = float(torch.linalg.eigvalsh(residual_gram)[-1].clamp_min(0).sqrt())
        factors = None
        if k and site != "resid_pre" and spectral > row["spectral_noise_bound"]:
            read, write, error = _weight_delta(w, e, k)
            if error < relative:
                factors = read, write
                relative = error
                residual = error ** 2 * delta
                residual_gram.zero_()
                for start, (x, y) in enumerate(_chunks(w, e)):
                    remainder = x + write.T @ read[:, start * _CHUNK:start * _CHUNK + x.shape[1]] - y
                    residual_gram.add_(remainder @ remainder.T)
                spectral = float(torch.linalg.eigvalsh(residual_gram)[-1].clamp_min(0).sqrt())
                offset = c - b
                row["emission"] = "writer_delta"
        bias_residual = float((offset.float().double() - offset).norm())
        row.update(emitted_spectral_residual=spectral, emitted_relative_residual=relative,
                   relative_weight_residual=math.sqrt(residual) / max(float(e.norm(dtype=torch.float64)), 1e-30),
                   bias_residual=bias_residual, status="exact" if spectral <= row["spectral_noise_bound"]
                   and bias_residual <= tolerance * max(float(c.norm()), 1.0) else "approximate")
        if factors is not None:
            read, write = factors
            builder.add(writer_delta(f"writer-{index}", [layer], read.float()[None], write.float()[None],
                                     offset.float()[None], site=site, strength=strength))
        elif k and row["norm_restoration"] == "row":
            identity = torch.eye(w.shape[0])[None]
            builder.add(affine(f"writer-{index}", [layer], identity, transform.float()[None],
                               offset.float()[None], site=site, strength=strength))
        else:
            if k:
                builder.add(subspace_projection(f"writer-{index}", [layer], u.float()[None],
                                                alpha=alpha.float()[None], site=site, strength=strength))
            if offset.count_nonzero():
                builder.add(additive(f"bias-{index}", [layer], offset.float()[None], unit="abs",
                                     site=site, strength=strength))
    carried, folded_failures = [], {}
    by_name = {row["name"]: row for row in rows}
    for entry in target.carried:
        row = by_name[entry["writer"]]
        if row["emitted_spectral_residual"] <= row["spectral_noise_bound"]:
            carried.append(entry)
        else:
            handled.remove(entry["name"])
            folded_failures[entry["name"]] = (
                f"folded into {entry['writer']}, rank-capped residual {row['emitted_spectral_residual']}")
    unsupported = sorted((set(original) ^ set(target)) - handled)
    for name in sorted((set(original) & set(target)) - handled):
        if not torch.equal(original[name], target[name]):
            unsupported.append(name)
    # A tied embedding change also edits the readout after final normalization.
    config = json.loads((Path(base) / "config.json").read_text())
    tied = (config.get("text_config") or config).get(
        "tie_word_embeddings", config.get("tie_word_embeddings", True))
    if tied and any(r["site"] == "resid_pre" and r["rank"] for r in rows):
        unsupported.append("tied LM head (embedding change)")
    status = "exact" if not unsupported and all(r["status"] == "exact" for r in rows) else "approximate"
    recovery = {"status": status, "writers": rows, "restoration_fit": fit_restoration,
                "carried_changes": carried,
                "unsupported_changes": unsupported,
                "unsupported_details": [{"name": name, "reason": folded_failures.get(name) or (
                    "tensor absent from one snapshot; format operations cannot add or remove checkpoint modules"
                    if name in set(original) ^ set(raw_target) else
                    "no supported activation-site representation")} for name in unsupported],
                "edited_weights_digest": binding_from_snapshot(edited).weights_digest,
                "strength": 1.0, "verification": {"status": "not_measured"},
                "scope": "all checkpoint tensors audited; dense writer matrices and biases reconstructed"}
    builder.metadata["provenance"]["x-recovery"] = recovery
    if not builder.operations:
        raise ExtractError(f"snapshots do not differ in any representable writer; unsupported changes: {unsupported}", code="no_difference")
    out.parent.mkdir(parents=True, exist_ok=True)
    digests = builder.save(out)
    return {"path": str(out), "behavior_digest": digests.behavior_digest, **recovery}
