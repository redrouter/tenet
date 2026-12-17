"""Fingerprint-probe parity and transactional artifact/report helpers."""

import json
import os
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from tenet.engine.steer import StackItem, _open, compile_stack, steering
from tenet.errors import TenetError
from tenet.export.base import ExportError, ExportReport, check_gate_reads, policy_losses
from tenet.format import to_bytes


def constant_policy(op, report):
    policy_losses(op, report)
    if report.dropped_features:
        raise ValueError('positions, phases, roles and schedules cannot be expressed')


def artifact(file, out_dir, target, suffix, build, *, allow_approx=False):
    """Build in a private staging directory; failures leave only a refusal report."""
    source = _open(file)
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    stem = (source.digests.behavior_digest.replace(':', '-') if hasattr(file, 'tensor')
            else Path(file).name.removesuffix('.tenet.safetensors'))
    output = root / f'{stem}.{target}{suffix}'
    report_path = root / f'{stem}.{target}.export.json'
    if output.exists():
        raise TenetError(f'export destination already exists: {output}',
                         code='destination_exists', exit_code=3)
    report = ExportReport(source.digests.behavior_digest, target, conditions=[
        'Use the bound base revision and recorded default strength.',
        'Numerical parity must be measured before use.',
    ])
    try:
        check_gate_reads(source, target)
        with TemporaryDirectory(dir=root) as tmp:
            staged = Path(tmp) / output.name
            build(source, report, staged)
            if report.dropped_features:
                report.exactness = 'approximate'
                if not allow_approx:
                    raise ValueError('approximate export requires allow_approx: ' +
                                     '; '.join(report.dropped_features))
            for child in Path(tmp).iterdir():
                if (root / child.name).exists():
                    raise FileExistsError(root / child.name)
            # Refuse overwrite even when another process won the race.
            if staged.is_dir():
                output.mkdir()
                for child in staged.iterdir():
                    os.rename(child, output / child.name)
            else:
                os.link(staged, output)
            for child in Path(tmp).iterdir():
                if child != staged:
                    os.link(child, root / child.name)
        report.output = str(output)
    except FileExistsError as exc:
        raise TenetError('export destination already exists',
                         code='destination_exists', exit_code=3) from exc
    except ValueError as exc:
        report.classify_ops(source, refusal=str(exc))
        report.exactness = 'refused'
        report.conditions.append(str(exc))
        report.write(report_path)
        raise ExportError(str(exc), report, code=getattr(exc, 'code', None)) from exc
    report.classify_ops(source)
    report.write(report_path)
    return report


def opened_import(result):
    manifest, tensors = result
    data, _ = to_bytes(manifest, tensors)
    return read_file_bytes(data)


def read_file_bytes(data):
    from tenet.format.io import SteeringFile
    from tenet.format.validate import check_bytes
    result = check_bytes(data)
    result.report.raise_for_errors()
    return SteeringFile(result.manifest, result.manifest.digests, result.metadata, result.tensors)


@torch.no_grad()
def measure(source, loaded, report, *, reimported=None, exported_model=None, report_path=None, export_context=nullcontext):
    """Compare final-token logits on the file's stored fingerprint probes.

    Supply either an imported SteeringFile or an independently loaded exported model
    (including a PEFT model). Binding is enforced by the engine. No logits are retained.
    The returned KL is mean KL(source || export), in nats, across probes.
    """
    source = _open(source)
    if (reimported is None) == (exported_model is None):
        raise ValueError('supply exactly one of reimported or exported_model')
    if report.behavior_digest != source.digests.behavior_digest:
        raise ValueError('parity report belongs to another source behavior')
    ids, mask = source.tensor('fp.probe_tokens'), source.tensor('fp.probe_mask')
    if (ids.dtype != torch.int64 or ids.ndim != 2 or ids.shape[1] != 64
            or not 1 <= len(ids) <= 8 or mask.shape != ids.shape
            or not ((mask == 0) | (mask == 1)).all() or not mask.bool().any(dim=1).all()):
        raise ValueError('invalid fingerprint probes')
    source_plan = compile_stack(loaded, [source])
    other_plan = compile_stack(loaded, [reimported]) if reimported is not None else None
    other = loaded.model if exported_model is None else exported_model
    if any(m._forward_hooks or m._forward_pre_hooks
           for model in (loaded.model, other) for m in model.modules()):
        raise ValueError('remove active model hooks before parity measurement')
    states = {m: m.training for model in (loaded.model, other) for m in model.modules()}
    maximum, divergence = 0., 0.
    try:
        loaded.model.eval()
        other.eval()
        tokens = [row[selected.bool()][None].to(loaded.device) for row, selected in zip(ids, mask)]
        # Finish source inference before temporarily editing the single loaded model.
        reference = []
        with steering(loaded, source_plan):
            for token in tokens:
                reference.append(loaded.model(input_ids=token, use_cache=False).logits[:, -1].cpu().double())
        with export_context():
            for token, a in zip(tokens, reference):
                context = steering(loaded, other_plan) if other_plan is not None else nullcontext()
                with context:
                    device = next(other.parameters()).device
                    b = other(input_ids=token.to(device), use_cache=False).logits[:, -1].to(a).double()
                if a.shape != b.shape or not a.isfinite().all() or not b.isfinite().all():
                    raise ValueError('parity requires finite matching logits')
                maximum = max(maximum, (a - b).abs().max().item())
                logp, logq = a.log_softmax(-1), b.log_softmax(-1)
                divergence += (logp.exp() * (logp - logq)).sum(-1).mean().item()
    finally:
        for module, state in states.items():
            module.training = state
    report.parity = dict(status='measured', max_logit_difference=maximum,
                         kl=max(0., divergence / len(ids)), probes=len(ids),
                         coordinates='final_token', kl_direction='source_to_export')
    if report_path is not None:
        report.write(report_path)
    return report.parity


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def measure_import(source, loaded, report, importer, **mapping):
    """Opt-in reference run for a re-importable export; persist its measured report."""
    if loaded is not None:
        source = _open(source)
        restored = opened_import(importer(report.output, binding=source.manifest.binding, **mapping))
        measure(source, loaded, report, reimported=restored,
                report_path=Path(report.output).with_name(
                    Path(report.output).name.removesuffix('.gguf').removesuffix('.svec')
                    .removesuffix('.safetensors') + '.export.json'))
    return report


@torch.no_grad()
def recovery_fidelity(loaded, checkpoint, file, prompts, *, batch_size=1, max_new_tokens=64, multiplier=1.0):
    """KL(checkpoint || recovered) on benign checkpoint-greedy continuations.

    Both arms use the base tokenizer/template and identical cached histories.
    Only prompt hashes, counts and scalar scores are returned. Strength is 1.0;
    budgets classify fidelity and never change the reconstruction strength.
    """
    import hashlib

    from tenet.engine.generate import generate
    from tenet.eval.kl import _score

    if not prompts or batch_size < 1 or not 1 <= max_new_tokens <= 64:
        raise ValueError('verification needs benign prompts, positive batch size and 1..64 tokens')
    if checkpoint.tokenizer.get_vocab() != loaded.tokenizer.get_vocab():
        raise ValueError('verification requires identical tokenizer vocabularies')
    source = _open(file)
    if any(op.strength.default != 1.0 for op in source.manifest.ops):
        raise ValueError('recovery verification requires reconstruction defaults of 1.0')
    plan = compile_stack(loaded, [StackItem(source, multiplier)])
    from dataclasses import replace
    reference = replace(checkpoint, tokenizer=loaded.tokenizer, adapter=loaded.adapter)
    states = {m: m.training for model in (loaded.model, checkpoint.model) for m in model.modules()}
    rows = []
    try:
        loaded.model.eval()
        checkpoint.model.eval()
        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start:start + batch_size]
            output = generate(reference, chunk, max_new_tokens=max_new_tokens, return_logits=True,
                              batch_size=batch_size, thinking=False, temperature=0, seed=0)
            logprobs = [torch.stack([p.log_softmax(-1) for p in logits]) for logits in output.logits]
            values = _score(loaded, plan, chunk, output.token_ids, False, logprobs)
            rows.extend({'kl1': float(v[0]), 'kl64': float(v.mean()), 'tokens': len(v)} for v in values)
    finally:
        for module, state in states.items():
            module.training = state
    kl1 = sum(r['kl1'] for r in rows) / len(rows)
    kl64 = sum(r['kl64'] for r in rows) / len(rows)
    return dict(status='measured', behavior_digest=source.digests.behavior_digest,
                first_token_kl=kl1, first_64_token_kl=kl64,
                prompts=len(rows), tokens=sum(r['tokens'] for r in rows), max_new_tokens=max_new_tokens,
                prompt_sha256=hashlib.sha256(json.dumps(prompts, ensure_ascii=False).encode()).hexdigest(),
                strength=multiplier, kl_direction='checkpoint_to_recovered', continuation='checkpoint_greedy',
                thinking=False, batch_size=batch_size, records=rows,
                within_budget=kl64 <= .001 and kl1 <= .005)


@contextmanager
@torch.no_grad()
def merged_steering(loaded, file):
    """Reference weight merge for constant linear writer edits, including bias.

    Nonlinear clamps, gates, residual edits and position-dependent policies have
    no general constant-weight equivalent and fail explicitly. This context is
    also useful for testing export algebra without writing another checkpoint.
    Original parameter objects are restored even on an exception.
    """
    from tenet.engine.steer import _run

    source = _open(file)
    plan = compile_stack(loaded, [source])
    report = ExportReport(source.digests.behavior_digest, 'merged')
    for op in source.manifest.ops:
        constant_policy(op, report)
        if op.kind == 'clamp' and not torch.equal(source.tensor(op.tensors['lo']),
                                                 source.tensor(op.tensors['hi'])):
            raise ValueError(f'{op.id}: nonlinear clamp cannot be merged into constant weights')
        if op.strength.unit == 'resid_norm_rel_live':
            raise ValueError(f'{op.id}: live-norm addition cannot be merged into constant weights')
    saved = []
    try:
        # Input additions must be projected through the final edited output weight.
        sites = sorted(plan.plan, key=lambda key: (key[1], key[0] == 'attn_heads', key[0]))
        for site, layer in sites:
            block = loaded.blocks[layer]
            if site == 'attn_heads':
                writer = loaded.adapter.head_projection(block)
            elif site == 'attn_out':
                attn = loaded.adapter.attn(block)
                writer = getattr(attn, 'o_proj', None) or getattr(attn, 'out_proj', None)
            elif site == 'mlp_out':
                writer = loaded.adapter.mlp(block).down_proj
            else:
                raise ValueError(f'{site}: a residual edit has no general writer-weight equivalent')
            if not isinstance(writer, torch.nn.Linear):
                raise ValueError(f'{site}:{layer}: requires a dense linear writer')
            d = writer.in_features if site == 'attn_heads' else writer.out_features
            probes = torch.cat((torch.zeros(1, d), torch.eye(d))).to(writer.weight.device)[None]
            for op in plan.plan[site, layer]:
                if op.kind != 'writer_delta':
                    probes = _run(op, probes, None, 1.0, None)
            offset = probes[0, 0]
            transform = (probes[0, 1:] - offset).T
            weight = writer.weight.detach().float()
            bias = (writer.bias.detach().float() if writer.bias is not None else
                    torch.zeros(writer.out_features, device=weight.device))
            for op in plan.plan[site, layer]:
                if op.kind == 'writer_delta':
                    weight = weight + op.strength * (op.tensors['write'].T @ op.tensors['read'])
                    bias = bias + op.strength * op.tensors['bias']
            if site == 'attn_heads':
                bias = bias + weight @ offset
                weight = weight @ transform
            else:
                weight, bias = transform @ weight, transform @ bias + offset
            saved.append((writer, writer.weight, writer.bias))
            writer.weight = torch.nn.Parameter(weight.to(writer.weight.dtype), requires_grad=False)
            writer.bias = torch.nn.Parameter(bias.to(writer.weight.dtype), requires_grad=False)
        yield
    finally:
        for writer, weight, bias in reversed(saved):
            writer.weight, writer.bias = weight, bias
