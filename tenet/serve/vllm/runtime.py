"""The ``vllm.general_plugins`` entry point, run in every vLLM process; inactive unless configured.

Patches ``Qwen3_5DecoderLayer.forward`` (edits on ``hidden + residual``, written into
``residual``), Model Runner V2 (tables at load; request stacks on add/remove; slots and
per-token factors in ``prepare_inputs``, on the forward pass's stream) and
``InputProcessor._validate_params`` (a ``tenet`` argument must carry the server's signature).
"""

from __future__ import annotations

import os

import torch

from . import VLLM_VERSION
from .tables import ENV, SECRET, Config, Tables, compile_payload, fill_factors, verify

STATE = None


def register():
    if not (text := os.environ.get(ENV)):
        return
    import vllm
    from vllm.exceptions import VLLMValidationError
    from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer as Layer
    from vllm.v1.engine.input_processor import InputProcessor
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner as V2
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner as V1

    if vllm.__version__.split("+")[0] != VLLM_VERSION:
        raise RuntimeError(f"tenet's vLLM plugin is pinned to vllm {VLLM_VERSION}, found {vllm.__version__}")
    if getattr(Layer.forward, "_tenet", False):
        return
    config, layer_forward = Config.loads(text), Layer.forward
    validate, load, add, remove, prepare = (InputProcessor._validate_params, V2.load_model,
                                            V2.add_requests, V2._remove_request, V2.prepare_inputs)

    def forward(self, hidden_states, residual, positions, **kwargs):
        hidden_states, residual = _steer("resid_pre", self.layer_idx, hidden_states, residual)
        hidden_states, residual = layer_forward(self, hidden_states, residual, positions, **kwargs)
        return _steer("resid_post", self.layer_idx, hidden_states, residual)

    def _validate_params(self, params, *args, **kwargs):
        verify(getattr(params, "extra_args", None), os.environ.get(SECRET), VLLMValidationError)  # 400, not 500
        return validate(self, params, *args, **kwargs)

    def load_model(self, *args, **kwargs):
        global STATE
        load(self, *args, **kwargs)
        STATE = Worker(config, self.vllm_config, self.device)

    def refuse_v1(self, *args, **kwargs):
        raise RuntimeError("tenet's vLLM plugin needs Model Runner V2 (VLLM_USE_V2_MODEL_RUNNER=1)")

    def add_requests(self, scheduler_output):
        for req_id in scheduler_output.finished_req_ids:
            STATE.prompt_lengths.pop(req_id, None)
        add(self, scheduler_output)  # it removes each new id first, so register after
        for new in scheduler_output.scheduled_new_reqs:
            STATE.add(new.req_id, new.sampling_params, new.prompt_len)

    def _remove_request(self, req_id):
        STATE.requests.pop(req_id, None)
        return remove(self, req_id)

    def prepare_inputs(self, *args, **kwargs):
        batch = prepare(self, *args, **kwargs)
        STATE.prepare(batch)
        return batch

    forward._tenet = True
    Layer.forward, InputProcessor._validate_params, V1.load_model = forward, _validate_params, refuse_v1
    V2.load_model, V2.add_requests, V2._remove_request, V2.prepare_inputs = (
        load_model, add_requests, _remove_request, prepare_inputs)


def _steer(site, layer, hidden, residual):
    """Runs while Dynamo traces: a location without capacity adds nothing to the graph."""
    i = None if STATE is None else STATE.tables.index.get((site, layer))
    if i is None:
        return hidden, residual
    if residual is None:
        return (hidden.float() + STATE.tables.delta(i, hidden)).to(hidden.dtype), None
    delta = STATE.tables.delta(i, hidden.float() + residual.float())
    return hidden, (residual.float() + delta).to(residual.dtype)


class Worker:
    def __init__(self, config: Config, vllm_config, device):
        from tenet.engine.models import get_spec
        from tenet.format.binding import binding_from_snapshot

        parallel = vllm_config.parallel_config
        if vllm_config.speculative_config or parallel.tensor_parallel_size * parallel.pipeline_parallel_size > 1:
            raise RuntimeError("tenet steering is verified on one GPU without speculative decoding")
        if not vllm_config.model_config.enforce_eager and os.environ.get("VLLM_DISABLE_COMPILE_CACHE") != "1":
            raise RuntimeError("set VLLM_DISABLE_COMPILE_CACHE=1: a graph cached without the plugin drops steering")
        if vllm_config.scheduler_config.max_num_seqs >= config.capacity.slots:
            raise RuntimeError("--max-num-seqs must be smaller than tenet table slots, including unsteered slot 0")
        self.actual = binding_from_snapshot(config.snapshot, hf_repo=config.hf_repo, revision=config.revision)
        self.config, self.spec, self.capacity = config, get_spec(config.model), config.capacity
        self.tables = Tables(config.capacity, device, vllm_config.scheduler_config.max_num_batched_tokens)
        from .frontend import VllmRegistry

        registry = VllmRegistry(config, self.spec, self.actual)
        self.snapshots = {i.file.digests.behavior_digest: i.file
                          for entry in registry.entries.values() for i in entry.items}
        self.requests, self.lowered, self.slots = {}, {}, [None] * config.capacity.slots
        self.prompt_lengths = {}
        self.dirty = False  # factor rows may be nonzero

    def add(self, req_id, params, prompt_len):
        text = (getattr(params, "extra_args", None) or {}).get("tenet")
        if text is None:
            return
        original = self.prompt_lengths.setdefault(req_id, prompt_len)
        assert prompt_len == original, "resumed request changed its original prompt length"
        if text not in self.lowered:
            if len(self.lowered) >= 256:  # keep the stacks of live requests and slots
                live = {t for t, _ in self.requests.values()} | set(self.slots)
                self.lowered = {t: v for t, v in self.lowered.items() if t in live}
            self.lowered[text] = compile_payload(text, self.config, self.spec, self.actual, self.snapshots)
        self.requests[req_id] = (text, prompt_len)

    def prepare(self, batch):
        steered = {r: self.requests[r] for r in batch.req_ids if r in self.requests}
        needed = dict.fromkeys(text for text, _ in steered.values())
        free = [s for s in range(1, len(self.slots)) if self.slots[s] not in needed]
        for text in (t for t in needed if t not in self.slots):
            if not free:
                raise RuntimeError(f"{len(needed)} distinct stacks in one batch exceed "
                                   f"{len(self.slots) - 1} table slots")
            self.slots[free[0]] = text
            self.tables.put(free.pop(0), self.lowered[text])
        rows = [(int(batch.query_start_loc_np[i]), int(batch.num_scheduled_tokens[i]),
                 int(batch.num_computed_tokens_np[i]), steered[r][1], self.slots.index(steered[r][0]),
                 self.lowered[steered[r][0]]) for i, r in enumerate(batch.req_ids) if r in steered]
        if not rows and not self.dirty:
            return  # unsteered steps after an unsteered step cost nothing here
        # A steered step rewrites the rows it reads, [:n]; the next unsteered step zeroes every row.
        n = batch.num_tokens_after_padding if rows else self.tables.factor.shape[0]
        host = fill_factors(torch.zeros(n, self.tables.factor.shape[1]), rows, self.capacity.groups)
        self.tables.factor[:n].copy_(host, non_blocking=True)
        self.dirty = bool(rows)
