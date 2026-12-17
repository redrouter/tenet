"""Heuristic direction readout through the loaded family's final norm and head.

This is not a prediction of generated text, especially at early layers. Zero
readout is subtracted so output-head and normalization biases cancel.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def logit_lens(loaded, directions, *, top_n=10):
    """Return promoted/suppressed token ids, decoded strings and signed logits.

    ``directions`` is [layers, hidden]. Stable sorting resolves ties by token id.
    No model forward or generated text is needed.
    """
    x = torch.as_tensor(directions).detach()
    if x.ndim != 2 or not x.numel() or not torch.isfinite(x).all():
        raise ValueError("lens directions must be finite nonempty [layers, hidden]")
    head = loaded.model.get_output_embeddings()
    if x.shape[-1] != head.weight.shape[-1]:
        raise ValueError("lens directions do not match the unembedding width")
    if type(top_n) is not int or not 1 <= top_n <= head.weight.shape[0]:
        raise ValueError("top_n must be within the vocabulary size")
    norm = loaded.adapter.final_norm(loaded.model)
    x = x.to(device=loaded.device, dtype=loaded.dtype)
    scores = (head(norm(x)) - head(norm(torch.zeros_like(x)))).float().cpu()

    def tokens(row, descending):
        ids = torch.argsort(row, descending=descending, stable=True)[:top_n].tolist()
        return [{"id": i, "token": loaded.tokenizer.decode([i]), "logit": float(row[i])}
                for i in ids]

    return [{"promoted": tokens(row, True), "suppressed": tokens(row, False)} for row in scores]
