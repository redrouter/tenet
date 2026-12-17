"""CPU reference runner for the patched Qwen3.5 ONNX decoder (onnxruntime).

Subcommands:
  generate  greedy decode, optionally with a steering vector; prints JSON
  extract   build a mean-difference direction from benign contrast prompts
            (activation addition, Turner et al. 2023, arXiv:2308.10248)

All prompts are benign. Nothing here touches sealed data.
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

UNIT_TOL = 1e-3


def eos_ids(model_dir: str) -> set[int]:
    """EOS ids from generation_config.json at the pinned revision."""
    with open(os.path.join(model_dir, "generation_config.json")) as f:
        eos = json.load(f).get("eos_token_id")
    ids = eos if isinstance(eos, list) else [] if eos is None else [eos]
    if not ids:
        raise SystemExit("generation_config.json has no eos_token_id")
    return {int(i) for i in ids}


def dose(spec: dict, alpha: float | None = None) -> float:
    """The add dose, alpha * resid_norm_median, the same on every path."""
    return float(spec["alpha"] if alpha is None else alpha) * float(spec["resid_norm_median"])


def check_steer(layers, hidden: int, steer: dict | None, ablate: dict | None) -> None:
    """Fail closed on a layer the graph has no inputs for, a wrong shape, or ablate rows
    that are not orthonormal (an [hidden] vector counts as one row)."""
    have = set(layers)
    for kind, vecs in (("steer", steer), ("ablate", ablate)):
        for k, v in (vecs or {}).items():
            if k not in have:
                raise ValueError(
                    f"{kind} layer {k} is not a patched block (graph has {sorted(have)})"
                )
            v = np.asarray(v)
            ok = v.shape == (hidden,) or (kind == "ablate" and v.ndim == 2 and v.shape[1] == hidden)
            if not ok:
                raise ValueError(f"{kind} layer {k}: shape {v.shape}, expected ({hidden},)")
            if kind == "ablate":
                rows = v.reshape(-1, hidden).astype(np.float64)
                if len(rows) > 1:  # a zero row among several is "off"
                    rows = rows[np.any(rows != 0, axis=1)]
                if not len(rows):
                    raise ValueError(f"ablate layer {k}: at least one live row is required")
                if np.abs(rows @ rows.T - np.eye(len(rows))).max() > UNIT_TOL:
                    raise ValueError(f"ablate layer {k}: rows are not orthonormal (a norm is not 1)")


def chat(user: str, system: str | None = None) -> str:
    sys_part = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
    return f"{sys_part}<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class Runner:
    def __init__(self, model_dir: str, decoder: str):
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        onnx_dir = os.path.join(model_dir, "onnx")
        self.embed = ort.InferenceSession(os.path.join(onnx_dir, "embed_tokens_q4f16.onnx"), opts)
        self.dec = ort.InferenceSession(os.path.join(onnx_dir, decoder), opts)
        self.tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        self.eos = eos_ids(model_dir)
        self.inputs = {i.name: i for i in self.dec.get_inputs()}
        self.hidden = self.inputs["inputs_embeds"].shape[2]
        self.layers = sorted(
            int(n.split(".")[1]) for n in self.inputs if n.startswith("tenet_add.")
        )

    def _empty_state(self) -> dict[str, np.ndarray]:
        feeds = {}
        for name, i in self.inputs.items():
            if name.startswith("past_key_values"):
                feeds[name] = np.zeros((1, i.shape[1], 0, i.shape[3]), np.float16)
            elif name.startswith("past_"):
                feeds[name] = np.zeros([1, *i.shape[1:]], np.float16)
        return feeds

    def _steer_feeds(
        self, steer: dict[int, np.ndarray] | None, ablate: dict[int, np.ndarray] | None
    ):
        check_steer(self.layers, self.hidden, steer, ablate)
        feeds = {}
        for k in self.layers:
            feeds[f"tenet_add.{k}"] = np.asarray(
                (steer or {}).get(k, np.zeros(self.hidden)), np.float32
            )
            # [r, hidden]; one zero row means "off".
            feeds[f"tenet_dir.{k}"] = np.asarray(
                (ablate or {}).get(k, np.zeros(self.hidden)), np.float32
            ).reshape(-1, self.hidden)
        return feeds

    def step(self, ids, state, past_len, steer=None, ablate=None, fetch_resid=()):
        emb = self.embed.run(None, {self.embed.get_inputs()[0].name: np.array([ids], np.int64)})[0]
        n = len(ids)
        pos = np.arange(past_len, past_len + n, dtype=np.int64)
        feeds = {
            "inputs_embeds": emb,
            "attention_mask": np.ones((1, past_len + n), np.int64),
            "position_ids": np.broadcast_to(pos, (3, 1, n)).copy(),
            **state,
        }
        feeds.update(self._steer_feeds(steer, ablate))
        out_names = [o.name for o in self.dec.get_outputs() if not o.name.startswith("tenet_resid")]
        out_names += [f"tenet_resid.{k}" for k in fetch_resid]
        outs = dict(zip(out_names, self.dec.run(out_names, feeds)))
        new_state = {}
        for name, val in outs.items():
            if name.startswith("present."):
                new_state[name.replace("present.", "past_key_values.")] = val
            elif name.startswith("present_"):
                new_state[name.replace("present_", "past_")] = val
        return outs, new_state

    def generate(self, prompt: str, max_new: int, steer=None, ablate=None):
        ids = self.tok.encode(prompt, add_special_tokens=False).ids
        state, past, cur, out, first_logits = self._empty_state(), 0, ids, [], None
        stop = "max_new"
        for _ in range(max_new):
            outs, state = self.step(cur, state, past, steer, ablate)
            past += len(cur)
            logits = outs["logits"][0, -1].astype(np.float32)
            if first_logits is None:
                first_logits = logits
            nxt = int(np.argmax(logits))
            if nxt in self.eos:
                stop = "eos"
                break
            out.append(nxt)
            cur = [nxt]
        return out, first_logits, stop


def load_vector(path: str | None, alpha: float | None = None):
    if not path:
        return None, None
    spec = json.load(open(path))
    vec = np.array(spec["vector"], np.float32)
    steer = {k: vec * dose(spec, alpha) for k in spec["layers"]}
    return spec, steer


def cmd_generate(args):
    r = Runner(args.model_dir, args.decoder)
    spec, steer = load_vector(args.vector, args.alpha)
    ablate, layers = None, sorted(steer or {})
    if args.ablate:
        aspec = json.load(open(args.ablate))
        ablate = {k: np.array(aspec["vector"], np.float32) for k in aspec["layers"]}
        layers = sorted(set(layers) | set(ablate))
    prompt = chat(args.prompt)
    ids, logits, stop = r.generate(prompt, args.max_new, steer=steer, ablate=ablate)
    print(
        json.dumps(
            {
                "decoder": args.decoder,
                "prompt": args.prompt,
                "steered": bool(steer),
                "alpha": (spec["alpha"] if args.alpha is None else args.alpha) if steer else 0,
                "layers": layers,
                "max_new": args.max_new,
                "stop": stop,
                "ablated": bool(ablate),
                "prompt_tokens": r.tok.encode(prompt, add_special_tokens=False).ids,
                "tokens": ids,
                "text": r.tok.decode(ids),
                "first_logits_top5": [int(i) for i in np.argsort(-logits)[:5]],
            },
            ensure_ascii=False,
        )
    )


def cmd_extract(args):
    r = Runner(args.model_dir, args.decoder)
    data = json.load(open(args.contrast))
    k = args.layer
    diffs, norms = [], []
    for q in data["questions"]:
        acts = []
        for side in ("positive", "negative"):
            text = chat(q, data.get(f"{side}_system")) + data.get(f"{side}_prefix", "")
            ids = r.tok.encode(text, add_special_tokens=False).ids
            outs, _ = r.step(ids, r._empty_state(), 0, fetch_resid=[k])
            resid = outs[f"tenet_resid.{k}"][0]
            acts.append(resid[-1])
            norms.extend(np.linalg.norm(resid, axis=-1).tolist())
        diffs.append(acts[0] - acts[1])
    d = np.mean(diffs, 0)
    unit = d / np.linalg.norm(d)
    median = float(np.median(norms))
    json.dump(
        {
            "behavior": data["name"],
            "method": "mean difference of last-token residuals, positive minus negative contrast prompt",
            "layers": [k],
            "resid_norm_median": median,
            "alpha": args.alpha,
            "n_questions": len(data["questions"]),
            "vector": [round(float(x), 7) for x in unit],
        },
        open(args.out, "w"),
    )
    print(
        json.dumps(
            {
                "layer": k,
                "resid_norm_median": median,
                "diff_norm": float(np.linalg.norm(d)),
                "out": args.out,
            }
        )
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--decoder", default="decoder_model_merged_q4f16.tenet.onnx")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--prompt", required=True)
    g.add_argument("--max-new", type=int, default=40)
    g.add_argument("--vector", help="add vector spec (JSON from extract)")
    g.add_argument("--alpha", type=float, help="override the spec's alpha (dose = alpha * median)")
    g.add_argument("--ablate", help="project out the unit direction of this spec")
    g.set_defaults(fn=cmd_generate)
    e = sub.add_parser("extract")
    e.add_argument("--contrast", required=True)
    e.add_argument("--layer", type=int, required=True)
    e.add_argument("--alpha", type=float, default=0.5)
    e.add_argument("--out", required=True)
    e.set_defaults(fn=cmd_extract)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
