# Exports and imports

A steering file can be converted for other runtimes, and some foreign steering
formats can be imported as steering files. For GGUF formats, run
`pip install 'tenet-steer[gguf]'`.

```sh
tenet export --list
tenet export FILE.tenet.safetensors --to llamacpp --out out/
tenet export FILE.tenet.safetensors --to lora --model NAME --out out/
tenet export FILE.tenet.safetensors --to merged --model NAME --device cpu --out out/
tenet import vector.gguf --from llamacpp --binding binding.json --out new.tenet.safetensors
```

## Targets

| Target | Writes | Extra |
|---|---|---|
| `llamacpp` | `.llamacpp.gguf` control vector (refuses block 0) | `gguf` |
| `glp` | `.glp.gguf` | `gguf` |
| `easysteer` | `.easysteer.gguf`, or for erase mode a folder of `erase-N.gguf` plus `invocation.json` | `gguf` |
| `svec` | `.svec` JSON plus a `.svec.json` sidecar | none |
| `obliteratus` | `.safetensors` concept pack plus `.json` | none |
| `lora` | PEFT adapter folder | none |
| `merged` | weight-edited checkpoint plus README | none |

For `lora` and `merged`, choose the file’s bound base model in **Advanced → Export and import**
or pass its registered name with `--model` (required, exit 2 if missing).
`--device` defaults to `auto`. Other targets do not load a model.

Each export reports its exactness: `exact`, `exact_if`, `approximate` or
`refused`. A target that cannot carry a feature of the file (a gate, a clamp, a
non-rank-one ablation) makes the export `approximate`, which needs
`--allow-approx`. A refused export exits 3 and still writes a
`<stem>.<target>.export.json` report saying why.

## Parity

Parity compares final-token logits between the steering file and the export on
the file's fingerprint probes and reports KL. The CLI and app measure parity for
`lora` and `merged`. Other CLI exports report `not_measured`.

## Imports

`tenet import` reads `llamacpp`, `glp`, `easysteer`, `svec` (with `--layers`
and `--site resid_post`) and `obliteratus`. A binding JSON names the base the
result binds to. Imports never overwrite an existing output and always report
parity as `not_measured`. `lora` and `merged` imports are refused.
