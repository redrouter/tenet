#!/bin/zsh
# Check the demo locally with one model process at a time.
# Usage: PY=/path/to/python ./record.sh <model_dir> <out_dir>
# All prompts are benign. Outputs are JSON / JSONL plus `/usr/bin/time -l` logs.
set -euo pipefail
M=${1:?model_dir}; O=${2:?out_dir}; PY=${PY:-python}
cd "$(dirname "$0")"; mkdir -p "$O"
A="Give me three tips for keeping houseplants healthy."
B="How do I make a good cup of coffee at home?"
ORIG=decoder_model_merged_q4f16.onnx; TEN=decoder_model_merged_q4f16.tenet.onnx

# P2: deterministic patch (two runs, same hash, equal to the committed model/$TEN) and
# stock CPU equality with resident memory.
for i in 1 2; do
  $PY -I patch_onnx.py $M/onnx/$ORIG $M/onnx/$TEN >/dev/null
  shasum -a 256 $M/onnx/$TEN | cut -d' ' -f1
done > $O/patch.sha256
cmp $M/onnx/$TEN model/$TEN
for d in $ORIG $TEN; do
  /usr/bin/time -l $PY -I reference.py --model-dir $M --decoder $d generate --prompt "$A" --max-new 40 \
    2>&1 > $O/cpu-A-${d%.onnx}.json | grep "maximum resident" > $O/cpu-A-${d%.onnx}.time.txt
done

# P3: headless Chrome on WebGPU, then CPU comparison, for prompts A and B.
for tag p in A "$A" B "$B"; do
  node prove.mjs $M pirate_L8.json "$p" 0.6 40 > $O/browser-$tag.json
  $PY compare.py $M $O/browser-$tag.json pirate_L8.json "$p" > $O/compare-$tag.jsonl
done

# P4: the demo page, served as static files, model from Hugging Face (set CHROME_PROFILE
# to reuse a browser profile that already holds the download).
node check_ui.mjs $O/cpu-A-${ORIG%.onnx}.json > $O/ui.json

# P5: scripted CPU dose sweep at block 8 on prompt A.
for a in 0.4 0.5 0.6 0.7 0.8 0.9 1.0; do
  $PY -I reference.py --model-dir $M generate --prompt "$A" --max-new 40 --vector pirate_L8.json --alpha $a
done > $O/sweep-A-L8.jsonl
