# Compare checkpoints

Use public Hugging Face repositories with matching tensor names. These commands
read metadata and byte ranges without importing model code or running inference.
Supply repository IDs and a regular expression for the tensors you want to inspect.

```sh
tenet diff discover "$QUERY" --limit 50
pattern='layers\.(?P<layer>\d+)\.self_attn\.o_proj\.weight$'
tenet diff scan "$BASE" "$A" --pattern "$pattern" --out a.json
tenet diff scan "$BASE" "$B" --pattern "$pattern" --out b.json
tenet diff report a.json
tenet diff compare a.json b.json --json
```

Use `--base-revision` and `--target-revision` to pin known commits.
By default the scanner resolves main once per repository, selects eight
evenly spaced matching layer IDs and reads one repeatable block of eight
rows per matrix. Without a numeric named layer group it selects by tensor
name instead. Set `--layers 0` or `--rows 0` to cover all matching layers or
all rows. Combining both can transfer the full selected weights. Reduce
`--workers` to limit memory and concurrent requests.

Reports include the selected coordinates, skipped names, decoded value
hashes, relative Frobenius norms and sample spectra. Supported weights
are F16, BF16, F32 and E4M3 with 32-square E8M0 scales or 128-square F32
inverse scales. Conversion and rounding can dominate a difference.

Comparison requires the same base revision and matching sampled coordinates.
Signed cosine uses a 1,024-bucket CountSketch and excludes zero vectors.
The median weights each common nonzero matrix equally. Hash equality on
samples covers only observed values. A matching multiset of all indexed
shard hashes establishes identical weight files, independent of filenames.
Neither measure establishes authorship. The scan cannot recover unsampled
weights. Use `tenet recover` with complete local snapshots for steering files.

All commands support `--json`. Exit codes are 0 on success, 2 for usage,
3 for invalid input, and 5 for unavailable resources or I/O errors.
