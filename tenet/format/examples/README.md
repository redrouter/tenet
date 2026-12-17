These are benign synthetic coordinate edits for `tenet.testing.tiny_loaded()`.
They have no measured behavioral effect or calibration claim. The conditional
example caps a coordinate when a linear probe fires; its firing rate is unmeasured.

Locate them with `importlib.resources.files("tenet.format").joinpath("examples")`.
Use `importlib.resources.as_file` when an API requires a filesystem path.
`profile.json` references the two files beside it; `binding.json` records their
local tiny-model snapshot identity, rather than a downloaded model revision.

The repository's `examples/files/generate.py` reproduces the files using the
recorded binding. The package copies are checked against those source examples.
