# Tenet file format specification

[`tenet-format.md`](tenet-format.md) specifies `*.tenet.safetensors`, a file that carries model behavior changes as activation-space operations applied at run time to an unchanged base model.

- **Version:** 0.1, draft. The format may still change. It will be frozen as 1.0 at the first public release.
- **License:** the specification text is licensed under [CC BY 4.0](LICENSE). Code that implements it may use any license.
- **Reference implementation:** the `tenet.format` (container, manifest, validation, digests) and `tenet.ops` (operation math, composition) packages in this repository. Where the two disagree, report it: the specification is meant to describe the reference implementation exactly, and section 18 lists what the specification reserves but the implementation does not yet do.
- **Example:** section 19 holds a complete manifest. The test suite loads it from this file and checks that the reference reader accepts it unchanged.
