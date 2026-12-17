# Qwen3-1.7B examples

These experimental files can cause runaway replies and large capability losses.
Use them to try the file format and serving API.

For example, use `qwen3-1.7b+uppercase@1.5` in `tenet serve`, or
`SteeringEntry(path, 1.5)` in the SDK. The compiler multiplies `strength.default`
by the requested multiplier and clamps the result to the file's range. Check
the compile report for clamping, especially with `json-format@2.0`.
