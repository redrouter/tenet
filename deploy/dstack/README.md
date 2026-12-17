# dstack (template only)

Replace the image with your qualified private registry reference; configure its
registry credentials in your own dstack account. First create two network volumes
named `tenet-runs` and `tenet-model-cache` in your selected backend and region,
following https://dstack.ai/docs/concepts/volumes/ . Ensure both are writable by
uid/gid 1000 using a root maintenance task before launch; see
[volume initialization](../../docker/README.md). The entrypoint exits 2 with an
ownership error if either mount is unwritable. Set TENET_TOKEN through dstack secrets. Apply the task with
`dstack apply -f deploy/dstack/tenet.dstack.yml`. Its port forwarding reaches the
UI/API without a public share link; test app hostname validation over that tunnel.
The task starts UI/API only; separate inference needs the VM Compose topology.
No dstack schema validator or deployment was run; YAML parsing alone was checked.
