# SkyPilot (template only)

Static YAML and shell syntax were checked; no SkyPilot schema validation or
cloud launch was performed. The referenced image must already exist in your
own private registry; the task never builds or publishes it.

Pass TENET_IMAGE, TENET_MODEL_REVISION and TENET_TOKEN as environment variables
using SkyPilot's `--env` flags. Keep the token out of saved configs and logs.
Set TENET_APP_INFERENCE=1 for Workbench chat, copy a compatible benign steering
file into the runs volume's workspace/files folder, and keep the separate
inference profile off. Connect to host loopback port 8080 with SSH forwarding.
See [Docker startup](../../docker/README.md) for storage and auth requirements.
