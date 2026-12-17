# DGX Spark / arm64 (template only)

Use the CUDA 13 image and a compatible host driver (580+). Both pinned upstream
vLLM indexes include linux/arm64, verified on 2026-12-09. This does not establish
GB10 kernel compatibility: Spark execution and steering parity are unmeasured.

Build natively on Spark: `docker build --platform linux/arm64 -f docker/Dockerfile
-t tenet:0.1.0-cu13 .`, then follow `docker/README.md` for the verified model commit and
Compose launch. Connect locally or use SSH forwarding. Cache and runs volumes
persist on the Spark disk; export backups separately. Brev Connect is optional.
Nothing here has been run on Spark hardware.
