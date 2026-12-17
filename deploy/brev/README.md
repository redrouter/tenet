# Brev Launchable console recipe (template only)

No Launchable has been created or run. Deploy from your own Brev organization
and billing. Never put a
cloud API key into an image, Compose file or launch parameter default.

1. Build the selected image with `docker/README.md`. Push only to your own private
   registry reachable by the deploying account; replace `TENET_IMAGE` with its
   versioned reference. If your copy of the repository is private, upload a rendered Compose
   file rather than expecting Brev to fetch a private GitHub URL anonymously.
2. In the [Brev Console](https://brev.nvidia.com), create a Launchable. Set a
   name and describe it as a single-user Tenet research environment.
3. Select an L4 or A10G-class card with **24 GB minimum** for chat/extraction.
   Recommend **48–80 GB** for hill climbs and distillation. Choose a CUDA 13
   compatible host (driver 580+) or the CUDA 12.9 image for a compatible older
   host. Provision sufficient disk for the image, models and run artifacts.
4. Choose **Docker Compose** runtime. Use `docker/compose.yaml`: UI and API in
   `app` by default. The private `inference` service is opt-in via its profile
   for standalone private serving. For Workbench, set TENET_APP_INFERENCE=1
   on app instead; do not start both model processes.
   Build first and render using
   `docker compose -f docker/compose.yaml config`; remove the `build` blocks in
   the uploaded copy when using a registry image. Do not upload a rendered file
   containing secrets; supply HF_TOKEN and TENET_TOKEN via Brev secrets instead.
5. Define `TENET_IMAGE`, `TENET_MODEL` and the required verified
   `TENET_MODEL_REVISION` as launch parameters. Optional `HF_TOKEN` is a user
   secret, never a default. Set TENET_TOKEN for every app launch. Keep `TENET_BIND=127.0.0.1` unless Brev's proxy
   requires a different host binding; set TENET_TOKEN before widening it, then
   test behind its login. The entrypoint rejects public binds without a token.
6. Add a **Secure Link** to UI port **8080**, labelled “Open Tenet”, as the
   call-to-action. Leave raw public TCP/UDP ports closed. Use Brev port-forward
   for scripts. Test app host validation with the secure-link hostname.
7. Keep initial visibility organization-only. Verify launch from a second user
   account, streaming, auth, cache reuse and stop/start persistence before
   enabling link access.
8. Back up `/workspace/runs` and the cache before deleting the instance. Docker
   volumes survive a container restart, not destruction of the underlying disk.

See the [official builder fields](https://docs.nvidia.com/brev/latest/concepts/launchables.md).
Brev launch and Secure Link behavior remain untested.
