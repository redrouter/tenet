# Modal (template only)

Build/publish privately first. Set TENET_IMAGE to that reference and configure
registry access in your Modal account. Create a Modal secret named `tenet` with
TENET_TOKEN (and optional HF_TOKEN). Run `modal deploy deploy/modal/app.py`.
Modal proxy auth is required; clients must supply Modal's proxy credentials as
well as the app bearer token. A normal anonymous browser URL will not work;
configure an authenticated proxy client in your account before use. No public
share link is enabled. Verify host validation with the generated hostname.

The L4 selection is a minimum configuration; choose a 48–80 GB GPU for larger
jobs. Volumes must be writable by uid 1000; initialize them from a root maintenance
function before the non-root app launch (see [volume initialization](../../docker/README.md)).
The entrypoint fails with exit 2 before serving if ownership is wrong. Modal volume snapshot/commit and job
recovery behavior must be qualified before relying on persistence. This starts
the UI/API only, not a second inference service. The template has never been imported by `modal deploy`; no Modal deployment was run.
