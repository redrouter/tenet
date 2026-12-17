# RunPod (template only)

Use the JSON as console field values, not a promise of API-schema compatibility.
Replace imageName with your approved private registry image and configure registry
credentials in your own RunPod account. Fill the required, initially empty TENET_TOKEN field using a provider secret;
the entrypoint refuses startup while it is empty. Enter it in
UI Settings. Choose a 24 GB+ GPU and compatible driver. Mount persistent storage
at /workspace. Before the normal uid-1000 launch, attach that volume to a root
maintenance container/shell and run:

```sh
mkdir -p /workspace/runs /workspace/cache
chown -R 1000:1000 /workspace/runs /workspace/cache
```

Stop the maintenance container and start Tenet as uid/gid 1000. If your launch
flow cannot initialize ownership, do not launch against the uninitialized volume:
the entrypoint checks write access and exits 2 before serving or downloading.
Expose HTTP 8080 via the
provider proxy. Confirm app host allowlisting before use. Do not expose inference.
This single-container UI/API template does not start a separate inference service;
use an SSH VM with Compose for the full topology. Container disks are disposable;
export run artifacts before termination. No template ID or referral link has been
created; project template referrals, when configured, fund verification runs and
must be disclosed. No RunPod deployment was performed.
