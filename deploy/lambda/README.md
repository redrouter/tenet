# Lambda GPU VM (template only)

In your own Lambda account, create an NVIDIA VM with at least 24 GB VRAM (48–80 GB
recommended for hill climbs/distillation). Keep the default SSH-only firewall.
Install Docker Compose and NVIDIA Container Toolkit if the chosen VM image lacks
them. Confirm `nvidia-smi`, Docker GPU access and driver compatibility.

Copy this repository to the VM using your own Git credentials. Follow the image
build and Compose commands in `docker/README.md`; or set TENET_IMAGE to your own
approved private registry image and use `up --no-build`. Verify a real model
revision and set TENET_MODEL_REVISION before starting. Set TENET_TOKEN for the app; set TENET_APP_INFERENCE=1
for Workbench chat using one shared base. Do not also enable the separate
inference profile.

From your laptop: `ssh -L 8080:127.0.0.1:8080 <user>@<vm>`; open
http://localhost:8080. Keep the default localhost binding. Store backups outside
the VM before termination; persistent Docker volumes alone do not survive disk
deletion. No Lambda VM was created or tested. The same SSH/Compose recipe supports
DigitalOcean and Paperspace, subject to their terms warnings in adjacent folders.
