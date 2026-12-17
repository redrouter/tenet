---
title: Tenet private GPU workspace
sdk: docker
app_port: 8080
suggested_hardware: l4x1
---

# Hugging Face Docker Space (template only)

Duplicate these files into a **private Space in your own account** and select a
paid GPU with at least 24 GB VRAM. This is not a ZeroGPU app. Replace the Dockerfile
base with an image accessible to the Space builder; private-registry access needs
qualification and no Tenet image is published yet. Add TENET_TOKEN through Space
secrets, and optional HF_TOKEN for gated models. Never store cloud keys here.

The Space's private access control protects the UI; the app token protects API
calls. Test app host validation against the Space hostname. This template starts
UI/API only. Separate OpenAI inference and mounted persistent runs/cache storage
need configuration in your own account before using long jobs. The default Space
filesystem is ephemeral; do not claim stop/restart persistence without testing
storage. See https://huggingface.co/docs/hub/spaces-sdks-docker .
