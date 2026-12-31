# Qwen4 image handoff for ProbeEP private P0

This directory contains source and test evidence only. It does not contain model weights, credentials, Docker layers, or a Docker image binary.

## Exact image contract

- Registry digest: `registry.mthreads.com/mcctest/inference/sglang@sha256:01ae69bcd4357ad9d3561a9bbd8fd0fcfc2a7640a19fecba8b3fd48c149bd86b`
- Local handoff tag: `registry.mthreads.com/mcctest/inference/sglang:qwen4-handoff-20261224`
- Image ID: `sha256:63177c556793bb695fc1a74e64f61c9bf929f50b7810de397b77d948d4e08ac8`
- NFS archive: `yf-moe/lab/handoff/qwen4-image-63177c.tar.gz`
- NFS archive SHA256: `73a618528a4d56684dee03fff2e888ebac78f919530e2d0f6057c265158ba3fa`

The image archive is kept in the shared NFS handoff and is intentionally not stored in Git.

## Scope and boundary

The P0 change makes prediction/competition asynchronous on the request path and falls back to owner-only execution on missing, late, invalid, or unpublished plans. It preserves the existing competition function in the background predictor.

The included checks are CPU/static checks only. They do not prove a Qwen4 service run, MUSA stream/event completion, EP8 collectives, or performance gain.

The old MIMO images/containers are not part of this contract.
