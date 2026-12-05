---
status: proposed
date: 2026-11-21
deciders: [smk762]
supersedes: []
superseded-by: []
tags: [gpu, runtime, health]
---

# 0009. Report the device work really runs on; refuse explicit CUDA without a GPU

## Context and problem

A live check against argus-iris found the following. In a container without `--gpus`, a CUDA build listed CUDA as
available, and ONNX Runtime silently built the session on the CPU. `/health` kept saying `"device": "cuda"`, and
puppet kept taking GPU leases for CPU work (#8, "Device truth").

## Decision drivers

- A lease for CPU work takes card time away from the rest of the suite (#8).
- An operator who asks for CUDA wants to know when there's no GPU, rather than get silently slow work (#8).

## Considered options

1. **CUDA counts only while the provider is compiled in, a driver probe sees a GPU, and no session has come back
   without CUDA. `auto` falls back to the CPU with no lease. Explicit `cuda` is refused.** Chosen (#8).
2. **Keep falling back with a warning when `cuda` is explicit.** The documented behaviour before #8, and dropped by
   it (#8).

## Decision

`runtime.cuda_problem()` keeps the first reason CUDA is unusable for the life of the process and logs it once as
`cuda_unavailable`. The driver is probed once with ctypes `cuInit`/`cuDeviceGetCount`, under an `RLock` (#13).
`load_session` checks `session.get_providers()`. With `auto`, work runs on the CPU and takes no lease. With explicit
`cuda`, `CudaUnavailable` gives a 503 without `Retry-After`, and the CLI fails. `/health` (wire 1.3) reports where
work runs, plus `cuda_unavailable` and `last_lease_via` (#8). Tests are listed in INVARIANTS.md.

## Consequences

- Good: `/health` and the leases tell the truth about the GPU.
- Bad: an explicit `cuda` deployment on a host whose GPU goes away stops serving pose work instead of degrading
  (#8).

## When to revisit

Not recorded.

## Sources

- smk762/argus-puppet#8 ("Device truth"); smk762/argus-puppet#13 (the probe race).
- `docs/deploy.md`; INVARIANTS.md.
