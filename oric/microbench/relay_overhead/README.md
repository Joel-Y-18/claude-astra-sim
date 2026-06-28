# Relay overhead microbench (real GPUs)

Measures the **software overhead** of the expander store-and-forward EP relay
(`A -> D -> C`) that the analytical microbench (`oric/microbench/`) assumes is
free. The paper-ready measurement plan is in
[`GPU_OVERHEAD_STUDY.md`](GPU_OVERHEAD_STUDY.md). The benchmark separates:

1. **GPU resource the relay consumes** — the metadata-driven forward-copy
   (gather) kernel on the relay GPU `D`, reported as wall time + achieved HBM
   bandwidth, launch geometry, and theoretical residency. Measured active
   warps and achieved occupancy come from Nsight Compute.
2. **Added collective latency**, decomposed into the fundamental second hop,
   the larger coalesced first-hop transfer, and metadata gather/pack cost.

The relay is memory- and transport-bound, not FLOP-bound. Report integer
instructions and memory traffic alongside occupancy; do not summarize its GPU
cost as FLOPs alone.

For a new GPU server, start with [`SERVER_RUNBOOK.md`](SERVER_RUNBOOK.md). It
contains repository-sync checks, environment discovery, smoke tests, full-run
commands, profiling, and the expected handoff report.

## Experiment 1: isolated relay (3 GPUs)

Minimal isolating case — `PE0=A` (source), `PE1=D` (relay), `PE2=C` (dest) —
no contention, so the per-relay cost is clean.

### NVSHMEM version (recommended transport baseline)

`exp1_relay_nvshmem.cu`. The forward `put` is ordered on `D`'s CUDA stream after
the gather and gated by an on-stream signal wait. This version uses NVSHMEM's
host-enqueued stream APIs: it removes a host synchronization between receive
and forward, but the host still knows the fixed destination and enqueues the
operation. It is **not yet** the final metadata-decoded device API path.

```bash
cd oric/microbench/relay_overhead
make SM=90 NVSHMEM_HOME=/opt/nvshmem MPI_HOME=/usr/lib/x86_64-linux-gnu/openmpi
mpirun -np 3 ./exp1_relay_nvshmem --tokens 5120 --hidden 7168 --iters 200
```

Defaults are one DeepSeek-V3 microbatch token (hidden=7168, bf16, tokens=5120),
forward-fraction = 7/15 (non-direct destination share on the 16-node degree-8
expander). Flags: `--tokens --hidden --forward-fraction --iters --warmup`.

### NCCL version (upper bound, no NVSHMEM needed)

`exp1_isolated_relay.py` — PyTorch + NCCL P2P. Forces a host round-trip on `D`
(recv -> inspect -> enqueue forward), so its added-latency is an **upper bound**;
useful as a first number on any multi-GPU box and as the "why NVSHMEM is better"
contrast.

```bash
torchrun --nproc_per_node=3 exp1_isolated_relay.py --hidden 7168 --tokens 5120
```

Both implementations print four latency rows:

| Path | Meaning |
|---|---|
| `direct` | Same `Nf` destination rows sent `A -> C`; switched/full-mesh lower bound. |
| `two_hop` | Same rows sent `A -> D -> C`; isolates hop serialization. |
| `coalesced` | `A -> D` carries `N` local+forward rows, then a contiguous `Nf` view goes to C. |
| `metadata` | Same wire bytes as `coalesced`, plus metadata-indexed gather on D. |

The important software delta is `metadata - coalesced`. The important topology
delta is `two_hop - direct`. Do not use only `metadata - direct`, because that
mixes software, bytes, and path length.

### Warp and SM profiling

```bash
make profile-ncu \
  SM=90 NVSHMEM_HOME=/opt/nvshmem \
  MPI_HOME=/usr/lib/x86_64-linux-gnu/openmpi
```

This profiles `gather_rows` only on relay rank 1 and writes an Nsight Compute
report under `profiles/`. Metric names and the interpretation of "SMs used" are
documented in `GPU_OVERHEAD_STUDY.md`.

## Notes / likely tweaks

- `SM` must match the GPU (90=H100, 80=A100, 86=A10). Wrong arch → launch errors.
- NVSHMEM API names (`nvshmemx_putmem_signal_on_stream`,
  `nvshmemx_signal_wait_until_on_stream`) are stable across recent NVSHMEM but
  check `nvshmemx.h` if the link step complains.
- If `mpirun` doesn't export a local-rank env var, the program falls back to the
  global rank for `cudaSetDevice` (fine for single node, 3 GPUs).
- The gather forwards the first `Nf` received rows (identity index). Experiment
  2 will replace this with the real per-token marker decode + multi-destination
  scatter on the full 16-rank expander.
- The current code does not calculate relay choices on the GPU. That planner is
  a separate ablation in the study design and must be integrated before making
  an end-to-end device-planning claim.
