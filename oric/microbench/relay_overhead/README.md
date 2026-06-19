# Relay overhead microbench (real GPUs)

Measures the **software overhead** of the expander store-and-forward EP relay
(`A -> D -> C`) that the analytical microbench (`oric/microbench/`) assumes is
free. Two numbers:

1. **GPU resource the relay consumes** — the metadata-driven forward-copy
   (gather) kernel on the relay GPU `D`, reported as wall time + achieved HBM
   bandwidth. The relay is **memory-bound, not FLOP-bound** (the routing
   decision is a few integer ops per token), so bandwidth is the honest
   "GPU stolen from expert compute" metric.
2. **Added collective latency** — 2-hop relay (`A -> D -> C`) minus an
   idealized 1-hop `A -> C` of the same payload.

## Experiment 1: isolated relay (3 GPUs)

Minimal isolating case — `PE0=A` (source), `PE1=D` (relay), `PE2=C` (dest) —
no contention, so the per-relay cost is clean.

### NVSHMEM version (faithful, recommended)

`exp1_relay_nvshmem.cu`. The forward `put` is issued on `D`'s CUDA stream right
after the gather kernel, gated by an on-stream signal-wait, so the per-iteration
data path never returns to the host. This is the property NCCL cannot give and
the reason NVSHMEM is the right transport.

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
