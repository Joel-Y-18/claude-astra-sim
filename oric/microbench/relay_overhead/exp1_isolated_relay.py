#!/usr/bin/env python3
"""Experiment 1: isolated cost of a store-and-forward EP relay (A -> D -> C).

Goal
----
Measure, on real GPUs, the two overheads the analytical microbench assumes are
zero when it decomposes a multi-hop EP send into A->D (direct) + D->C (forward):

  1. GPU resource the relay D spends doing the forward (the per-token
     metadata-driven gather/scatter copy). Reported as kernel wall time and
     achieved HBM bandwidth -- NOT FLOPs, because the relay is memory-bound,
     not compute-bound (the routing decision is a handful of integer ops/token).
  2. Added end-to-end latency of the 2-hop relay path vs an idealized 1-hop
     A->C send of the same destination payload.

The communication path is split into four ablations:

  direct:       A sends C's contiguous rows directly to C.
  two_hop:      A sends those rows to D, which forwards the same view to C.
  coalesced:    A sends a larger D-owned + C-forwarded buffer to D; C's rows
                are contiguous, so D can forward a view without gathering.
  metadata:     same bytes as coalesced, but D gathers C's rows using metadata.

`two_hop - direct` is the unavoidable extra-hop/serialization cost.
`metadata - coalesced` isolates the metadata-driven relay software tax.

Topology for this experiment is the minimal isolating case: 3 ranks.
  rank 0 = A (source)
  rank 1 = D (relay: consumes its own share, forwards the rest to C)
  rank 2 = C (final destination)

Transport here is NCCL point-to-point (torch.distributed). This is an UPPER
BOUND on the relay overhead: NCCL forces a host round-trip between "recv done
-> inspect metadata -> enqueue forward". The NVSHMEM stream-ordered version
removes that synchronization point. A metadata-decoded device-side NVSHMEM put
is still the final implementation milestone.

Run
---
  torchrun --nproc_per_node=3 oric/microbench/relay_overhead/exp1_isolated_relay.py
  torchrun --nproc_per_node=3 oric/microbench/relay_overhead/exp1_isolated_relay.py \
      --hidden 7168 --tokens 5120 --forward-fraction 0.467 --iters 200

Defaults match a DeepSeek-V3 microbenchmark point (hidden=7168, bf16). The forward
fraction defaults to (N-1-degree)/(N-1) = 7/15 = 0.467, the share of a source's
destinations that are non-direct on the 16-node degree-8 expander (i.e. the
fraction of received tokens a relay must forward on average).
"""

from __future__ import annotations

import argparse
import os

import torch
import torch.distributed as dist

A_RANK = 0  # source
D_RANK = 1  # relay
C_RANK = 2  # destination


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tokens", type=int, default=5120, help="tokens A sends to D per iteration")
    p.add_argument("--hidden", type=int, default=7168, help="hidden dim per token (DSv3=7168)")
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp8"], default="bf16")
    p.add_argument(
        "--forward-fraction",
        type=float,
        default=7.0 / 15.0,
        help="fraction of received tokens the relay forwards to C (default 7/15, the "
        "non-direct destination share on the 16-node degree-8 expander)",
    )
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--warmup", type=int, default=20)
    return p.parse_args()


def dtype_of(name: str) -> torch.dtype:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    if name == "fp8":
        # fp8 e4m3 if available; fall back to int8 footprint otherwise.
        return getattr(torch, "float8_e4m3fn", torch.int8)
    raise ValueError(name)


def cuda_time_loop(fn, iters: int, warmup: int) -> float:
    """Return average per-iteration GPU time (ms) for fn over `iters` runs."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def main() -> None:
    args = parse_args()

    dist.init_process_group("nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    if world != 3:
        if rank == 0:
            print(f"ERROR: this experiment needs exactly 3 ranks (got {world}). "
                  f"Run with: torchrun --nproc_per_node=3 ...")
        dist.destroy_process_group()
        return

    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    dev = torch.device("cuda", local_rank)

    dt = dtype_of(args.dtype)
    N = args.tokens
    H = args.hidden
    Nf = max(1, int(round(N * args.forward_fraction)))
    elem_bytes = torch.empty(0, dtype=dt).element_size()
    bytes_AD = N * H * elem_bytes
    bytes_DC = Nf * H * elem_bytes

    # Buffers (allocated on every rank; only the relevant ones are touched).
    payload = torch.randn(N, H, device=dev, dtype=torch.float32).to(dt)  # A's send buffer
    recv_d = torch.empty(N, H, device=dev, dtype=dt)                     # D's coalesced recv buffer
    recv_d_two_hop = torch.empty(Nf, H, device=dev, dtype=dt)            # D's plain relay buffer
    fwd_buf = torch.empty(Nf, H, device=dev, dtype=dt)                   # D's forward staging buffer
    direct_payload = payload[:Nf]
    recv_c_direct = torch.empty(Nf, H, device=dev, dtype=dt)            # C's recv on the 1-hop baseline
    recv_c_relay = torch.empty(Nf, H, device=dev, dtype=dt)            # C's recv on the relay path
    # Metadata: which received tokens get forwarded. In production this is a
    # per-token marker carried in the packet; here it's a precomputed index
    # list so the relay step is a representative metadata-driven gather.
    fwd_idx = torch.arange(Nf, device=dev, dtype=torch.long)

    def baseline_direct() -> None:
        # Idealized single hop A -> C (the link the expander does NOT have).
        if rank == A_RANK:
            dist.isend(direct_payload, dst=C_RANK).wait()
        elif rank == C_RANK:
            dist.irecv(recv_c_direct, src=A_RANK).wait()

    def two_hop_path() -> None:
        # Plain store-and-forward: same Nf rows and bytes on both hops.
        if rank == A_RANK:
            dist.isend(direct_payload, dst=D_RANK).wait()
        elif rank == D_RANK:
            dist.irecv(recv_d_two_hop, src=A_RANK).wait()
            dist.isend(recv_d_two_hop, dst=C_RANK).wait()
        elif rank == C_RANK:
            dist.irecv(recv_c_relay, src=D_RANK).wait()

    def coalesced_path() -> None:
        # Same wire volume as metadata_path, but C's rows are contiguous.
        if rank == A_RANK:
            dist.isend(payload, dst=D_RANK).wait()
        elif rank == D_RANK:
            dist.irecv(recv_d, src=A_RANK).wait()
            dist.isend(recv_d[:Nf], dst=C_RANK).wait()
        elif rank == C_RANK:
            dist.irecv(recv_c_relay, src=D_RANK).wait()

    def metadata_path() -> None:
        # A -> D, then D inspects metadata, gathers forward tokens, D -> C.
        if rank == A_RANK:
            dist.isend(payload, dst=D_RANK).wait()
        elif rank == D_RANK:
            dist.irecv(recv_d, src=A_RANK).wait()
            torch.index_select(recv_d, 0, fwd_idx, out=fwd_buf)  # the relay "kernel"
            dist.isend(fwd_buf, dst=C_RANK).wait()
        elif rank == C_RANK:
            dist.irecv(recv_c_relay, src=D_RANK).wait()

    def relay_kernel_only() -> None:
        # Just the gather D performs, isolated from any comm.
        torch.index_select(recv_d, 0, fwd_idx, out=fwd_buf)

    dist.barrier()
    direct_ms = cuda_time_loop(baseline_direct, args.iters, args.warmup)
    dist.barrier()
    two_hop_ms = cuda_time_loop(two_hop_path, args.iters, args.warmup)
    dist.barrier()
    coalesced_ms = cuda_time_loop(coalesced_path, args.iters, args.warmup)
    dist.barrier()
    metadata_ms = cuda_time_loop(metadata_path, args.iters, args.warmup)
    dist.barrier()

    # Relay-kernel-only GPU time is local to D.
    kernel_ms = cuda_time_loop(relay_kernel_only, args.iters, args.warmup) if rank == D_RANK else 0.0

    # Reduce per-iteration latencies to the cross-rank max (critical path).
    direct_t = torch.tensor([direct_ms], device=dev)
    two_hop_t = torch.tensor([two_hop_ms], device=dev)
    coalesced_t = torch.tensor([coalesced_ms], device=dev)
    metadata_t = torch.tensor([metadata_ms], device=dev)
    kernel_t = torch.tensor([kernel_ms], device=dev)
    dist.all_reduce(direct_t, op=dist.ReduceOp.MAX)
    dist.all_reduce(two_hop_t, op=dist.ReduceOp.MAX)
    dist.all_reduce(coalesced_t, op=dist.ReduceOp.MAX)
    dist.all_reduce(metadata_t, op=dist.ReduceOp.MAX)
    dist.all_reduce(kernel_t, op=dist.ReduceOp.MAX)  # only D is non-zero

    if rank == 0:
        direct_ms = direct_t.item()
        two_hop_ms = two_hop_t.item()
        coalesced_ms = coalesced_t.item()
        metadata_ms = metadata_t.item()
        kernel_ms = kernel_t.item()
        hop_tax_ms = two_hop_ms - direct_ms
        coalescing_tax_ms = coalesced_ms - two_hop_ms
        software_tax_ms = metadata_ms - coalesced_ms
        # The relay kernel reads recv_d[fwd_idx] and writes fwd_buf => 2x bytes_DC moved.
        kernel_gbps = (2 * bytes_DC) / (kernel_ms * 1e-3) / 1e9 if kernel_ms > 0 else 0.0

        def mb(x: int) -> float:
            return x / 1e6

        print("=" * 72)
        print("Experiment 1: isolated relay overhead (A -> D -> C), NCCL P2P")
        print("=" * 72)
        print(f"  tokens={N}  hidden={H}  dtype={args.dtype}  forward_fraction={args.forward_fraction:.3f}")
        print(f"  bytes A->D = {mb(bytes_AD):8.2f} MB   bytes D->C = {mb(bytes_DC):8.2f} MB")
        print(f"  iters={args.iters} (warmup={args.warmup})")
        print("-" * 72)
        print(f"  direct       A->C (Nf rows)  : {direct_ms:9.4f} ms")
        print(f"  two_hop      A->D->C (Nf)    : {two_hop_ms:9.4f} ms")
        print(f"  coalesced    A->D (N), D->C  : {coalesced_ms:9.4f} ms")
        print(f"  metadata     coalesced+gather: {metadata_ms:9.4f} ms")
        print(f"  fundamental extra-hop tax    : {hop_tax_ms:9.4f} ms")
        print(f"  coalescing/wire-volume tax    : {coalescing_tax_ms:9.4f} ms")
        print(f"  metadata relay software tax  : {software_tax_ms:9.4f} ms")
        print("-" * 72)
        print(f"  relay GPU-kernel time on D   : {kernel_ms:9.4f} ms")
        print(f"  relay kernel HBM bandwidth   : {kernel_gbps:9.1f} GB/s  (gather is memory-bound, ~0 FLOPs)")
        print(f"  timed gather / software tax  : {kernel_ms/software_tax_ms*100:6.1f}%" if software_tax_ms > 0 else
              "  timed gather / software tax  :    n/a")
        print("=" * 72)
        print("Note: NCCL P2P is an UPPER BOUND on overhead (host round-trip on D).")
        print("      The NVSHMEM stream-ordered relay removes that synchronization.")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
