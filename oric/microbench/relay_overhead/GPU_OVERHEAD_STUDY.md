# GPU Overhead Study For Token-Aware Relays

## Paper Question

How much latency and GPU capacity does token-aware relay planning and
forwarding add, beyond sending the same token payload without the optimization?

The study must keep three costs separate:

1. **Topology cost:** an extra serialized network hop.
2. **Traffic-layout cost:** receiving a coalesced local+relay buffer instead of
   only the final destination's rows.
3. **Software cost:** relay selection, metadata creation/parse, gather/pack,
   and the device-initiated forward operation.

A single `relay - direct` number combines all three and cannot support a claim
about software overhead.

## Workload Point

Use the existing DeepSeek-V3 microbenchmark defaults for the primary point:

| Parameter | Value |
|---|---:|
| Hidden size | 7,168 |
| Activation type | bf16 |
| Bytes per token payload | 14,336 |
| Tokens per rank | 5,120 |
| Top-k | 8 |
| Routing endpoints | 16 |
| Direct degree | 8 |

Also sweep token count `{1, 8, 32, 128, 512, 2048, 5120}`. Small messages
expose fixed launch and signaling latency; large messages expose bandwidth and
occupancy pressure.

## Experiment 1: Three-GPU Latency Decomposition

Use `A=GPU0`, `D=GPU1`, and `C=GPU2`. Report median, p95, and p99 across at
least 200 measured iterations after 30 warmups.

| ID | Path | First hop | Relay work | Second hop | What the delta means |
|---|---|---|---|---|---|
| E1-A | Direct | `A -> C`, `Nf` rows | none | none | Switched/full-mesh lower bound |
| E1-B | Plain relay | `A -> D`, `Nf` rows | contiguous view | `D -> C`, `Nf` | `B-A`: unavoidable hop serialization |
| E1-C | Coalesced relay | `A -> D`, `N` rows | contiguous view | `D -> C`, `Nf` | `C-B`: coalesced first-hop bytes/layout |
| E1-D | Metadata relay | `A -> D`, `N` rows | index gather | `D -> C`, `Nf` | `D-C`: metadata gather software tax |
| E1-E | GPU-planned relay | same as D | plan + metadata parse + gather | device RMA | `E-D`: online planner and dynamic dispatch tax |

The current NCCL and NVSHMEM programs implement average-latency versions of
E1-A through E1-D. Add per-iteration percentile output before collecting paper
results. E1-E is the next implementation milestone. It must read the
destination PE and segment
boundaries from GPU-resident metadata and invoke a device NVSHMEM RMA operation;
a host-enqueued stream RMA to a fixed `C` does not qualify.

Report these derived quantities:

```text
extra_hop_us       = latency(E1-B) - latency(E1-A)
coalescing_us      = latency(E1-C) - latency(E1-B)
metadata_sw_us     = latency(E1-D) - latency(E1-C)
gpu_planner_us     = latency(E1-E) - latency(E1-D)
total_relay_us     = latency(E1-E) - latency(E1-A)
```

## Experiment 2: Planner-Only GPU Cost

The source GPU receives top-k expert assignments from the gate. Time only the
kernel that converts those assignments plus the adjacency table into relay
metadata. Compare:

1. no planner: precomputed relay IDs;
2. direct/common-neighbor lookup;
3. greedy free-ride lookup using `F(A,C) intersect D(t)`;
4. the paper policy, including its weighted or look-ahead selection.

Report nanoseconds per token and per `(token, destination)`, integer
instructions per decision, metadata bytes written, and planner latency as a
fraction of E1-E. Use the same routing policy as `gen_microbench.py`; a
first-set-bit stand-in is useful for bring-up but not a paper result.

## Experiment 3: GPU Capacity And Interference

"How many SMs does it consume?" needs three answers:

1. **Launch demand:** blocks, threads, warps launched, registers/thread, and
   theoretical resident blocks/SM. The NVSHMEM executable prints these.
2. **Measured occupancy:** active warps as a fraction of the architecture's
   maximum while the relay kernel is resident.
3. **Useful capacity stolen:** slowdown of expert compute when relay and GEMM
   overlap. This is the strongest paper metric because a short kernel can touch
   every SM without materially delaying the GEMM.

Profile the relay kernel with Nsight Compute sections `LaunchStats`,
`Occupancy`, `SpeedOfLight`, `MemoryWorkloadAnalysis`, and `InstructionStats`.
At minimum retain:

| Metric | Interpretation |
|---|---|
| `sm__warps_active.avg.pct_of_peak_sustained_active` | Achieved warp occupancy while active |
| `sm__throughput.avg.pct_of_peak_sustained_elapsed` | Aggregate SM pressure |
| `dram__throughput.avg.pct_of_peak_sustained_elapsed` | HBM pressure |
| `smsp__issue_active.avg.pct_of_peak_sustained_active` | Scheduler issue pressure |
| `launch__registers_per_thread` | Register footprint limiting coexistence |
| `launch__occupancy_limit_*` | Resource that limits theoretical occupancy |

Do not translate achieved occupancy directly into "X SMs reserved." CUDA can
schedule a small block on many SMs, and the set changes over time. Report the
launch's SM coverage upper bound and measured active-warp percentage, then use
the overlap experiment to quantify actual interference.

For overlap, run a representative DSv3 expert GEMM on a separate stream:

```text
gemm_slowdown_pct = (GEMM_with_relay / GEMM_alone - 1) * 100
relay_hidden_pct  = (relay_alone + GEMM_alone - overlapped_wall)
                    / relay_alone * 100
```

Sweep relay grid caps `{1, 2, 4, 8, all}` SM-equivalents or persistent-block
counts. This produces the practical latency-versus-compute-interference curve
for the networking library design.

## Experiment 4: Full Dispatch

After the three-GPU primitive is correct, run the 16-rank token distribution
and adjacency already used by `oric/microbench/gen_microbench.py`. Compare:

1. plain two-hop routing with no free-ride optimization;
2. optimized routing with a CPU/precomputed plan;
3. optimized routing with the GPU online planner;
4. optimized routing overlapped with expert GEMM.

Report collective p50/p95/p99, tokens/s, maximum per-GPU planner time, maximum
per-GPU relay time, HBM bytes, active-warp percentage, and expert-GEMM
slowdown. Keep network byte savings from `meta.json` in a separate column from
GPU software cost.

## Required Plots

1. Latency stack: direct, extra hop, coalescing, metadata, GPU planner.
2. Relay kernel time and achieved HBM bandwidth versus forwarded tokens.
3. Active-warps percentage and DRAM throughput versus forwarded tokens.
4. Expert-GEMM slowdown versus relay concurrency/SM cap.
5. Net dispatch latency: no optimization versus optimized routing, with and
   without software overhead.

The headline table should include both absolute microseconds and percentage of
the unoptimized collective. Percentages alone hide whether the result is a
few microseconds or a layer-scale cost.

## Claim Boundary

Until E1-E is implemented, the current NVSHMEM result supports this statement:

> A stream-ordered NVSHMEM prototype measures the gather/pack and forwarding
> overhead for a predeclared relay destination.

It does not yet support:

> The GPU dynamically computes the relay, decodes it at the intermediate GPU,
> and initiates forwarding without host knowledge.

NVSHMEM exposes host, stream, and device APIs; the final prototype specifically
needs the device API path. See the official [NVSHMEM API overview](https://docs.nvidia.com/nvshmem/api/api/overview.html)
and [Nsight Compute documentation](https://docs.nvidia.com/nsight-compute/2025.3/).
