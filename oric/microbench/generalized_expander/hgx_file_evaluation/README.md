# Archived: HGX Degree-64 File-Distribution Evaluation

> **Stale methodology; do not use for current experiments or paper results.**
> This study predates the repository-wide V5.5 MC1 x 1,000 selected-weight
> policy. Its optional weighted-lookahead proof trained on the evaluated
> traffic seed and therefore does not satisfy the current held-out-weight
> methodology. Source and the historical tables below are retained for
> provenance only. Generated traces, logs, result files, and weight tables
> were removed during the 2026-07-19 cleanup.

This experiment evaluates 128, 256, 512, and 1,024 routing nodes. Each routing
node represents an eight-GPU HGX server:

- 8 GPUs and 32 experts per routing node (four experts/GPU);
- 64 external ports per node at 12.5 GB/s each, for 800 GB/s aggregate;
- switch baseline at 800 GB/s per routing node;
- expert peak compute and local-memory bandwidth pooled to 8x the single-GPU
  microbenchmark values: 6,400 TFLOP/s and 12,800 GB/s;
- optimized degree-64 topology, graph seed `64001`;
- the initial scaling point uses 512 unique tokens per HGX node (64/GPU),
  top-k 8, hidden 7,168, BF16;
- full-forward ASTRA phase: exact dispatch, sized expert compute, exact
  reverse-tree combine.

## File Traffic Extrapolation

The measured 64-rank, 64-expert distribution is used directly as a compact
profile source. For a larger experiment:

1. routing node `r` uses measured source profile `r mod 64`;
2. the 64 expert weights are tiled to the target expert count;
3. the target expert columns are permuted once using the traffic seed;
4. each token samples distinct experts using exact sequential rejection.

This matches the established MLSynth tile/repeat extrapolation without writing
hundreds of megabytes of repeated JSON. The generator requires the explicit
`--extrapolate-file-distribution` flag, so it cannot silently fall back to
uniform traffic.

## Four Categories

| Category | Meaning |
|---|---|
| `switch` | Flat shared-switch baseline. |
| `expander_no_opt` | Each destination independently follows a shortest path; no cross-destination reuse. |
| `expander_bw_tax_only` | Aggressive distance-reduction tree lookahead without physical-link counters. |
| `expander_tree_load_balancer` | The same lookahead plus source-private directed-edge counters. |

## Historical Commands

Run the fast analytical matrix across every size:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/generalized_expander/hgx_file_evaluation/run.py \
  --mode fast --nodes 128 256 512 1024
```

Run one ASTRA size at a time, starting with 128:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/generalized_expander/hgx_file_evaluation/run.py \
  --mode astra --nodes 128
```

ASTRA results record trace-generation time separately from the host runtime of
each simulator process. Exact trace payloads are removed after a successful
simulation by default; compact metadata and logs remain. The next node size is
not launched automatically.

The established inference packetization is retained: 14 KiB for the switch
and 10,000 KiB for the expander. Both values are command-line options.

## Completed Fast Matrix

The table reports physical bytes per direction divided by switch bytes and
the maximum/average nonzero directed-entry load. For expanders an entry is a
physical directed link; for the switch it is a logical source/destination
pair, so switch spread is not directly comparable to expander link spread.
One optimized topology (`64001`) and traffic seed `0xdeadbeef` are used.

| HGX nodes | GPUs | Category | Byte tax | Max/average directed entry | Fast host time |
|---:|---:|---|---:|---:|---:|
| 128 | 1,024 | switch | 1.000000 | 1.7002 | 2.47 s |
| 128 | 1,024 | no optimization | 1.496113 | 1.5560 | 0.08 s |
| 128 | 1,024 | bandwidth-tax-only | 1.004351 | 2.3500 | 2.47 s |
| 128 | 1,024 | tree load balancer | 1.004351 | 1.7384 | 2.93 s |
| 256 | 2,048 | switch | 1.000000 | 2.4070 | 16.41 s |
| 256 | 2,048 | no optimization | 1.748578 | 1.5456 | 0.27 s |
| 256 | 2,048 | bandwidth-tax-only | 1.086438 | 1.7998 | 16.41 s |
| 256 | 2,048 | tree load balancer | 1.086361 | 3.4389 | 20.41 s |
| 512 | 4,096 | switch | 1.000000 | 2.7673 | 69.55 s |
| 512 | 4,096 | no optimization | 1.874885 | 1.5971 | 0.78 s |
| 512 | 4,096 | bandwidth-tax-only | 1.221788 | 1.6124 | 69.55 s |
| 512 | 4,096 | tree load balancer | 1.221742 | 3.8570 | 77.68 s |
| 1,024 | 8,192 | switch | 1.000000 | 3.9395 | 200.29 s |
| 1,024 | 8,192 | no optimization | 1.937595 | 1.7655 | 2.20 s |
| 1,024 | 8,192 | bandwidth-tax-only | 1.372509 | 1.5663 | 200.29 s |
| 1,024 | 8,192 | tree load balancer | 1.372049 | 4.2659 | 224.11 s |

The aggregate no-opt result is mathematically identical to per-token
round-robin shortest paths but distributes pair counts over each ordered path
set in one operation. The other rows construct every token tree exactly.

At 128 nodes, source-local balancing reduces the bandwidth-only maximum link
from 2.093 MB to 1.548 MB. At 256 nodes and above, however, it worsens global
spread even though each source improves its private counters. The likely
mechanism is that repeating only 64 measured source profiles gives independent
sources correlated choices that their private counters cannot observe. This
is a limitation of source-private state, not an implementation of centralized
load state.

## Token-Count Convergence Check

The initial 512-token point was chosen by carrying an inference-shaped value
of 64 unique tokens/GPU into an eight-GPU server. It is not a trained weight
size: each HGX source makes 512 token-tree decisions, or 4,096 expert
applications after top-k 8.

The byte-tax estimate is already converged at this point, but source-local
load balance is not. Increasing the number of independently sampled tokens
substantially reduces the maximum/average physical-link load:

| HGX nodes | Unique tokens/HGX | Tokens/GPU | Tree byte tax | Max/average link |
|---:|---:|---:|---:|---:|
| 128 | 512 | 64 | 1.004351 | 1.738390 |
| 128 | 1,024 | 128 | 1.004321 | 1.505333 |
| 128 | 2,048 | 256 | 1.004293 | 1.324464 |
| 128 | 4,096 | 512 | 1.004345 | 1.197505 |
| 256 | 512 | 64 | 1.086361 | 3.438930 |
| 256 | 1,024 | 128 | 1.086262 | 2.304702 |
| 256 | 2,048 | 256 | 1.086190 | 1.679297 |

Therefore 512 tokens/HGX is a valid low-token inference point but not a
converged point for judging the load balancer. At 128 nodes even the
2,048-to-4,096 increase improves the spread by 9.6%, so the plateau lies
beyond 2,048 for this traffic seed. The 256-node ASTRA run at 512 tokens is
retained for an apples-to-apples comparison with the completed 128-node run;
it must not be presented as the asymptotic load-balancing result. The compact
generated CSV was removed; the historical values remain in the table above.

## Top-k Sweep

The fast four-category matrix is complete for top-k 8, 10, 12, and 16 at all
four HGX scales. The table below shows the tree load balancer, since its byte
tax and global link spread are the two main scaling signals. The generated
aggregate CSV was removed; the historical values remain in the table below.

| HGX nodes | Top-k | Tree byte tax | Max/average directed link |
|---:|---:|---:|---:|
| 128 | 8 | 1.004351 | 1.7384 |
| 128 | 10 | 1.000989 | 1.6923 |
| 128 | 12 | 1.000216 | 1.5757 |
| 128 | 16 | 1.000011 | 1.4749 |
| 256 | 8 | 1.086361 | 3.4389 |
| 256 | 10 | 1.051465 | 3.0956 |
| 256 | 12 | 1.030198 | 2.6014 |
| 256 | 16 | 1.009833 | 2.1013 |
| 512 | 8 | 1.221742 | 3.8570 |
| 512 | 10 | 1.171937 | 3.8802 |
| 512 | 12 | 1.133864 | 3.5528 |
| 512 | 16 | 1.081249 | 3.1282 |
| 1,024 | 8 | 1.372049 | 4.2659 |
| 1,024 | 10 | 1.315488 | 3.9066 |
| 1,024 | 12 | 1.271388 | 3.7097 |
| 1,024 | 16 | 1.206152 | 3.3825 |

The 128-node ASTRA sweep is also complete. These are full-forward results:

| Top-k | Switch | No opt / switch | BW-only / switch | Tree / switch | Tree ASTRA host time |
|---:|---:|---:|---:|---:|---:|
| 8 | 0.204686 ms | 1.8973x | 1.9316x | 1.5012x | 51.23 s |
| 10 | 0.254039 ms | 1.8971x | 2.1101x | 1.4620x | 54.33 s |
| 12 | 0.303843 ms | 1.8165x | 2.3420x | 1.3956x | 67.34 s |
| 16 | 0.400548 ms | 1.7244x | 2.8780x | 1.3009x | 91.06 s |

Higher top-k gives the tree policy more multicast reuse and relay choice. Its
full-forward ratio improves monotonically, while bandwidth-tax-only becomes
worse because its increasingly imbalanced dependency schedule is not
corrected by link counters. The 256-node ASTRA matrix currently contains only
top-k 8; top-k 10/12/16 remain gated on review of these 128-node runtimes.
The generated aggregate CSV was removed; completed historical rows remain
below.

Run `aggregate_topk_results.py` after additional per-k runs to regenerate both
compact top-k CSVs.

## Completed 128-Node ASTRA Matrix

These are full-forward runs with exact dispatch, 8x pooled expert compute,
and exact reverse-tree combine. `Simulator time` is measured host wall-clock
time around only the ASTRA Docker process; trace generation is separate.

| Category | Simulated wall | Time / switch | Trace generation | Simulator time |
|---|---:|---:|---:|---:|
| switch | 0.204686 ms | 1.0000x | 7.77 s | 74.98 s |
| no optimization | 0.388350 ms | 1.8973x | 90.15 s | 70.13 s |
| bandwidth-tax-only | 0.395374 ms | 1.9316x | 18.47 s | 48.55 s |
| tree load balancer | 0.307278 ms | 1.5012x | 19.36 s | 51.23 s |

The tree load balancer is 22.3% faster than bandwidth-tax-only and 20.9%
faster than no optimization, but remains 50.1% slower than the switch. The
bandwidth-only tree's 0.44% byte tax is therefore not sufficient: its link
spread and exact tree dependencies dominate.

## Completed 256-Node ASTRA Matrix

This uses the same low-token configuration as the 128-node matrix. The ASTRA
process time excludes trace generation. The no-opt trace-generation number is
for the successful attempt; an earlier partial generation was discarded when
the orchestration wrapper reached its original ten-minute timeout.

| Category | Simulated wall | Time / switch | Trace generation | Simulator time |
|---|---:|---:|---:|---:|
| switch | 0.212574 ms | 1.0000x | 51.74 s | 260.99 s |
| no optimization | 0.450227 ms | 2.1180x | 369.11 s | 209.22 s |
| bandwidth-tax-only | 0.341691 ms | 1.6074x | 69.82 s | 118.21 s |
| tree load balancer | 0.597676 ms | 2.8116x | 72.58 s | 120.77 s |

At only 512 unique tokens/HGX, the source-private tree balancer is the worst
category despite having the same byte tax as the bandwidth-only tree. This is
consistent with its 3.4389 maximum/average directed-link load. The convergence
sweep reduces that spread to 1.6793 at 2,048 tokens/HGX, so this ASTRA point is
evidence about low-token behavior rather than the converged policy.

The compact machine-readable result directory was removed as stale output.

## Experimental Weighted Lookahead (128 Nodes, k=8)

This is an experimental fifth policy and is not silently substituted for the
four canonical categories above. It keeps distance-reduction lookahead as the
primary objective. When multiple destinations, relays, or paths have the same
lookahead benefit, it minimizes:

```text
(source-private projected edge load) * (offline-trained directed-edge cost)
```

The static costs encode load created by all sources during offline training,
including unavoidable direct traffic. At runtime, however, a source reads no
other source's counters and performs no centralized coordination. It uses only
the fixed cost table and its own dissemination-tree edge counters.

For the exact 128-node, degree-64, 512-token/HGX, top-k 8, file-distribution
case, the first two multiplicative cost updates were best. The same-traffic
seed weight table was removed as a stale artifact.

| Policy | Byte tax | Max/average link | Maximum link | ASTRA wall | Time / switch |
|---|---:|---:|---:|---:|---:|
| switch | 1.000000 | 1.700234 | 0.759808 MB | 0.204686 ms | 1.0000x |
| source-local tree | 1.004351 | 1.738390 | 1.548288 MB | 0.307278 ms | 1.5012x |
| weighted source-local tree | 1.004351 | 1.432562 | 1.275904 MB | 0.262295 ms | 1.2815x |

Thus weighted lookahead reduces maximum-link load by 17.6% and full-forward
ASTRA time by 14.6% versus the unweighted source-local tree. It cuts slowdown
versus switch from 50.1% to 28.1%. Dispatch and exact reverse-tree combine
both carry 7,296,163,840 bytes; compute uses the same pooled 8-GPU roofline as
the canonical run. These weights were optimized and evaluated on the same
traffic seed, so this is a proof that the combined rule can help, not yet a
cross-seed generalization result.

The historical command was:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/generalized_expander/train_weighted_lookahead_costs.py \
  --routes-file oric/microbench/generalized_expander/hgx_file_evaluation/output/generated/routes_128n_seed64001.json \
  --distribution-file extern/MLSynth/distribution_files/traffic_matrix_64experts_per_iteration.json \
  --output /tmp/stale_hgx_link_costs.json \
  --iterations 2 --learning-rate 0.05
```

The generated JSON artifact was removed. The summary table above is the
retained provenance record.
