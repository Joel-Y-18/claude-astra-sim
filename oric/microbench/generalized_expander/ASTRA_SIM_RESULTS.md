# ASTRA-sim Results For The Optimized 64-Node Expander

Policy specifications are versioned as [V5.0 round-robin](versions/v5_0_complete_path_round_robin/README.md),
[V5.1 one-hop weights](versions/v5_1_one_hop_relay_weights/README.md), and
[V5.2 runtime look-ahead](versions/v5_2_runtime_lookahead/README.md).

## V5.5 Weighted Source-Local Balanced Lookahead

V5.5 repeats the canonical V5.4 one-seed uniform dispatch matrix with
1,000 KiB packets and topology/top-k-specific static directed-edge costs.
Lookahead benefit remains primary; tied choices minimize projected
source-private load multiplied by the trained cost.

| Top-k | Switch | V5.4 | V5.5 | V5.5 / switch | V5.5 improvement |
|---:|---:|---:|---:|---:|---:|
| 8 | 6.022311 ms | 8.070111 ms | **7.414599 ms** | 1.2312x | 8.12% |
| 10 | 7.250591 ms | 9.225279 ms | **8.529657 ms** | 1.1764x | 7.54% |
| 12 | 8.582627 ms | 10.327085 ms | **9.566787 ms** | 1.1147x | 7.36% |
| 16 | 11.078391 ms | 12.242697 ms | **11.625003 ms** | 1.0493x | 5.05% |
| 20 | 13.434793 ms | 14.148495 ms | **13.634941 ms** | 1.0149x | 3.63% |

Complete analytical, tree-structure, training, and reproduction details are
in the [V5.5 version record](versions/v5_5_weighted_source_local_balanced_lookahead/README.md).

## Evaluation Configuration

- Dispatch only
- Optimized 64-node, degree-8, diameter-3 expander
- 256 experts, top-k 8 or top-k 10, 5120 tokens per rank
- Hidden size 7168, two bytes per value
- Uniform token distribution, seed `0xdeadbeef`
- ASTRA-sim Analytical Congestion Aware backend
- Shared-switch baseline: 100 GB/s per node
- Expander: eight explicit edges per node, 12.5 GB/s per edge
- Link latency: 500 ns
- EP packet size: 10000 bytes
- Reported time: maximum simulated wall time across all 64 ranks

## Top-k 8 Results

| Routing method | Physical bytes | Maximum physical-link load | Maximum divided by average | ASTRA-sim dispatch time | Difference from switch | Difference from round-robin |
|---|---:|---:|---:|---:|---:|---:|
| Single-switch baseline | 35.495 GB | 9.906 MB | 1.125 | 6.943507 ms | baseline | not applicable |
| Complete-path interleaved round-robin | 49.244 GB | 114.516 MB | 1.191 | 9.162049 ms | +31.95% | baseline |
| One-hop-only trained weights | 49.244 GB | 114.000 MB | 1.185 | 9.121906 ms | +31.37% | -0.44% |
| Newly-enabled-one-hop look-ahead | 45.940 GB | 113.584 MB | 1.266 | 9.087320 ms | +30.88% | -0.82% |

Every run completed with 64 reported rank wall times and no simulation errors
or deadlocks.

## Top-k 8 Interpretation

The one-hop-only weights have little effect because only 1.77% of physical
bytes have multiple eligible one-hop relays. Their 0.45% reduction in maximum
physical-link load produces a matching 0.44% ASTRA-sim improvement.

The simple look-ahead policy removes 3.304 GB, or 6.71% of round-robin's total
physical bytes. This is 24.0% of the excess bytes above the switch. Its
ASTRA-sim improvement is only 0.82%, however, because the maximum physical-link
load falls by only 0.81%. The saved bytes are primarily removed from links that
do not determine the final straggler.

The look-ahead policy is still the best of the three expander approaches. The
next optimization target should be the maximum-loaded links while preserving
the look-ahead policy's one-hop coverage gain.

## Top-k 10 Results

The one-hop-only weights were retrained specifically for top-k 10 before trace
generation. All other system and network settings are unchanged from top-k 8.

| Routing method | Physical bytes | Maximum physical-link load | Maximum divided by average | ASTRA-sim dispatch time | Difference from switch | Difference from round-robin |
|---|---:|---:|---:|---:|---:|---:|
| Single-switch baseline | 43.844 GB | 12.143 MB | 1.117 | 8.094714 ms | baseline | not applicable |
| Complete-path interleaved round-robin | 56.985 GB | 129.884 MB | 1.167 | 10.390882 ms | +28.37% | baseline |
| One-hop-only trained weights | 56.985 GB | 128.981 MB | 1.159 | 10.319121 ms | +27.48% | -0.69% |
| Newly-enabled-one-hop look-ahead | 53.562 GB | 128.078 MB | 1.224 | 10.246735 ms | +26.59% | -1.39% |

At top-k 10, `126,507` of `1,754,286` one-hop relay deliveries have
multiple relay choices (`7.21%`). The look-ahead policy converts `238,745`
deliveries from two hops to one hop, reducing round-robin physical bytes by
`6.01%` and removing `26.05%` of the excess bytes above the switch.

The bottleneck relationship remains direct: trained weights reduce maximum
physical-link load by `0.70%` and ASTRA-sim time by `0.69%`; look-ahead reduces
maximum load by `1.39%` and ASTRA-sim time by `1.39%`. Runtime look-ahead
scoring averages `38.5` candidate actions per token at top-k 10.

## Dispatch, Expert Compute, And Combine Evaluation

This evaluation extends the same optimized 64-node topology and workloads to
one complete forward mixture-of-experts phase:

1. Generalized staged dispatch.
2. Sized expert computation after every dispatch receive at that rank.
3. Fused combine over the reversed token dissemination tree.

Expert computation uses `6 * 7168 * 2048 = 88,080,384` operations per
token-expert application and the system configuration's 800 tera-operations
per second peak. The maximum rank processes 41,365 applications at top-k 8
and 51,582 at top-k 10.

For combine, every dispatch tree edge is traversed once in reverse. Each node
waits for all next-depth child returns, fuses them with any local expert output,
and sends one token-sized result toward the source. Consequently, dispatch and
combine have equal physical byte volume. This is bulk tree fusion, not
packet-level streaming reduction.

### Top-k 8 Full Forward Phase

| Routing method | Bytes per direction | ASTRA-sim wall time | Slowdown from switch | Difference from round-robin |
|---|---:|---:|---:|---:|
| Single-switch baseline | 35.495 GB | 17.307942 ms | baseline | not applicable |
| Complete-path interleaved round-robin | 49.244 GB | **23.973324 ms** | +38.51% | baseline |
| One-hop-only trained weights | 49.244 GB | 24.476200 ms | +41.42% | +2.10% |
| Newly-enabled-one-hop look-ahead | 45.940 GB | 24.465843 ms | +41.36% | +2.05% |

At top-k 8, the byte-saving look-ahead policy is not the fastest full-phase
policy. Its reverse-tree dependency critical path outweighs its dispatch and
byte-volume improvement. Trained one-hop weights behave similarly.

### Top-k 10 Full Forward Phase

| Routing method | Bytes per direction | ASTRA-sim wall time | Slowdown from switch | Difference from round-robin |
|---|---:|---:|---:|---:|
| Single-switch baseline | 43.844 GB | 21.370653 ms | baseline | not applicable |
| Complete-path interleaved round-robin | 56.985 GB | 28.542223 ms | +33.56% | baseline |
| One-hop-only trained weights | 56.985 GB | 28.139836 ms | +31.68% | -1.41% |
| Newly-enabled-one-hop look-ahead | 53.562 GB | **27.376375 ms** | +28.10% | -4.08% |

At top-k 10, the additional fanout gives look-ahead enough routing opportunity
to improve both byte volume and the full-phase critical path. It is the best
evaluated top-k 10 expander policy.

Every full-phase run completed with all 64 rank wall times and no errors or
deadlocks. The traces and logs are under directories ending in `_both` inside
`astra_sim_traces/`.
