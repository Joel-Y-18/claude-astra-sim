# V5.3 Generalized Fused Tree Combine

## Goal

Evaluate the optimized 64-node generalized expander over a complete forward
mixture-of-experts phase instead of dispatch alone:

```text
dispatch -> expert compute -> combine
```

## Combine Semantics

Generalized dispatch builds a reached set for each token. Direct destinations
are reached first; each later one-hop or two-hop action adds its destination
and any intermediate nodes. This forms a rooted dissemination tree even when
the tree is deeper than the graph's three-hop source-to-destination diameter.

Combine reverses that tree:

1. Deepest children return one token-sized expert output to their parent.
2. A parent waits for all next-depth child returns.
3. The parent fuses those results with any local expert result.
4. It sends one token-sized result toward the source.

Every dispatch edge therefore carries the same number of bytes in reverse
during combine. The implementation groups traffic by source, physical edge,
and tree stage to preserve acyclic dependencies.

## Expert Compute

- Hidden size: 7,168.
- Expert intermediate size: 2,048.
- Operations per token-expert application: `6 * 7168 * 2048 = 88,080,384`.
- Configured peak: 800 tera-operations per second per rank.
- Compute starts only after all dispatch receives at that rank complete.
- Combine operations at the rank depend on that expert computation.

## Results

| Top-k | Routing method | Wall time | Slowdown from switch |
|---:|---|---:|---:|
| 8 | Single-switch baseline | 17.307942 ms | baseline |
| 8 | Complete-path interleaved round-robin | **23.973324 ms** | +38.51% |
| 8 | One-hop-only trained weights | 24.476200 ms | +41.42% |
| 8 | Newly-enabled-one-hop look-ahead | 24.465843 ms | +41.36% |
| 10 | Single-switch baseline | 21.370653 ms | baseline |
| 10 | Complete-path interleaved round-robin | 28.542223 ms | +33.56% |
| 10 | One-hop-only trained weights | 28.139836 ms | +31.68% |
| 10 | Newly-enabled-one-hop look-ahead | **27.376375 ms** | +28.10% |

At top-k 8, round-robin has the shortest full-phase critical path even though
look-ahead sends fewer bytes. At top-k 10, look-ahead is 4.08% faster than
round-robin and remains the best policy.

## Validation

- Combine byte matrix equals the transpose of the physical dispatch matrix.
- Per-edge stage counts sum exactly to dispatch forward counts.
- A smoke workload exercised an eight-stage token dissemination tree.
- Every full run reported all 64 rank wall times.
- No simulation errors or deadlocks were observed.

## Limitation

Combine is modeled as bulk tree fusion: an upstream aggregate waits for all
next-depth child aggregates. It does not stream partial reductions while child
packets are still arriving. A streaming implementation could shorten the
combine critical path and must be evaluated separately.

## Files

- `../../gen_microbench_generalized.py`: stage-aware tree construction and
  reverse combine emission.
- `../../run_astra_sim_64.sh`: ASTRA-sim runner.
- `../../ASTRA_SIM_RESULTS.md`: dispatch-only and full-phase result tables.
- `../../astra_sim_traces/optimized_64_topk8_complete_path_round_robin_both/`
  and the corresponding `_both` policy directories: generated traces/logs.
