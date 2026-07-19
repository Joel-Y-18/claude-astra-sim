# Extrapolated 256-Expert Optimized-Expander Matrix

This historical ASTRA-sim study compares optimized degree-8, diameter-two expanders
against a 100 GB/s shared switch. Every run uses 1,000 KiB
expert-parallel packets, 5,120 tokens per GPU, 256 experts, hidden size 7,168,
BF16, and seed `0xdeadbeef`. Traffic comes from the DeepSeek-V3 distribution
file; at 32 GPUs, its 16 source-rank profiles repeat using the generator's
modulo mapping.

This directory preserves the pre-BATON staged-middle experiment and its
distribution-dependent weight trainer for historical reproducibility. It is
not the current weighted-tree policy or the canonical selected-weight paper
evaluation under `paper_evaluation/` and `reproducibility2/`.

The 256-expert input is explicitly extrapolated from the measured 64-expert
file. These results are therefore a separate extrapolated scenario. The
corrected measured 32-GPU, 64-expert evaluation is in
[`file64_32gpu/`](file64_32gpu/).

Routing methods:

- **Independent two-hop routing:** each non-neighbor destination independently
  uses a two-hop path; there is no token relay reuse.
- **Staged relay round-robin:** destinations and newly introduced middle hops
  become available as relays for later destinations.
- **Staged relay trained weights:** the same staged policy, with a separately
  trained artifact for every GPU count and top-k. Training includes direct
  traffic, source-to-relay residual traffic, and relay-to-destination traffic.

## 16-GPU Wall Time

| Top-k | Shared switch | Independent two-hop routing | Staged relay round-robin | Staged relay trained weights |
|---:|---:|---:|---:|---:|
| 8 | 4.905881 ms | 7.968497 ms (+62.43%) | 5.292207 ms (+7.87%) | **4.907151 ms (+0.03%)** |
| 10 | 5.810995 ms | 9.365395 ms (+61.17%) | 6.103575 ms (+5.03%) | **5.810199 ms (-0.01%)** |
| 12 | 6.544116 ms | 10.612056 ms (+62.16%) | 6.871395 ms (+5.00%) | **6.537909 ms (-0.09%)** |

## 32-GPU Wall Time

| Top-k | Shared switch | Independent two-hop routing | Staged relay round-robin | Staged relay trained weights |
|---:|---:|---:|---:|---:|
| 8 | 5.747949 ms | 11.779579 ms (+104.94%) | 7.225509 ms (+25.71%) | **6.403181 ms (+11.40%)** |
| 10 | 6.989138 ms | 14.314184 ms (+104.81%) | 8.754273 ms (+25.26%) | **7.617441 ms (+8.99%)** |
| 12 | 8.086867 ms | 16.617119 ms (+105.48%) | 10.030771 ms (+24.04%) | **8.660301 ms (+7.09%)** |

## Physical Byte Tax

| GPUs | Top-k | Independent two-hop routing | Staged relay round-robin | Staged relay trained weights |
|---:|---:|---:|---:|---:|
| 16 | 8 | +46.64% | +0.28% | +0.29% |
| 16 | 10 | +46.64% | +0.06% | +0.06% |
| 16 | 12 | +46.64% | +0.01% | +0.01% |
| 32 | 8 | +74.21% | +10.56% | +10.58% |
| 32 | 10 | +74.24% | +5.68% | +5.68% |
| 32 | 12 | +74.25% | +3.01% | +3.01% |

Weights improve physical-link balance rather than total bytes. The six weight
artifacts are trained for their exact topology, GPU count, top-k, traffic file,
token count, and seed.

Machine-readable results are in `results.csv`; traces, raw logs, and weights
are retained below this directory. Reproduce with:

```bash
PYTHONPYCACHEPREFIX=/private/tmp/codex_pycache \
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/generalized_expander/file_distribution_expander_matrix/run_matrix.py
```

## Dispatch, Expert Computation, And Combine

The complete forward-phase evaluation uses the same workloads, topologies,
routing methods, and exact-case weights. It adds sized expert computation and
combine after dispatch.

| GPUs | Top-k | Shared switch | Independent two-hop routing | Staged relay round-robin | Staged relay trained weights |
|---:|---:|---:|---:|---:|---:|
| 16 | 8 | 14.782901 ms | 20.941536 ms | 15.588956 ms | **14.819844 ms** |
| 16 | 10 | 17.778196 ms | 24.979688 ms | 18.456048 ms | **17.763864 ms** |
| 16 | 12 | 20.515750 ms | 28.733550 ms | 21.252228 ms | **20.536478 ms** |
| 32 | 8 | 16.394386 ms | 28.514265 ms | 19.398528 ms | **17.761767 ms** |
| 32 | 10 | 20.122347 ms | 34.828271 ms | 23.689622 ms | **21.441733 ms** |
| 32 | 12 | 23.618113 ms | 40.653064 ms | 27.494231 ms | **24.827178 ms** |

Staged combine reverses the exact per-token dissemination tree. The model does
not pipeline phases: all dispatch receives at a rank precede its full expert
compute block, and combine starts afterward. Machine-readable results are in
`full_forward_results.csv`. Reproduce with `run_full_forward.py`.
