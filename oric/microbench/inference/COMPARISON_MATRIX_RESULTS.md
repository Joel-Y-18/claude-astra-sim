# Inference comparison matrix: 16, 32, and 64 ranks

This report contains the corrected rerun: switch traffic uses 14 KiB packets
(one hidden-7168 BF16 token vector), while staged dispatch and combine use
exact per-token trees. Earlier results using 10,000 KiB switch messages and
aggregate staged dependencies are superseded.

This is the origin-faithful inference matrix requested for 64, 128, and 256
unique source tokens per GPU. A token count in this report is **before** top-k
multiplication. With top-k 8, each source therefore creates 8x as many expert
token assignments.

All 324 ASTRA-Sim variant runs completed successfully (3 rank counts x 3 token
counts x 3 routing profiles x 2 phases x 3 seeds x switch/expander).

## Fixed configuration

| Ranks | Total experts | Experts/GPU | Optimized graph | Trained weights |
|---:|---:|---:|---|---|
| 16 | 64 | 4 | diameter-2 degree-8 `1,2,3,4` graph | staged-middle, 1000 samples/source |
| 32 | 128 | 4 | diameter-2 degree-8 `1,2,8,13` graph | staged-middle, 500 samples/source |
| 64 | 256 | 4 | optimized diameter-3 degree-8 graph, 50,000 swaps | generalized one-hop relay weights |

All scales use top-k 8, hidden size 7168, BF16 activations, uniform expert
selection, three routing seeds, and 100 GB/s total injection per GPU. The
expander divides this into eight 12.5 GB/s physical links. `both` adds the same
idealized sized expert compute (intermediate size 2048) to both fabrics and
then performs combine.

The three expander profiles are:

- `regular_full_tax`: ordinary independent two-hop forwarding, with no
  piggyback/reuse and no load-balancing weights. A degree-8 sparse graph cannot
  literally reach every destination without a physical relay; this is the
  intended "expander without relaying optimization" baseline.
- `staged_mid_uniform`: aggressive staged relay reuse, including residual
  middle relays in the reached set, but uniform relay selection and no trained
  load balancing.
- `staged_mid_weighted`: the same aggressive staged approach with the trained
  weights for the corresponding 16- or 32-rank graph.

At 64 ranks, the equivalent profiles use the diameter-3 generalized router:
`regular_full_tax` independently round-robins shortest paths with no reuse;
`staged_mid_uniform` uses complete-path interleaved round-robin with reached-set
reuse; and `staged_mid_weighted` adds the optimized graph's trained one-hop
relay weights while leaving longer-path selection identical.

For staged `both` runs, combine reverses the actual staged dispatch tree from
deepest child to source. Dispatch and combine have exactly equal total bytes;
the smoke and full runs completed on every rank without dependency deadlock.

## ASTRA-Sim results

The entries below are `expander wall time / switch wall time`, averaged over
three paired seeds. Less than 1 is faster than the switch; 1.05 is the chosen
"within 5%" boundary.

### 16 ranks, 64 experts

| Tokens/GPU | Profile | Dispatch only | Dispatch + compute + combine |
|---:|---|---:|---:|
| 64 | regular full tax | 1.874 | 1.600 |
| 64 | staged-middle uniform | 1.264 | 1.165 |
| 64 | staged-middle weighted | 1.299 | 1.188 |
| 128 | regular full tax | 1.799 | 1.554 |
| 128 | staged-middle uniform | 1.240 | 1.159 |
| 128 | staged-middle weighted | 1.185 | 1.123 |
| 256 | regular full tax | 1.794 | 1.538 |
| 256 | staged-middle uniform | 1.126 | 1.087 |
| 256 | staged-middle weighted | **1.109** | **1.073** |

Absolute weighted times (milliseconds):

| Tokens/GPU | Switch dispatch | Expander dispatch | Switch full | Expander full |
|---:|---:|---:|---:|---:|
| 64 | 0.065 | 0.084 | 0.188 | 0.223 |
| 128 | 0.125 | 0.148 | 0.366 | 0.411 |
| 256 | 0.243 | 0.269 | 0.713 | 0.765 |

### 32 ranks, 128 experts

| Tokens/GPU | Profile | Dispatch only | Dispatch + compute + combine |
|---:|---|---:|---:|
| 64 | regular full tax | 2.217 | 1.849 |
| 64 | staged-middle uniform | 1.408 | 1.274 |
| 64 | staged-middle weighted | 1.365 | 1.268 |
| 128 | regular full tax | 2.155 | 1.812 |
| 128 | staged-middle uniform | 1.328 | 1.222 |
| 128 | staged-middle weighted | 1.329 | 1.222 |
| 256 | regular full tax | 2.132 | 1.783 |
| 256 | staged-middle uniform | 1.276 | 1.185 |
| 256 | staged-middle weighted | **1.241** | **1.154** |

Absolute weighted times (milliseconds):

| Tokens/GPU | Switch dispatch | Expander dispatch | Switch full | Expander full |
|---:|---:|---:|---:|---:|
| 64 | 0.075 | 0.102 | 0.210 | 0.266 |
| 128 | 0.142 | 0.188 | 0.402 | 0.492 |
| 256 | 0.278 | 0.345 | 0.792 | 0.914 |

### 64 ranks, 256 experts

| Tokens/GPU | Profile | Dispatch only | Dispatch + compute + combine |
|---:|---|---:|---:|
| 64 | regular full tax | 2.686 | 2.205 |
| 64 | staged-middle uniform | 2.089 | 1.763 |
| 64 | staged-middle weighted | 2.089 | 1.760 |
| 128 | regular full tax | 2.709 | 2.211 |
| 128 | staged-middle uniform | 1.812 | 1.575 |
| 128 | staged-middle weighted | 1.799 | 1.569 |
| 256 | regular full tax | 2.686 | 2.193 |
| 256 | staged-middle uniform | 1.702 | 1.496 |
| 256 | staged-middle weighted | **1.698** | **1.488** |

Absolute weighted times (milliseconds):

| Tokens/GPU | Switch dispatch | Expander dispatch | Switch full | Expander full |
|---:|---:|---:|---:|---:|
| 64 | 0.078 | 0.162 | 0.215 | 0.378 |
| 128 | 0.151 | 0.271 | 0.420 | 0.658 |
| 256 | 0.295 | 0.500 | 0.823 | 1.225 |

## Spread verifier

`Wire/switch` is total physical expander dispatch bytes divided by logical
switch dispatch bytes. `Edge max/mean` is the busiest directed degree-8 link
divided by the mean directed-link load. Values are three-seed means.

| Ranks | Tokens/GPU | Profile | Wire/switch | Edge max/mean | Max edge MB |
|---:|---:|---|---:|---:|---:|
| 16 | 64 | regular full tax | 1.467 | 1.411 | 1.501 |
| 16 | 64 | staged-middle uniform | 1.002 | 1.388 | 1.008 |
| 16 | 64 | staged-middle weighted | 1.002 | 1.415 | 1.027 |
| 16 | 128 | regular full tax | 1.465 | 1.317 | 2.800 |
| 16 | 128 | staged-middle uniform | 1.002 | 1.321 | 1.921 |
| 16 | 128 | staged-middle weighted | 1.002 | 1.265 | 1.840 |
| 16 | 256 | regular full tax | 1.467 | 1.274 | 5.424 |
| 16 | 256 | staged-middle uniform | 1.002 | 1.171 | 3.402 |
| 16 | 256 | staged-middle weighted | 1.002 | 1.149 | 3.340 |
| 32 | 64 | regular full tax | 1.742 | 1.446 | 2.055 |
| 32 | 64 | staged-middle uniform | 1.103 | 1.423 | 1.281 |
| 32 | 64 | staged-middle weighted | 1.103 | 1.402 | 1.262 |
| 32 | 128 | regular full tax | 1.740 | 1.336 | 3.799 |
| 32 | 128 | staged-middle uniform | 1.102 | 1.298 | 2.337 |
| 32 | 128 | staged-middle weighted | 1.101 | 1.293 | 2.327 |
| 32 | 256 | regular full tax | 1.742 | 1.298 | 7.393 |
| 32 | 256 | staged-middle uniform | 1.103 | 1.225 | 4.415 |
| 32 | 256 | staged-middle weighted | 1.103 | 1.192 | 4.296 |
| 64 | 64 | regular full tax | 2.122 | 1.414 | 2.595 |
| 64 | 64 | staged-middle uniform | 1.386 | 1.662 | 1.993 |
| 64 | 64 | staged-middle weighted | 1.386 | 1.658 | 1.988 |
| 64 | 128 | regular full tax | 2.125 | 1.382 | 5.089 |
| 64 | 128 | staged-middle uniform | 1.388 | 1.405 | 3.379 |
| 64 | 128 | staged-middle weighted | 1.388 | 1.395 | 3.355 |
| 64 | 256 | regular full tax | 2.124 | 1.344 | 9.892 |
| 64 | 256 | staged-middle uniform | 1.388 | 1.298 | 6.241 |
| 64 | 256 | staged-middle weighted | 1.388 | 1.293 | 6.217 |

## Takeaway

- No corrected expander row beats the simulated switch.
- At 16 ranks, aggressive weighted routing is 29.9%, 18.5%, and 10.9% slower
  in dispatch at 64, 128, and 256 tokens/GPU. The full-path gaps are 18.8%,
  12.3%, and 7.3%.
- At 32 ranks, aggressive weighted routing remains 36.5%, 32.9%, and 24.1%
  slower in dispatch. The full-path gaps are 26.8%, 22.2%, and 15.4%.
- At 64 ranks, aggressive weighted routing remains 108.9%, 79.9%, and 69.8%
  slower in dispatch. The full-path gaps are 76.0%, 56.9%, and 48.8%.
- The aggressive mechanism removes almost all two-hop wire tax at 16 ranks
  (about 1.002x logical bytes), but only reduces it to about 1.103x at 32
  ranks. This structural residual is consistent with the weaker 32-rank result.
- Trained weights generally reduce edge spread at 128/256, but do not always
  improve small-load latency. At 16 ranks and 64 tokens, uniform remains
  slightly better.

These are optimistic network-simulator results. They exclude device routing,
relay kernels, metadata handling, synchronization, and streaming-reduction
software overhead, so a small simulated win is not yet evidence of a real
inference win.

## Reproduction and raw data

Run the full matrix with:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/inference/run_comparison_matrix.py

extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/inference/run_comparison_64.py
```

Generated data (ignored by git) is in `results_matrix/`:

- `astra_raw.csv`: all 216 switch/expander simulation rows.
- `astra_summary.csv`: paired three-seed wall times and ratios.
- `verifier_raw.csv`: per-seed byte and spread metrics.
- `verifier_summary.csv`: three-seed spread summaries.

The corresponding 64-rank files are under `results_64_matrix/` with the same
four filenames.
