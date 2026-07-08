# Aggressive relaying: round-robin versus trained weights

This validation names the reached-set policy **aggressive relaying**. Its
legacy implementation identifier remains `piggyback_staged_mid` for CLI and
artifact compatibility. A destination or intermediate reached while routing a
token becomes eligible to relay later destinations of that same token.

The experiment compares:

- `aggressive_relaying_rr`: cyclic round-robin among eligible relays;
- `aggressive_relaying_weighted`: the same reachability/order algorithm with
  scale-specific trained subset weights (`subset_lp_rr`).

Both profiles use 256 unique tokens/GPU, top-k 8, hidden size 7168, BF16,
uniform expert selection, four experts/GPU, exact token-tree dependencies, and
three held-out traffic seeds. Results are dispatch-only ASTRA-Sim timings at
100 GB/s total injection per GPU. The 16-node graph has 64 experts; the
32-node graph has 128 experts.

## ASTRA-Sim wall time

| Nodes | Selection | Switch (ms) | Expander (ms) | Expander/switch |
|---:|---|---:|---:|---:|
| 16 | round-robin | 0.242532 | 0.281082 | 1.158972 |
| 16 | trained weights | 0.242532 | **0.268858** | **1.108627** |
| 32 | round-robin | 0.277949 | 0.350606 | 1.261492 |
| 32 | trained weights | 0.277949 | **0.345092** | **1.241486** |

Weights reduce expander wall time by 4.35% at 16 nodes and 1.57% at 32 nodes.

## Physical-link spread

| Nodes | Selection | Wire/switch | Edge max/mean | Max edge (MB) | Node-egress max/mean |
|---:|---|---:|---:|---:|---:|
| 16 | round-robin | 1.001815 | 1.201909 | 3.493205 | 1.051500 |
| 16 | trained weights | 1.001815 | **1.149345** | **3.340288** | **1.038562** |
| 32 | round-robin | 1.102825 | 1.210224 | 4.362923 | 1.104354 |
| 32 | trained weights | 1.102803 | **1.191675** | **4.296021** | **1.090443** |

Training does not materially change total bytes. It reduces edge max/mean by
4.37% at 16 nodes and 1.53% at 32 nodes; the maximum-edge reductions closely
track the ASTRA wall-time improvements.

## Relay-candidate distribution

`Reached relay` means the token is already present at every candidate.
`Residual source path` bootstraps progress when no reached holder can deliver;
the weighted policy intentionally uses round-robin for this residual case.
Values are percentages of decisions of the indicated kind, aggregated across
the three seeds.

| Nodes | Decision kind | 1 relay | 2 relays | 3 relays | 4 relays | 5 relays | 6 relays |
|---:|---|---:|---:|---:|---:|---:|---:|
| 16 | reached relay | 8.09% | 35.87% | 41.70% | 13.03% | 1.29% | 0.03% |
| 16 | residual source path | 0% | 0% | 0% | 24.11% | 0% | 75.89% |
| 32 | reached relay | 71.89% | 27.39% | 0.71% | 0.004% | 0% | 0% |
| 32 | residual source path | 14.45% | 37.47% | 37.02% | 11.06% | 0% | 0% |

The weighted runtime had complete table coverage: 36,148/36,148 reached-relay
lookups at 16 nodes and 111,960/111,960 at 32 nodes, with zero fallback misses.
Only multiple-candidate decisions are steerable, however. That is 91.9% of
reached-relay decisions at 16 nodes but only 28.1% at 32 nodes, explaining why
the 32-node benefit is smaller.

## Reproduction

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/inference/run_comparison_matrix.py \
  --ep-sizes 16,32 \
  --tokens-per-rank 256 \
  --profiles aggressive_relaying_rr,aggressive_relaying_weighted \
  --phases dispatch \
  --seeds 0xdeadbeef,0xcafebabe,0x12345678 \
  --out-dir oric/microbench/inference/output_aggressive_validation \
  --results-dir oric/microbench/inference/results_aggressive_validation
```

Raw and summary CSVs are in `results_aggressive_validation/`.
