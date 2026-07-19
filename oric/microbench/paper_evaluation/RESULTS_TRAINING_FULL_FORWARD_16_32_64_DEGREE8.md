# Training Full-Forward Results: 16/32/64-GPU Degree-8 Expanders

This study adds dispatch + sized expert compute + exact reverse-tree combine
results without replacing the canonical dispatch-only frontier. The existing
dispatch-only data remains in `artifacts/16_32_frontier/frontier.csv` and
`artifacts/64_degree_comparison/comparison.csv`; the new full-forward data is
in `artifacts/training_full_forward_16_32_64_degree8/`.

## Configuration

- 5,120 unique source tokens/GPU before top-k multiplication.
- Top-k 8, 10, and 12.
- Degree-8 expanders; 4 experts/GPU.
- Held-out file traffic at runtime.
- The displayed frozen values used uniform-trained MC16 link-cost tables; no
  training was performed during that historical run. Every new rerun uses the
  shared V5.5 uniform MC1 x 1,000 tables.
- Hidden size 7,168, BF16, intermediate size 2,048.
- ASTRA `phase=both`: dispatch, sized per-GPU expert compute, and combine.
- 1,000 KiB packet setting.
- Four categories: switch, no optimization, relaying only, and fully optimized.
- 16/32 use three seeds for all categories. At 64 GPUs, switch uses three
  seeds and expander modes use the established single seed `0xdeadbeef`.
- The 64-GPU no-optimization k=10 and k=12 cells use isolated 2,000-token/GPU
  ASTRA runs multiplied by 2.5, because the exact 5,120-token k=10 graph
  exceeded the Docker VM's 31.3 GiB memory limit.

The figure and tables below use a single normalization rule at every size:
the displayed category wall-time aggregate is divided by the displayed
Switch wall-time aggregate for the same top-k. This deliberately recomputes
ratios from the wall times and does not trust a stale pre-aggregated ratio
column. For 16/32 GPUs both aggregates are three-seed means. At 64 GPUs the
Switch aggregate is the three-seed mean and each expander aggregate is the
recorded `0xdeadbeef` result.

## 16 GPUs

| k | Switch (ms) | No Opt (ms / ratio) | Relaying Only (ms / ratio) | Fully Optimized (ms / ratio) |
|---:|---:|---:|---:|---:|
| 8 | 15.124661 | 21.724490 / 1.436× | 16.302382 / 1.078× | **15.215974 / 1.006×** |
| 10 | 18.310080 | 26.042624 / 1.422× | 19.524176 / 1.066× | **18.338448 / 1.002×** |
| 12 | 21.066256 | 29.997618 / 1.424× | 22.382066 / 1.062× | **21.174182 / 1.005×** |

## 32 GPUs

| k | Switch (ms) | No Opt (ms / ratio) | Relaying Only (ms / ratio) | Fully Optimized (ms / ratio) |
|---:|---:|---:|---:|---:|
| 8 | 17.226402 | 29.073885 / 1.688× | 19.225758 / 1.116× | **17.745890 / 1.030×** |
| 10 | 21.068785 | 35.621265 / 1.691× | 23.193490 / 1.101× | **21.285067 / 1.010×** |
| 12 | 24.765125 | 41.730398 / 1.685× | 27.118510 / 1.095× | **24.910550 / 1.006×** |

## 64 GPUs, Degree 8

| k | Switch (ms) | No Opt (ms / ratio) | Relaying Only (ms / ratio) | Fully Optimized (ms / ratio) |
|---:|---:|---:|---:|---:|
| 8 | 18.458215 | 37.122029 / 2.011× | 24.032305 / 1.302× | **21.246675 / 1.151×** |
| 10 | 22.797419 | 44.575315* / 1.955× | 28.737471 / 1.261× | **25.246280 / 1.107×** |
| 12 | 27.129472 | 53.284688* / 1.964× | 33.223715 / 1.225× | **29.116475 / 1.073×** |

\* Extrapolated by the requested factor of 2.5 from measured 2,000-token/GPU
ASTRA wall times: 17.830126 ms at k=10 and 21.313875 ms at k=12. The isolated
runs took 493 and 613 process seconds, respectively. The exact 5,120-token
k=10 simulation previously exited with code 137; exact k=12 was not attempted
at 5,120 tokens because its event graph is larger. The k=8 value is an exact
5,120-token/GPU measurement.

## Interpretation

The current fully optimized method remains close to switch for 16 and 32 GPUs
after compute and combine are included: within 0.2–0.6% at 16 GPUs and
0.6–3.0% at 32 GPUs. The 64-GPU degree-8 gap improves from 15.1% at k=8 to
7.3% at k=12. Relaying-only is consistently worse than the load-balanced
method, and no optimization is substantially worse where it is simulatable.
The two starred no-optimization cells are extrapolations rather than exact
5,120-token simulations.

At 64 GPUs and k=8, BATON has **15.1%** overhead and Min-Hop is **101.1%**
slower. Both values divide by the 18.458215-ms Switch mean stored in this
table.

## Canonical Figures

This artifact feeds three final training figures:

- `full_moe_switch_normalized_breakdown_without_bar_values`: the 27-bar main
  result with Switch, BATON, and Min-Hop. Despite the historical filename,
  only BATON bars carry fractional overhead labels.
- `full_moe_k8_policy_overhead_vs_switch`: top-k-8 isolation of Min-Hop,
  Bandwidth Tax, and BATON overhead.
- `full_moe_size_64_degree_impact_combined_spread_bw_aspect`: the 64-GPU
  degree-8/degree-16 comparison. The degree-16 full-MoE line is constructed
  from measured dispatch, exact reverse combine, and the matching measured
  compute component; it is not a separate degree-16 full-MoE ASTRA run.

The frozen configuration and normalization rules for all three are in
[`CANONICAL_TRAINING_FIGURES.md`](CANONICAL_TRAINING_FIGURES.md).

## Reproduction

The canonical new-weight entrypoint is the thin gate:

```bash
./oric/microbench/reproducibility2/training/reproduce.sh full 2
```

It verifies and supplies
`generalized_expander/weights/v5_5_mc1_t1000/selected/`. A direct equivalent is:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/paper_evaluation/run_training_full_forward_16_32_64_degree8.py \
  --jobs 2
```

The direct driver has the same shared MC1 x 1,000 default. The new-weight
validation changed aggregate BATON wall time by at most 0.145%; the qualitative
and plotted conclusions are unchanged. The frozen table above remains an
immutable record of the already-produced figure rather than an approved weight
source for future experiments.

The driver writes only to
`paper_evaluation/output/training_full_forward_16_32_64_degree8/`; it does not
modify dispatch-only outputs. Compact tracked artifacts contain:

- `configuration.json`
- `raw_results.csv`
- `summary.csv`
- `driver_timings.csv`

The generator validates combine as the exact transpose of dispatch before
writing every trace. All retained metadata uses `phase=both`, sized compute,
and exact independent-path or exact token-tree dependencies. For the two
memory-limited no-optimization cells, the driver reproduces the 2,000-token
ASTRA sources and applies the documented 2.5 factor while collecting results.
