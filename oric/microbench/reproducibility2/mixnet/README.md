# Correlated-Zipf Full-MoE Figure Reproduction

This directory reproduces only the current 16-GPU skew figure: six
correlated/head-smoothed Zipf--Mandelbrot points plus the recorded DSv3 and
reduced Qwen3 markers. It produces the absolute and switch-relative full-MoE
wall-time figures in SVG and PDF. The directory retains the historical
`mixnet` name, but no MixNet hybrid-switch or link-bell experiment is part of
this reproduction.

The complete scientific definition and result table are in
[`CORRELATED_ZIPF_FULL_MOE_EVALUATION.md`](../../paper_evaluation/CORRELATED_ZIPF_FULL_MOE_EVALUATION.md).

## Rebuild From Saved Results

```bash
./oric/microbench/reproducibility2/mixnet/reproduce.sh saved
```

This never launches ASTRA, rebuilds both figures under
`reproducibility2/mixnet/output/saved/figures/`, and verifies the exact 40-row
matrix, provenance fields, and four SVG/PDF outputs.

## Full ASTRA Rerun

The full rerun uses the frozen sampled inputs and optimized graphs. It reuses
the canonical fixed-expander BATON table and retrains only the graph-specific
BATON tables with the V5.5 `MC=1`, `T=1000` policy before invoking ASTRA. It
does not repeat the analytical topology search.

The Qwen3 source matrix is friend-provided and is not copied into the
repository. Point `QWEN3_INPUT` at the original file; the wrapper rejects any
file whose SHA-256 is not
`f0f9e0ac1710bf2f78aec3cd6cc6d63336cb3440e074027576c6fb8a7c8406ec`.

```bash
QWEN3_INPUT=/path/to/traffic_matrix_ep128_8k_layer00.txt \
  ./oric/microbench/reproducibility2/mixnet/reproduce.sh full
```

The checkpointed rerun is written under
`reproducibility2/mixnet/output/full/`; it never modifies the saved paper
store. Repeating the command skips completed rows. The frozen reproduction
wrapper intentionally does not expose `--force`, because that could replace
saved topology or weight artifacts instead of merely rerunning ASTRA.

To rebuild and verify figures from an existing local rerun without launching
ASTRA:

```bash
./oric/microbench/reproducibility2/mixnet/reproduce.sh plot
```

To audit interpreters, frozen inputs, and the optional Qwen3 source file:

```bash
QWEN3_INPUT=/path/to/traffic_matrix_ep128_8k_layer00.txt \
  ./oric/microbench/reproducibility2/mixnet/reproduce.sh check
```

## Frozen Scope

- 16 GPUs, degree 8, 64 experts, four experts/GPU, top-k 8.
- 5,120 tokens/GPU, BF16, 1,000 KiB packets, 100 GB/s aggregate injection.
- Full MoE (`phase=both`): dispatch, sized expert FFN compute with intermediate
  size 2,048, and exact combine.
- Synthetic ASTRA seed: `0xdeadbeef`.
- Six calibrated synthetic alphas: `0.9701156616210938`,
  `1.4829254150390625`, `2.214202880859375`, `3.041839599609375`,
  `3.533111572265625`, and `4.21600341796875`.
- BATON weight training: uniform traffic, seed `0x0badf00d`, one
  1,000-token/GPU Monte Carlo workload per update, three updates, learning rate
  0.05, and at most one three-update refinement. The fixed expander reuses the
  canonical saved V5.5 table; every traffic-optimized graph gets its own table.
- Five policies: Switch, BATON, Min-Hop, Topology Optimized, and Topology
  Optimized, BATON.
- The DSv3 Switch/BATON/Min-Hop values remain the exact three-seed means from
  the existing full-MoE figure source. The other plotted rows are single-seed
  ASTRA measurements.

## Canonical Inputs And Outputs

- Calibration and x coordinates:
  [`summary.json`](../../paper_evaluation/artifacts/correlated_zipf_topology/16n/summary.json)
- Frozen workload/topology inputs:
  [`16n`](../../paper_evaluation/artifacts/correlated_zipf_topology/16n)
- Canonical fixed-expander BATON table:
  [`baton_v5_5_16d8_K8_uniform_mc1_T1000_seed0badf00d.json`](../../generalized_expander/weights/v5_5_mc1_t1000/selected/baton_v5_5_16d8_K8_uniform_mc1_T1000_seed0badf00d.json)
- Saved 40-row table:
  [`results.csv`](../../paper_evaluation/artifacts/correlated_zipf_topology/16n/full_moe_mc1_t1000/results.csv)
- Full-MoE driver:
  [`run_correlated_zipf_full_moe_evaluation.py`](../../paper_evaluation/run_correlated_zipf_full_moe_evaluation.py)
- Figure builder:
  [`plot_correlated_zipf_full_moe.py`](../../paper_evaluation/plot_correlated_zipf_full_moe.py)
- Generated paper figures:
  [`figures`](../../paper_evaluation/artifacts/correlated_zipf_topology/16n/full_moe_mc1_t1000/figures)

Generated Chakra `.et` payloads are deleted after successful ASTRA runs.
Compact distributions, traffic matrices, graphs, weights, metadata, and
result CSVs are retained.
