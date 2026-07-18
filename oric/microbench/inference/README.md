# Inference-shaped EP microbench

This directory answers a narrower question than the training-number runs: for
inference-sized token populations, does a degree-8 expander complete its EP
collective competitively with the equal-injection-bandwidth switch?

The primary three-seed result is the origin-faithful optimized **32-rank**
experiment and is recorded in [`RESULTS.md`](RESULTS.md). It preserves the
original 128 experts (4/rank), topology, routing modes, and weight artifacts.
Staged-middle weighted routing is within 1.0% at local batch 256 and has a
temporary simulated advantage from roughly batch 512 through 4,096, but it is
3.1% slower again at the original T=5,120 workload. This is a scheduling
window, not a permanent throughput crossover.

The newer matched 16/32-rank matrix, including dispatch-only, sized expert
compute, and a generalized reverse-tree combine, is in
[`COMPARISON_MATRIX_RESULTS.md`](COMPARISON_MATRIX_RESULTS.md). It uses the
original 4 experts/GPU at both scales and compares regular full-tax routing,
aggressive staged-middle routing without trained load balancing, and the same
aggressive routing with scale-specific trained weights at 64/128/256 unique
source tokens per GPU.

The historical MC16 16/32 source matrix is retained in
[`WEIGHTED_TREE_RERUN_RESULTS.md`](WEIGHTED_TREE_RERUN_RESULTS.md). The current
16/32/64 result instead uses the canonical V5.5 uniform-trained MC1 x 1,000
weights at top-k 8/10/12 and 64/128/256 unique tokens/GPU. Its canonical
combined record is
[`RESULTS_INFERENCE_FULL_MOE_16_32_64.md`](../paper_evaluation/inference/RESULTS_INFERENCE_FULL_MOE_16_32_64.md).
The complete compact data is under
`reproducibility2/inference/results/mc1_t1000/`. No inference distribution or
batch is used to retrain weights.

The degree-64 HGX supernode study is in
[`LARGE_SCALE_INFERENCE_RESULTS.md`](LARGE_SCALE_INFERENCE_RESULTS.md). It
scales from 128 to 2,048 eight-GPU supernodes and evaluates 512/1,024/2,048
unique tokens per supernode with the optimized graph family. This is an
external-byte Monte Carlo study rather than an ASTRA-Sim timing run.

The focused validation of trained load-balancing weights for the reached-set
policy is in
[`AGGRESSIVE_RELAYING_WEIGHT_VALIDATION.md`](AGGRESSIVE_RELAYING_WEIGHT_VALIDATION.md).
This policy is now called **aggressive relaying** in user-facing experiments;
`piggyback_staged_mid` remains its compatibility identifier in the generator.

That report now also includes the matching 64-rank, 256-expert generalized
diameter-3 experiment. Reproduce its exact-path matrix with
`run_comparison_64.py`; generated traces and CSVs live in `output_64_matrix/`
and `results_64_matrix/`.

`sweep_32.py` reproduces the original 32-rank dispatch policies while sweeping
only inference batch. `sweep_16.py` is a separate 256-expert sensitivity run;
it does not reproduce the original 64-expert 16-rank setup.
`sweep.py` retains the 64-node generalized dispatch/tree-combine experiment.

## Workload model

`batch size` means **local active sequences per EP source rank**, consistent
with the existing generator's `tokens-per-rank` convention. Consequently:

| Regime | Tokens entering the MoE layer per source rank | Default sweep |
|---|---:|---|
| Decode | local batch size | 1, 2, 4, 8, 16, 32, 64, 128 |
| Prefill | local batch size x prompt length | batch 1, 2, 4, 8 x prompt 128, 512, 2048 |

The whole EP group carries `EP size x tokens-per-rank` source tokens: 32x for
the primary sweep. This is deliberately
not called a global serving batch: the current trace generator gives every
source rank the same number of tokens and cannot represent a partially occupied
EP group. For a serving stack, convert its placement into local active
sequences/rank before interpreting a row.

Within this EP-only model, decode and prefill labels with the same
`tokens-per-rank` produce the same trace: there is no attention, KV cache, or
token-by-token scheduler here. The separate regimes make the serving
assumption and token-count conversion explicit; they are not different EP
algorithms.

Inference differs from the old training defaults in more than batch size:

- No run includes backward, optimizer, gradients, or DP all-reduce. The
  origin-faithful 32-rank sweep is dispatch-only; the separate 16/64 drivers
  can also emit dispatch, expert FFN, and combine.
- There is no training capacity-factor inflation. Decode contributes one real
  token per active sequence; prefill contributes the actual prompt tokens.
- The 32-rank run retains the original uniform routing distribution. The
  checked-in traffic matrix is training-derived and is not presented as
  measured inference routing.
- The 32-rank run contains no expert compute. In the separate full-forward
  drivers, `experts-compute=none` isolates communication and `sized` adds the
  ideal 800-TFLOP/s roofline model.
- Top-k, hidden width, precision, and expert width are model properties, not
  training/inference properties, so the DeepSeek-like defaults remain top-k 8,
  hidden 7168, BF16, intermediate 2048.

## Primary origin-faithful 32-rank sweep

This runs the five original 32-rank dispatch policies over local decode batch
sizes. Runs are resumable; existing traces and valid logs are reused.

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/inference/sweep_32.py \
  --batch-sizes 1,2,4,8,16,32,64,128,256,512,1024 \
  --seeds 0xdeadbeef,0xcafebabe,0x12345678
```

Generate traces without Docker:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/inference/sweep_32.py --generate-only
```

The fixed configuration is 32 ranks, 128 experts, 4 experts/rank, top-k 8,
hidden 7168, BF16, uniform traffic, and the optimized diameter-2 topology. The
default profiles are:

- `oneshot_rr`
- `staged_rr`
- `staged_weighted`
- `staged_mid_rr`
- `staged_mid_weighted`

The 32-rank sweep is intentionally dispatch-only, matching the original
experiment. The legacy combine emitter cannot reverse staged trees, so the
result is not presented as complete forward-layer latency.

Generated outputs are written to `output_32/` and `results_32/`.

The driver writes:

- `results_32/raw_results.csv`: one 32-rank variant and seed per row.
- `results_32/summary.csv`: paired seed means, expander/switch latency ratio,
  wire-byte ratio, and a mechanical `within 5%` indicator.
- `output_32/`: generated 32-rank traces and ASTRA-sim logs.

## Matched 16/32 inference matrix

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/inference/run_comparison_matrix.py
```

This is the preferred driver for comparing 64, 128, and 256 unique source
tokens/GPU. It fixes 4 experts/GPU (64 total at 16 ranks; 128 total at 32),
uses each scale's optimized degree-8 graph and trained weights, runs three
seeds, and emits both dispatch-only and dispatch + idealized sized expert
compute + combine results. Its staged combine reverses the actual dispatch
tree, so it supports chained aggressive relay dependencies rather than the
legacy two-level-only reduction.

Generated traces and CSVs are written to `output_matrix/` and
`results_matrix/`; both are ignored by git.

## Separate 16-rank sensitivity sweep

The existing 16-rank driver currently models 256 experts, not the original 64:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/inference/sweep_16.py \
  --seeds 0xdeadbeef,0xcafebabe,0x12345678
```

Do not compare that run directly with the original 64-expert 16-rank results.

These generated directories are ignored by git.

## 64-rank generalized follow-up

The original generalized sweep remains available for decode and prefill:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/inference/sweep.py --regimes decode,prefill
```

## Useful sensitivity sweeps

Training-derived traffic distribution versus neutral uniform routing:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/inference/sweep.py \
  --distributions uniform,file \
  --seeds 0xdeadbeef,0xcafebabe,0x12345678
```

The established full-forward winner at top-k 8 is
`interleaved_rr`. Compare it with byte-saving look-ahead explicitly rather than
assuming fewer bytes means lower inference latency:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/inference/sweep.py \
  --policies interleaved_rr,lookahead_new_onehop
```

## What the result can and cannot establish

This is a fair link-budget comparison inside the simulator: switch injection is
100 GB/s per node; the expander has eight 12.5 GB/s edges per node; both use
500 ns link latency. A ratio at or below 1.05 says the simulated EP layer is
within 5% under those assumptions.

It is still an **optimistic lower bound for the expander**. ASTRA-sim does not
include device-side route planning, metadata decode, relay kernel launch and
signaling, or packet-level streaming-reduction costs. Those fixed costs matter
most at small decode batches and belong in `../relay_overhead/`. Conversely,
this microbench does not include attention, KV-cache reads, sampling, or other
non-MoE inference work; adding them would dilute an EP-layer difference in
end-to-end token latency.

Any `sized` compute rows from the separate full-forward drivers are idealized.
Small inference expert batches do not generally reach the configured
800-TFLOP/s roofline. Use `none` to judge the network mechanism, and treat
`sized` only as a common compute-denominator sensitivity—not a faithful
time-to-first-token or inter-token-latency model.
