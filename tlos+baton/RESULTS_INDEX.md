# Results provenance index

This is the entry point for every results-related task in this repository.
Do not copy a number into a paper or figure until its result set is identified
below.

## TLOS2 — current resubmission

The only authoritative human-readable TLOS2 result table is
[`tlos2/RESULTS.md`](tlos2/RESULTS.md). Its machine-readable inputs are:

- [`tlos2/results.csv`](tlos2/results.csv): corrected-B1024 Qwen2, Qwen3.6,
  and DeepSeek-V3 comparison; 36 rows verified against raw 64-rank logs. Its
  27 empirical wait profiles are additionally verified against all 270
  referenced 16-rank microbenchmark logs.
- [`tlos2/e2e_five_seed_summary.csv`](tlos2/e2e_five_seed_summary.csv): the
  current five-realization Qwen2-57B-A14B (S=8192),
  Qwen3-Coder-480B-A35B (S=8192), and DeepSeek-V3 (S=4096) comparison used
  for Figure 9 means and min/max whiskers. The older Qwen2/Qwen3.6 rows in
  `results.csv` are retained as superseded provenance. Reproduce and verify
  it with `bash tlos+baton/tlos2/reproduce_e2e_five_seed.sh all`. Qwen3-Coder
  uses the same measured 64-expert demand profile as Qwen2, repeated and
  truncated to its 160-expert namespace; it is not a uniform proxy.
- [`tlos2/llama4_results.csv`](tlos2/llama4_results.csv): three supplied
  max-over-ranks Llama4 iteration times.
- [`tlos2/full_packet_validation.csv`](tlos2/full_packet_validation.csv):
  corrected DeepSeek 800-Gb/s validation. The exact full-packet value is
  intentionally blank until the B1024 rerun is supplied.
- [`tlos2/experiment2/results.csv`](tlos2/experiment2/results.csv): 32-GPU,
  top-k-8 DeepSeek-style full-MoE microbenchmark at 800 Gb/s. Switch, Min-Hop,
  and BATON are explicit imports from the canonical BATON-paper artifact;
  Splittable BATON and the physical 2x4x4 torus are new TLOS2 simulations.
- `tlos2/experiment3/`: corrected DeepSeek resilience implementation using a
  normal 18-node expander obtained by minimally augmenting the proven 16-node
  graph. [`tlos2/experiment3/healthy_results.csv`](tlos2/experiment3/healthy_results.csv)
  contains the completed three-seed healthy comparison; the 18-node mean is
  within 0.74% of the 16-node baseline. The bounded one-seed active-fault
  probes are recorded separately in
  [`tlos2/experiment3/fault_sanity_results.csv`](tlos2/experiment3/fault_sanity_results.csv):
  `{0}` completes in 16.587971 ms and `{0,1}` in 18.709307 ms. These are
  implementation sanity checks, not worst-case or aggregate fault results;
  the exhaustive fault grid remains pending.
  The former 519-row splittable-topology sweep is retained only as
  `superseded_splittable_results.csv` and must not be used as a TLOS2 result.
  The six healthy simulator logs and metadata sidecars are committed beneath
  `logs/augmented_base_v3/full/`; the compact-vs-exact trace check has both
  hashed source logs recorded in `dependency_aggregation_validation.csv`.
- [`results/hardware_emulation_results.csv`](results/hardware_emulation_results.csv):
  TLOS2 physical-emulation input supplied separately by the user.

`results/figure1_iteration_time_manifest.csv` and `figures/figure1/` are
generated derivatives, not independent sources. Regenerate them with
`bash tlos+baton/tlos2/reproduce.sh figures`.

The remote-run checklist for the blank DeepSeek exact point is
`tlos2/DEEPSEEK_EXACT_AGENT_PROMPT.md`.

## TLOS1 — historical reference only

The original TLOS paper and its old experiments live in `tlos-paper/`,
`thesis/`, `april_scripts/qwen_results.md`,
`docs/moe_topology_simulation_results.md`, and
`results/tlos_legacy_iteration_times.csv`. These values may be imported as
explicit TLOS1 baselines, but they must never replace a TLOS2 row silently.

## BATON paper — separate evaluation

The standalone BATON microbenchmark paper lives under
`oric/microbench/generalized_expander/paper/` and its canonical evaluation
artifacts live under `oric/microbench/paper_evaluation/`. These are BATON-paper
results, not TLOS1 or TLOS2 training-iteration results. TLOS2 may reuse the
BATON method and plotting style without treating those measurements as TLOS2.

## Rule for future updates

Update the relevant TLOS2 CSV first, update `tlos2/RESULTS.md`, run
`bash tlos+baton/tlos2/reproduce.sh validate`, and then regenerate figures.
Working notes and old logs are provenance only.
