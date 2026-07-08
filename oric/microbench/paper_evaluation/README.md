# Paper Evaluation: Reproducible 64-GPU Case

This directory is the canonical reproduction harness for the paper's
64-GPU, degree-8 expander boundary experiment. It runs the same sampled token
workload through a fast analytical backend and exact ASTRA-sim traces.

## Fixed Paper Configuration

- 64 GPUs in one expert-parallel group
- Optimized degree-8, diameter-3 expander
- 256 experts
- 5,120 unique tokens per GPU
- 327,680 unique tokens per seed
- Hidden size 7,168, bf16 (14,336 bytes per token transmission)
- File-distribution traffic from
  `extern/MLSynth/distribution_files/traffic_matrix_256experts_per_iteration.json`
- EP ranks 0-63 use source rows 0-63 of that 256-row file. Expert columns
  are permuted once per seed, identically for every compared category.
- Top-k: 8, 10, 12, 16, 20
- Seeds: `0xdeadbeef`, `0xcafebabe`, `0x12345678`
- Dispatch only
- 1,000 KiB EP packets for both switch and expander ASTRA runs
- ASTRA-sim Analytical Congestion Aware backend
- Switch: 100 GB/s per node
- Expander: eight explicit 12.5 GB/s edges per node

The script refuses to silently fall back to uniform traffic if the file
distribution cannot be loaded.

## Compared Categories

| Category | Exact definition |
|---|---|
| `switch` | Flat source-to-destination dispatch on the shared switch. |
| `expander_no_opt` | Every destination independently follows a shortest physical path. No cross-destination token reuse. |
| `expander_bw_tax_only` | Aggressive token-tree reuse with total remaining-hop-reduction lookahead. Equal choices use deterministic round-robin; no physical-edge load counters are consulted. |
| `expander_tree_load_balancer` | The same distance-reduction lookahead plus source-private physical-edge counters used to choose among equivalent paths. No live state is shared between GPUs. |

Using the same lookahead in the final two categories isolates the incremental
effect of source-local physical-link balancing.

## Commands

The shell wrapper always uses the MLSynth virtual environment required by the
Chakra protobuf imports.

Fast analytical evaluation only:

```bash
./oric/microbench/paper_evaluation/run_64_case.sh --mode fast
```

Exact ASTRA-sim evaluation only:

```bash
./oric/microbench/paper_evaluation/run_64_case.sh --mode astra
```

Run both backends:

```bash
./oric/microbench/paper_evaluation/run_64_case.sh --mode all
```

Print every trace-generation and ASTRA command without running Docker or
deleting an existing trace:

```bash
./oric/microbench/paper_evaluation/run_64_case.sh --mode astra --dry-run
```

For a small smoke test:

```bash
./oric/microbench/paper_evaluation/run_64_case.sh \
  --mode fast --top-k 8 --seeds 0xdeadbeef \
  --tokens-per-rank 8 \
  --output-dir /tmp/paper64-smoke
```

## Checkpointing And Disk Use

Results are checkpointed after every `(backend, seed, top-k, category)`.
Re-running the same command skips completed entries. `--force` starts a new
result store in the selected output directory.

Exact token traces are large. By default, after a successful ASTRA result the
script removes only the generated `switch/` or `expander/` trace payload for
that case, while retaining its compact `meta.json`, log, and consolidated
results. Pass `--keep-traces` to retain all Chakra files.

The default output directory is:

```text
oric/microbench/paper_evaluation/output/64gpu_file_training/
```

It is excluded from Git.

## Outputs

- `results.json`: complete configuration and per-seed raw results
- `results.csv`: the same raw results in tabular form
- `summary.csv`: mean and population standard deviation across completed seeds
- `traces/<case>/meta.json`: compact generator metadata for ASTRA cases
- `traces/<case>/log/`: ASTRA logs retained after trace cleanup

Fast rows contain physical bytes, bandwidth tax, maximum-link load/spread,
sender spread, and tree depth where applicable. ASTRA rows contain maximum
64-rank wall time, normalized time versus switch (`1.0` is parity), fractional
slowdown, and slowdown percentage. Every comparison uses the matching switch
with the same top-k and seed.

## Runtime Expectations

The fast backend still enumerates all sampled tokens and may take tens of
minutes for the full 3-seed sweep. Exact ASTRA traces contain millions of
communication/dependency events and can take hours for the complete matrix.
The harness runs cases sequentially to bound memory and disk use.

## Versioned Policy Documentation

The final policy, limitations, validated uniform-training results, and file
map are documented as
[`V5.4 Source-Local Balanced Lookahead`](../generalized_expander/versions/v5_4_source_local_balanced_lookahead/README.md).
