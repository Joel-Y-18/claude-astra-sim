# Full-MoE Inference Reproducibility

This directory is the self-contained entry point for the finalized
switch-normalized full-MoE inference result on 16-, 32-, and 64-GPU degree-8
expanders. It produces 64/128/256-token panels, top-k 8/10/12, and exactly
three systems: Switch, BATON, and Min-Hop. It never trains routing weights.

The canonical figure is the compact vertical variant with signed fractional
values above BATON bars only. A clean vertical version and a wider horizontal
layout are generated from the same 81-row plotted snapshot.

[`experiment.json`](experiment.json) is the machine-readable contract for the
workload, source artifacts, traffic files, topology files, weight directories,
and output basenames. `verify.py` checks the rerun against that contract rather
than accepting whatever files happen to be present.

## Rebuild And Verify Saved Results

```bash
./oric/microbench/reproducibility2/inference/reproduce.sh saved
```

`saved` is the default, so invoking `reproduce.sh` without an argument is
equivalent.

This reads the frozen three-seed summaries and raw rows, regenerates the
plotted CSV and all SVG/PDF variants, and verifies every value against both the
source artifacts and frozen reference table. It never launches ASTRA-Sim,
generates Chakra traces, or trains weights.

Outputs are written under:

```text
oric/microbench/reproducibility2/inference/output/saved/figures/
```

The entire `output/` directory is ignored. Rebuilding cannot overwrite the
canonical artifacts or figures.

## Full Scientific Rerun

Start the Docker service used by ASTRA-Sim, then run:

```bash
./oric/microbench/reproducibility2/inference/reproduce.sh full
```

This runs only the full-MoE rows consumed by the graph: 16/32/64 GPUs, three
token counts, three top-k values, three policies, and three evaluation seeds.
The 243 ASTRA rows are checkpointed under `output/full/`. Repeating the command
resumes incomplete work. Existing uniform-trained weights are always passed
explicitly; neither driver has a weight-training stage in this workflow.

After an interrupted or completed rerun, rebuild and verify only its graph:

```bash
./oric/microbench/reproducibility2/inference/reproduce.sh plot
```

Check interpreters and all frozen inputs without running simulations:

```bash
./oric/microbench/reproducibility2/inference/reproduce.sh check
```

Print and validate the exact ASTRA driver commands without launching a
simulation:

```bash
./oric/microbench/reproducibility2/inference/reproduce.sh dry-run
```

## Validation Performed

The verifier fails on any of the following:

- wrong sizes, degree, expert count, token counts, top-k values, phase,
  packet size, evaluation seeds, categories, or weight directory;
- missing or malformed traffic and route files, including a route-table node
  count or degree mismatch;
- missing, ambiguous, distribution-aware, wrong-topology, wrong-top-k, or
  wrong-size weight tables;
- weight training that does not use uniform traffic, 1,000 tokens/GPU,
  base seed `0x0badf00d`, one Monte Carlo sample, three optimizer iterations
  per stage, at most one conditional continuation, and learning rate 0.05;
- overlap between evaluation seeds and weight-training substreams;
- missing or duplicate raw ASTRA rows, non-sized compute, non-14-KiB packets,
  or a ratio that is not paired with the matching Switch seed;
- a summary mean or population standard deviation that differs from raw rows;
- a plotted value that differs from its summary or frozen reference;
- missing figure labels, stale policy names, unexpected phase-breakdown
  labels, values on non-BATON bars, or missing SVG/PDF variants.

## Frozen Configuration

- GPU sizes: 16, 32, and 64; degree 8; four experts/GPU.
- Unique tokens/GPU before top-k: 64, 128, and 256.
- Top-k: 8, 10, and 12.
- Evaluation seeds: `0xdeadbeef`, `0xcafebabe`, and `0x12345678`.
- File-distribution traffic and 14-KiB ASTRA packets.
- Full MoE: dispatch, sized expert compute, and exact combine.
- Hidden size 7,168; intermediate size 2,048; BF16 values.
- BATON weights: canonical V5.5 uniform-trained MC1 x 1,000 tables,
  independent of the evaluation distribution, documented at
  `generalized_expander/versions/v5_5_weighted_source_local_balanced_lookahead/`
  `TRAINING_SAMPLE_CONVERGENCE.md`.
- Normalization: each policy divided by Switch for the same size, token count,
  top-k, and seed before averaging.

The traffic files are training-derived evaluation inputs. The 16-rank file
aggregates groups of four source rows from the recorded 64-expert matrix; the
32-rank and 256-expert files use the documented extrapolated matrices. Weight
training never reads these files.

## Canonical Inputs And Outputs

- Complete compact result set: [`results/mc1_t1000`](results/mc1_t1000)
- 16/32 saved summary: [`summary.csv`](results/mc1_t1000/16_32/summary.csv)
- 16/32 saved raw rows: [`raw_results.csv`](results/mc1_t1000/16_32/raw_results.csv)
- 64 saved summary: [`summary.csv`](results/mc1_t1000/64/summary.csv)
- 64 saved raw rows: [`raw_results.csv`](results/mc1_t1000/64/raw_results.csv)
- Result assembler: [`assemble_results.py`](assemble_results.py)
- 16/32 driver: [`run_inference_weighted_tree_16_32.py`](../../paper_evaluation/inference/run_inference_weighted_tree_16_32.py)
- 64 driver: [`run_inference_full_moe_64.py`](../../paper_evaluation/inference/run_inference_full_moe_64.py)
- Figure builder: [`plot_inference_full_moe_16_32_64.py`](../../paper_evaluation/inference/plot_inference_full_moe_16_32_64.py)
- Canonical figure: [`inference_full_moe_16_32_64`](../../paper_evaluation/inference/figures/inference_full_moe_16_32_64)
- BATON-value variant: `inference_full_moe_normalized_to_switch_by_tokens_vertical_with_baton_values.{svg,pdf}`
- Frozen experiment contract: [`experiment.json`](experiment.json)
- Semantic and numerical verifier: [`verify.py`](verify.py)
