# TLOS resubmission — results and figure plan

> **Planning document only.** Current numbers live exclusively in
> [`tlos2/RESULTS.md`](tlos2/RESULTS.md) and its CSVs. See
> [`RESULTS_INDEX.md`](RESULTS_INDEX.md) before using historical TLOS1 or
> standalone BATON-paper data.

This document is the single checklist for the resubmission figures. It keeps
historical TLOS results, new BATON results, and externally supplied validation
results distinct while preserving their workload and abstraction metadata.

## Source material available locally

- The old TLOS thesis/paper source is present in `thesis/main/`.  Its TLOS
  evaluation is `thesis/main/06-evaluation.tex`; the rendered legacy figures
  are in `thesis/graphics/tlos/`.
- The original Qwen2 full-simulation tables are recorded in
  `april_scripts/qwen_results.md`; the earlier broad Qwen topology study is
  `docs/moe_topology_simulation_results.md`.
- The model configurations and run handoffs are local under
  `tlos+baton/mlsynth/configs/` and `oric/handoffs/`.
- BATON plotting style is defined by
  `oric/microbench/generalized_expander/paper/figures/plot_acm_baton_comparisons.py`.
  New figures will reuse its Arial/Helvetica/DejaVu Sans stack, 9 pt base
  type, 8 pt tick/legend type, 0.8 pt axes, 0.22-alpha grid, editable SVG
  text, and Type-42 PDF fonts.  As requested, PDF exports have no title.

The old TLOS figure PDFs are useful provenance but are not the numerical data
source.  We will recover/verify values from logs, result tables, or a
versioned CSV before plotting; no values will be digitized from a figure.

## Common plotting contract

- **Bandwidth labels:** 800, 1600, and 3200 Gb/s, corresponding exactly to
  the existing 100, 200, and 400 GB/s result directories.  Source data keeps
  its native GB/s field so this conversion is explicit and reversible.
- **Metric:** maximum rank iteration wall time, in seconds.  A row must state
  whether it is packet-level E2E or an E2E run with an empirical EP wait.
- **Styling:** Switch is white with a black outline; Torus is green
  (`#029E73`); TLOS + Min Hop is orange (`#DE8F05`); and TLOS + BATON is
  blue (`#0173B2`). No hatching is used because each bar already has a unique
  system/color mapping.
- **Reconfiguration:** report it as metadata, not an implicit assumption.
  The current comparison convention is Switch with no reconfiguration and
  direct-connect variants with the existing 8 ms policy, unless the original
  TLOS model run demonstrably used another setting.
- **Unavailable is not zero:** a topology that is not meaningful for a model
  is omitted and annotated in the caption/data sheet; it is never represented
  as a zero-height bar.

## Figure 1 — end-to-end training iteration time

### Requested figure

Three bandwidth panels (800/1600/3200 Gb/s), each with grouped model bars:

1. Llama3-8B
2. Llama3-70B
3. Mixtral-8x7B
4. Mixtral-8x22B
5. Qwen2-57B-A14B
6. Qwen3.6-35B-A3B
7. DeepSeek-V3
8. Llama4 Maverick

The intended topology columns are **Switch**, **TLOS 3D ring (8 ms)**,
**3D torus**, **min-hop expander**, and **BATON**, where applicable. Llama4
has supplied BATON points at all three bandwidths. Llama3 and Mixtral
intentionally have no BATON bar: Llama3 has no MoE EP traffic, and the
evaluated Mixtral EP=8 topology is fully connected, so there is no
relay/load-balancing choice for BATON.

DeepSeek-V3 receives a separate 800-Gb/s validation figure. Its corrected
B1024 Switch/BATON wait baselines are complete, but the matching exact full
packet value is blank pending the corrected B1024 run.

### Audited material already available

| Model | Switch / min-hop/TLOS data | BATON wait data | Status for Figure 1 |
|---|---|---|---|
| Llama3-8B | Complete Switch, 3D-ring, and 3D-torus saved logs at all three BWs | Not applicable | Recovered into `results/tlos_legacy_iteration_times.csv`; graph uses Switch, the TLOS 3D ring (uniform 8-ms reconfiguration), and 3D torus. |
| Llama3-70B | Complete Switch, 3D-ring, and 3D-torus saved logs at all three BWs | Not applicable | Recovered into `results/tlos_legacy_iteration_times.csv`; graph uses Switch, the TLOS 3D ring (uniform 8-ms reconfiguration), and 3D torus. |
| Mixtral-8x7B | Switch, 3D-torus, and EP=8 full-mesh-expander table at all three BWs | Not applicable by design | Recovered into `results/tlos_legacy_iteration_times.csv`. |
| Mixtral-8x22B | Switch, 3D-torus, and EP=8 full-mesh-expander table at all three BWs | Not applicable by design | Recovered into `results/tlos_legacy_iteration_times.csv`; model is a documented simulation approximation. |
| Qwen2-57B | Complete matched Switch, physical Torus, and TLOS + Min Hop values at all three BWs | Complete corrected-B1024 BATON wait E2E | Ready; use `tlos2/results.csv`, not values copied into this plan. |
| Qwen3.6-35B-A3B | Complete Switch/Min-Hop/Torus values at all three BWs | Complete corrected-B1024 BATON wait E2E | Ready; use `tlos2/results.csv`. |
| DeepSeek-V3 | Corrected B1024 Switch/torus/min-hop values are complete at all three BWs | Corrected B1024 BATON wait E2E is complete at all three BWs | Main comparison ready; exact 800-Gb/s full-packet value remains blank. See `tlos2/RESULTS.md`. |
| Llama4 Maverick | Supplied max-over-ranks iteration times at all three BWs | BATON wait E2E only | Recorded in `tlos2/llama4_results.csv`; 1024 ranks and 8-ms reconfiguration. |

For Qwen3.6 the traffic is deliberately the shared 256-expert DeepSeek-V3
file distribution.  That fact will be printed in the result manifest and
caption/appendix notes rather than described as a Qwen3.6 router trace.

### Figure-1 audit rules

1. Keep a checked-in CSV/JSON manifest with one row per
   `(model, bandwidth_gbps, topology)` and the fields below. The canonical
   B1024 Qwen2/Qwen3.6/DeepSeek table is also recorded in
   `tlos2/results.csv` and checked against all 36 raw logs.
2. The original Llama3 and Mixtral rows are now in
   `results/tlos_legacy_iteration_times.csv`.  Do a one-pass source audit
   while constructing the final combined manifest; the legacy PDFs are no
   longer needed as a numerical source.
3. Use Qwen2 `b=1024, S=4096`, which matches Qwen3.6 and the prior BATON
   comparison family.  Its BATON wait-E2E maxima are already recovered from
   logs at 800/1600/3200 Gb/s; retain the abstraction label in the final
   manifest.
4. Leave the DeepSeek exact field blank until the B1024/S4080/C48 run reports
   64 rank wall times. The excluded B256 result is not a TLOS2 value.
5. Review all rows for equal bandwidth accounting (per-NIC total bandwidth,
   not per-link bandwidth) and for the stated reconfiguration policy.

### Required manifest schema

```text
model,model_family,gpu_count,global_batch,sequence_length,parallelism,
ep_size,top_k,traffic_distribution,bandwidth_gbps,topology,routing_policy,
reconfiguration_ns,ep_packet_kib,abstraction,iteration_max_ms,source_path,
command_or_commit,notes
```

`abstraction` is mandatory and must be one of `packet_e2e`, `wait_e2e`, or
`microbenchmark`.  A plotting script will reject mixed abstractions within a
bar group unless the row is explicitly marked as the DeepSeek exact-run
callout.

### Figure-1 revision set delivered

The audited Figure-1 manifest is
`results/figure1_iteration_time_manifest.csv`; the generator is
`tools/build_figure1_revision.py`; and four title-free PDF / editable SVG
figure pairs are in `figures/figure1/`. The set follows the old TLOS
small-multiple layout and BATON-paper palette, while the manifest and figure
README state the abstraction used for every bar.

The remaining intentionally absent cells are documented in
`figures/figure1/README.md`: Mixtral has no BATON result. Qwen2, Qwen3.6,
DeepSeek-V3, and the three supplied Llama4 points have complete
Switch, Torus, TLOS + Min Hop, and TLOS + BATON values at all three bandwidths.

## Figure 2 — DeepSeek-V3 isolated EP microbenchmark

### Requested figure

Compare **3D torus**, **Switch**, **min-hop expander**, **BATON**, and
**splittable BATON** on the same DeepSeek-style microbenchmark at 800 Gb/s.
The metric is maximum full-MoE completion time across the 32-rank EP group:
dispatch, sized expert compute, and exact reverse combine. All variants use
the same three traffic/routing seeds and report mean, range, and sample spread.

### Existing components

- Canonical 32-rank reference: EP=32, 128 experts, top-k=8, 5,120 unique
  tokens/GPU, hidden size 7,168, intermediate size 2,048, BF16, and 1,000-KiB
  packets.
- Switch, Min-Hop, and BATON are audited imports from the canonical BATON
  full-MoE artifact.
- Splittable BATON uses the connected 32-node, degree-8 seed-315 topology and
  topology-specific uniform-trained weights.
- Torus uses direct traffic on a physical 2x4x4 torus at 34 GB/s per
  dimension, with no reconfiguration.

### Needed work

Complete. All five variants have three audited 800-Gb/s seed rows in
`tlos2/experiment2/results.csv`. The dedicated runners preserve the physical
torus and splittable-expander topology choices instead of emulating either as
a generic fully connected network.

## Figure 3 — DeepSeek-V3 resilience

### Requested matrix

Evaluate the 16-node expander and an 18-node resilient expander at 0, 1, and
2 failed nodes.  In every 18-node case, **exactly 16 GPUs host experts and
compute**, while the network relay substrate has 16, 17, or 18 usable nodes:

| Scenario | Active compute/expert ranks | Usable forwarding ranks | Failed ranks |
|---|---:|---:|---:|
| 16-node baseline | 16 | 16 | 0 |
| 18-node healthy | 16 | 18 | 0 |
| 18-node, one failure | 16 | 17 | 1 |
| 18-node, two failures | 16 | 16 | 2 |

The corrected design uses a normal, non-splittable degree-8 expander obtained
by removing one perfect matching from the proven 16-node graph and replacing
each removed edge by a two-hop path through forwarding-only rank 16 or 17.
Healthy routing reuses the exact trained 16-node BATON decisions; only a used
removed edge is expanded through its idle node. Dependency-preserving
1,000-KiB packet aggregation permits streaming through the relay.

The completed three-seed healthy comparison passes: 14.794790 ms for 18 nodes
versus 14.686226 ms for 16 nodes (+0.739%). Review the logical-to-physical
mapping after faults before running a fault sample. The previous 519-row
splittable sweep is superseded and must not be used in Figure 3.

## Figure 4 — physical emulation

The reported physical 3D Megatron/NCCL reconfiguration values are recorded in
`results/hardware_emulation_results.csv` and
`results/hardware_emulation_results.md`. They cover TP=2/4, PP=2, DP=1/2,
8/16 microbatches, and Vanilla/0-ms/0.1-ms/8-ms variants.

The supplied table did not include time units, hardware, NCCL version,
reconfiguration mechanism, repetition count, warm-up policy, or raw samples.
Those are deliberately marked unspecified. Obtain them before presenting this
as a standalone result or making claims about statistical significance.

## Execution order

1. Finish and audit Figure 1's result manifest; generate its title-free PDF
   and editable SVG only after all expected cells are either populated or
   intentionally marked unavailable.
2. Agree the Figure 2 topology implementation, then run the microbenchmark.
3. Agree the Figure 3 logical-to-physical fault mapping, then implement and
   run resilience.
4. Add the missing physical-emulation metadata before deciding whether Figure
   4 is a standalone figure or a validation callout.
