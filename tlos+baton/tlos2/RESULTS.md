# TLOS2 experiment results

This is the only authoritative human-readable TLOS2 results ledger. See
`../RESULTS_INDEX.md` for the separation between TLOS1, TLOS2, and the
standalone BATON-paper evaluation.

Notation:

- `—` means the experiment is required or planned but no valid result exists.
- `N/A` means the comparison is intentionally inapplicable.
- E2E values are maximum iteration wall time across ranks, in seconds.

## Completion summary

| ID | Experiment | Status |
|---|---|---|
| 1A | Llama3 dense-model E2E | Complete |
| 1B | Mixtral E2E | Complete |
| 1C | Qwen2/Qwen3-Coder/DeepSeek routed-MoE E2E | Complete (five realizations) |
| 1D | Llama4 E2E | Partial: Switch and Torus missing |
| 1E | DeepSeek exact full-packet validation | Partial: corrected exact result missing |
| 2 | DeepSeek EP microbenchmark including splittable BATON | Complete |
| 3 | DeepSeek expander resilience | Partial: healthy comparison and bounded one-seed fault probes pass; exhaustive grid pending |
| 4 | Physical NCCL reconfiguration gate | Complete |

## Experiment 1 — training iteration time

### 1A. Llama3 dense models — complete

Historical TLOS1 baselines imported explicitly into TLOS2: 64 GPUs, global
batch 256, sequence length 8192, DP4/PP4/TP4. The TLOS 3D Ring uses uniform
8-ms reconfiguration; Switch and 3D Torus do not. BATON is not applicable
because these models have no expert-parallel traffic.

| Model | Bandwidth | Switch | 3D Torus | TLOS 3D Ring | BATON |
|---|---:|---:|---:|---:|---:|
| Llama3-8B | 800 Gb/s | 50.671 | 69.396 | 50.215 | N/A |
| Llama3-8B | 1600 Gb/s | 45.369 | 55.040 | 45.229 | N/A |
| Llama3-8B | 3200 Gb/s | 42.718 | 47.547 | 42.736 | N/A |
| Llama3-70B | 800 Gb/s | 402.744 | 496.181 | 400.427 | N/A |
| Llama3-70B | 1600 Gb/s | 376.794 | 425.035 | 375.718 | N/A |
| Llama3-70B | 3200 Gb/s | 363.811 | 387.906 | 363.364 | N/A |

Source paths and unrounded values are in
`../results/tlos_legacy_iteration_times.csv`.

### 1B. Mixtral models — complete

Historical TLOS1 baselines imported explicitly into TLOS2: 64 GPUs, global
batch 256, sequence length 8192, DP16/PP4/TP1/EP8. The EP8 expander is a
fully connected EP group and uses uniform 8-ms reconfiguration. BATON is N/A
because there is no relay or load-balancing choice on this full mesh.

| Model | Bandwidth | Switch | 3D Torus | TLOS FC EP8 | BATON |
|---|---:|---:|---:|---:|---:|
| Mixtral-8x7B | 800 Gb/s | 38.770 | 62.020 | 40.510 | N/A |
| Mixtral-8x7B | 1600 Gb/s | 30.940 | 42.930 | 31.920 | N/A |
| Mixtral-8x7B | 3200 Gb/s | 26.970 | 32.980 | 27.630 | N/A |
| Mixtral-8x22B | 800 Gb/s | 58.660 | 87.880 | 60.780 | N/A |
| Mixtral-8x22B | 1600 Gb/s | 48.680 | 63.820 | 49.890 | N/A |
| Mixtral-8x22B | 3200 Gb/s | 43.700 | 51.270 | 44.460 | N/A |

Mixtral-8x22B is the documented simulation approximation. Source paths and
unrounded values are in `../results/tlos_legacy_iteration_times.csv`.

### 1C. Routed MoE models — complete

Qwen2, Qwen3-Coder, and DeepSeek-V3 use 64 GPUs, global batch 1024,
DP16/PP4/TP1/EP16, and 1,000-KiB EP packets. Qwen2 and Qwen3-Coder use
sequence length 8192; DeepSeek-V3 retains sequence length 4096. Switch and
Torus have no reconfiguration, while TLOS uses uniform 8-ms reconfiguration.
Each value below is the mean of five end-to-end realizations; the associated
minimum, maximum, sample standard deviation, and seed set are recorded in
`e2e_five_seed_summary.csv`. Torus is packet-level E2E on the physical 4x4x4
torus. Qwen3-Coder uses the same recorded expert-demand profile as Qwen2,
repeated and truncated from 64 to 160 experts before each seed's routing
permutation.

| Model | Bandwidth | Switch | 3D Torus | TLOS |
|---|---:|---:|---:|---:|
| Qwen2 | 800 Gb/s | 29.697 | 47.266 | 31.575 |
| Qwen2 | 1600 Gb/s | 23.362 | 29.794 | 24.458 |
| Qwen2 | 3200 Gb/s | 20.294 | 22.677 | 20.899 |
| Qwen3-Coder | 800 Gb/s | 75.712 | 152.135 | 79.495 |
| Qwen3-Coder | 1600 Gb/s | 57.478 | 96.879 | 59.671 |
| Qwen3-Coder | 3200 Gb/s | 48.378 | 68.037 | 49.758 |
| DeepSeek-V3 | 800 Gb/s | 49.488 | 105.917 | 52.010 |
| DeepSeek-V3 | 1600 Gb/s | 35.689 | 63.979 | 37.178 |
| DeepSeek-V3 | 3200 Gb/s | 28.767 | 42.095 | 29.762 |

The superseded single-run Qwen2/Qwen3.6 rows remain in `results.csv` only for
provenance. Reproduce all 135 end-to-end runs and rebuild this table with
`bash tlos+baton/tlos2/reproduce_e2e_five_seed.sh all`; use the `check` action
to verify an existing output tree against `e2e_five_seed_summary.csv`.

### 1D. Llama4 Maverick — partial

Configuration: 1024 GPUs, global batch 1024, sequence length 4096; Dense
DP16/PP8/TP8 and MoE DP4/PP8/TP1/EP32. BATON uses 1,000-KiB microbenchmark
packets and uniform 8-ms reconfiguration. The reported result is the supplied
max-over-ranks iteration time, not the EP-wait median.

| Bandwidth | Switch | 3D Torus | TLOS + BATON |
|---:|---:|---:|---:|
| 800 Gb/s | — | — | 19.678 |
| 1600 Gb/s | — | — | 15.917 |
| 3200 Gb/s | — | — | 14.037 |

The missing Switch and Torus values will be supplied later. Machine-readable
BATON values are in `llama4_results.csv`.

### 1E. DeepSeek full-packet validation — partial

Only the corrected 800-Gb/s exact point is required. It must use global batch
1024, 64 ranks, 1,000-KiB EP packets, uniform 8-ms reconfiguration, S=4080,
and exact BATON with C=48. S4080/C48 gives 20,400 capacity-adjusted tokens and
425 routing samples per rank. The earlier B256 exact run is excluded.

| Result | Iteration time | Status |
|---|---:|---|
| Switch wait E2E, B1024 | 49.252 | Complete |
| BATON wait E2E, B1024 | 52.012 | Complete |
| BATON exact full-packet E2E, B1024 | — | Pending corrected run |

The machine-readable state is in `full_packet_validation.csv`; the remote-run
checklist is `DEEPSEEK_EXACT_AGENT_PROMPT.md`.

## Experiment 2 — DeepSeek-style 32-GPU EP microbenchmark

The current Figure 2 target follows the canonical BATON-paper 32-GPU,
top-k-8 full-MoE configuration: 128 experts (four/GPU), 5,120 unique source
tokens/GPU, hidden size 7,168, intermediate size 2,048, BF16, dispatch plus
sized expert compute plus exact reverse combine, three evaluation seeds, and
1,000-KiB packets. Reconfiguration is disabled for this isolated benchmark.

The ordinary Min-Hop and BATON systems use the optimized randomized-circulant
32-node degree-8 topology. Splittable BATON uses the connected state of the
seed-315 splittable 32-node degree-8 topology. Its static BATON costs were
trained separately on uniform MC1 x 1,000 traffic, never on the held-out
evaluation distribution. Values are three-seed means `[min, max]`, followed
by sample standard deviation, in milliseconds.

| Bandwidth | Switch | 3D Torus | Min-Hop | BATON | Splittable BATON |
|---:|---:|---:|---:|---:|---:|
| 800 Gb/s | 17.226 [16.969, 17.740], σ=0.445 | 30.959 [30.563, 31.258], σ=0.357 | 29.074 [28.341, 29.510], σ=0.638 | 17.746 [17.472, 18.179], σ=0.379 | **18.126 [17.905, 18.359], σ=0.227** |

The Switch, Min-Hop, and BATON rows are explicit imports from the canonical
BATON-paper full-MoE artifact. The Splittable BATON and physical 2x4x4-torus
values are new TLOS2 ASTRA-Sim runs. Torus receives 34 GB/s in each dimension,
following the established TLOS one-third-per-dimension convention for the
nominal 100-GB/s aggregate case. Raw seed rows and provenance hashes are in
`experiment2/results.csv`. The imported frozen BATON row used its documented historical
uniform MC16 x 10,000 table, while the new Splittable BATON row uses the
current uniform MC1 x 1,000 procedure. Before the final direct comparison, the
ordinary BATON case should be rerun with its current metadata-matched table;
the prior study reports that this changes its aggregate by at most 0.145%.

## Experiment 3 — DeepSeek resilience

This is one DeepSeek-style full-MoE microbenchmark: dispatch, sized expert
compute, and reverse combine. Exactly 16 GPUs host experts and compute;
additional healthy GPUs forward only. The corrected 18-node topology is a
normal, non-splittable degree-8 expander created from the proven 16-node graph:
one perfect matching is removed and each removed edge is replaced by a
two-hop path through forwarding-only rank 16 or 17. The 18-node run therefore
reuses the exact trained 16-node BATON decisions and physicalizes only a
logical edge that is absent from the augmented graph.

The three-seed analytical sanity check preserves the matching 16-node maximum
directed-link load exactly. Incident dispatch traffic through ranks 16 and 17
is approximately 1.70--1.72 GB, while total dispatch wire bytes rise about
11.2%. Dependency-preserving aggregation uses the required 1,000-KiB packets,
allowing relays to pipeline packets instead of waiting for an entire aggregate.
Across the completed three-seed healthy comparison, the 16-node mean is
14.686226 ms and the 18-node mean is 14.794790 ms: +0.108563 ms (+0.739%).
Per-seed slowdowns are 0.093%--1.319%. Machine-readable rows and raw-log paths
are in `experiment3/healthy_results.csv`.

For a bounded implementation sanity check, active rank 0 was failed and its
logical compute/expert slot was remapped to spare rank 16. The two-fault probe
failed active ranks 0 and 1 and remapped both logical slots to ranks 16 and 17.
Routing was recomputed on the surviving physical graph. Each fault state used
its own static BATON cost table trained on uniform MC4 x 1,000 traffic, never
on the held-out DeepSeek evaluation seed. Both probes use only `0xdeadbeef` and
are deliberately not presented as worst-case fault selection or final means.

| Scenario | Computing GPUs | Usable network GPUs | Failed GPUs | Full-MoE time | Status |
|---|---:|---:|---:|---:|---|
| 16-node expander, 0 faults | 16 | 16 | 0 | 14.686226 ms | Complete, three-seed mean |
| 18-node expander, 0 faults | 16 | 18 | 0 | 14.794790 ms | Complete, +0.739% |
| 18-node expander, fault `{0}` | 16 | 17 | 1 | 16.587971 ms | One-seed sanity; +10.82% vs matched healthy seed |
| 18-node expander, faults `{0,1}` | 16 | 16 | 2 | 18.709307 ms | One-seed sanity; +24.99% vs matched healthy seed |

The maximum directed-link load for the matched healthy seed is 61.516 MB.
It rises to 71.909 MB (+16.9%, max/mean 1.223) with fault `{0}` and
85.643 MB (+39.2%, max/mean 1.349) with faults `{0,1}`. The maximum expert
application count remains exactly 45,460 in every case, so the sanity-gap is
network concentration rather than changed expert compute. With one fault,
the remaining forwarding-only rank carries 0.831 GB of incident dispatch
traffic. Machine-readable probe rows are in
`experiment3/fault_sanity_results.csv`.

The former 519-row splittable-topology sweep is preserved as
`experiment3/superseded_splittable_results.csv` for provenance only. It is
not a current TLOS2 result.

## Experiment 4 — physical NCCL reconfiguration gate

These measurements use the NCCL reconfiguration-gate prototype on one DGX
node with 8x NVIDIA A100-SXM4-40GB GPUs. The runtime is patched NCCL~2.19.3
built for sm_80 with `NCCL_ALGO=Ring`. It trains a static PyTorch transformer
with Megatron-style TP, PP=2, and optional DP; it is not an integration with
the Megatron framework. Each row reports the maximum-rank median of four
measured steps after two warm-up steps. The 0-ms, 0.1-ms, and 8-ms variants
are gated runs; delay is applied only when the required TP, DP, or PP state
changes. Consequently, delayed runs should be compared to the 0-ms gated
baseline, not to vanilla, which permits overlapping DDP reduction.

| Parallelism / microbatches | Vanilla | 0 ms | 0.1 ms | 8 ms |
|---|---:|---:|---:|---:|
| TP2/PP2/DP2; 8 microbatches | 11.2803 | 11.1926 | 11.2000 | 11.3994 |
| TP4/PP2/DP1; 8 microbatches | 6.4950 | 6.5200 | 6.5223 | 6.7185 |
| TP2/PP2/DP2; 16 microbatches | 22.5784 | 22.3864 | 22.3921 | 22.7918 |
| TP4/PP2/DP1; 16 microbatches | 12.9976 | 13.0431 | 13.0432 | 13.4376 |

Machine-readable measurements and provenance are in
`../results/hardware_emulation_results.csv`.

## Packet-size and superseded-result policy

All current routed-MoE and EP-microbenchmark values use 1,000-KiB packets or
waits derived from 1,000-KiB microbenchmarks. Wait nodes do not packetize
traffic themselves. Historical 40,000-KiB Qwen sweeps, B256 DeepSeek exact
runs, intermediate reconfiguration probes, and mixed-abstraction figures are
excluded from this ledger.
