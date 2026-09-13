# Experiment 3: DeepSeek resilience microbenchmark

This experiment measures one full MoE layer interval: dispatch, sized expert
FFN compute, and exact reverse combine. It is not an end-to-end training run.

## Fixed workload

- 16 logical compute/expert ranks and 256 experts (16 per active rank)
- 5,120 unique tokens per active rank, top-k 8
- hidden size 7,168, expert intermediate size 2,048, BF16
- 800 Gb/s aggregate injection, degree 8, 12.5 GB/s per directed link
- 500-ns link latency, 1,000-KiB EP packets, no reconfiguration delay
- evaluation seeds `0xdeadbeef`, `0xcafebabe`, and `0x12345678`

## Corrected 18-node topology

The resilience topology is a normal expander, not a splittable expander. It is
a minimal augmentation of the exact proven 16-node degree-8 BATON graph. One
perfect matching is removed from that graph; four removed edges are replaced
by paths through rank 16 and four by paths through rank 17. Every active rank
therefore retains seven of its original active neighbours and receives one
idle neighbour as its eighth link. Both idle ranks have degree eight.

The deterministic search samples perfect matchings from the fixed baseline
and considers all balanced four/four assignments of matching edges to the two
idle ranks. Selection uses only topology connectivity and failure diameter;
the DeepSeek evaluation distribution is never consulted. The selected graph
remains connected and within three hops after every one- and two-node removal.

## Baseline-compatible BATON forwarding

The healthy 18-node case runs the same trained uniform-only BATON table and
the same logical 16-node routing decisions as the baseline. An unchanged
logical edge is emitted directly. Only when a selected logical edge belongs
to the removed matching is it physicalized as `parent -> idle -> child`.
If that token has already reached the same idle through another replaced edge,
the existing idle copy is reused. The spare nodes are therefore available for
forwarding without attracting unrelated traffic or altering the routing of
the other 56 baseline edges.

Large identical-dependency batches are split into 1,000-KiB packets while
retaining their exact token-tree dependencies. This permits packet streaming
across a relay. The earlier whole-aggregate dependency representation forced
an intermediate rank to receive a complete multi-megabyte aggregate before
forwarding it and incorrectly produced an 18.146717-ms wall time.

## Healthy analytical gate

Run the required analytical gate with:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  tlos+baton/tlos2/experiment3/run_resilience.py prepare
extern/MLSynth/mlsynth_venv/bin/python \
  tlos+baton/tlos2/experiment3/run_resilience.py train
extern/MLSynth/mlsynth_venv/bin/python \
  tlos+baton/tlos2/experiment3/analyze_healthy.py
```

Across the three held-out DeepSeek seeds, the corrected 18-node maximum
directed-link load is exactly the matching 16-node maximum. Approximately
1.70--1.72 GB of incident dispatch traffic uses ranks 16 and 17. Dispatch wire
bytes increase about 11.2%, below the 12.5% increase in directed-link count.

After reviewing that gate, run exactly one full-size seed for the two healthy
configurations:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  tlos+baton/tlos2/experiment3/run_resilience.py sanity
```

The `sanity` action does not publish `results.csv`. Review its wall times and
link-load diagnostics before running any fault case. An unbounded `run` or
`all` action is rejected unless `--approved-full-grid` is supplied explicitly.

## Bounded fault sanity

Run the fixed one-seed probes with:

```bash
bash tlos+baton/tlos2/reproduce.sh experiment3 fault-sanity
```

This reuses the `0xdeadbeef` healthy controls and runs exactly two new
full-size cases: active fault `{0}` and active faults `{0,1}`. The first maps
logical rank 0 to physical spare 16 and leaves logical ranks 1--15 in place;
rank 17 remains forwarding-only. The second maps logical ranks 0 and 1 to
physical spares 16 and 17 and leaves logical ranks 2--15 in place. These fixed
probes exercise both spare-takeover states; they were not chosen from the
evaluation traffic and are not claimed to be worst cases.

For a fault state, the surviving reconfigurable optical ports are rewired so
every healthy node retains degree eight. The one-fault state maps a
deterministically generated optimized 17-node degree-8, diameter-2 expander
onto the physical survivors; the two-fault state maps the proven 16-node
degree-8, diameter-2 expander. BATON paths and a fault-specific static cost
table are recomputed for that topology. Each table is trained on uniform
MC16 x 1,000-token traffic using
`source_local_weighted_edge_balance_optional_forwarding`; the held-out
DeepSeek file distribution is used only for evaluation. Reconfiguration delay
is zero because this isolated microbenchmark measures the post-reconfiguration
dispatch, expert compute, and combine interval.

The canonical 17-node graph is reproducibly generated with:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/expander_switch_graph/generate_regular_diameter_expander.py \
  --node-count 17 --degree 8 --max-diameter 2 \
  --strategy randomized_circulant --randomization-iterations 1000000 \
  --randomization-seed 20260621 \
  --output-dir tlos+baton/tlos2/experiment3/topology/reconfigured_17n
```

It has spectral gap 6.585786 and at least three common neighbours for every
non-direct pair. The generated graph and route files are checked in.

| Probe (`0xdeadbeef`) | Wall time | Delta vs 18-node healthy | Max directed link | Max/mean |
|---|---:|---:|---:|---:|
| Healthy 18-node | 14.968065 ms | — | 61.516 MB | 1.105 |
| Fault `{0}` | 14.912143 ms | -0.374% | 61.860 MB | 1.128 |
| Faults `{0,1}` | 15.534889 ms | +3.787% | 65.802 MB | 1.170 |

The maximum expert application count is 45,460 for all three, so the slowdown
is not a compute-work change. Degree-preserving rewiring removes the earlier
one-fault capacity loss; the residual two-fault overhead tracks the 6.97%
increase in peak directed-link load. `fault_sanity_results.csv`, the two
fault-state route files, uniform-training artifacts, simulator logs, and
metadata sidecars are the reproducibility record. The exhaustive 18 one-fault
and 153 two-fault cases remain pending.

Recreate the published paired three-seed healthy result with:

```bash
bash tlos+baton/tlos2/reproduce.sh experiment3 healthy
bash tlos+baton/tlos2/reproduce.sh validate
```

The first command writes `healthy_results.csv`. Its six compact ASTRA-Sim logs
and per-run JSON metadata are checked in, so the second command validates every
published wall time from a clean clone without rerunning the simulation.

### Healthy wall-time result

All three healthy seed pairs completed successfully at 800 Gb/s:

| Seed | 16-node | 18-node | Difference |
|---|---:|---:|---:|
| `0xdeadbeef` | 14.849022 ms | 14.968065 ms | +0.119043 ms (+0.802%) |
| `0xcafebabe` | 14.641938 ms | 14.835064 ms | +0.193126 ms (+1.319%) |
| `0x12345678` | 14.567719 ms | 14.581240 ms | +0.013521 ms (+0.093%) |
| **Mean** | **14.686226 ms** | **14.794790 ms** | **+0.108563 ms (+0.739%)** |

This passes the healthy wall-time gate. For `0xdeadbeef`, rank 17 is the final
forwarding-only rank at 14.968065 ms, and active rank 6 completes at the same
wall time. Fault mapping and routing must still be reviewed before any one- or
two-fault sweep. Machine-readable rows are in `healthy_results.csv`; the raw
logs and sidecars are under `logs/augmented_base_v3/full/`.

Packet dependency aggregation remains validated against the exact-token
16-node `0xdeadbeef` trace: 14.849022 ms versus 14.841764 ms (0.048903%
difference). Both source logs and their SHA-256 hashes are recorded in
`dependency_aggregation_validation.csv`.

## Superseded data

The former splittable-topology sweep is retained as
`superseded_splittable_results.csv` and
`superseded_splittable_summary.csv`. Those 519 rows are historical diagnostics,
not TLOS2 resilience results.
