# Boardfly Routing Evaluation

This directory is the self-contained Boardfly routing experiment, analogous to
`oric/microbench/mixnet`. It uses a Python analytical model rather than Chakra
traces or ASTRA-Sim. The primary result is a dispatch-only comparison of
**Min-Hop Routing**, **BW-Tax**, and **BATON**. Analytical dispatch + compute +
combine estimates are retained as supplementary results.

## Scope

- 256 routing nodes: 32 groups with eight boards per group.
- 1,024 experts: four experts per board.
- Two workloads: 5,120 source tokens per board (Training) and 256 source tokens
  per board (Inference).
- Top-k 8, 10, and 12.
- Measured 256-expert traffic tiled and permuted to 1,024 experts.
- Dispatch is evaluated by a token-precise Python analytical model.
- One evaluation seed (`0xdeadbeef`). Top-k-specific BATON costs use the
  disjoint training seed `0x0badf00d`, 512 tokens per board, five update
  iterations, and learning rate 0.2. The same frozen costs are reused for both
  workloads.
- Training and evaluation draw different samples from the same tiled measured
  traffic-distribution family. The saved costs are therefore
  distribution-specific; this experiment does not establish
  distribution-agnostic generalization.

The four TPUs and their internal ring are abstracted into one board endpoint.
Each physical board-to-board cable has 3.2 Tbps of capacity.

The supplementary full-forward model retains four independent compute lanes
per board: one expert and one TPU per lane. Google publishes 10.1 peak FP4
PFLOP/s per TPU 8i,
but not BF16 throughput. We assume FP4 is 4x BF16 and therefore use 2.525 BF16
PFLOP/s per TPU, or 10.1 BF16 PFLOP/s aggregate per four-TPU board. The network
model includes all 16 board-facing cables: 11 intra-group and five inter-group,
totaling 51.2 Tbps.

## Topology construction

The graph generator enforces:

- Inside every group, one cable connects every board pair (`K8`). A random
  4-regular graph adds a second cable to four peers per board. Every board
  therefore has 11 internal cables and every pair has multiplicity one or two.
- Between groups, one cable connects every group pair (`K32`). A random
  9-regular graph adds a second cable to nine distinct peer groups. Every group
  therefore has 40 external cables, every board has five, and every group pair
  has multiplicity one or two.
- The 40 group-level cable endpoints are randomized across the eight boards,
  subject to exactly five external cables per board and no board using two
  cables to the same remote group.

Generate the default graph with:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/boardfly/generate_boardfly_graph.py
```

The resulting graph has 256 boards and 2,048 undirected physical cables. The
output retains every cable and also emits aggregated board-pair edges with
`multiplicity` and `capacity_tbps`.

Parallel board-pair cables are evaluated with perfect striping. Directed load
`L` on multiplicity `m` contributes `m` physical directed cables with load
`L/m` each. Extra connections between a pair of groups normally terminate at
different boards and therefore remain separate board edges.

## Routing categories

1. **Min-Hop Routing** (`no_optimization`): every destination independently
   uses round-robin across all shortest paths of at most three hops;
   destinations of the same token do not share traffic.
2. **BW-Tax** (`piggyback_only`): token-local distance-reduction lookahead
   builds one dissemination tree and reuses already reached relays. It has no
   link-load counters or trained link costs.
3. **BATON** (`piggyback_weighted_tree`): preserves BW-Tax's
   distance-reduction objective, then uses source-local directed-edge counters
   and offline-trained directed-edge costs to choose among equally useful
   actions. Each source sees only the trees that it originates; there is no
   global online load oracle.

## Metrics

- **Bandwidth tax**: physical hop-bytes divided by direct source-to-destination
  bytes.
- **Maximum physical-link load**: the primary tail-latency proxy because every
  physical cable has equal bandwidth. Results normalize this to the maximum
  of Min-Hop Routing for the same workload and top-k. Loads are measured in
  token units on directed physical cables; this is not a wall-clock latency
  measurement.
- **Class spread**: maximum/average load reported separately for inter-group
  and intra-group cables. This is diagnostic; mixing the classes into one
  average is misleading because 31.25% of cables carry most inter-group work.
- **Traffic significance**: each class's share of physical cables versus its
  share of routed hop-bytes.

## Reproduction

The supported entry point for rebuilding the final dispatch-only figure from
saved results, or rerunning its analytical inputs with frozen costs, is:

[`../reproducibility2/boardfly/README.md`](../reproducibility2/boardfly/README.md)

To regenerate the fixed topology directly:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/boardfly/generate_boardfly_graph.py
```

To train top-k-specific costs and rerun the 5,120-token dispatch evaluation:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/boardfly/run_dispatch_evaluation.py
```

To generate the older single-workload dispatch figure:

```bash
python3 oric/microbench/boardfly/plot_dispatch_results.py
```

The following commands reproduce supplementary analytical full-forward
estimates; they are not inputs to the final dispatch-only figure. Extend saved
dispatch results to dispatch + compute + combine without retraining or
rerouting:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/boardfly/run_full_forward_evaluation.py

python3 oric/microbench/boardfly/plot_full_forward_results.py
```

Run the 256-token-per-board inference case with the existing trained weights:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/boardfly/run_inference_dispatch_evaluation.py

extern/MLSynth/mlsynth_venv/bin/python \
  oric/microbench/boardfly/run_full_forward_evaluation.py \
  --dispatch-results oric/microbench/boardfly/results/inference_256 \
  --output-dir oric/microbench/boardfly/results/inference_256 \
  --tokens-per-node 256

python3 oric/microbench/boardfly/plot_full_forward_results.py \
  --results-dir oric/microbench/boardfly/results/inference_256 \
  --base-name inference \
  --svg-title "Boardfly Inference"

python3 oric/microbench/boardfly/plot_dispatch_training_inference_panels.py
```

The panel plotter writes the final synchronized SVG/PDF vector figures plus the
exact 18-row plotted CSV. The SVG includes a title; the PDF intentionally does
not. Results and analysis are documented in
[`results/dispatch_5k/README.md`](results/dispatch_5k/README.md) and
[`results/full_forward_5k/README.md`](results/full_forward_5k/README.md). The
256-token inference case is documented in
[`results/inference_256/README.md`](results/inference_256/README.md). The
dispatch-only training/inference comparison is documented in
[`results/dispatch_training_inference/README.md`](results/dispatch_training_inference/README.md).

## Directory layout

```text
boardfly/
  generate_boardfly_graph.py       constrained randomized topology generator
  run_dispatch_evaluation.py       training and token-precise evaluation
  diagnose_dispatch_bottlenecks.py class and cut-bound diagnostics
  plot_dispatch_results.py         SVG/PDF grouped-column figure
  run_full_forward_evaluation.py   BF16 compute and reverse-combine extension
  run_inference_dispatch_evaluation.py 256-token dispatch with saved weights
  plot_full_forward_results.py     full-forward SVG/PDF figure
  plot_dispatch_training_inference.py dispatch-only workload comparison
  plot_dispatch_training_inference_panels.py side-by-side workload panels
  generated/                       fixed topology artifact
  results/dispatch_5k/             results, weights, diagnostics, figures
  results/full_forward_5k/         full-forward results and figures
  results/inference_256/           256-token inference results and figures
  results/dispatch_training_inference/ dispatch-only comparison figure
```

## Limitations

- One topology seed and one evaluation traffic seed are reported.
- BATON's static costs were trained on the same traffic-distribution family as
  evaluation, using a disjoint random seed; distribution shift was not tested.
- Perfect striping is assumed across parallel cables.
- Board-internal TPU-ring traffic is outside this abstraction.
- Maximum link load is a bandwidth-only tail-latency proxy; serialization,
  credits, packet scheduling, and execution overlap are not modeled.
- Full-forward phase time is a barriered analytical lower bound. It assumes
  peak BF16 compute, line-rate links, and no fixed or per-hop latency.
- TPU 8i BF16 throughput is inferred as one quarter of the disclosed FP4 peak,
  because Google has not published a BF16 peak for TPU 8i.
