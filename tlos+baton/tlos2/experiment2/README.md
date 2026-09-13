# Experiment 2: 32-GPU topology microbenchmark

This directory contains the TLOS2 DeepSeek-style 32-GPU microbenchmark.
Numerical results become authoritative only after they are audited and imported
into `../RESULTS.md` and the TLOS2 results index.

The Splittable BATON case uses the connected state of the seed-315 splittable
32-node, degree-8 expander:

`oric/expander_switch_graph/expander_32n_8d_seed315/routes_32n_8d_min_hops_seed315.json`

Its BATON link costs are trained from uniform synthetic traffic only. Runtime
evaluation uses the held-out 32-rank file distribution used by the canonical
BATON 32-GPU experiment.

Fixed evaluation settings:

- 32 GPUs, 128 experts, four experts/GPU
- 5,120 unique tokens/GPU, top-k 8
- hidden size 7,168, intermediate size 2,048, BF16
- dispatch, sized expert compute, and exact reverse combine (`phase=both`)
- evaluation seeds `0xdeadbeef`, `0xcafebabe`, and `0x12345678`
- 1,000-KiB ASTRA EP packets
- 100 GB/s aggregate injection per GPU (800 Gb/s)
- degree-8 expander links at 12.5 GB/s
- physical 2x4x4 torus links at 34 GB/s per dimension
- no reconfiguration delay inside the isolated microbenchmark

Run the Splittable BATON case with:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  tlos+baton/tlos2/experiment2/run_splittable_baton.py all
```

The workflow is resumable. Raw logs, generated traces, topology-specific
weights, and summaries remain below this directory.

Run the physical-torus baseline with:

```bash
extern/MLSynth/mlsynth_venv/bin/python \
  tlos+baton/tlos2/experiment2/run_torus.py all
```
