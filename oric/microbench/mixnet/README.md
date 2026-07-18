# Topology Optimization Helpers (Historical Directory Name)

This directory keeps the small topology-search implementation used by the
current correlated-Zipf experiment. The directory name is historical; the
current paper labels the policies **Topology Optimized** and **Topology
Optimized, BATON**, not MixNet.

Current dependencies:

- `run_mixnet_comparison.py` contains graph construction, exact naive routed
  load evaluation, and degree-preserving topology refinement helpers.
- `run_astra_comparison.py` constructs reproducible traffic files, reuses or
  optimizes degree-8 graphs, trains graph-specific V5.5 BATON tables, generates
  traces, and checkpoints ASTRA results.
- `run_expander_skew_matching.py` remains only for the older Zipf ablations
  that will be removed separately.

Every newly trained table defaults to the canonical V5.5 policy: uniform
traffic, `MC=1`, 1,000 tokens/GPU, training seed `0x0badf00d`, learning rate
0.05, iterations 0--3, and at most one conditional continuation. Evaluated
traffic is never used for weight training.

The current experiment, its historical workload-model discussion, and its
saved results are documented in
[`CORRELATED_ZIPF_FULL_MOE_EVALUATION.md`](../paper_evaluation/CORRELATED_ZIPF_FULL_MOE_EVALUATION.md).
Its frozen entrypoint is
[`reproducibility2/mixnet/reproduce.sh`](../reproducibility2/mixnet/reproduce.sh).

Obsolete standalone MixNet output, link-bell result stores, copied figures, and
the old paper wrapper were deleted. Their method and conclusions remain in
[`MIXNET_EVALUATION.md`](../paper_evaluation/MIXNET_EVALUATION.md).
