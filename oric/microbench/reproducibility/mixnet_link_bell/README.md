# Archived MixNet Link-Bell Experiment

This documentation records the link-bell traffic construction used during the
16-/32-node MixNet investigation. Generated inputs, results, and figures were
deleted after the experiment was superseded.

## Historical Record

- Methodology and results: [`MIXNET_EVALUATION.md`](../../paper_evaluation/MIXNET_EVALUATION.md)
- The link-bell model applied a deterministic Gaussian field of
  `0.15 * log(s)` endpoint log-multipliers, then used iterative proportional
  fitting to preserve source rows and sharpen the recorded destination prior
  with exponent `1 + 0.75 * log(s)`.
- It was smoother than isolated random hotspots but remained a
  repository-specific workload definition, so it was not selected for the
  paper curve.
- Full methodology, results, and conclusions:
  [`MIXNET_EVALUATION.md`](../../paper_evaluation/MIXNET_EVALUATION.md)

This directory no longer provides an executable saved-result reproduction.
