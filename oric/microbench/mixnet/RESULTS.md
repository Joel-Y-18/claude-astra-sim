# Superseded MixNet Result Notes

The earliest comparison trained BATON weights on the evaluated traffic file.
That result was invalid as a distribution-agnostic baseline and is not used.
All later and current experiments train static costs only on held-out uniform
traffic; the production budget is V5.5 `MC=1` with 1,000 tokens/GPU.

The corrected historical direct-graph and six-port-hybrid numbers, the graph
construction details, and the reasons the hybrid was dropped are preserved in
[`MIXNET_EVALUATION.md`](../paper_evaluation/MIXNET_EVALUATION.md). The current
paper result is the correlated-Zipf full-MoE evaluation documented in
[`CORRELATED_ZIPF_FULL_MOE_EVALUATION.md`](../paper_evaluation/CORRELATED_ZIPF_FULL_MOE_EVALUATION.md).
