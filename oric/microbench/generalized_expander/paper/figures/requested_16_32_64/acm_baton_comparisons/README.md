# ACM BATON Comparisons

These figures preserve the earlier layered plots and present the requested
grouped comparison. Each `(expander size, top-k)` group contains Switch,
BATON, and the baseline routing policy; each figure states whether BATON or
Switch is its normalization reference.
Full-MoE `ratio_to_switch` values are recomputed from each row's wall time and
the matching `(expander size, top-k)` Switch wall time; stale pre-aggregated
ratio columns in the source summary are intentionally ignored.

- `dispatch_baton_normalized_grouped`: dispatch-only wall time.
- `full_moe_baton_normalized_breakdown`: dispatch + expert compute + combine.
  Color identifies the system and hatch identifies the phase.
  The labeled version displays ratios (`1.00` is Switch), uses 18-point result
  labels, and omits redundant Switch `0.00` labels.
  `full_moe_switch_normalized_breakdown_without_bar_values` preserves that
  Switch-normalized styling and scale while labeling only the BATON bars in
  12-point type;
  Switch and Min-Hop remain unlabeled. The historical filename is preserved
  so existing paper references do not break.
- `full_moe_baton_normalized_grouped`: the same full-MoE totals without phase
  hatching, available both clean and with signed percentage labels.
- `full_moe_k8_policy_overhead_vs_switch`: full-MoE overhead at top-k 8 for
  BATON, Min-Hop, and Bandwidth Tax routing. This is the 7.6:4.7
  paper-aspect graph; the smaller alternative is available with the `_compact`
  suffix. The paper-aspect graph uses 25-point ticks/legend, a 26-point x-axis
  title, a 22-point y-axis title, and a 23-point SVG title.
- `../degree_comparison/full_moe_size_64_degree_impact`: 64-GPU full-MoE
  overhead for BATON degree 8 and degree 16. Degree 8 and Switch are measured
  full-MoE ASTRA results; degree 16 combines measured dispatch, exact reverse
  combine, and the matching measured topology-independent compute component.
  It intentionally stops at k=12 because no full-MoE k=16 compute point exists.
  Additional `combined_spread_bw_aspect` clean and percentage-labeled versions
  use the exact 7.6:4.7 aspect ratio of the combined bandwidth-tax/load-spread
  figure. The clean aspect-matched version uses 24-point ticks, a 25-point
  legend, 26-point x-axis text, a 21-point y-axis title, and a 22-point SVG
  title.

## Canonical Training Semantics

The three paper figures named above use 5,120 unique tokens/GPU, file traffic,
four experts/GPU, top-k 8/10/12, degree-8 expanders unless degree 16 is named,
1,000-KiB ASTRA packets, and full MoE (dispatch, sized compute, exact combine).
The currently saved figure values used uniform-trained 10,000-token/GPU MC16
tables; no evaluation traffic file was used to train them. That is frozen
figure provenance only. Every new figure rerun uses the shared V5.5 uniform
MC1 x 1,000 tables under
`generalized_expander/weights/v5_5_mc1_t1000/selected/`.

Every `ratio_to_switch` and overhead value is recomputed from the plotted wall
time and the matching Switch wall time in the same source table. In particular,
the corrected 64-GPU top-k-8 values are 15.1% for BATON, 30.2% for Bandwidth
Tax, and 101.1% for Min-Hop. The degree-16 full-MoE line is constructed from
measured degree-16 dispatch, exact reverse combine, and the matching measured
compute component; it is not a separate degree-16 `phase=both` simulation.

The complete frozen specification is
`paper_evaluation/CANONICAL_TRAINING_FIGURES.md`.

Each graph also has a separate `with_percent_results` version. Labels report
BATON's conventional signed performance relative to each alternative:
`+(alternative / BATON - 1)` when BATON is faster, and
`-(BATON / alternative - 1)` when BATON is slower. BATON itself is 0%. The
signed k=8 line version applies the same rule relative to Switch, placing
slowdowns below the zero baseline.

For the full-MoE breakdown, dispatch is the matching dispatch-only ASTRA wall
time, combine uses the exact reverse-path value and therefore equals dispatch,
and compute is the non-negative remainder of the full ASTRA wall time. Phase
shares are scaled to each system's canonical paired ratio so every stacked bar
sums to the reported normalized total. The 64-GPU direct-routing k=10 and k=12
totals retain the documented 2,000-token/GPU ASTRA times multiplied by 2.5.

The figures are ACM double-column/single-column sized, use embedded 9-point
sans-serif typography, and use Seaborn's colorblind blue/orange/green theme for
BATON/direct-routing/bandwidth-tax-only. Switch remains white with a dark
outline in bar figures. PDFs omit global titles; SVGs retain titles for
standalone inspection.

Reproduce with:

```bash
python3 oric/microbench/generalized_expander/paper/figures/plot_acm_baton_comparisons.py
```
