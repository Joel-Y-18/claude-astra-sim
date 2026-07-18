# Full-MoE Inference Evaluation

The canonical inference evaluation covers 16, 32, and 64 GPUs with degree-8
expanders, four experts per GPU, 64/128/256 unique tokens per GPU, and top-k
8/10/12. It compares Switch, BATON, and Min-Hop using full-MoE ASTRA-Sim
execution: dispatch, sized expert compute, and exact combine.

BATON reuses the V5.5 uniform-trained MC1 x 1,000 weights in
`../generalized_expander/weights/v5_5_mc1_t1000/selected/`. Inference traffic
is never used to train or select weights.

Current files:

- Evaluation documentation and drivers:
  [`../paper_evaluation/inference/`](../paper_evaluation/inference/README.md)
- Final result table:
  [`../paper_evaluation/inference/RESULTS_INFERENCE_FULL_MOE_16_32_64.md`](../paper_evaluation/inference/RESULTS_INFERENCE_FULL_MOE_16_32_64.md)
- Frozen raw and summary results:
  [`../reproducibility2/inference/results/mc1_t1000/`](../reproducibility2/inference/results/mc1_t1000/)
- Reproduction and validation workflow:
  [`../reproducibility2/inference/`](../reproducibility2/inference/README.md)

Rebuild and verify the final figures without launching simulations:

```bash
./oric/microbench/reproducibility2/inference/reproduce.sh saved
```

Validate all frozen inputs:

```bash
./oric/microbench/reproducibility2/inference/reproduce.sh check
```

Rerun all 243 ASTRA-Sim cases:

```bash
./oric/microbench/reproducibility2/inference/reproduce.sh full
```

The former inference directory contained exploratory batch sweeps, MC16
comparisons, and their generated traces. Those superseded experiments are
available through Git history and are not part of the current workflow.
