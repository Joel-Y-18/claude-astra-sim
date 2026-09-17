# Result-handling rules for agents

Before reading or changing experiment results, read `RESULTS_INDEX.md` and
`tlos2/RESULTS.md`.

- Treat `tlos2/results.csv`, `tlos2/e2e_five_seed_summary.csv`,
  `tlos2/llama4_results.csv`,
  `tlos2/full_packet_validation.csv`, `tlos2/experiment2/results.csv`, and
  `tlos2/experiment3/healthy_results.csv` (healthy resilience), plus a future
  complete validated `tlos2/experiment3/results.csv` (fault grid), as
  the only current TLOS2 numerical sources of truth.
- Treat `tlos-paper/`, `thesis/`, `april_scripts/`,
  `docs/moe_topology_simulation_results.md`, and
  `results/tlos_legacy_iteration_times.csv` as TLOS1/historical provenance.
- Treat `oric/microbench/generalized_expander/paper/` and
  `oric/microbench/paper_evaluation/` as the separate BATON-paper evaluation.
- Treat `results/figure1_iteration_time_manifest.csv` and `figures/` as
  generated outputs. Never edit their numbers by hand.
- The DeepSeek full-packet TLOS2 value is blank until a corrected global-batch
  1024 run is supplied. Do not restore or cite the excluded B256 value.
- Validate changes with `bash tlos+baton/tlos2/reproduce.sh validate`.
