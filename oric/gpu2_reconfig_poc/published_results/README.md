# Published DGX snapshots

Compact copies of host-side `summary.json` / provenance for jobs whose
full logs stay on `dpl-dgx01` (`~/oric/gpu2_reconfig_poc/results/`, gitignored).

| Sweep | Job | What |
| --- | --- | --- |
| `s38mb_20260909T192946Z_job79122/` | 79122 | 8 GPU, TP=2 and TP=4, mb 8 and 16, vanilla / 0 ms / 0.1 ms / 8 ms |

Write-up: [`../dgx_results.md`](../dgx_results.md). Reproduce: `../run_dgx_s3_8gpu.sbatch` via `../ssh_dgx_sbatch.sh`.
