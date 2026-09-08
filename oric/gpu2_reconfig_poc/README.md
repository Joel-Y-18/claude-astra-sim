# NCCL P2P reconfiguration-gate PoC

All experiment code lives in this directory. Results and the in-container NCCL
build cache stay local (`results/`, `.cache-container/`) and are gitignored.

| File | Role |
| --- | --- |
| `gpu2_real_gpu_reconfiguration_poc.md` | Original spec |
| `benchmark.py` | `TP × PP × DP` training (`PP=2`), optional `--microbatches` |
| `nccl_p2p_patch/` | GPU wait kernel + NCCL 2.19.3 patches |
| `run_container.sh` | Ephemeral NVIDIA Docker launch (gpu2) |
| `run_enroot.sh` | In-container torchrun (DGX enroot) |
| `run_gate_proofs.sh` | Mismatch, late peer, timeout, TRACE diary |
| `run_sweep.sh` | Correctness + measurement matrix |
| `run_scale.sh` / `run_s3_variants.sh` | Larger-model timing |
| `run_dgx_*.sbatch` | Slurm + enroot on `dpl-dgx01` |
| `ssh_dgx_sbatch.sh` | Rsync PoC and `sbatch` with stdin closed |
| `dgx_results.md` | Measured A100 step times (vanilla / 0ms / 8ms) |

## gpu2 (Quadro GV100, sm_70)

```bash
cd oric/gpu2_reconfig_poc
./run_gate_proofs.sh
```

Default image is NGC PyTorch 23.10. Default `NVCC_GENCODE` is `sm_70`.

## DGX (`dpl-dgx01`, A100-SXM4-40GB, sm_80)

From gpu2:

```bash
cd oric/gpu2_reconfig_poc
./ssh_dgx_sbatch.sh run_dgx_enroot.sbatch          # 4-GPU gate proofs
./ssh_dgx_sbatch.sh run_dgx_s3_timings.sbatch      # 4-GPU TP=1, vanilla / 0ms / 8ms
./ssh_dgx_sbatch.sh run_dgx_tp2pp2.sbatch          # 4-GPU TP=2 PP=2, 8 microbatches
./ssh_dgx_sbatch.sh run_dgx_s3_8gpu.sbatch         # 8-GPU both meshes, 8 and 16 mb
```

Measured numbers: [`dgx_results.md`](dgx_results.md).

`sbatch` must not inherit SSH stdin (`</dev/null` in `ssh_dgx_sbatch.sh`). Image: `~/images/megatron-trace-v3.sqsh`. The sbatch script detects compute capability and rebuilds NCCL if `NVCC_GENCODE` changes.

Patched NCCL is still 2.19.3 (same as the 23.10 image). The gate only applies
to 2-rank communicators. Keep `NCCL_ALGO=Ring`. Do not set `NCCL_P2P_DISABLE`.
