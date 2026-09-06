# NCCL P2P reconfiguration-gate PoC

All experiment code lives in this directory. Results and the in-container NCCL
build cache stay local (`results/`, `.cache-container/`) and are gitignored.

| File | Role |
| --- | --- |
| `gpu2_real_gpu_reconfiguration_poc.md` | Original spec |
| `benchmark.py` | 4-GPU `DP=2/PP=2` training |
| `nccl_p2p_patch/` | GPU wait kernel + NCCL 2.19.3 patches |
| `run_container.sh` | Ephemeral NVIDIA Docker launch |
| `run_gate_proofs.sh` | Mismatch, late peer, timeout, TRACE diary |
| `run_sweep.sh` | Correctness + measurement matrix |
| `run_scale.sh` / `run_s3_variants.sh` | Larger-model timing |

## gpu2 (Quadro GV100, sm_70)

```bash
cd oric/gpu2_reconfig_poc
./run_gate_proofs.sh
```

Default image is NGC PyTorch 23.10. Default `NVCC_GENCODE` is `sm_70`.

## DGX

This agent cannot SSH to `132.68.48.156` (blocked). On that host:

```bash
# 1. Copy this directory (from gpu2 or a laptop that can SSH):
rsync -a --exclude results --exclude .cache-container \
  oric/gpu2_reconfig_poc/ ori.cohen@132.68.48.156:~/nccl_reconfig_gate/

# 2. On the DGX, inspect GPUs then set arch:
ssh ori.cohen@132.68.48.156
nvidia-smi --query-gpu=index,name --format=csv
# A100 -> sm_80, H100 -> sm_90

cd ~/nccl_reconfig_gate
# If this tree is not inside astra-sim-pytorch, run_container.sh expects
# repo root two levels up. Prefer cloning the branch and running from
# oric/gpu2_reconfig_poc/ inside the repo.

export NVCC_GENCODE='-gencode=arch=compute_80,code=sm_80'   # A100
export POC_GPUS=0,1,2,3
export POC_NPROC=4
export NCCL_DEBUG=WARN
./run_gate_proofs.sh
```

Patched NCCL is still 2.19.3 (same as the 23.10 image). The gate only applies
to 2-rank communicators. Keep `NCCL_ALGO=Ring`. Do not set `NCCL_P2P_DISABLE`.
