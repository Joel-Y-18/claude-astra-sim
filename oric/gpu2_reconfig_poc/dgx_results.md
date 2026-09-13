# DGX reconfig-gate results (`dpl-dgx01`)

Node: 8× **NVIDIA A100-SXM4-40GB**, driver 535.183.01, NVLink **NV12** between every pair, P2P OK. Image `~/images/megatron-trace-v3.sqsh`. Patched NCCL **2.19.3** built for **sm_80**. `NCCL_ALGO=Ring`.

Step times are **max-rank medians** over 4 measured steps (2 warmup). Compare gated runs to **`alt_0ms`**, not vanilla: vanilla uses overlapping DDP allreduce; gated variants flatten DP after PP.

The spin runs on a **GPU-wide state change** among **TP**, **DP**, and **PP**. Mesh membership is `RECONFIG_{TP,DP,PP}_GROUPS`. The wait kernel handshakes every rank in the communicator (including 4-rank TP). Jobs through **79118** lumped 2-rank TP allreduce as DP and skipped 4-rank TP (`nRanks != 2`).

s3 shape: `d_model=2048`, 16 heads, `d_ff=8192`, 16 layers, `seq=1024`, `batch=8`, vocab 32k. Sequential microbatches (not 1F1B). Custom TP encoder when `tp>1`.

Compact JSON for the canonical 8-GPU 8/16 sweep is in
[`published_results/s38mb_20260909T192946Z_job79122/`](published_results/s38mb_20260909T192946Z_job79122/).
Full logs stay on the DGX under `~/oric/gpu2_reconfig_poc/` (`reconfig_*.log`, gitignored `results/`).

## Canonical: 8 GPU, 8 and 16 microbatches (job 79122)

9 Sep 2026. Both meshes × mb 8/16 × **vanilla / alt_0ms / alt_0p1ms / alt_8ms** (16 runs). `COMPLETED` in 32 min 6 s, `rc=0`. Sweep `s38mb_20260909T192946Z`. Delay medians **0.100 ms** and **8.000 ms**. Rank-0 measured-step labels are `TPx16 PPx2` repeating; DP=2 adds a trailing `DP` allreduce.

| run | median s | vs 0ms | delay med ms | trans/rank | GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| tp2_pp2_dp2 mb=8 vanilla | 11.2803 | — | — | 0 | 10.11 |
| tp2_pp2_dp2 mb=8 0ms | 11.1926 | — | — | 17.5 | 11.10 |
| tp2_pp2_dp2 mb=8 0.1ms | 11.2000 | **+7 ms** | 0.100 | 17.5 | 11.10 |
| tp2_pp2_dp2 mb=8 8ms | 11.3994 | **+207 ms** | 8.000 | 17.5 | 11.10 |
| tp4_pp2_dp1 mb=8 vanilla | 6.4950 | — | — | 0 | 7.86 |
| tp4_pp2_dp1 mb=8 0ms | 6.5200 | — | — | 16.0 | 7.86 |
| tp4_pp2_dp1 mb=8 0.1ms | 6.5223 | **+2 ms** | 0.100 | 16.0 | 7.86 |
| tp4_pp2_dp1 mb=8 8ms | 6.7185 | **+198 ms** | 8.000 | 16.0 | 7.86 |
| tp2_pp2_dp2 mb=16 vanilla | 22.5784 | — | — | 0 | 10.11 |
| tp2_pp2_dp2 mb=16 0ms | 22.3864 | — | — | 33.5 | 11.10 |
| tp2_pp2_dp2 mb=16 0.1ms | 22.3921 | **+6 ms** | 0.100 | 33.5 | 11.10 |
| tp2_pp2_dp2 mb=16 8ms | 22.7918 | **+405 ms** | 8.000 | 33.5 | 11.10 |
| tp4_pp2_dp1 mb=16 vanilla | 12.9976 | — | — | 0 | 7.86 |
| tp4_pp2_dp1 mb=16 0ms | 13.0431 | — | — | 32.0 | 7.86 |
| tp4_pp2_dp1 mb=16 0.1ms | 13.0432 | **+0 ms** | 0.100 | 32.0 | 7.86 |
| tp4_pp2_dp1 mb=16 8ms | 13.4376 | **+395 ms** | 8.000 | 32.0 | 7.86 |

0.1 ms is handshake plus a 0.1 ms spin (a few milliseconds on an 11–23 s step). 8 ms tax is ~200 ms at 8 mb and ~400 ms at 16 mb for both mappings. TP=4 **0 ms** now records 16 / 32 transitions (4-rank TP allreduce is gated).

## Gate proofs (job 79114)

Mismatch, late peer, timeout (`err=2`, `magic_cleared=1`), and TRACE `alt_1ms` (requested 1.000000 ms, measured **~1.000047 ms**) all passed.

## Earlier jobs (pre three-state gate, or incomplete variants)

Keep these only as history. Do not mix them with 79122 when quoting 8-GPU 8/16 numbers.

### 4 GPU, TP=1 PP=2 DP=2, 1 microbatch (job 79115)

Fused `TransformerEncoderLayer`. ~470M params, **15.11 GiB**.

| variant | median s | vs 0ms | delay med ms | trans/rank |
| --- | ---: | ---: | ---: | ---: |
| vanilla | 2.5817 | — | — | — |
| alt_0ms | 2.5830 | — | — | 2 |
| alt_8ms | 2.5952 | **+12 ms** | 8.000 | 2 |

### 4 GPU, TP=2 PP=2 DP=1, 8 microbatches (job 79117)

Custom TP encoder. ~269M params/rank, **10.11 GiB**. TP allreduce was labeled DP.

| variant | median s | vs 0ms | delay med ms | trans/rank |
| --- | ---: | ---: | ---: | ---: |
| vanilla | 11.1358 | — | — | 0 |
| alt_0ms | 11.1594 | — | 0 | 16 |
| alt_8ms | 11.3625 | **+203 ms** | 8.000 | 16 |

### 8 GPU, 1 microbatch (job 79116)

Old 2-state gate. TP=4 4-rank AR skipped (0 transitions).

| mesh | vanilla | 0ms | 8ms | 8ms − 0ms | delay | trans | GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TP=2 PP=2 DP=2 | 1.4130 | 1.4065 | 1.4308 | +24 ms | 8.000 | (gated) | 10.11 |
| TP=4 PP=2 DP=1 | 0.8128 | 0.8180 | 0.8285 | +11 ms | none | 0 | 7.24 |

### 8 GPU, 8 and 16 microbatches, old 2-state gate (job 79118)

TP=4 8 ms had **0 transitions**. Superseded by 79122.

### 8 GPU, alt_8ms only after TP/DP split (job 79121)

Four `alt_8ms` runs. 8 ms times match 79122; this job did not rerun vanilla / 0 ms / 0.1 ms.

| run | median s | delay med ms | trans/rank |
| --- | ---: | ---: | ---: |
| tp2_pp2_dp2 mb=8 8ms | 11.3951 | 8.000 | 17.5 |
| tp4_pp2_dp1 mb=8 8ms | 6.7156 | 8.000 | 16.0 |
| tp2_pp2_dp2 mb=16 8ms | 22.7832 | 8.000 | 33.5 |
| tp4_pp2_dp1 mb=16 8ms | 13.4401 | 8.000 | 32.0 |

## Reproduce

From gpu2 (rsyncs this directory, then `sbatch` with stdin closed on the remote):

```bash
cd oric/gpu2_reconfig_poc
./run_tp_dp_classify.sh                         # local gpu2: TP vs DP labels
./ssh_dgx_sbatch.sh run_dgx_enroot.sbatch        # DGX 4-GPU proofs
./ssh_dgx_sbatch.sh run_dgx_s3_8gpu.sbatch       # DGX 8 GPU, both meshes, mb 8/16, vanilla/0/0.1/8
```

`run_dgx_s3_8gpu.sbatch` sets `POC_VARIANTS='vanilla alt_0ms alt_0p1ms alt_8ms'` and `POC_MICROBATCHES_LIST='8 16'`. On the DGX node itself: `enroot` + `./run_s3_8gpu_timings.sh`.
