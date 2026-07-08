# Shared-Switch File-Distribution Packet-Size Sweep

This sweep uses only the DeepSeek-V3 file-based expert distribution. Both
workloads use top-k 8 dispatch, 5,120 tokens per GPU, 256 experts, hidden size
7,168, BF16, seed `0xdeadbeef`, and a 100 GB/s shared switch. The 32-GPU trace
repeats the distribution file's 16 rank profiles using the generator's modulo
mapping.

| GPU count | 100 KiB | 500 KiB | 1,000 KiB | 5,000 KiB | 10,000 KiB |
|---:|---:|---:|---:|---:|---:|
| 16 | **4.866048 ms** | 4.877598 ms | 4.905881 ms | 5.062634 ms | 5.605763 ms |
| 32 | **5.679507 ms** | 5.723498 ms | 5.747949 ms | 6.125784 ms | 6.479537 ms |

For this range, wall time increases monotonically with packet size. Moving
from 10,000 KiB to 100 KiB improves wall time by 13.20% at 16 GPUs and 12.35%
at 32 GPUs. Packet size changes scheduling in ASTRA-sim, not transferred bytes.

The 16-GPU trace is the original documented `fmtx_reg` file-distribution
workload. The generated 32-GPU trace, raw logs, and `results.csv` are retained
in this directory.

Reproduce with:

```bash
./oric/microbench/generalized_expander/run_switch_file_distribution_packet_sweep.sh
```
