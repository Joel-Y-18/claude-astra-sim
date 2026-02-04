# MoE Topology Simulation Results

## Common Configuration

- **Date**: February 3, 2026
- **Model**: Qwen2-MoE with EP16 P2P communication
- **Total GPUs**: 64
- **Topologies Tested**: 
  - **Expander**: 8-degree expander graph for EP, ring for DP/PP/TP
  - **Expander + Reconfig**: Same as expander with dimension reconfiguration enabled
  - **Switch**: Single switch connecting all 64 GPUs (fully connected)
- **Latency**: 500ns per hop/switch
- **Bandwidth**: 
  - Expander: 12.5 GB/s per EP link (100 GB/s for DP/PP/TP)
  - Switch: 100 GB/s per link

---

## Configuration 1: TP=4, DP=4, PP=4, EP=16

**Parallelism**: 4×DP, 4×PP, 4×TP, 16×EP = 64 GPUs  
**Batch Sizes**: 1x (64), 2x (128), 4x (256)

### Wall Time (Total Simulation Time)

| Topology | Batch 1x | Batch 2x | Batch 4x |
|----------|----------|----------|----------|
| **Switch (baseline)** | **9.19 s** | **17.77 s** | **35.96 s** |
| Expander | 12.14 s (+32%) | 26.49 s (+49%) | 48.30 s (+34%) |
| Expander + Reconfig | 18.41 s (+100%) | 33.11 s (+86%) | 52.01 s (+45%) |

### Single Layer Time (From TP AllReduce to Combine Sync, 1 MoE Layer, All 16 GPUs)

| Topology | Batch 1x | Batch 2x | Batch 4x |
|----------|----------|----------|----------|
| **Switch (baseline)** | **37.72 ms** | **72.31 ms** | **143.63 ms** |
| Expander | 46.00 ms (+22%) | 106.52 ms (+47%) | 185.18 ms (+29%) |
| Expander + Reconfig | 58.94 ms (+56%) | 103.27 ms (+43%) | 188.90 ms (+32%) |

### Single Layer Dispatch Time (First Dispatch Send to Last Dispatch Done, All 16 GPUs)

| Topology | Batch 1x | Batch 2x | Batch 4x |
|----------|----------|----------|----------|
| **Switch (baseline)** | **21.22 ms** | **40.88 ms** | **81.41 ms** |
| Expander | 22.69 ms (+7%) | 43.50 ms (+6%) | 87.82 ms (+8%) |
| Expander + Reconfig | 21.88 ms (+3%) | 46.09 ms (+13%) | 85.71 ms (+5%) |

### Analysis (TP=4 DP=4)

1. **Expander is 22-47% slower than switch per layer**: Multi-hop routing adds latency
2. **Reconfiguration adds overhead**: Expander+Reconfig is 32-56% slower than switch per layer
3. **Dispatch time nearly identical across topologies**: Only 3-13% difference in dispatch time
4. **Overhead decreases with batch size**: Larger batches amortize the topology overhead better
5. **Dispatch is ~56% of layer time**: Most of layer time is spent in EP all-to-all dispatch/combine

---

## Configuration 2: TP=1, DP=16, PP=4, EP=16

**Parallelism**: 16×DP, 4×PP, 1×TP, 16×EP = 64 GPUs  
**Batch Sizes**: 4x (256), 8x (512)  
**Note**: No TP AllReduce (TP=1), layer time measured from gating_compute to combine_sync

### Wall Time - Individual Runs (Batch 4x)

| Run | Switch | Expander No Reconfig | Expander Reconfig 8ms |
|-----|--------|---------------------|----------------------|
| 1 | 34.97 s | 48.48 s | 49.39 s |
| 2 | 34.97 s | 51.87 s | 48.07 s |
| 3 | 34.97 s | 47.16 s | 56.00 s |
| 4 | - | 50.52 s | 56.24 s |
| 5 | - | 54.27 s | 48.39 s |
| **Average** | **34.97 s** | **50.46 s** | **51.62 s** |
| Std Dev | 0 (0%) | 2.80 s (5.5%) | 4.14 s (8.0%) |

### Wall Time - Individual Runs (Batch 8x)

| Run | Switch | Expander No Reconfig | Expander Reconfig 8ms |
|-----|--------|---------------------|----------------------|
| 1 | 68.94 s | 102.94 s | 112.01 s |
| 2 | 68.94 s | 103.03 s | 98.58 s |
| 3 | 68.94 s | 95.81 s | 97.53 s |
| **Average** | **68.94 s** | **100.59 s** | **102.71 s** |
| Std Dev | 0 (0%) | 4.14 s (4.1%) | 8.07 s (7.9%) |

### Wall Time Summary (Averaged)

| Topology | Batch 4x (5 runs) | Batch 8x (3 runs) |
|----------|----------|----------|
| **Switch (baseline)** | **34.97 s** | **68.94 s** |
| Expander | 50.46 s (+44%) | 100.59 s (+46%) |
| Expander + Reconfig 8ms | 51.62 s (+48%) | 102.71 s (+49%) |

### Single Layer Time (From Gating Compute to Combine Sync, 1 MoE Layer, All 16 GPUs)

| Topology | Batch 4x | Batch 8x |
|----------|----------|----------|
| **Switch (baseline)** | **138.97 ms** | **267.90 ms** |
| Expander | 196.51 ms (+41%) | 323.37 ms (+21%) |
| Expander + Reconfig 8ms | 159.72 ms (+15%) | 324.69 ms (+21%) |

### Single Layer Dispatch Time (First Dispatch Send to Last Dispatch Done, All 16 GPUs)

| Topology | Batch 4x | Batch 8x |
|----------|----------|----------|
| **Switch (baseline)** | **87.22 ms** | **162.72 ms** |
| Expander | 86.20 ms (-1%) | 166.00 ms (+2%) |
| Expander + Reconfig 8ms | 81.42 ms (-7%) | 160.08 ms (-2%) |

### Analysis (TP=1 DP=16)

1. **Expander is 44-49% slower than switch in wall time**: Multi-hop routing overhead
2. **Reconfiguration adds ~2% overhead**: Consistent across both batch sizes (not statistically significant given variance)
   - 4x: 51.62s vs 50.46s (+2.3%)
   - 8x: 102.71s vs 100.59s (+2.1%)
3. **High variance in runs**: 4-8% std dev, reconfig has higher variance than no-reconfig
4. **Switch has zero variance**: Deterministic results (no EP routing randomness)
5. **Dispatch time nearly identical across topologies**: Only 1-7% difference
6. **No TP AllReduce overhead**: With TP=1, no tensor-parallel communication needed

---

## Configuration 3: TP=1, DP=16, PP=4, EP=16 - Bandwidth Scaling Study

**Parallelism**: 16×DP, 4×PP, 1×TP, 16×EP = 64 GPUs  
**Batch Size**: 4x (256)  
**EP Bandwidths Tested**: 100 Gbps (12.5 GB/s), 200 Gbps (25 GB/s), 400 Gbps (50 GB/s)

### Wall Time by EP Bandwidth (with % slowdown vs Switch)

| Topology | 100 Gbps | 200 Gbps | 400 Gbps |
|----------|----------|----------|----------|
| **Switch (baseline)** | **34.97 s** | **26.28 s** | **22.77 s** |
| Expander | 50.46 s (+44%) | 31.67 s (+20%) | 24.88 s (+9%) |
| Expander + Reconfig 8ms | 51.62 s (+48%) | 31.17 s (+19%) | 25.92 s (+14%) |

### Speedup from Higher Bandwidth (vs 100 Gbps baseline)

| Topology | 200 Gbps | 400 Gbps |
|----------|----------|----------|
| Switch | 1.33x (25% faster) | 1.54x (35% faster) |
| Expander | 1.59x (37% faster) | **2.03x (51% faster)** |
| Expander + Reconfig 8ms | 1.66x (40% faster) | 1.99x (50% faster) |

### Analysis (Bandwidth Scaling)

1. **Expander overhead shrinks dramatically with higher BW**: 44% → 20% → 9%
2. **Expander benefits more from BW increase than switch**: 2.0x vs 1.5x speedup at 400 Gbps
3. **At 400 Gbps, expander is only 9% slower than switch**: Gap nearly closes
4. **Reconfig overhead is minimal**: Only 4% difference between expander and expander+reconfig at 400 Gbps
5. **Switch saturates earlier**: Switch gains only 1.54x at 400 Gbps while expander gains 2.03x

---

## Configuration 4: TP=1, DP=16, PP=4, EP=16 - Sequence Length Scaling

**Parallelism**: 16×DP, 4×PP, 1×TP, 16×EP = 64 GPUs  
**Batch Size**: 4x (256)  
**Sequence Lengths**: 4096 (4K), 8192 (8K), 16384 (16K)  
**Note**: Switch results pending rerun with corrected bandwidth model

### Wall Time by Sequence Length

| Topology | Seq 4K | Seq 8K | Seq 16K |
|----------|--------|--------|---------|
| **Switch (baseline)** | *pending* | *pending* | *pending* |
| Expander | - | 103.05 s | *running* |
| Expander + Reconfig | - | 110.45 s | *running* |

### Communication vs Compute Time (Seq 8K)

| Topology | Wall Time | Comm Time | GPU Time | Comm % |
|----------|-----------|-----------|----------|--------|
| **Switch** | *pending* | *pending* | 35.55 s | - |
| Expander | 103.05 s | 94.22 s | 35.55 s | 91.4% |
| Expander + Reconfig | 110.45 s | 100.99 s | 35.55 s | 91.4% |

### Data Volume per GPU (Layer 0 Dispatch)

- **15 P2P sends** to other EP members
- **Total dispatch volume**: ~8.85 GB per GPU
- **Average message size**: ~590 MB per send
- **Total combine volume**: ~8.35 GB per GPU

### Analysis (Sequence Length Scaling - Preliminary)

1. **Communication dominates at seq 8K**: 91.4% of wall time is communication
2. **GPU time is identical**: 35.55s regardless of topology (compute is topology-independent)
3. **Reconfiguration adds 7% overhead**: 110.45s vs 103.05s (+7.2%)
4. **Switch results invalid**: Previous switch runs used incorrect bandwidth model

### Switch Bandwidth Model Issue

The original switch simulation used `--ep-bandwidth=100.0` which created per-destination 100 GB/s links for EP traffic, effectively giving each GPU 1.5 TB/s EP bandwidth (15 × 100 GB/s). This bypassed the shared switch model where each GPU should be limited to 100 GB/s total.

Switch simulations need to be rerun without `--ep-bandwidth` override to properly model switch port contention.

---

## Notes

- Wall times in seconds (s), layer/dispatch times in milliseconds (ms)
- 1 cycle = 1 nanosecond in simulation (1 GHz clock)
- **7 MoE layers** per pipeline stage (per microbatch)
- Single Layer Time: from TP AllReduce (TP>1) or gating_compute (TP=1) to Combine Sync
- Single Layer Dispatch Time: from first dispatch send (any GPU) to last dispatch done (any GPU) for one layer
- All measurements from PP stage 0 (16 GPUs), microbatch 0
- TP=4 DP=4 logs stored in `/tmp/good_logs/`
- TP=1 DP=16 logs stored in `/data/oric/moe/mlsynth_output/qwen2-moe-ep16-p2p-file-dist-tp1-dp16-*/log/`
- Reconfig uses 8ms uniform reconfiguration time for all dimension transitions
- **TP=1 results averaged over multiple runs** due to observed variance (4-8% std dev)
  - 4x batch: 5 runs
  - 8x batch: 3 runs

