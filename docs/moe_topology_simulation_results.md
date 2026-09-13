# MoE Topology Simulation Results

> **TLOS1/HISTORICAL — NOT TLOS2.** Current TLOS2 values and the standalone
> BATON-paper evaluation are classified in `tlos+baton/RESULTS_INDEX.md`.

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

### Wall Time by Sequence Length

| Topology | Seq 4K | Seq 8K | Seq 16K |
|----------|--------|--------|---------|
| **Switch (baseline)** | **34.97 s** | **72.69 s** | **159.61 s** |
| Expander + Reconfig | 50.32 s (+44%) | 98.11 s (+35%) | 209.04 s (+30%) |

### Switch Scaling Analysis

| Seq Length | Switch Wall Time | vs 4K |
|------------|------------------|-------|
| 4K (4096) | 34.97 s | baseline |
| 8K (8192) | 72.69 s | 2.08x |
| 16K (16384) | 159.61 s | 4.57x |

**Observation**: Wall time scales roughly linearly with sequence length (2x seq → ~2x time).

### Communication vs Compute Time (Seq 8K)

| Topology | Wall Time | Comm Time | GPU Time | Comm % |
|----------|-----------|-----------|----------|--------|
| **Switch** | 72.69 s | ~37.1 s | 35.55 s | 51% |
| Expander | 103.05 s | 67.50 s | 35.55 s | 65.5% |
| Expander + Reconfig | 110.45 s | 74.90 s | 35.55 s | 67.8% |

### Data Volume per GPU (Layer 0 Dispatch)

- **15 P2P sends** to other EP members
- **Total dispatch volume**: ~8.85 GB per GPU
- **Average message size**: ~590 MB per send
- **Total combine volume**: ~8.35 GB per GPU

### Analysis (Sequence Length Scaling)

1. **Expander is 42-52% slower than switch**: Consistent overhead across sequence lengths
2. **Switch scales linearly**: 2x sequence → 2x wall time
3. **Communication is significant portion**: 51% for switch, 65-68% for expander
4. **Reconfiguration adds 7% overhead**: 110.45s vs 103.05s (+7.2%) at 8K seq

---

## Configuration 5: TP=1, DP=16, PP=4, EP=16 - New Expander Seed 315B

**Parallelism**: 16×DP, 4×PP, 1×TP, 16×EP = 64 GPUs  
**Batch Sizes**: 4x (256), 8x (512)  
**Routes File**: `routes_16n_8d_min_hops_seed315_b.json` (new seed vs original `routes_16n_8d_min_hops.json`)  
**Reconfiguration**: 8ms uniform

### Wall Time - Individual Runs (Seed 315B)

| Run | Batch 4x | Batch 8x |
|-----|----------|----------|
| 1 | 49.98 s | 98.54 s |
| 2 | 52.42 s | 109.80 s |
| 3 | 48.56 s | 96.13 s |
| **Average** | **50.32 s** | **101.49 s** |
| Std Dev | 1.96 s (3.9%) | 7.24 s (7.1%) |

### Comparison: Seed 315B vs Original Routes

| Topology | Batch 4x | Batch 8x |
|----------|----------|----------|
| **Switch (baseline)** | **34.97 s** | **68.94 s** |
| Expander + Reconfig (original) | 51.62 s (+48%) | 102.71 s (+49%) |
| Expander + Reconfig (seed315B) | 50.32 s (+44%) | 101.49 s (+47%) |
| **Difference** | **-1.30 s (-2.5%)** | **-1.22 s (-1.2%)** |


| Topology | Time |
|----------|----------|
| **Switch (baseline)** | **34.97 s** |
| Expander + Reconfig (original) | 51.62 s (+48%) |
| Expander + Reconfig (seed315B) | 50.32 s (+44%) |
| **Difference** | **-1.30 s (-2.5%)** |
### Analysis (Seed 315B vs Original)

1. **Seed 315B is slightly faster**: -2.5% for 4x batch, -1.2% for 8x batch
2. **Difference is within variance**: Both results overlap within std dev ranges
3. **Similar overhead vs switch**: Both expander configs ~44-49% slower than switch
4. **Variance is consistent**: Both show 4-8% std dev across runs

**Conclusion**: The seed315B routes perform similarly to the original routes. The small improvement (~1-2%) is not statistically significant given the run-to-run variance.

---

## Configuration 6: TP=1, DP=16, PP=4, EP=16 - IO Bandwidth Study (Expander Seed 315B)

**Parallelism**: 16×DP, 4×PP, 1×TP, 16×EP = 64 GPUs  
**Sequence Lengths**: 8K (8192), 16K (16384)  
**Network Bandwidths**: 100 GB/s, 200 GB/s, 400 GB/s  
**Reconfiguration**: 8ms uniform  
**Routes File**: `routes_16n_8d_min_hops_seed315_b.json`  
**EP Packet Size**: 10000 (8K), 20000 (16K)

### Wall Time by Network Bandwidth - Seq 8K (% slowdown vs Switch)

| Topology | 100 GB/s | 200 GB/s | 400 GB/s |
|----------|----------|----------|----------|
| **Switch (baseline)** | **72.69 s** | **55.41 s** | **48.78 s** |
| Expander + Reconfig 8ms | 98.16 s (+35%) | 64.66 s (+17%) | 53.00 s (+9%) |

**Individual Runs (Expander + Reconfig 8ms):**

| Bandwidth (EP BW) | Run 1 | Run 2 | Average | Std Dev |
|-------------------|-------|-------|---------|---------|
| **100 GB/s (12.5)** | 98.15 s | 97.98 s | **98.16 s** | 0.12 s (0.1%) |
| **200 GB/s (25)** | 64.75 s | 64.58 s | **64.66 s** | 0.12 s (0.2%) |
| **400 GB/s (50)** | 53.07 s | 52.93 s | **53.00 s** | 0.10 s (0.2%) |

### Wall Time by Network Bandwidth - Seq 16K (% slowdown vs Switch)

| Topology | 100 GB/s | 200 GB/s | 400 GB/s |
|----------|----------|----------|----------|
| **Switch (baseline)** | **159.61 s** | **125.73 s** | **112.64 s** |
| Expander + Reconfig 8ms | 209.04 s (+31%) | 143.45 s (+14%) | 120.68 s (+7%) |

**Individual Runs (Expander + Reconfig 8ms):**

| Bandwidth (EP BW) | Run 1 | Run 2 | Average | Std Dev |
|-------------------|-------|-------|---------|---------|
| **100 GB/s (12.5)** | 209.04 s | - | **209.04 s** | - |
| **200 GB/s (25)** | 144.22 s | 142.68 s | **143.45 s** | 1.09 s (0.8%) |
| **400 GB/s (50)** | 120.71 s | 120.66 s | **120.68 s** | 0.04 s (0.0%) |

### Analysis (IO Bandwidth Scaling)

1. **Both expander and switch benefit from higher bandwidth**:
   - Switch 8K: 72.69 s → 55.41 s → 48.78 s (1.31x → 1.49x speedup)
   - Switch 16K: 159.61 s → 125.73 s → 112.64 s (1.27x → 1.42x speedup)
   - Expander 8K: 98.16 s → 64.66 s → 53.00 s (1.52x → 1.85x speedup)
   - Expander 16K: 209.04 s → 143.45 s → 120.68 s (1.46x → 1.73x speedup)
2. **Expander overhead shrinks with higher bandwidth**:
   - At 100 GB/s: +31-35% slower than switch
   - At 200 GB/s: +14-17% slower than switch
   - At 400 GB/s: **+7-9% slower than switch**
3. **Expander scales better than switch**: Expander gets 1.7-1.9x speedup vs switch's 1.4-1.5x at 400 GB/s
4. **At 400 GB/s, expander nearly matches switch**: Only 7-9% overhead with multi-hop routing

---

## Configuration 7: TP=1, DP=16, PP=4, EP=16 - Reconfiguration Time Study (Expander Seed 315B)

**Parallelism**: 16×DP, 4×PP, 1×TP, 16×EP = 64 GPUs  
**Sequence Length**: 16K (16384)  
**Network Bandwidth**: 100 GB/s (base network)  
**Reconfiguration Times**: 0ms, 0.1ms, 8ms  
**Routes File**: `routes_16n_8d_min_hops_seed315_b.json`  
**EP Packet Size**: 20000

### Wall Time by Reconfiguration Time (% slowdown vs Switch)

| Topology | Wall Time | vs Switch |
|----------|-----------|-----------|
| **Switch (baseline)** | **159.61 s** | **baseline** |
| Expander + 0ms reconfig | 208.81 s | **+30.8%** |
| Expander + 0.1ms reconfig | 208.79 s | **+30.8%** |
| Expander + 8ms reconfig | 209.04 s | **+30.9%** |

**Individual Runs:**

| Reconfig Time | Run 1 | Run 2 | Run 3 | Average | Std Dev |
|---------------|-------|-------|-------|---------|---------|
| **8ms** | 209.04 s | - | - | **209.04 s** | - |
| **0.1ms** | 210.44 s | 208.52 s | 207.40 s | **208.79 s** | 1.54 s (0.7%) |
| **0ms** | 206.43 s | 210.51 s | 209.48 s | **208.81 s** | 2.09 s (1.0%) |

### Analysis (Reconfiguration Time Impact)

1. **Switch is 31-32% faster than all expander configs**: Multi-hop routing overhead dominates
2. **Reconfiguration time has minimal impact**: 0ms, 0.1ms, 8ms all give ~209-211 s
3. **Results within run-to-run variance**: 0.7-1.0% std dev across runs
4. **Expander overhead is ~31%**: Regardless of reconfig time, expander adds ~31% overhead vs switch
5. **Reconfig time not the bottleneck**: At 16K seq length, the reconfig transitions are amortized

---

## Configuration 8: Topology Comparison - Switch vs Expander vs Direct Connect

**Date**: February 4, 2026  
**Parallelism**: 16×DP, 4×PP, 1×TP, 16×EP = 64 GPUs  
**Batch Size**: 4x (256)  
**Sequence Lengths**: 4K, 8K, 16K  
**Reconfiguration**: 8ms uniform  
**Backend**: Congestion-Aware  
**EP Packet Size**: 10000 (4K/8K), 20000 (16K)

### Topology Characteristics

| Topology | Hops | EP Links per Node | EP Bandwidth | Description |
|----------|------|-------------------|--------------|-------------|
| **Switch** | 2 | 1 (to switch) | 100 GB/s | All traffic through central switch |
| **Expander 315_b** | 1-3 | 8 | 12.5 GB/s | 8-degree expander graph, multi-hop routing |
| **Direct Connect** | 1 | 15 | 6.667 GB/s | Fully connected, direct link to every node |

### Wall Time by Sequence Length (cycles)

| Topology | Seq 4K | Seq 8K | Seq 16K |
|----------|--------|--------|---------|
| **Switch (100 GB/s)** | 34,993,270,106 | 72,691,561,769 | 159,681,990,141 |
| **Direct Connect (6.67 GB/s)** | 34,701,835,900 | 72,214,836,633 | 159,061,928,465 |
| **Expander 315_b (12.5 GB/s)** | ~49,507,412,938 | ~99,646,593,443 | ~213,114,772,720 |

### Wall Time Comparison (% vs Direct Connect baseline)

| Topology | Seq 4K | Seq 8K | Seq 16K |
|----------|--------|--------|---------|
| **Direct Connect (baseline)** | **34.70 s** | **72.21 s** | **159.06 s** |
| Switch | 34.99 s (+0.8%) | 72.69 s (+0.7%) | 159.68 s (+0.4%) |
| Expander 315_b | 49.51 s (+42.7%) | 99.65 s (+38.0%) | 213.11 s (+34.0%) |

### Individual Run Results

**Direct Connect (EP BW 6.6667 GB/s)** - Deterministic (identical across runs):

| Seq Len | Run 1 | Run 2 |
|---------|-------|-------|
| 4K | 34,701,835,900 | 34,701,835,900 |
| 8K | 72,214,836,633 | 72,214,836,633 |
| 16K | 159,061,928,465 | 159,061,928,465 |

**Switch (EP BW 100 GB/s)** - Single run:

| Seq Len | Wall Time |
|---------|-----------|
| 4K | 34,993,270,106 |
| 8K | 72,691,561,769 |
| 16K | 159,681,990,141 |

### Analysis (Topology Comparison)

1. **Direct Connect is fastest despite lowest EP bandwidth (6.67 GB/s)**:
   - Single-hop routing eliminates multi-hop latency overhead
   - 0.4-0.8% faster than switch across all sequence lengths

2. **Switch (100 GB/s) is nearly identical to Direct Connect**:
   - High bandwidth compensates for 2-hop routing
   - Only 0.4-0.8% slower than direct connect

3. **Expander is 34-43% slower despite 12.5 GB/s EP bandwidth**:
   - Multi-hop routing (1-3 hops) adds significant latency
   - Limited 8-degree connectivity creates routing bottlenecks
   - Run-to-run variance (0.6-5.7%) due to routing randomness

4. **Bandwidth vs Hops tradeoff**:
   - Direct Connect: 6.67 GB/s × 1 hop = fastest
   - Switch: 100 GB/s × 2 hops = nearly as fast (high BW compensates)
   - Expander: 12.5 GB/s × 1-3 hops = slowest (multi-hop dominates)

5. **Direct Connect results are deterministic**: Zero variance across runs (single-hop, no routing decisions)

### Speedup Summary (vs Direct Connect baseline)

| Topology | Seq 4K | Seq 8K | Seq 16K |
|----------|--------|--------|---------|
| **Direct Connect** | baseline | baseline | baseline |
| Switch | 0.99x (-0.8%) | 0.99x (-0.7%) | 1.00x (-0.4%) |
| Expander 315_b | 0.70x (-30%) | 0.72x (-28%) | 0.75x (-25%) |

---

## Configuration 9: TP=1, DP=16, PP=4, EP=16 - 3D Torus Topology (4×4×4 Ring)

**Parallelism**: 16×DP, 4×PP, 1×TP, 16×EP = 64 GPUs  
**Topology**: 3D Torus (Ring×Ring×Ring) with 4×4×4 = 64 nodes  
**Bandwidth**: 34 GB/s per dimension (1/3 of typical 100 GB/s)  
**Latency**: 500ns per hop  
**Backend**: Congestion-Aware  
**Stage**: stage4.1_numeric_pg  
**Reconfiguration**: Disabled  
**EP Bandwidth**: Using topology routing (ep-bandwidth=0)

### Torus Network Configuration

```yaml
# 3D_dims_4_4_4_torus_34gbps.yml
topology: [ Ring, Ring, Ring ]
npus_count: [ 4, 4, 4 ]
bandwidth: [ 34.0, 34.0, 34.0 ]  # GB/s per dimension
latency: [ 500.0, 500.0, 500.0 ]  # ns per dimension
```

### Wall Time by Sequence Length

| Topology | Seq 4K | Seq 8K | Seq 16K |
|----------|--------|--------|---------|
| **4×4×4 Torus (34 GB/s)** | **69.0 s** | **139.4 s** | **291.2 s** |

### Detailed Metrics

| Seq Len | Wall Time | Comm Time | GPU Time | Compute Bound |
|---------|-----------|-----------|----------|---------------|
| **4K** | 69.0 s | 67.3 s | 16.2 s | 99.66% |
| **8K** | 139.4 s | 134.1 s | 35.6 s | 99.75% |
| **16K** | 291.2 s | 268.5 s | 84.0 s | 99.82% |

### Comparison with Other Topologies (Seq 8K)

| Topology | Wall Time | vs Switch | Notes |
|----------|-----------|-----------|-------|
| **Switch (100 GB/s)** | **72.69 s** | baseline | Single switch, full BW |
| Direct Connect (6.67 GB/s) | 70.19 s | -3% | 1-hop, limited BW |
| Expander + Reconfig (12.5 GB/s) | 98.16 s | +35% | 8-degree, multi-hop |
| **4×4×4 Torus (34 GB/s)** | **139.4 s** | **+92%** | Ring topology, low BW |

### Analysis (3D Torus)

1. **Torus is ~2x slower than switch at 8K**: 139.4s vs 72.69s (+92%)
2. **Lower bandwidth is the primary factor**: 34 GB/s vs 100 GB/s (3x less bandwidth)
3. **Ring topology adds multi-hop overhead**: Worst case 2 hops per ring dimension
4. **Highly compute bound**: 99.66-99.82% compute bound despite communication overhead
5. **Linear scaling with sequence length**: 2x seq → ~2x wall time (69→139→291)
6. **Communication dominates**: Comm time is 97% of wall time (67.3/69.0 for 4K)

### Key Insights

- **Torus with 1/3 bandwidth performs worse than expander**: Even with multi-hop routing, bandwidth is the bottleneck
- **For EP-heavy MoE workloads**, direct connectivity (switch/direct connect) is preferred
- **Torus may be more suitable** for workloads with local communication patterns (e.g., 2D convolutions, stencils)
- **At equal bandwidth**, torus would still be slower than switch due to multi-hop routing

---

## Configuration 10: 3D Torus Bandwidth Scaling Study (67 GB/s, 134 GB/s)

**Date**: February 5, 2026  
**Parallelism**: 16×DP, 4×PP, 1×TP, 16×EP = 64 GPUs  
**Topology**: 3D Torus (Ring×Ring×Ring) with 4×4×4 = 64 nodes  
**Bandwidths Tested**: 34 GB/s, 67 GB/s, 134 GB/s per dimension  
**Latency**: 500ns per hop  
**Backend**: Congestion-Aware  
**Reconfiguration**: Disabled  
**EP Bandwidth**: Using topology routing (ep-bandwidth=0)

### Wall Time by Bandwidth and Sequence Length

| Bandwidth | Seq 4K | Seq 8K | Seq 16K |
|-----------|--------|--------|---------|
| **34 GB/s** | **69.0 s** | **139.4 s** | **291.2 s** |
| **67 GB/s** | **39.16 s** | **81.01 s** | **176.41 s** |
| **134 GB/s** | **27.42 s** | **58.14 s** | **131.09 s** |

### Detailed Metrics - 67 GB/s Torus

| Seq Len | Wall Time | Comm Time | GPU Time | Compute Bound |
|---------|-----------|-----------|----------|---------------|
| **4K** | 39.16 s | 34.64 s | 16.17 s | 99.66% |
| **8K** | 81.01 s | 68.79 s | 35.55 s | 99.75% |
| **16K** | 176.41 s | 139.25 s | 84.01 s | 99.82% |

### Detailed Metrics - 134 GB/s Torus

| Seq Len | Wall Time | Comm Time | GPU Time | Compute Bound |
|---------|-----------|-----------|----------|---------------|
| **4K** | 27.42 s | 19.37 s | 16.17 s | 99.66% |
| **8K** | 58.14 s | 38.85 s | 35.55 s | 99.75% |
| **16K** | 131.09 s | 79.70 s | 84.01 s | 99.82% |

### Speedup from Higher Bandwidth (vs 34 GB/s baseline)

| Bandwidth | Seq 4K | Seq 8K | Seq 16K |
|-----------|--------|--------|---------|
| **34 GB/s** | baseline | baseline | baseline |
| **67 GB/s** | 1.76x | 1.72x | 1.65x |
| **134 GB/s** | 2.52x | 2.40x | 2.22x |

### Comparison with Other Topologies (Seq 8K)

| Topology | Wall Time | vs Switch | Notes |
|----------|-----------|-----------|-------|
| **Switch (100 GB/s)** | **72.69 s** | baseline | Single switch, full BW |
| Direct Connect (6.67 GB/s) | 70.19 s | -3% | 1-hop, limited BW |
| **4×4×4 Torus (34 GB/s)** | **139.4 s** | **+92%** | Ring, low BW |
| **4×4×4 Torus (67 GB/s)** | **81.01 s** | **+11%** | Ring, medium BW |
| **4×4×4 Torus (134 GB/s)** | **58.14 s** | **-20%** | Ring, high BW |
| Expander + Reconfig (12.5 GB/s) | 98.16 s | +35% | 8-degree, multi-hop |

### Analysis (Torus Bandwidth Scaling)

1. **Bandwidth is the dominant factor for torus performance**:
   - 2x BW (34→67 GB/s): 1.65-1.76x speedup
   - 4x BW (34→134 GB/s): 2.22-2.52x speedup

2. **At 134 GB/s, torus beats switch**:
   - 134 GB/s torus: 58.14 s vs Switch: 72.69 s (-20% faster)
   - High bandwidth overcomes multi-hop routing overhead

3. **At 67 GB/s, torus is close to switch**:
   - 67 GB/s torus: 81.01 s vs Switch: 72.69 s (+11% slower)
   - Near parity with switch at 2/3 bandwidth

4. **Speedup diminishes at longer sequences**:
   - 4K: 2.52x speedup (134 vs 34 GB/s)
   - 16K: 2.22x speedup (134 vs 34 GB/s)
   - Compute overhead becomes more significant at scale

5. **Communication scales linearly with bandwidth**:
   - 34 GB/s: 134.1 s comm (8K)
   - 67 GB/s: 68.79 s comm (8K) → 1.95x reduction
   - 134 GB/s: 38.85 s comm (8K) → 3.45x reduction vs 34 GB/s

### Torus Bandwidth Crossover Point

| BW Required | Target Performance |
|-------------|-------------------|
| **~67 GB/s** | Match Switch (100 GB/s) within 15% |
| **~100 GB/s** | Match Switch exactly |
| **>134 GB/s** | Beat Switch significantly |

### Key Insights

- **Torus can outperform switch with sufficient bandwidth**: At 134 GB/s, torus is 20% faster than switch
- **Break-even is ~70-80 GB/s per dimension**: At this point torus ≈ switch performance
- **Ring topology amortizes overhead at high BW**: Multi-hop latency is hidden by transfer time
- **For budget-constrained designs**: 67 GB/s torus provides near-switch performance at lower total bandwidth

---

## Configuration 11: Llama 4 Maverick - 1024 GPU High-Scale Simulation

**Date**: February 4-5, 2026  
**Model**: Llama 4 Maverick (Interleaved Dense + MoE)  
**Total GPUs**: 1024  
**Architecture**:
- 48 total layers: 24 Dense + 24 MoE, alternating
- 128 experts with top-1 routing
- Multi-Head Latent Attention (MLA)

**Parallelism**:
- Dense layers: TP=8, DP=16, PP=8 → 8×16×8 = 1024 GPUs
- MoE layers: EP=32, DP=4, PP=8 → 32×4×8 = 1024 GPUs
- Each PP stage: 3 Dense + 3 MoE layers

**Configuration**:
- Batch size: 1024
- Sequence length: 4096
- Hidden size: 5120
- MoE intermediate size: 8192
- Token distribution: File-based (extrapolated 128-expert distribution)
- Expander: 32-node, 8-degree, seed 315, min-hop routing
- Reconfiguration: 8ms or 0.1ms uniform

### Wall Time Comparison @ 100 GB/s

| Topology | Wall Time | Comm Time | GPU Time | vs Switch |
|----------|-----------|-----------|----------|-----------|
| **Switch (baseline)** | **105.76 s** | 58.64 s | 47.99 s | baseline |
| Expander + 0.1ms Reconfig | 111.1 s | 63.22 s | 47.99 s | **+5.0%** |
| Expander + 8ms Reconfig | 111.94 s | 63.52 s | 47.99 s | **+5.8%** |

### Wall Time by Bandwidth - Full Topology Comparison

| Bandwidth | Switch | Expander 8ms | Slowdown | Expander 0.1ms | Slowdown | Torus | Slowdown |
|-----------|--------|--------------|----------|----------------|----------|-------|----------|
| **100 GB/s** | **105.76 s** | 111.94 s | **+5.8%** | 111.1 s | **+5.0%** | 143.99 s | **+36.1%** |
| **200 GB/s** | **88.04 s** | 88.67 s | **+0.7%** | 87.99 s | **~0%** | 106.97 s | **+21.5%** |
| **400 GB/s** | **79.18 s** | 79.74 s | **+0.7%** | 79.04 s | **~0%** | 88.60 s | **+11.9%** |

### Torus Configuration

Torus uses 3D Ring topology (TP=8, PP=8, DP=16 = 1024 GPUs) with bandwidth split per dimension:
- **33 GB/s** per dim corresponds to ~100 GB/s total
- **67 GB/s** per dim corresponds to ~200 GB/s total
- **133 GB/s** per dim corresponds to ~400 GB/s total

Network configs: `3D_tp8_pp8_dp16_torus_33gbps.yml`, `3D_tp8_pp8_dp16_torus_67gbps.yml`, `3D_tp8_pp8_dp16_torus_133gbps.yml`

### Speedup from Higher Bandwidth (vs 100 GB/s baseline)

| Topology | 200 GB/s | 400 GB/s |
|----------|----------|----------|
| Switch | 1.20x (17% faster) | 1.34x (25% faster) |
| Expander 8ms | 1.26x (21% faster) | 1.40x (29% faster) |
| Torus | 1.35x (26% faster) | 1.62x (38% faster) |

### Analysis (Llama 4 Maverick 1024 GPU)

1. **Expander is only 5.8% slower than switch at 100 GB/s**: Much lower overhead than Qwen2 64-GPU experiments (44-49%)
2. **At 200-400 GB/s, expander matches switch**: Only 0.7% overhead, essentially identical performance
3. **Torus overhead shrinks dramatically with bandwidth**: 36% → 22% → 12% as bandwidth increases
4. **GPU time identical across topologies**: 47.99s (compute is not affected by topology)
5. **Larger scale benefits all topologies**: The overhead shrinks from ~44% (64 GPU Qwen2) to ~6% (1024 GPU Llama4)
6. **Torus benefits most from higher bandwidth**: 1.62x speedup at 400 GB/s vs 1.34x for switch

### Key Insights

- **Scale matters**: At 1024 GPUs with Llama 4 Maverick's compute-heavy workload, topology overhead is minimal
- **Top-1 routing reduces EP traffic**: 128 experts with top-1 vs top-8 routing means less all-to-all traffic
- **Interleaved architecture amortizes overhead**: Alternating Dense/MoE layers hide some communication latency
- **Bandwidth is critical for torus**: Torus needs higher per-link bandwidth to compensate for multi-hop routing
- **At high bandwidth, all topologies converge**: Expander matches switch at 200+ GB/s; torus reaches 12% overhead at 400 GB/s

---

## Configuration 12: Mixtral 8x7B and 22B - 64 GPU Topology Comparison

**Date**: February 5, 2026  
**Models**: Mixtral 8x7B (4096 hidden), Mixtral 22B (5120 hidden)  
**Total GPUs**: 64  
**Parallelism**: 16×DP, 4×PP, 1×TP, 8×EP = 64 GPUs  
**Batch Size**: 256  
**Sequence Length**: 8192  
**Token Distribution**: File-based (8-expert distribution)  
**Backend**: Congestion-Aware  
**EP Packet Size**: 10000

### Topology Configurations

| Topology | EP Bandwidth | Notes |
|----------|--------------|-------|
| **Switch** | 100/200/400 GB/s | Single switch, 2-hop |
| **3D Torus (4×4×4)** | 34/67/134 GB/s per dim | Ring×Ring×Ring, multi-hop |
| **FC Expander (1×4×16)** | 14.3/28.6/57.1 GB/s | 8-node direct connect, 1-hop EP |

### Mixtral 8x7B Wall Time Results

| Topology | 100 GB/s | 200 GB/s | 400 GB/s |
|----------|----------|----------|----------|
| **Switch (baseline)** | **38.77 s** | **30.94 s** | **26.97 s** |
| Expander 8ms | 40.51 s (+4.5%) | 31.92 s (+3.2%) | 27.63 s (+2.4%) |
| Expander 0.1ms | 40.24 s (+3.8%) | 31.65 s (+2.3%) | 27.36 s (+1.4%) |
| Torus (34/67/134 GB/s) | 62.02 s (+60%) | 42.93 s (+39%) | 32.98 s (+22%) |

### Mixtral 22B Wall Time Results

| Topology | 100 GB/s | 200 GB/s | 400 GB/s |
|----------|----------|----------|----------|
| **Switch (baseline)** | **58.66 s** | **48.68 s** | **43.70 s** |
| Expander 8ms | 60.78 s (+3.6%) | 49.89 s (+2.5%) | 44.46 s (+1.7%) |
| Expander 0.1ms | 60.51 s (+3.2%) | 49.62 s (+1.9%) | 44.19 s (+1.1%) |
| Torus (34/67/134 GB/s) | 87.88 s (+50%) | 63.82 s (+31%) | 51.27 s (+17%) |

### Analysis (Mixtral 8x7B and 22B)

1. **Switch is fastest, followed closely by Expander**:
   - 8x7B: Expander is 1.4-4.5% slower than switch
   - 22B: Expander is 1.1-3.6% slower than switch
   - Overhead decreases at higher bandwidths

2. **Torus is significantly slower than both Switch and Expander**:
   - At 100 GB/s equivalent: +50-60% slower than switch
   - At 400 GB/s equivalent: +17-22% slower than switch
   - Multi-hop ring routing adds latency overhead

3. **Reconfiguration time impact is minimal**:
   - 8ms vs 0.1ms: Only ~0.7-1% difference
   - Reconfiguration overhead is amortized over the workload

4. **Bandwidth scaling benefits all topologies**:
   - Switch: 1.25x (8x7B) / 1.20x (22B) speedup from 100→200 GB/s
   - Expander: 1.27x (8x7B) / 1.22x (22B) speedup from 100→200 GB/s
   - Torus: 1.45x (8x7B) / 1.38x (22B) speedup from 34→67 GB/s

5. **Expander gap to Switch narrows at higher bandwidth**:
   - At 100 GB/s: 3.6-4.5% overhead
   - At 400 GB/s: 1.1-2.4% overhead
   - At very high bandwidths, Expander approaches Switch performance

### Key Insights

- **Switch topology provides best performance** for EP=8 Mixtral workloads
- **Expander is within 2-5% of Switch** and narrows the gap at higher bandwidths
- **Torus needs 134+ GB/s per dimension to approach Switch 100 GB/s performance**
- **Reconfiguration overhead is negligible** for these workloads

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
- **Configuration 6 & 7**: Date February 4, 2026, using seed315B routes
  - IO Bandwidth study: 100/200/400 GB/s network bandwidth
  - Reconfig time study: 0/0.1/8ms reconfiguration times
  - EP packet size: 10000 (8K seq), 20000 (16K seq)
- **Configuration 8**: Topology comparison (Switch vs Expander vs Direct Connect)
  - Date: February 4, 2026
  - Direct Connect uses `routes_16n_direct_connect.json` (1-hop fully connected)
  - Expander uses `routes_16n_8d_min_hops_seed315_b.json` (8-degree, multi-hop)
  - EP bandwidth: 6.667 GB/s (Direct Connect), 12.5 GB/s (Expander), 100 GB/s (Switch)
  - EP packet size: 10000 (4K/8K), 20000 (16K)
  - Direct Connect is fastest due to single-hop routing despite lowest EP bandwidth
  - Direct Connect results are deterministic (zero variance), Expander has 0.6-5.7% variance
  - 2 runs each for Direct Connect and Expander
- **Configuration 9**: 3D Torus (4×4×4 Ring) topology study
  - Date: February 4, 2026
  - Network config: `3D_dims_4_4_4_torus_34gbps.yml`
  - 34 GB/s per dimension (1/3 of typical bandwidth)
  - Congestion-aware backend, no reconfiguration
- **Configuration 10**: 3D Torus bandwidth scaling study
  - Date: February 5, 2026
  - Network configs: `3D_dims_4_4_4_torus_67gbps.yml`, `3D_dims_4_4_4_torus_134gbps.yml`
  - Bandwidths: 34, 67, 134 GB/s per dimension
  - Key finding: Torus beats switch at 134 GB/s, near-parity at 67 GB/s
- **Configuration 11**: Llama 4 Maverick 1024-GPU high-scale simulation
  - Date: February 4-5, 2026
  - Model: Llama 4 Maverick interleaved (24 Dense + 24 MoE layers)
  - Dense: TP=8, DP=16, PP=8; MoE: EP=32, DP=4, PP=8
  - 128 experts, top-1 routing
  - Token distribution: File-based (extrapolated 128-expert)
  - Expander: 32-node, 8-degree, seed 315
  - Topologies tested: Switch, Expander (8ms/0.1ms reconfig), 3D Torus
  - Bandwidths tested: 100, 200, 400 GB/s
  - Torus configs: `3D_tp8_pp8_dp16_torus_33gbps.yml` (33/67/133 GB/s per dim)
  - Key findings:
    - Expander @ 100 GB/s: **+5.8%** slowdown vs switch
    - Expander @ 200-400 GB/s: **<1%** slowdown (matches switch)
    - Torus @ 100 GB/s: **+36%** slowdown vs switch
    - Torus @ 400 GB/s: **+12%** slowdown vs switch
  - Logs: `/data/oric/moe/mlsynth_output/llama4-maverick-file-dist_16ddp_4mdp_8pp_8tp_32ep_1024B_4096S_202048V_5120d_2b_100scale/log/`
- **Configuration 12**: Mixtral 8x7B and 22B 64-GPU topology comparison
  - Date: February 5, 2026
  - Models: Mixtral 8x7B (4096 hidden), Mixtral 22B (5120 hidden)
  - Parallelism: 16×DP, 4×PP, 1×TP, 8×EP = 64 GPUs
  - Batch size: 256, Sequence length: 8192
  - Token distribution: File-based (8-expert)
  - Topologies: Switch, 3D Torus (4×4×4), FC Expander (1×4×16 with 8-node direct connect)
  - Bandwidths: 100/200/400 GB/s (Switch/Expander), 34/67/134 GB/s (Torus)
  - Reconfiguration: 8ms and 0.1ms (Expander only)
  - Key findings:
    - Switch is fastest; Expander is 1-5% slower
    - Torus is 17-60% slower than switch (multi-hop overhead)
    - Reconfiguration time has minimal impact (~0.7-1%)
    - Expander gap narrows at higher bandwidths (1-2% at 400 GB/s)
  - Logs: `extern/MLSynth/output/mixtral-moe_*/log/`, `extern/MLSynth/output/mixtral-22b-moe_*/log/`
