# Run MoE ASTRA-sim Analytical Simulation

Run a 4D MoE simulation using the analytical congestion-unaware backend.

## IMPORTANT: EP Bandwidth Parameter

For MoE simulations with EP P2P communication, you **MUST** specify the EP bandwidth:

| Parameter | Description |
|-----------|-------------|
| `--ep-bandwidth=12.5` | EP P2P bandwidth in GB/s (12.5 GB/s = 100 Gb/s) |
| `--ep-bandwidth=0` | Use topology routing (same BW as other dims, default) |

**If the user doesn't specify EP bandwidth, ASK for clarification before running.**

Common values:
- `12.5` = 100 Gb/s (typical for cross-node EP)
- `100` = 800 Gb/s (same as other dimensions)
- `0` = Use topology routing (default, same as other dims)

## IMPORTANT: Path Handling in Docker

**DO NOT use shell variables (like `${TRACE_PATH}`) inside `docker run bash -c "..."`** - they won't expand correctly inside the container.

**CORRECT:** Use literal paths directly:
```bash
docker run ... bash -c "./build/.../AstraSim... \
    --workload-configuration=extern/MLSynth/output/my-trace/stage4.1_numeric_pg/my-trace \
    ..."
```

**INCORRECT:** Using shell variables inside docker bash -c:
```bash
docker run ... bash -c "./build/.../AstraSim... \
    --workload-configuration=\${TRACE_PATH}/stage4.1_numeric_pg/... \  # FAILS!
    ..."
```

## IMPORTANT: Symlink Directories in Docker

The `extern/MLSynth/output` directory is a **symlink** to `/data/oric/moe/mlsynth_output`. Docker doesn't follow symlinks, so you **MUST mount both**:

```bash
docker run ... \
  -v "/home/ori.cohen/astra-sim-pytorch:/workspace" \
  -v "/data/oric/moe/mlsynth_output:/workspace/extern/MLSynth/output" \
  ...
```

**Without the second mount**, the container won't see the trace files!

## IMPORTANT: Running Multiple Simulations in Parallel

When running multiple simulations in parallel:

1. **Use different docker container names** for each simulation (e.g., `--name astra-sim-no-reconfig` and `--name astra-sim-reconfig`)
2. **Run each simulation in a separate Shell command** - do NOT combine them in one command
3. **Background each command** with `&` at the end

Example for parallel runs:
- First command: `docker run --name astra-sim-no-reconfig ... &`
- Second command (separate): `docker run --name astra-sim-reconfig ... &`

## Example: 64-GPU MoE P2P (No Reconfiguration, EP=12.5 GB/s)

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
mkdir -p extern/MLSynth/output/qwen2-moe-ep16-p2p_4dp_4pp_4tp_16ep_64B_4096S_151936V_3584d_2b_100scale/log && \
docker rm -f astra-sim-no-reconfig 2>/dev/null; \
docker run --rm -t \
  --name astra-sim-no-reconfig \
  --shm-size=8g \
  -v "/home/ori.cohen/astra-sim-pytorch:/workspace" \
  -w /workspace \
  astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware \
    --workload-configuration=extern/MLSynth/output/qwen2-moe-ep16-p2p_4dp_4pp_4tp_16ep_64B_4096S_151936V_3584d_2b_100scale/stage4.1_numeric_pg/qwen2-moe-ep16-p2p_4dp_4pp_4tp_16ep_64B_4096S_151936V_3584d_2b_100scale \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_4_4_4.json \
    --network-configuration=examples/network/analytical/3D_dims_4_4_4_fc.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=extern/MLSynth/output/qwen2-moe-ep16-p2p_4dp_4pp_4tp_16ep_64B_4096S_151936V_3584d_2b_100scale/stage4.1_numeric_pg/comm_groups.json \
    --bw-output-file=extern/MLSynth/output/qwen2-moe-ep16-p2p_4dp_4pp_4tp_16ep_64B_4096S_151936V_3584d_2b_100scale/log/bw_fc_no_reconfig.csv \
    --num-queues-per-dim=1 \
    --comm-scale=1.0 \
    --ep-bandwidth=12.5 \
    --enable-reconfiguration=false" 2>&1 | tee extern/MLSynth/output/qwen2-moe-ep16-p2p_4dp_4pp_4tp_16ep_64B_4096S_151936V_3584d_2b_100scale/log/fc_no_reconfig.log
```

## Example: 64-GPU MoE P2P (With Reconfiguration, EP=12.5 GB/s)

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
mkdir -p extern/MLSynth/output/qwen2-moe-ep16-p2p_4dp_4pp_4tp_16ep_64B_4096S_151936V_3584d_2b_100scale/log && \
docker rm -f astra-sim-reconfig 2>/dev/null; \
docker run --rm -t \
  --name astra-sim-reconfig \
  --shm-size=8g \
  -v "/home/ori.cohen/astra-sim-pytorch:/workspace" \
  -w /workspace \
  astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware \
    --workload-configuration=extern/MLSynth/output/qwen2-moe-ep16-p2p_4dp_4pp_4tp_16ep_64B_4096S_151936V_3584d_2b_100scale/stage8a_reconfig_after/qwen2-moe-ep16-p2p_4dp_4pp_4tp_16ep_64B_4096S_151936V_3584d_2b_100scale \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_4_4_4.json \
    --network-configuration=examples/network/analytical/3D_dims_4_4_4_fc.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=extern/MLSynth/output/qwen2-moe-ep16-p2p_4dp_4pp_4tp_16ep_64B_4096S_151936V_3584d_2b_100scale/stage8a_reconfig_after/comm_groups.json \
    --bw-output-file=extern/MLSynth/output/qwen2-moe-ep16-p2p_4dp_4pp_4tp_16ep_64B_4096S_151936V_3584d_2b_100scale/log/bw_fc_reconfig.csv \
    --num-queues-per-dim=1 \
    --comm-scale=1.0 \
    --ep-bandwidth=12.5 \
    --enable-reconfiguration=true \
    --reconfiguration-config=examples/reconfiguration/uniform_10ms.json" 2>&1 | tee extern/MLSynth/output/qwen2-moe-ep16-p2p_4dp_4pp_4tp_16ep_64B_4096S_151936V_3584d_2b_100scale/log/fc_reconfig.log
```

## Example: 64-GPU MoE Native All-to-All (No EP P2P)

For native EP All-to-All (not P2P), use `--ep-bandwidth=0` or omit the parameter:

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
mkdir -p extern/MLSynth/output/qwen2-moe_4dp_4pp_4tp_4ep_64B_4096S_151936V_3584d_2b_100scale/log && \
docker rm -f astra-sim-run 2>/dev/null; \
docker run --rm -t \
  --name astra-sim-run \
  --shm-size=8g \
  -v "/home/ori.cohen/astra-sim-pytorch:/workspace" \
  -w /workspace \
  astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware \
    --workload-configuration=extern/MLSynth/output/qwen2-moe_4dp_4pp_4tp_4ep_64B_4096S_151936V_3584d_2b_100scale/stage8a_reconfig_after/qwen2-moe_4dp_4pp_4tp_4ep_64B_4096S_151936V_3584d_2b_100scale \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_4_4_4.json \
    --network-configuration=examples/network/analytical/3D_dims_4_4_4_fc.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=extern/MLSynth/output/qwen2-moe_4dp_4pp_4tp_4ep_64B_4096S_151936V_3584d_2b_100scale/stage8a_reconfig_after/comm_groups.json \
    --bw-output-file=extern/MLSynth/output/qwen2-moe_4dp_4pp_4tp_4ep_64B_4096S_151936V_3584d_2b_100scale/log/bw_fc_reconfig.csv \
    --num-queues-per-dim=1 \
    --comm-scale=1.0 \
    --enable-reconfiguration=true \
    --reconfiguration-config=examples/reconfiguration/uniform_10ms.json" 2>&1 | tee extern/MLSynth/output/qwen2-moe_4dp_4pp_4tp_4ep_64B_4096S_151936V_3584d_2b_100scale/log/fc_reconfig.log
```

## Example: 1D Single Switch Simulation (Congestion-Aware)

For single switch topology simulation using `stage9_single_switch/` traces:

- Uses **Congestion_Aware** backend (not Unaware)
- Uses `1D_64npus_shared_switch.yml` network config
- Uses `1D_64npus.json` system config
- All traffic goes through dimension 0 (single switch)

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
mkdir -p /data/oric/moe/mlsynth_output/<trace_name>/log && \
docker rm -f astra-sim-switch 2>/dev/null; \
docker run --rm -t \
  --name astra-sim-switch \
  --shm-size=8g \
  -v "/home/ori.cohen/astra-sim-pytorch:/workspace" \
  -v "/data/oric/moe/mlsynth_output:/workspace/extern/MLSynth/output" \
  -w /workspace \
  astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
    --workload-configuration=extern/MLSynth/output/<trace_name>/stage9_single_switch/<trace_name> \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/1D_64npus.json \
    --network-configuration=examples/network/analytical/1D_64npus_shared_switch.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=extern/MLSynth/output/<trace_name>/stage9_single_switch/comm_groups.json \
    --ep-bandwidth=100.0 \
    --no-bw-recording=true \
    --enable-reconfiguration=false \
    --ep-main-topo-split=true \
    --ep-packet-size=10000 \
    --link-random-queue=true" 2>&1 | tee /data/oric/moe/mlsynth_output/<trace_name>/log/switch_1d.log
```

### Concrete Example: TP1 DP16 4x batch

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
mkdir -p /data/oric/moe/mlsynth_output/qwen2-moe-ep16-p2p-file-dist-tp1-dp16-4xbatch_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale/log && \
docker rm -f astra-sim-switch-tp1-4x 2>/dev/null; \
docker run --rm -t \
  --name astra-sim-switch-tp1-4x \
  --shm-size=8g \
  -v "/home/ori.cohen/astra-sim-pytorch:/workspace" \
  -v "/data/oric/moe/mlsynth_output:/workspace/extern/MLSynth/output" \
  -w /workspace \
  astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
    --workload-configuration=extern/MLSynth/output/qwen2-moe-ep16-p2p-file-dist-tp1-dp16-4xbatch_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale/stage9_single_switch/qwen2-moe-ep16-p2p-file-dist-tp1-dp16-4xbatch_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/1D_64npus.json \
    --network-configuration=examples/network/analytical/1D_64npus_shared_switch.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=extern/MLSynth/output/qwen2-moe-ep16-p2p-file-dist-tp1-dp16-4xbatch_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale/stage9_single_switch/comm_groups.json \
    --ep-bandwidth=100.0 \
    --no-bw-recording=true \
    --enable-reconfiguration=false \
    --ep-main-topo-split=true \
    --ep-packet-size=10000 \
    --link-random-queue=true" 2>&1 | tee /data/oric/moe/mlsynth_output/qwen2-moe-ep16-p2p-file-dist-tp1-dp16-4xbatch_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale/log/switch_tp1_dp16_4x.log
```

## Example: 3D Torus Topology (1024 GPUs: TP=8, PP=8, DP=16)

For 3D torus topology simulation using `stage4.1_numeric_pg/` traces:

- Uses **Congestion_Aware** backend
- Uses Ring topology in each dimension (torus = ring per dim)
- Bandwidth is split between dimensions in a torus
- Uses `3D_ring_dims_8_8_16.json` system config
- Uses `3D_tp8_pp8_dp16_torus_*.yml` network configs

### Available Torus Network Configs

| Config File | Bandwidth per Dim |
|-------------|-------------------|
| `3D_tp8_pp8_dp16_torus_33gbps.yml` | 33.3 GB/s |
| `3D_tp8_pp8_dp16_torus_67gbps.yml` | 66.7 GB/s |
| `3D_tp8_pp8_dp16_torus_133gbps.yml` | 133.3 GB/s |

### Template Command

```bash
docker run --rm -t \
  --name astra-sim-torus_<BW>gb \
  --shm-size=8g \
  -v "/home/ori.cohen/astra-sim-pytorch:/workspace" \
  -v "/data/oric/moe/mlsynth_output:/workspace/extern/MLSynth/output" \
  -w /workspace \
  astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
    --workload-configuration=extern/MLSynth/output/<trace_name>/stage4.1_numeric_pg/<trace_name> \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_8_8_16.json \
    --network-configuration=examples/network/analytical/3D_tp8_pp8_dp16_torus_<BW>gbps.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=extern/MLSynth/output/<trace_name>/stage4.1_numeric_pg/comm_groups.json \
    --no-bw-recording=true \
    --enable-reconfiguration=false \
    --ep-main-topo-split=true \
    --ep-packet-size=10000 \
    --link-random-queue=true" 2>&1 > /data/oric/moe/mlsynth_output/<trace_name>/log/torus_1024gpu_<BW>.log
```

### Concrete Example: Llama4 1024-GPU Torus at 33 GB/s

```bash
docker run --rm -t \
  --name astra-sim-torus_33gb \
  --shm-size=8g \
  -v "/home/ori.cohen/astra-sim-pytorch:/workspace" \
  -v "/data/oric/moe/mlsynth_output:/workspace/extern/MLSynth/output" \
  -w /workspace \
  astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
    --workload-configuration=extern/MLSynth/output/llama4-maverick-file-dist_16ddp_4mdp_8pp_8tp_32ep_1024B_4096S_202048V_5120d_2b_100scale/stage4.1_numeric_pg/llama4-maverick-file-dist_16ddp_4mdp_8pp_8tp_32ep_1024B_4096S_202048V_5120d_2b_100scale \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_8_8_16.json \
    --network-configuration=examples/network/analytical/3D_tp8_pp8_dp16_torus_33gbps.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=extern/MLSynth/output/llama4-maverick-file-dist_16ddp_4mdp_8pp_8tp_32ep_1024B_4096S_202048V_5120d_2b_100scale/stage4.1_numeric_pg/comm_groups.json \
    --no-bw-recording=true \
    --enable-reconfiguration=false \
    --ep-main-topo-split=true \
    --ep-packet-size=10000 \
    --link-random-queue=true" 2>&1 > /data/oric/moe/mlsynth_output/llama4-maverick-file-dist_16ddp_4mdp_8pp_8tp_32ep_1024B_4096S_202048V_5120d_2b_100scale/log/torus_1024gpu_33.log
```

### Concrete Example: Llama4 1024-GPU Torus at 67 GB/s

```bash
docker run --rm -t \
  --name astra-sim-torus_67gb \
  --shm-size=8g \
  -v "/home/ori.cohen/astra-sim-pytorch:/workspace" \
  -v "/data/oric/moe/mlsynth_output:/workspace/extern/MLSynth/output" \
  -w /workspace \
  astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
    --workload-configuration=extern/MLSynth/output/llama4-maverick-file-dist_16ddp_4mdp_8pp_8tp_32ep_1024B_4096S_202048V_5120d_2b_100scale/stage4.1_numeric_pg/llama4-maverick-file-dist_16ddp_4mdp_8pp_8tp_32ep_1024B_4096S_202048V_5120d_2b_100scale \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_8_8_16.json \
    --network-configuration=examples/network/analytical/3D_tp8_pp8_dp16_torus_67gbps.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=extern/MLSynth/output/llama4-maverick-file-dist_16ddp_4mdp_8pp_8tp_32ep_1024B_4096S_202048V_5120d_2b_100scale/stage4.1_numeric_pg/comm_groups.json \
    --no-bw-recording=true \
    --enable-reconfiguration=false \
    --ep-main-topo-split=true \
    --ep-packet-size=10000 \
    --link-random-queue=true" 2>&1 > /data/oric/moe/mlsynth_output/llama4-maverick-file-dist_16ddp_4mdp_8pp_8tp_32ep_1024B_4096S_202048V_5120d_2b_100scale/log/torus_1024gpu_67.log
```

### Concrete Example: Llama4 1024-GPU Torus at 133 GB/s

```bash
docker run --rm -t \
  --name astra-sim-torus_133gb \
  --shm-size=8g \
  -v "/home/ori.cohen/astra-sim-pytorch:/workspace" \
  -v "/data/oric/moe/mlsynth_output:/workspace/extern/MLSynth/output" \
  -w /workspace \
  astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
    --workload-configuration=extern/MLSynth/output/llama4-maverick-file-dist_16ddp_4mdp_8pp_8tp_32ep_1024B_4096S_202048V_5120d_2b_100scale/stage4.1_numeric_pg/llama4-maverick-file-dist_16ddp_4mdp_8pp_8tp_32ep_1024B_4096S_202048V_5120d_2b_100scale \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_8_8_16.json \
    --network-configuration=examples/network/analytical/3D_tp8_pp8_dp16_torus_133gbps.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=extern/MLSynth/output/llama4-maverick-file-dist_16ddp_4mdp_8pp_8tp_32ep_1024B_4096S_202048V_5120d_2b_100scale/stage4.1_numeric_pg/comm_groups.json \
    --no-bw-recording=true \
    --enable-reconfiguration=false \
    --ep-main-topo-split=true \
    --ep-packet-size=10000 \
    --link-random-queue=true" 2>&1 > /data/oric/moe/mlsynth_output/llama4-maverick-file-dist_16ddp_4mdp_8pp_8tp_32ep_1024B_4096S_202048V_5120d_2b_100scale/log/torus_1024gpu_133.log
```

## Reconfiguration Config Files

Available in `examples/reconfiguration/`:

| Config File | Description | Optimized Pairs |
|-------------|-------------|-----------------|
| `uniform_8ms.json` | All transitions 8ms | none |
| `uniform_10ms.json` | All transitions 10ms | none |
| `moe_optimized.json` | EP transitions fast | PP-EP, TP-EP (0.1ms) |
| `ep_tp_only_optimized.json` | Only TP-EP fast | TP-EP (0.1ms) |
| `tp_pp_optimized.json` | Only PP-TP fast | PP-TP (0.1ms) |
| `tp_pp_tp_ep_optimized.json` | PP-TP and TP-EP fast | PP-TP, TP-EP (0.1ms) |
| `zero_reconfig.json` | All transitions 0ms | all (instant) |

**Note:** If `--reconfiguration-config` is not specified, defaults to 10ms for all transitions.

## Dimension Mapping

For 4D parallelism (used in config files):
- **1** = DP (Data Parallel)
- **2** = PP (Pipeline Parallel)
- **3** = TP (Tensor Parallel)
- **4** = EP (Expert Parallel)

## Key Parameters

| Parameter | Description |
|-----------|-------------|
| `--workload-configuration` | Path prefix to trace files |
| `--system-configuration` | Use `mlsynth_roofline/` configs for roofline-enabled |
| `--network-configuration` | Use `_fc.yml` for fully-connected topology |
| `--comm-group-configuration` | From `stage8a_reconfig_after/comm_groups.json` |
| `--bw-output-file` | Output CSV for bandwidth data (required unless `--no-bw-recording`) |
| `--no-bw-recording` | Disable BW recording for faster simulation (default: true) |
| `--ep-bandwidth` | **EP P2P bandwidth in GB/s (12.5 = 100Gb/s, 0 = use topology)** |
| `--enable-reconfiguration` | true/false to enable dimension reconfiguration |
| `--reconfiguration-config` | JSON file with per-dimension-pair reconfig times |

## EP Traffic Splitting & Shuffling (Congestion-Aware Only)

For improved congestion modeling with EP traffic, use these flags with **Congestion_Aware** backend only:

| Parameter | Description |
|-----------|-------------|
| `--ep-main-topo-split=true` | Split EP transfers into smaller packets (default: false) |
| `--ep-packet-size=10000` | Packet size in KB for splitting (10000 = 10MB packets) |
| `--link-random-queue=true` | Shuffle packet ordering at links for better interleaving (default: false) |

**When to use:**
- Use `--ep-main-topo-split=true` + `--ep-packet-size=10000` to split large EP transfers into 10MB packets
- Use `--link-random-queue=true` to interleave packets from different sources at congested links
- Both flags together provide more realistic congestion modeling for EP all-to-all traffic

**Note:** These flags only work with `AstraSim_Analytical_Congestion_Aware`, not the Unaware backend.

## Fast Mode (No BW Recording)

**Unless the user asks for bw recording, use faster simulation without bandwidth plots**, use `--no-bw-recording=true`:

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
mkdir -p extern/MLSynth/output/qwen2-moe-ep16-p2p_4dp_4pp_4tp_16ep_64B_4096S_151936V_3584d_2b_100scale/log && \
docker rm -f astra-sim-run 2>/dev/null; \
docker run --rm -t \
  --name astra-sim-run \
  --shm-size=8g \
  -v "/home/ori.cohen/astra-sim-pytorch:/workspace" \
  -w /workspace \
  astra-sim:latest \
  bash -c "./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware \
    --workload-configuration=extern/MLSynth/output/qwen2-moe-ep16-p2p_4dp_4pp_4tp_16ep_64B_4096S_151936V_3584d_2b_100scale/stage8a_reconfig_after/qwen2-moe-ep16-p2p_4dp_4pp_4tp_16ep_64B_4096S_151936V_3584d_2b_100scale \
    --system-configuration=examples/system/native_collectives/mlsynth_roofline/3D_ring_dims_4_4_4.json \
    --network-configuration=examples/network/analytical/3D_dims_4_4_4_fc.yml \
    --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
    --comm-group-configuration=extern/MLSynth/output/qwen2-moe-ep16-p2p_4dp_4pp_4tp_16ep_64B_4096S_151936V_3584d_2b_100scale/stage8a_reconfig_after/comm_groups.json \
    --no-bw-recording=true \
    --num-queues-per-dim=1 \
    --comm-scale=1.0 \
    --ep-bandwidth=12.5 \
    --enable-reconfiguration=true \
    --reconfiguration-config=examples/reconfiguration/uniform_10ms.json" 2>&1 | tee extern/MLSynth/output/qwen2-moe-ep16-p2p_4dp_4pp_4tp_16ep_64B_4096S_151936V_3584d_2b_100scale/log/fc_reconfig.log
```

This skips:
- BW CSV file creation (`--bw-output-file` not needed)
- Per-operation bandwidth attribute extraction  
- Bandwidth timeseries post-processing

**Note:** Without BW recording, you cannot use `/extract_moe_bw` to generate bandwidth plots.

## Results Summary (Qwen2-MoE 4x4x4x4)

| Configuration | Wall Time | Overhead vs No Reconfig |
|---------------|-----------|-------------------------|
| No reconfiguration | 9.34 sec | baseline |
| PP-TP + TP-EP opt | 9.67 sec | +3.6% |
| MoE optimized | 9.70 sec | +3.8% |
| EP-TP only | 10.00 sec | +7.1% |
| TP-PP only | 14.10 sec | +51.0% |
| Uniform 10ms | 14.43 sec | +54.5% |

**Key finding:** TP↔EP (3_4) is the dominant bottleneck for MoE workloads.
