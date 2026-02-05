# EP Expander Routing - Isolated PP Stage Implementation

## Overview

This document describes the implementation for Expert Parallel (EP) communication using expander routing with **physically isolated** EP topologies per Pipeline Parallel (PP) stage.

## Architecture

### Main Topology (TP, PP, DP)

- **3D Fully Connected** topology with 64 GPUs
- Dimensions: TP (4) × PP (4) × DP (4)
- Bandwidth: **100 GB/s** per dimension (from config file)
- Used for: TP all-reduce, PP point-to-point, DP all-reduce

### EP Topology (Separate from Main)

- **One EpExpanderTopology instance per PP stage** (4 total)
- Each instance has **16 Device objects** (virtual IDs 0-15)
- Bandwidth: **12.5 GB/s** per link (from `--ep-bandwidth`)
- Routes loaded from JSON file, constrain which paths are allowed
- **Complete physical isolation**: no contention between PP stages

### PP Stage Groups

Each PP stage has 16 GPUs forming an EP group:

| PP Stage | Physical GPUs | Virtual IDs |
|----------|---------------|-------------|
| PP0 | 0,1,2,3,16,17,18,19,32,33,34,35,48,49,50,51 | 0-15 |
| PP1 | 4,5,6,7,20,21,22,23,36,37,38,39,52,53,54,55 | 0-15 |
| PP2 | 8,9,10,11,24,25,26,27,40,41,42,43,56,57,58,59 | 0-15 |
| PP3 | 12,13,14,15,28,29,30,31,44,45,46,47,60,61,62,63 | 0-15 |

## Implementation

### 1. Create Separate EP Topologies (main.cc)

```cpp
// Create a SEPARATE expander topology for EACH PP stage
std::vector<std::shared_ptr<EpExpanderTopology>> ep_topologies;
for (int pp = 0; pp < pp_size; pp++) {
    auto ep_topo = std::make_shared<EpExpanderTopology>(
        ep_routes_file, ep_bandwidth, 0);  // 12.5 GB/s
    ep_topologies.push_back(ep_topo);
}
```

### 2. Select Correct Topology (CongestionAwareNetworkApi.cc)

```cpp
// Get the PP stage for this source GPU
int pp_stage = gpu_to_pp_stage_map[src];

// Use THIS PP stage's dedicated expander topology
auto& ep_topology = ep_expander_topologies[pp_stage];
```

### 3. Send Through EP Topology

```cpp
// Get route from expander (virtual IDs 0-15)
auto all_routes = ep_topology->get_all_routes_with_permutation(
    src_local, dst_local, layer_id);

// Send through EP topology (NOT main topology!)
auto chunk = std::make_unique<Chunk>(count, all_routes[0], callback, arg);
ep_topology->send(std::move(chunk));  // Uses 12.5 GB/s links
```

## Key Points

### Why Separate Topologies?

1. **Physical isolation**: Each PP stage's EpExpanderTopology has its own Device objects
2. **No contention**: PP0's Device[3] is different from PP1's Device[3]
3. **Correct bandwidth**: EP traffic uses 12.5 GB/s links (from `--ep-bandwidth`)
4. **Simple implementation**: No virtual-to-physical route conversion needed

### Traffic Flow

| Traffic Type | Topology Used | Bandwidth | Routing |
|--------------|---------------|-----------|---------|
| TP all-reduce | Main FC | 100 GB/s | Direct |
| PP point-to-point | Main FC | 100 GB/s | Direct |
| DP all-reduce | Main FC | 100 GB/s | Direct |
| EP dispatch/combine | EP expander (per PP) | 12.5 GB/s | Expander routes |

### Mapping

Physical GPU → Virtual Local ID (for expander lookup):
- `gpu_to_local_map[gpu_id]` → local ID (0-15)

Physical GPU → PP Stage (for topology selection):
- `gpu_to_pp_stage_map[gpu_id]` → pp_stage (0-3)

## Command Line Parameters

```bash
--ep-routes-file <path>   # Path to EP routes JSON file
--ep-bandwidth <GB/s>     # EP bandwidth per link (e.g., 12.5)
--ep-packet-size <KB>     # Optional: packet size for pipelining (default: 100)
```

The TP and PP sizes are automatically derived from the network configuration:
- **TP size**: `npus_count[0]` (first dimension)
- **PP size**: `npus_count[1]` (second dimension)

Example network config (`4D_dims_4_4_4_16.yml`):
```yaml
topology: [ FullyConnected, FullyConnected, FullyConnected, Switch ]
npus_count: [ 4, 4, 4, 1 ]  # TP=4, PP=4, DP=4, EP=1
bandwidth: [ 100.0, 100.0, 100.0, 100.0 ]
```

Example command:
```bash
./AstraSim_Analytical_Congestion_Aware \
    --network-configuration 4D_dims_4_4_4_16.yml \
    --ep-bandwidth 12.5 \
    --ep-routes-file routes_16n_8d_min_hops.json \
    ...
```

## Memory Usage

Each EpExpanderTopology instance contains:
- 16 Device objects
- ~64 Link objects (8 neighbors per node)
- Route map (from JSON)

With 4 PP stages: 4 × (16 devices + 64 links + routes) ≈ a few MB total.

**This is NOT a memory concern** - the previous 64GB issue was a bug, not inherent to this approach.

## Expected Behavior

- EP dispatch time: ~20ms (with 12.5 GB/s, multi-hop routing)
- Each PP stage's traffic is physically isolated
- TP/DP/PP traffic unchanged (direct FC routing at 100 GB/s)
- Per-layer permutation works (randomizes virtual ID assignment per layer)
