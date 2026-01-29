# MoE MLSynth Integration Plan

## Overview

Integrate profiled MoE traffic distributions into MLSynth with 4D parallelism (TP/PP/DP/EP), 1F1B scheduling, and compare switch vs expander-graph topologies in ASTRA-sim.

## Current State

| Component | Status | Location |
|-----------|--------|----------|
| Profiled traffic distribution | Available | `moe/traces/*/traffic/traffic_rank*.pt` |
| MLSynth MoE layer | Exists but buggy | `extern/MLSynth/Layer/TransformerMoeLayer.py` |
| MLSynth 1F1B orchestrator | Works for 3D (TP/PP/DP) | `extern/MLSynth/Orchestrator/MegatronLM.py` |
| Expander graph generator | Exists | `oric/expander_switch_graph/generate_expander_switch_graph.py` |
| ASTRA-sim | Built | `build/astra_analytical/` |

---

## Phase 1: Fix TransformerMoeLayer (Testable)

### Goal
Fix the MoE layer to have correct collective pattern: TP AllReduce for attention, EP All-to-All for MoE (dispatch + combine).

### Simplification: Same pg_name for TP and EP

Since `ep_size == tp_size` (same GPUs do both), we can use the **same process group** for both.
The collective **type** (AllReduce vs All-to-All) distinguishes them in the trace.

This minimizes changes - we keep single `pg_name` parameter.

### Current Bug Analysis

```python
# TransformerMoeLayer.py - CURRENT (BUGGY)
def fwd(self, name="node_fwd", pg_name=None, num_batches=1):
    attention_compute = compute(...)
    gating_compute = compute(...)
    
    # EP All-to-All dispatch - OK
    if self.ep_size > 1:
        ep_a2a_node = alltoall(..., pg_name=pg_name)
    
    # TP AllReduce after attention - OK
    if self.tp_size > 1:
        attention_allreduce = allreduce(..., pg_name=pg_name)
    
    ffwd_compute = compute(...)
    
    # BUG 1: TP AllReduce after FFN - WRONG for MoE!
    if self.tp_size > 1:
        ffwd_allreduce = allreduce(...)  # Experts aren't tensor-parallel!
    
    # BUG 2: MISSING EP All-to-All combine after expert FFN!
```

### Required Changes

```python
# TransformerMoeLayer.py - FIXED (keeps single pg_name)
def fwd(self, name="node_fwd", pg_name=None, num_batches=1):
    # 1. Attention block
    attention_compute = compute(...)
    
    # 2. TP AllReduce after attention
    attention_allreduce = None
    if self.tp_size > 1:
        attention_allreduce = allreduce(..., pg_name=pg_name)
    
    # 3. Gating (router)
    gating_compute = compute(...)
    
    # 4. EP All-to-All DISPATCH (tokens → experts)
    ep_a2a_dispatch = None
    if self.ep_size > 1:
        ep_a2a_dispatch = alltoall(..., pg_name=pg_name, name=f"{name}_ep_a2a_dispatch")
    
    # 5. Expert FFN compute
    ffwd_compute = compute(...)
    
    # 6. EP All-to-All COMBINE (results → original ranks) - NEW!
    ep_a2a_combine = None
    if self.ep_size > 1:
        ep_a2a_combine = alltoall(..., pg_name=pg_name, name=f"{name}_ep_a2a_combine")
    
    # NO ffwd_allreduce - REMOVED!
```

### Summary of Changes

| Issue | Fix |
|-------|-----|
| Missing A2A combine | Add `alltoall()` after expert FFN |
| Wrong TP AllReduce after FFN | Remove `ffwd_allreduce` |
| pg_name handling | Keep as-is (same group for TP and EP is fine) |

### Files to Modify

1. `extern/MLSynth/Layer/TransformerMoeLayer.py`
   - Add EP A2A combine after expert FFN
   - Remove `ffwd_allreduce`
   - Fix dependency chain

2. `extern/MLSynth/Model/TransformerMoe.py`
   - Add `pg_name` parameter to `fwd()` and `bckwd()` (currently missing!)

### Test 1.1: Generate MoE trace with fixed layer

```bash
cd ~/astra-sim-pytorch/extern/MLSynth

# Create test config
cat > configs/test_moe_ep_only.yaml << 'EOF'
model:
  name: "moe-transformer"
  num_layers: 4
  sequence_len: 512
  vocab_size: 32000
  hidden_size: 2048
  batch_size: 4
  num_microbatches: 2
  bytes_per_val: 2
  scale: 1

parallelism:
  dp_size: 1
  pp_size: 1
  tp_size: 2
  ep: 2

workload:
  trace_type: "moe"
  token_distribution: "uniform"
EOF

# Run MLSynth
python synthesise_workload.py --config configs/test_moe_ep_only.yaml --output output/test_moe_phase1

# Verify output
ls output/test_moe_phase1/
# Should have: comm_groups.json, *.et files
```

### Test 1.2: Verify comm_groups.json has TP groups (EP uses same groups)

```bash
cat output/test_moe_phase1/comm_groups.json
# Expected (EP uses same groups as TP - no separate EP entries needed):
# {
#   "tp_0": [0, 1],
#   "tp_1": [2, 3],  # if more NPUs
#   "pp_0_tp_0": [0, 4],  # DP groups
#   ...
# }
```

### Test 1.3: Run ASTRA-sim on generated traces

```bash
cd ~/astra-sim-pytorch

./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware \
  --workload-configuration=extern/MLSynth/output/test_moe_phase1/test_moe_phase1 \
  --system-configuration=inputs/system/analytical/dgx_v100_4gpu.json \
  --network-configuration=inputs/network/dgx_v100_4gpu.yml \
  --comm-group-configuration=extern/MLSynth/output/test_moe_phase1/comm_groups.json

# Success criteria: No deadlock, simulation completes
```

---

## Phase 2: Wire Up TransformerMoe Model (Testable)

### Goal
Fix TransformerMoe model to pass `pg_name` to its layers (currently missing!).

### Simplification from Phase 1
Since EP uses the same process group as TP, we do NOT need:
- Separate EP groups in comm_groups.json
- New `ep_pg_name` parameter

We just need to ensure `pg_name` flows through the model to the layer.

### Current State (Bug)

```python
# TransformerMoe.py - CURRENT (BROKEN)
def fwd(self, name, layer, num_batches) -> list[ChakraNode]:
    return self.layers[layer].fwd(name=name, num_batches=num_batches)
    # ^^^ MISSING pg_name! Layer never receives it!
```

### Required Changes

```python
# TransformerMoe.py - FIXED
def fwd(self, name, npu_id, layer, num_batches, pg_name=None) -> list[ChakraNode]:
    return self.layers[layer].fwd(name=name, num_batches=num_batches, pg_name=pg_name)

def bckwd(self, name, npu_id, layer, num_batches, pg_name=None) -> list[ChakraNode]:
    return self.layers[layer].bckwd(name=name, num_batches=num_batches, pg_name=pg_name)
```

This matches the `Transformer` (dense) model signature, so the orchestrator doesn't need changes!

### Files to Modify

1. `extern/MLSynth/Model/TransformerMoe.py`
   - Add `npu_id` and `pg_name` parameters to `fwd()` and `bckwd()`
   - Pass `pg_name` to layer calls

### Test 2.1: Generate 4D trace (TP=2, PP=2, EP=2)

```bash
cd ~/astra-sim-pytorch/extern/MLSynth

cat > configs/test_moe_4d.yaml << 'EOF'
model:
  name: "moe-transformer"
  num_layers: 4
  sequence_len: 512
  vocab_size: 32000
  hidden_size: 2048
  batch_size: 8
  num_microbatches: 4
  bytes_per_val: 2
  scale: 1

parallelism:
  dp_size: 1
  pp_size: 2
  tp_size: 2
  ep: 2

workload:
  trace_type: "moe"
  token_distribution: "uniform"
EOF

python synthesise_workload.py --config configs/test_moe_4d.yaml --output output/test_moe_phase2
```

### Test 2.2: Verify 1F1B schedule with EP

```bash
# Run ASTRA-sim
./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware \
  --workload-configuration=extern/MLSynth/output/test_moe_phase2/test_moe_phase2 \
  --system-configuration=inputs/system/analytical/dgx_v100_4gpu.json \
  --network-configuration=inputs/network/dgx_v100_4gpu.yml \
  --comm-group-configuration=extern/MLSynth/output/test_moe_phase2/comm_groups.json

# Success criteria:
# 1. No deadlock (simulation completes)
# 2. Bandwidth plots show both TP and EP traffic
```

---

## Phase 3: Integrate Profiled Distribution (Testable)

### Goal
Use real profiled token distribution instead of uniform distribution for All-to-All sizes.

### Profiled Data Format

```python
# traffic_rank{r}.pt (consolidated)
{
    'rank': int,
    'num_steps': int,              # = num_iterations * num_layers
    'num_experts': int,
    'steps': [1, 2, 3, ...],
    'indices': tensor[num_steps, seq_len, topk],
    'tokens_per_expert': tensor[num_steps, num_experts],
}

# Reshape to get per-layer distribution:
tokens_per_expert = data['tokens_per_expert']  # [num_steps, num_experts]
# Reshape: [num_iterations, num_layers, num_experts]
tokens_per_layer = tokens_per_expert.reshape(num_iterations, num_layers, num_experts)
```

### Required Changes

1. Add `token_distribution_file` config option:
```yaml
workload:
  trace_type: "moe"
  token_distribution: "profiled"  # or "uniform"
  token_distribution_file: "path/to/traffic_rank0.pt"
```

2. Load distribution in orchestrator:
```python
def load_token_distribution(self, filepath):
    data = torch.load(filepath)
    tokens = data['tokens_per_expert']  # [num_steps, num_experts]
    num_layers = self.model.get_num_layers()
    num_iterations = tokens.shape[0] // num_layers
    return tokens.reshape(num_iterations, num_layers, -1)  # [iter, layer, experts]
```

3. Pass distribution to layer:
```python
# In exec():
dist = self.token_distribution[iteration, layer, :]  # [num_experts]
cmp_nodes = self.model.fwd(..., token_distribution=dist)
```

4. Use distribution in layer:
```python
# In TransformerMoeLayer.fwd():
if token_distribution is not None:
    # Variable-sized All-to-All based on profiled distribution
    # tokens_to_expert[i] = token_distribution[i]
    total_tokens = token_distribution.sum()
    ep_comm_size = int(self.bytes_per_val * total_tokens * self.hidden_size)
else:
    # Uniform distribution (current behavior)
    tokens_per_rank = num_batches * self.sequence_len * self.capacity_factor * self.top_k
    ep_comm_size = int(self.bytes_per_val * tokens_per_rank * self.hidden_size)
```

### Files to Modify

1. `extern/MLSynth/Orchestrator/MegatronLM.py`
   - Add `load_token_distribution()` method
   - Pass distribution to model in `exec()`

2. `extern/MLSynth/Layer/TransformerMoeLayer.py`
   - Accept `token_distribution` parameter
   - Compute variable comm_size based on distribution

3. `extern/MLSynth/synthesise_workload.py`
   - Parse `token_distribution_file` from config

### Test 3.1: Generate trace with profiled distribution

```bash
cd ~/astra-sim-pytorch/extern/MLSynth

cat > configs/test_moe_profiled.yaml << 'EOF'
model:
  name: "moe-transformer"
  num_layers: 4
  sequence_len: 512
  vocab_size: 32000
  hidden_size: 2048
  batch_size: 8
  num_microbatches: 4
  bytes_per_val: 2
  scale: 1

parallelism:
  dp_size: 1
  pp_size: 1
  tp_size: 2
  ep: 2

workload:
  trace_type: "moe"
  token_distribution: "profiled"
  token_distribution_file: "../../oric/trace_generation/moe/qwen_consolidated_test/traffic/traffic_rank0.pt"
EOF

python synthesise_workload.py --config configs/test_moe_profiled.yaml --output output/test_moe_phase3
```

### Test 3.2: Verify variable All-to-All sizes

```bash
# Inspect generated .et files for variable comm_size in EP All-to-All nodes
# (This requires reading the protobuf - we can add a debug print in MLSynth)

# Run ASTRA-sim and check bandwidth variance
./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware \
  --workload-configuration=extern/MLSynth/output/test_moe_phase3/test_moe_phase3 \
  --system-configuration=inputs/system/analytical/dgx_v100_4gpu.json \
  --network-configuration=inputs/network/dgx_v100_4gpu.yml \
  --comm-group-configuration=extern/MLSynth/output/test_moe_phase3/comm_groups.json

# Success criteria: EP bandwidth should show variance (not uniform)
```

---

## Phase 4: Expander Graph Routing (Advanced)

### Goal
Replace ASTRA-sim's native All-to-All collective with explicit multi-hop P2P routing over expander graph.

### Key Insight

ASTRA-sim's native All-to-All uses built-in topology routing (Ring, Switch, FullyConnected).
For expander graphs, we need to **decompose** the collective into explicit P2P hops.

### Approach: MLSynth Generates Multi-Hop P2P

```
Example: All-to-All from rank 0 to rank 5 on degree-4 expander
Expander adjacency: 0: [1,2,3,4], 2: [0,3,5,6], 5: [2,4,6,7]

Shortest path: 0 → 2 → 5 (2 hops)

MLSynth generates:
  Rank 0: send(0→2, tokens_for_5)
  Rank 2: recv(2←0, tokens_for_5) → send(2→5, tokens_for_5)
  Rank 5: recv(5←2, tokens_for_5)
```

### Required Components

1. **Expander graph loader** (`expander_routing.py`):
```python
def load_expander_graph(filepath):
    """Load expander adjacency from JSON."""
    with open(filepath) as f:
        data = json.load(f)
    return data['connected_graph_adjacency']  # List of neighbor lists

def compute_shortest_paths(adjacency):
    """Compute all-pairs shortest paths using BFS."""
    n = len(adjacency)
    paths = {}
    for src in range(n):
        paths[src] = bfs_paths(adjacency, src)
    return paths

def decompose_alltoall_to_p2p(src_rank, dst_ranks, paths, data_sizes):
    """Convert All-to-All to list of P2P operations per hop."""
    p2p_ops = []
    for dst in dst_ranks:
        if src_rank == dst:
            continue
        path = paths[src_rank][dst]  # [src, hop1, hop2, ..., dst]
        for i in range(len(path) - 1):
            p2p_ops.append({
                'from': path[i],
                'to': path[i+1],
                'final_dst': dst,
                'size': data_sizes[dst],
            })
    return p2p_ops
```

2. **P2P-based All-to-All in MLSynth** (`utils.py`):
```python
def alltoall_p2p(comm_sizes_per_dst, expander_paths, src_rank, pg_name=None, parents=None, name="node_a2a_p2p"):
    """Generate P2P send/recv nodes for expander routing."""
    nodes = []
    for dst, size in comm_sizes_per_dst.items():
        if src_rank == dst:
            continue
        path = expander_paths[src_rank][dst]
        # Generate send to first hop
        send_node = send(src_rank, path[1], size, parents=parents, name=f"{name}_send_to_{dst}_hop0")
        nodes.append(send_node)
    return nodes
```

3. **Network config for expander**:
```yaml
# expander_64gpu.yml
topology: [ FullyConnected ]  # Direct links between neighbors only
npus_count: [ 64 ]
bandwidth: [ 100 ]  # Per-link (degree-4 = 400 total per node)
latency: [ 100 ]
```

### Test 4.1: Generate expander graph

```bash
cd ~/astra-sim-pytorch

python oric/expander_switch_graph/generate_expander_switch_graph.py \
  --node-count 8 \
  --degree 4 \
  --seed 42 \
  --output oric/expander_switch_graph/expander_8node_d4.json

cat oric/expander_switch_graph/expander_8node_d4.json
```

### Test 4.2: Generate traces with expander routing

```bash
# (After implementing expander_routing.py)
python synthesise_workload.py \
  --config configs/test_moe_expander.yaml \
  --output output/test_moe_phase4 \
  --expander-graph oric/expander_switch_graph/expander_8node_d4.json
```

### Test 4.3: Compare switch vs expander topologies

```bash
# Switch topology (reference)
./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware \
  --workload-configuration=extern/MLSynth/output/test_moe_phase4_switch/... \
  --network-configuration=inputs/network/switch_8gpu.yml \
  ...

# Expander topology
./build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Unaware \
  --workload-configuration=extern/MLSynth/output/test_moe_phase4_expander/... \
  --network-configuration=inputs/network/expander_8gpu.yml \
  ...

# Compare: latency, bandwidth utilization, total simulation time
```

---

## Summary: Testable Milestones

| Phase | Goal | Changes | Test | Success Criteria |
|-------|------|---------|------|------------------|
| 1 | Fix MoE layer | Add A2A combine, remove ffwd_allreduce | Generate trace, run ASTRA-sim | No deadlock, A2A dispatch+combine appear |
| 2 | Wire up TransformerMoe | Add pg_name to model.fwd/bckwd | Generate 4D trace with 1F1B | Simulation completes |
| 3 | Integrate profiled distribution | Load .pt files, variable comm sizes | Generate trace with real distribution | Variable All-to-All sizes |
| 4 | Expander routing | Decompose A2A to P2P hops | Compare switch vs expander | Both topologies simulate |

---

## Recommended Implementation Order

1. **Phase 1+2** (1-2 hours): Fix TransformerMoeLayer + TransformerMoe model
   - Small, tightly coupled changes
   - Immediately testable with ASTRA-sim
   - Uses same pg_name for TP and EP (simplification)

2. **Phase 3** (2-3 hours): Integrate profiled distribution
   - Independent of Phase 1+2
   - Adds realism to simulations

3. **Phase 4** (4-6 hours): Expander routing
   - Most complex, can be deferred
   - Requires new routing module

---

## Resolved Questions

1. **EP group placement**: ✅ RESOLVED - EP uses same group as TP (ep_size == tp_size)
   - Same `pg_name` for both TP AllReduce and EP All-to-All
   - Collective type distinguishes them

2. **A2A combine**: ✅ RESOLVED - MoE needs TWO All-to-All per layer
   - Dispatch: tokens → experts
   - Combine: results → original ranks

## Open Questions

1. **Distribution format**: Per-layer or aggregate?
   - Recommendation: Per-layer for accuracy, with option to aggregate

2. **Expander graph**: What degree and size?
   - Recommendation: Start with small (8 nodes, degree 4) for testing

3. **Backward pass distribution**: Same as forward or different?
   - Recommendation: Same distribution (MoE backward mirrors forward routing)

---

## EP Bandwidth Tracking (Implemented)

### Overview

Added 4th dimension (EP) to bandwidth tracking to separate EP All-to-All from TP AllReduce.

### Changes Made

| File | Change |
|------|--------|
| `astra-sim/workload/Statistics.hh` | Added `EP` to `CommParallelism` enum |
| `astra-sim/workload/Statistics.cc` | Added index 3 → EP mapping, EP bandwidth maps, 8-column CSV output |
| `oric/mlsynth_preprocess/moe/add_involved_dim_4d.py` | New script for 4D `involved_dim` [DP, PP, TP, EP] |
| `oric/moe/extract_parallelism_bw_4d.py` | New script for 4D bandwidth plotting |

### Detection Logic

EP nodes are detected by checking for `ep_a2a` in the node name:
- `ep_a2a_dispatch` → EP dimension (index 3)
- `ep_a2a_combine` → EP dimension (index 3)
- Other `tp_*` pg_name → TP dimension (index 2)

### IMPORTANT: Future Changes Required

**When EP is changed from All-to-All to Send/Recv nodes (for expander routing):**

1. The detection logic in `add_involved_dim_4d.py` will need to be updated
2. Current detection looks for `ep_a2a` in node name
3. With send/recv, nodes will have different names (e.g., `ep_send_to_X`, `ep_recv_from_X`)
4. Update the `get_involved_dim_4d()` function to detect the new naming pattern

### Backward Compatibility

- 3D workflows use original scripts (`add_involved_dim.py`, `extract_parallelism_bw.py`)
- 4D MoE workflows use new scripts in `moe/` directories
- C++ changes are backward compatible (3-element `involved_dim` arrays work as before)
