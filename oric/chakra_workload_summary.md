# Astra-sim Configuration Guide: Workload, System, and Network

## Overview: Four Configuration Layers

Astra-sim separates distributed training simulation into four independent configuration layers:

1. **Workload** (WHAT/WHEN): Application behavior - which collective operations to run and when
2. **System** (HOW): Execution strategy - algorithms and policies for implementing collectives  
3. **Network** (PHYSICAL): Hardware fabric - topology, bandwidth, congestion control
4. **Logical Topology** (ARRANGEMENT): Rank mapping - how NPUs are logically organized

## 1. Workload Configuration (The "What" and "When")

### Purpose
Defines the application's collective communication pattern - what operations are requested and their timing.

### Key Concepts
- **Rank = NPU**: One-to-one mapping between MPI ranks and Neural Processing Units
- **ET Files**: Binary Execution Traces containing SEND/RECV/COMP operations
  - Format: `<basename>.<rank>.et` (e.g., `all_gather.0.et` through `all_gather.15.et` for 16 NPUs)
  - Location: `examples/workload/...`
  - Passed via: `--workload-configuration` parameter

### Creating Workloads
- **XML Format**: Human-readable collective schedule
- **ET Generation**: Convert XML to binary traces
  ```bash
  python -m chakra.et_generator.et_generator \
    --algo-xml /path/to/schedule.xml \
    --out-prefix /path/to/output/basename
  ```

### Example Workload
```
examples/workload/microbenchmarks/all_gather/16npus_1MB/
  ├── all_gather.0.et    # Rank 0's trace
  ├── all_gather.1.et    # Rank 1's trace
  └── ...                 # One file per NPU
```

## 2. System Configuration (The "How")

### Purpose
Defines HOW collectives are executed - algorithms, chunking strategies, and system-level parameters.

### Key Parameters

| Parameter | Description | Example Values |
|-----------|-------------|----------------|
| `scheduling-policy` | Stream scheduling order | `FIFO`, `LIFO`, `EXPLICIT` |
| `endpoint-delay` | NPU processing delay (ns) | `10` |
| `preferred-dataset-splits` | Number of chunks for pipelining | `4` (splits data into 4 pieces) |
| `active-chunks-per-dimension` | Concurrent chunks per dim | `1` |
| `collective-optimization` | Optimization strategy | `localBWAware` |
| `local-mem-bw` | Local memory bandwidth (GB/s) | `1600` |
| `peak-perf` | Peak compute performance | `900` |

### Native vs Custom Collectives

#### Native Collectives
Built-in algorithms specified in system JSON:
```json
{
  "all-reduce-implementation": ["ring"],
  "all-gather-implementation": ["ring"],
  "reduce-scatter-implementation": ["ring"]
}
```

#### Custom Collectives
User-defined SEND/RECV patterns via ET files:
```json
{
  "all-reduce-implementation-custom": "/path/to/custom_allreduce"
}
```
Note: Path points to ET basename (without rank suffix)

### Example: Ring Algorithm with 4-way Chunking
`Ring_4chunks.json` implements:
1. **Data Splitting**: 1MB collective → 4 chunks of 256KB each
2. **Reduce-Scatter (RS)**: Circulate and reduce chunks around ring
3. **All-Gather (AG)**: Distribute reduced chunks to all ranks
4. **Benefits**: Overlaps communication with computation, improves bandwidth utilization

## 3. Network Configuration (Physical Layer)

### Purpose
Defines the physical network infrastructure and parameters.

### Configuration File Structure
Example: `config_clos.txt`

#### Network Topology
```
TOPOLOGY_FILE ../../scratch/topology/128_nodes_16_switch_topology.txt
```

#### Congestion Control
```
ENABLE_QCN 1                    # Quantized Congestion Notification
USE_DYNAMIC_PFC_THRESHOLD 1     # Priority Flow Control
CC_MODE 12                       # Congestion control algorithm
BUFFER_SIZE 32                   # Switch buffer size
```

#### Monitoring & Output
```
FLOW_FILE ../../scratch/output/flow.txt
TRACE_FILE ../../scratch/output/trace.txt
FCT_OUTPUT_FILE ../../scratch/output/fct.txt
PFC_OUTPUT_FILE ../../scratch/output/pfc.txt
```

## 4. Logical Topology Configuration

### Purpose
Maps NPU ranks to logical dimensions for collective algorithms.

### Example Configurations
- **1D Ring** (16 NPUs): `{"logical-dims": ["16"]}`
- **2D Mesh** (16 NPUs): `{"logical-dims": ["4", "4"]}`
- **3D Torus** (64 NPUs): `{"logical-dims": ["4", "4", "4"]}`

## Putting It All Together: Example Script

`Ring_allgather_16npus.sh` demonstrates the integration:

```bash
# Define configurations
WORKLOAD="${EXAMPLES}/workload/microbenchmarks/all_gather/16npus_1MB/all_gather"
SYSTEM="${EXAMPLES}/system/native_collectives/Ring_4chunks.json"
NETWORK="${NS3_DIR}/scratch/config/config_clos.txt"
LOGICAL_TOPOLOGY="${EXAMPLES}/network/ns3/sample_16nodes_1D.json"

# Run simulation
./ns3.42-AstraSimNetwork-default \
    --workload-configuration=${WORKLOAD} \
    --system-configuration=${SYSTEM} \
    --network-configuration=${NETWORK} \
    --logical-topology-configuration=${LOGICAL_TOPOLOGY}
```

## Key Distinction: Workload vs Algorithm

### Workload ETs (Application Layer)
- **What**: Collective operations requested by the application
- **Location**: `examples/workload/...`
- **Example**: "Perform all_gather of 1MB at timestep 1000"

### Algorithm/Custom Collective ETs (System Layer)
- **How**: SEND/RECV choreography to implement the collective
- **Location**: `examples/system/custom_collectives/...`
- **Example**: "Rank 0 sends chunk 1 to rank 1, receives chunk 15 from rank 15"

### Important Notes
- **Consistency Requirements**:
  - Number of ET files must match logical topology dimensions
  - Every SEND must have matching RECV (size/tag/peer)
- **Docker Usage**: Use absolute paths for ET basenames in system JSON
- **Binary Format**: ET files are binary - don't edit directly, regenerate from XML

## Common Use Cases

1. **Testing Different Algorithms**: Keep workload constant, change system config
2. **Network Topology Comparison**: Same workload/system, different network configs
3. **Chunking Strategy Optimization**: Vary `preferred-dataset-splits` (1, 4, 8, 16)
4. **Custom Collective Development**: Create XML schedule, generate ETs, reference in system JSON
