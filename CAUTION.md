# CAUTION: Known Limitations

## Phase 3 Global Reconfiguration Synchronization

### Status: ENABLED (Fixed Nov 2025)

Phase 3 global synchronization is now **working** for both Stage 8a and Stage 8b. The barrier logic synchronizes all systems within a pipeline stage before reconfiguration.

### Previous Issues (Now Fixed)

1. **Deadlock in 8a due to count not reset**: When the barrier completed, only the last system to join would reset its `reconfig_after_completed_counts`. Other systems kept accumulating counts (6/5, 7/5, etc.), causing incorrect barrier behavior.
   - **Fix**: Reset counts for ALL systems in the stage when barrier completes (in `try_start_stage_reconfig()`).

### Current Behavior (Phase 3)

With Phase 3, all sys in a pipeline stage reconfigure together:
- **8b (reconfig_before)**: All sys in stage reach their `reconfig_before` node, barrier completes, then all reconfigure simultaneously
- **8a (reconfig_after)**: All sys in stage complete their dimension sequence, barrier completes, then all reconfigure simultaneously

The 10ms reconfiguration delay happens once per stage, not per system.

### Multi-Stage Pipeline Parallelism (PP > 2)

**Status: FIXED (Jan 2026)**

The pipeline stage detection algorithm now uses `physical_dims` from the network configuration to correctly calculate PP stages for any PP size:

```cpp
// pp_stage = (rank / tp_size) % pp_size
// This matches MLSynth's rank formula:
// npu_id = dp_group * (pp_size * tp_size) + pp_stage * tp_size + tp_shard
```

For example, with 8 GPUs (DP=2, PP=2, TP=2):
- Stage 0: {0, 1, 4, 5} (ranks where pp_stage=0)
- Stage 1: {2, 3, 6, 7} (ranks where pp_stage=1)

This works correctly for any PP size (PP=2, PP=4, etc.).

### Files Affected

- `astra-sim/workload/Workload.cc`: Phase 3 code, `initialize_pipeline_stages()`, `try_start_stage_reconfig()`
- `astra-sim/workload/Workload.hh`: Static variables for pipeline stage tracking

---

## Asynchronous PP Communication Behavior

### How PP SEND/RECV Works in ASTRA-sim Analytical Backend

The simulation models **asynchronous/non-blocking communication** for PP (pipeline parallel) operations:

1. **SEND completion** = "sender pushed data to the network"
   - The `PacketSent` callback fires when data leaves the sender
   - The sender can proceed with other work immediately

2. **RECV completion** = "receiver pulled data from the network"
   - The `PacketReceived` callback only fires when:
     - The receiver has issued its RECV node (dependencies met)
     - AND the data has arrived from the sender

### Implications for Bandwidth Graphs

This can cause **apparent time gaps** between SEND and RECV:
- sys[4] might SEND at 422s
- sys[0] might RECV at 429s (7 seconds later!)

This is **realistic behavior** - the receiver (sys[0]) may be busy with other work (TP collectives, compute operations) and can't issue its RECV until its dependencies are met.

### Example from Stage 8b

```
sys[4] SEND node #1020: tick 422645289664 (~422.65s)
sys[4] SEND completed:  tick 422646540164 (~422.65s) - 1.25ms later
sys[0] RECV node #1570: tick 429459666884 (~429.46s) - 6.8s later!
```

The 6.8 second gap represents sys[0] completing other operations (TP collectives, compute) before it could issue its PP RECV.

### Network Buffering Assumption

The analytical backend assumes the network can **buffer data** until the receiver is ready. This models eager/rendezvous protocols in real MPI implementations where:
- Small messages are buffered at receiver before RECV is posted
- Large messages may use rendezvous (but simulation simplifies this)

