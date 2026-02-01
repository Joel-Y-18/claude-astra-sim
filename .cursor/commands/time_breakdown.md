# Time Breakdown

Analyze timing breakdown for one MoE layer from an ASTRA-sim simulation log.

## Usage

Set the log file path and run:

```bash
LOG_FILE="/home/ori.cohen/astra-sim-pytorch/extern/MLSynth/output/qwen2-moe-ep16-p2p-file-dist_4dp_4pp_4tp_16ep_64B_4096S_151936V_3584d_2b_100scale/log/fc_no_reconfig.log" \
SYS_ID=0 \
LAYER=0 \
MICROBATCH=0 \
python3 - <<'PY'
import re
import os
from collections import defaultdict

log_file = os.environ.get("LOG_FILE")
sys_id = int(os.environ.get("SYS_ID", "0"))
layer_num = int(os.environ.get("LAYER", "0"))
microbatch = int(os.environ.get("MICROBATCH", "0"))

if not log_file:
    print("ERROR: Set LOG_FILE environment variable")
    exit(1)

# Build pattern for the microbatch
mb_pattern = f"FWD_b{microbatch}"

# Storage for timing events
events = {}

# Track layer boundaries (attention_compute marks layer start)
layer_starts = []

print(f"Parsing log file: {log_file}")
print(f"Looking for sys[{sys_id}], layer {layer_num}, microbatch b{microbatch}")
print()

with open(log_file, 'r') as f:
    for line in f:
        if f'sys[{sys_id}]' not in line or 'Issue node' not in line:
            continue
        if mb_pattern not in line:
            continue
            
        # Extract tick
        tick_match = re.search(r'at tick (\d+)', line)
        if not tick_match:
            continue
        tick = int(tick_match.group(1))
        
        # Extract node name
        name_match = re.search(r"'([^']+)'", line)
        if not name_match:
            continue
        name = name_match.group(1)
        
        # Track layer starts (attention_compute)
        if 'attention_compute' in name and 'allreduce' not in name:
            layer_starts.append(tick)
        
        # Store events by tick
        if tick not in events:
            events[tick] = []
        events[tick].append(name)

# Sort layer starts and get the requested layer
layer_starts.sort()
if layer_num >= len(layer_starts):
    print(f"ERROR: Only {len(layer_starts)} layers found, requested layer {layer_num}")
    exit(1)

layer_start = layer_starts[layer_num]
layer_end = layer_starts[layer_num + 1] if layer_num + 1 < len(layer_starts) else None

print(f"Layer {layer_num} starts at tick {layer_start:,}")
if layer_end:
    print(f"Layer {layer_num} ends at tick {layer_end:,} (duration: {(layer_end - layer_start)/1e6:.3f} ms)")
print()

# Extract key timing points for this layer
timing = {}
sorted_ticks = sorted(events.keys())

for tick in sorted_ticks:
    if tick < layer_start:
        continue
    if layer_end and tick >= layer_end:
        break
        
    for name in events[tick]:
        # Attention
        if 'attention_compute' in name and 'allreduce' not in name and 'attention_compute' not in timing:
            timing['attention_compute'] = tick
        if 'attention_allreduce' in name and 'attention_allreduce' not in timing:
            timing['attention_allreduce'] = tick
            
        # Gating
        if 'gating_compute' in name and 'gating_compute' not in timing:
            timing['gating_compute'] = tick
            
        # Dispatch
        if 'ep_dispatch_send' in name and 'dispatch_start' not in timing:
            timing['dispatch_start'] = tick
        if 'ep_dispatch_recv' in name and 'dispatch_recv' not in timing:
            timing['dispatch_recv'] = tick
            
        # Shared expert
        if 'shared_expert_compute' in name and 'shared_expert' not in timing:
            timing['shared_expert'] = tick
            
        # Routed expert
        if 'routed_expert_compute' in name and 'routed_expert' not in timing:
            timing['routed_expert'] = tick
            
        # Combine
        if 'ep_combine_recv' in name and 'combine_recv' not in timing:
            timing['combine_recv'] = tick
        if 'ep_combine_send' in name and 'combine_send' not in timing:
            timing['combine_send'] = tick
        if 'ep_combine_sync' in name and 'combine_sync' not in timing:
            timing['combine_sync'] = tick

# Now we need to get shared_expert duration from the trace
# It runs in parallel with EP operations, ends when combine_sync happens
# Let's also scan all GPUs in EP group to find dispatch stagger

# EP group detection - find all GPUs that appear in dispatch sends
ep_gpus = set()
dispatch_done = {}  # When each GPU finishes dispatch (starts routed_expert)
combine_send_start = {}  # When each GPU starts combine sends

# Re-read for multi-GPU analysis
with open(log_file, 'r') as f:
    for line in f:
        if 'Issue node' not in line or mb_pattern not in line:
            continue
            
        sys_match = re.search(r'sys\[(\d+)\]', line)
        tick_match = re.search(r'at tick (\d+)', line)
        if not sys_match or not tick_match:
            continue
            
        gpu = int(sys_match.group(1))
        tick = int(tick_match.group(1))
        
        # Only look at ticks within our layer timeframe
        if tick < layer_start - 1000000:  # Allow some slack
            continue
        if layer_end and tick > layer_end + 1000000:
            continue
        
        name_match = re.search(r"'([^']+)'", line)
        if not name_match:
            continue
        name = name_match.group(1)
        
        # Track EP GPUs from dispatch sends
        if 'ep_dispatch_send_to_' in name:
            target = int(name.split('_to_')[-1])
            ep_gpus.add(gpu)
            ep_gpus.add(target)
        
        # Track when each GPU starts routed_expert (dispatch done)
        if 'routed_expert_compute' in name and gpu not in dispatch_done:
            dispatch_done[gpu] = tick
            
        # Track when each GPU starts combine sends
        if 'ep_combine_send' in name and gpu not in combine_send_start:
            combine_send_start[gpu] = tick

# Calculate durations
def ms(ticks):
    return ticks / 1e6

print("=" * 70)
print(f"{'TIMING BREAKDOWN - Layer ' + str(layer_num) + ', Microbatch b' + str(microbatch):^70}")
print("=" * 70)
print()

# Section 1: Attention
attn_compute_dur = timing.get('attention_allreduce', 0) - timing.get('attention_compute', 0)
attn_allreduce_dur = timing.get('gating_compute', 0) - timing.get('attention_allreduce', 0)
print(f"{'ATTENTION':=^70}")
print(f"  Attention Compute:     {ms(attn_compute_dur):8.3f} ms")
print(f"  Attention AllReduce:   {ms(attn_allreduce_dur):8.3f} ms")
print(f"  {'Subtotal:':20} {ms(attn_compute_dur + attn_allreduce_dur):8.3f} ms")
print()

# Section 2: Gating
gating_dur = timing.get('dispatch_start', 0) - timing.get('gating_compute', 0)
print(f"{'GATING':=^70}")
print(f"  Gating Compute:        {ms(gating_dur):8.3f} ms")
print()

# Section 3: MoE Block (Dispatch + Expert + Combine)
dispatch_dur = timing.get('routed_expert', 0) - timing.get('dispatch_start', 0)
routed_expert_dur = timing.get('combine_send', 0) - timing.get('routed_expert', 0)
combine_dur = timing.get('combine_sync', 0) - timing.get('combine_recv', 0)

# Shared expert runs in parallel with dispatch+routed+combine
shared_expert_end = timing.get('combine_sync', 0)  # shared expert must finish by combine_sync
shared_expert_start = timing.get('shared_expert', 0)
shared_expert_dur = shared_expert_end - shared_expert_start

# Calculate dispatch/combine stagger
if dispatch_done:
    min_dispatch = min(dispatch_done.values())
    max_dispatch = max(dispatch_done.values())
    dispatch_stagger = max_dispatch - min_dispatch
    slowest_dispatch_gpu = max(dispatch_done, key=dispatch_done.get)
else:
    dispatch_stagger = 0
    slowest_dispatch_gpu = "N/A"

if combine_send_start:
    min_combine = min(combine_send_start.values())
    max_combine = max(combine_send_start.values())
    combine_stagger = max_combine - min_combine
    slowest_combine_gpu = max(combine_send_start, key=combine_send_start.get)
    combine_transfer = timing.get('combine_sync', 0) - max_combine
else:
    combine_stagger = 0
    slowest_combine_gpu = "N/A"
    combine_transfer = 0

print(f"{'MOE BLOCK':=^70}")
print(f"  EP Dispatch:           {ms(dispatch_dur):8.3f} ms")
print(f"    - Dispatch stagger:  {ms(dispatch_stagger):8.3f} ms (slowest: GPU {slowest_dispatch_gpu})")
print(f"  Routed Expert Compute: {ms(routed_expert_dur):8.3f} ms")
print(f"  EP Combine:            {ms(combine_dur):8.3f} ms")
print(f"    - Combine stagger:   {ms(combine_stagger):8.3f} ms (slowest: GPU {slowest_combine_gpu})")
print(f"    - Pure transfer:     {ms(combine_transfer):8.3f} ms (after all GPUs ready)")
print()
print(f"  Shared Expert Compute: {ms(shared_expert_dur):8.3f} ms (parallel with EP ops)")
print()

# Section 4: Total layer time
total_layer = timing.get('combine_sync', 0) - timing.get('attention_compute', 0)
print(f"{'SUMMARY':=^70}")
print(f"  Total Layer Time:      {ms(total_layer):8.3f} ms")
print()

# Critical path analysis
critical_path = attn_compute_dur + attn_allreduce_dur + gating_dur + dispatch_dur + routed_expert_dur + combine_dur
print(f"  Critical Path:         {ms(critical_path):8.3f} ms")
print(f"    (Attention + Gating + Dispatch + Routed Expert + Combine)")
print()

# Communication vs Compute breakdown
comm_time = attn_allreduce_dur + dispatch_dur + combine_dur
compute_time = attn_compute_dur + gating_dur + routed_expert_dur

print(f"  Communication Time:    {ms(comm_time):8.3f} ms ({100*comm_time/total_layer:.1f}%)")
print(f"    - Attention AR:      {ms(attn_allreduce_dur):8.3f} ms")
print(f"    - EP Dispatch:       {ms(dispatch_dur):8.3f} ms")
print(f"    - EP Combine:        {ms(combine_dur):8.3f} ms")
print()
print(f"  Compute Time:          {ms(compute_time):8.3f} ms ({100*compute_time/total_layer:.1f}%)")
print(f"    - Attention:         {ms(attn_compute_dur):8.3f} ms")
print(f"    - Gating:            {ms(gating_dur):8.3f} ms")
print(f"    - Routed Expert:     {ms(routed_expert_dur):8.3f} ms")
print(f"    - Shared Expert:     {ms(shared_expert_dur):8.3f} ms (overlapped)")
print()

# EP group info
print(f"  EP Group Size:         {len(ep_gpus)} GPUs")
print(f"  EP GPUs:               {sorted(ep_gpus)[:8]}..." if len(ep_gpus) > 8 else f"  EP GPUs:               {sorted(ep_gpus)}")
print("=" * 70)
PY
```

## Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `LOG_FILE` | Path to the ASTRA-sim simulation log file | (required) |
| `SYS_ID` | GPU/system ID to analyze | 0 |
| `LAYER` | Layer number (0-indexed) | 0 |
| `MICROBATCH` | Microbatch number | 0 |

## Example Output

```
======================================================================
          TIMING BREAKDOWN - Layer 0, Microbatch b0           
======================================================================

================================ATTENTION==============================
  Attention Compute:        0.601 ms
  Attention AllReduce:      1.818 ms
  Subtotal:                 2.419 ms

==================================GATING===============================
  Gating Compute:           0.009 ms

================================MOE BLOCK==============================
  EP Dispatch:              5.706 ms
    - Dispatch stagger:     1.760 ms (slowest: GPU 33)
  Routed Expert Compute:    0.564 ms
  EP Combine:               9.281 ms
    - Combine stagger:      1.760 ms (slowest: GPU 33)
    - Pure transfer:        7.212 ms (after all GPUs ready)

  Shared Expert Compute:   14.987 ms (parallel with EP ops)

================================SUMMARY================================
  Total Layer Time:        17.416 ms

  Critical Path:           17.379 ms
    (Attention + Gating + Dispatch + Routed Expert + Combine)

  Communication Time:      16.805 ms (96.5%)
    - Attention AR:         1.818 ms
    - EP Dispatch:          5.706 ms
    - EP Combine:           9.281 ms

  Compute Time:             1.174 ms (6.7%)
    - Attention:            0.601 ms
    - Gating:               0.009 ms
    - Routed Expert:        0.564 ms
    - Shared Expert:       14.987 ms (overlapped)

  EP Group Size:           16 GPUs
======================================================================
```

## Notes

- **Dispatch stagger**: Time difference between fastest and slowest GPU to complete dispatch. Caused by traffic imbalance.
- **Combine stagger**: Same pattern in combine phase. Adds to total combine time.
- **Pure transfer**: Combine transfer time after all GPUs are ready to send (excludes stagger).
- **Shared Expert**: Runs in parallel with EP operations, shown separately as it doesn't add to critical path (unless it takes longer than EP ops).
- **Communication %**: Percentage of layer time spent on communication (AllReduce + EP P2P).
