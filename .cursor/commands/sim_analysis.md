# Simulation Analysis

Analyze MoE simulation results from ASTRA-sim log files. Extracts wall time, single layer time, and dispatch time.

## Quick Analysis (Single Log File)

```bash
LOG_FILE="/tmp/good_logs/switch_1d.log" python3 - <<'PY'
import re
import os
from collections import defaultdict

log_file = os.environ.get("LOG_FILE")
if not log_file:
    print("ERROR: Set LOG_FILE environment variable")
    exit(1)

# PP stage 0 GPUs (for 4DP x 4PP x 4TP = 64 GPUs)
pp0_gpus = set([0,1,2,3,16,17,18,19,32,33,34,35,48,49,50,51])

events_by_gpu = defaultdict(dict)

print(f"Parsing {log_file}...")

with open(log_file, 'r') as f:
    for line in f:
        if 'Issue node' not in line or '_FWD_b0_' not in line:
            continue
        
        sys_match = re.search(r'sys\[(\d+)\]', line)
        if not sys_match:
            continue
        gpu = int(sys_match.group(1))
        
        if gpu not in pp0_gpus:
            continue
        
        tick_match = re.search(r'at tick (\d+)', line)
        if not tick_match:
            continue
        tick = int(tick_match.group(1))
        
        name_match = re.search(r"'([^']+)'", line)
        if not name_match:
            continue
        name = name_match.group(1)
        
        if 'attention_allreduce' in name:
            if 'attn_ar' not in events_by_gpu[gpu]:
                events_by_gpu[gpu]['attn_ar'] = []
            events_by_gpu[gpu]['attn_ar'].append(tick)
        elif 'ep_dispatch_send' in name:
            if 'dispatch_send' not in events_by_gpu[gpu]:
                events_by_gpu[gpu]['dispatch_send'] = []
            events_by_gpu[gpu]['dispatch_send'].append(tick)
        elif 'routed_expert_compute' in name:
            if 'dispatch_done' not in events_by_gpu[gpu]:
                events_by_gpu[gpu]['dispatch_done'] = []
            events_by_gpu[gpu]['dispatch_done'].append(tick)
        elif 'ep_combine_sync' in name:
            if 'combine_sync' not in events_by_gpu[gpu]:
                events_by_gpu[gpu]['combine_sync'] = []
            events_by_gpu[gpu]['combine_sync'].append(tick)

# Analyze layer 0 (first MoE layer)
layer_idx = 0

attn_ar_times = []
dispatch_send_times = []
dispatch_done_times = []
combine_sync_times = []

for gpu in pp0_gpus:
    events = events_by_gpu[gpu]
    
    if 'attn_ar' in events and len(events['attn_ar']) > layer_idx:
        attn_ar_times.append(events['attn_ar'][layer_idx])
    if 'dispatch_send' in events and len(events['dispatch_send']) > layer_idx:
        dispatch_send_times.append(events['dispatch_send'][layer_idx])
    if 'dispatch_done' in events and len(events['dispatch_done']) > layer_idx:
        dispatch_done_times.append(events['dispatch_done'][layer_idx])
    if 'combine_sync' in events and len(events['combine_sync']) > layer_idx:
        combine_sync_times.append(events['combine_sync'][layer_idx])

print(f"\n{'='*60}")
print(f"Layer 0, Microbatch 0 (PP Stage 0 = {len(attn_ar_times)} GPUs)")
print(f"{'='*60}")

if attn_ar_times and combine_sync_times:
    layer_start = min(attn_ar_times)
    layer_end = max(combine_sync_times)
    layer_time = (layer_end - layer_start) / 1e6
    print(f"Single Layer Time: {layer_time:.3f} ms")
    print(f"  (from TP AllReduce to Combine Sync)")

if dispatch_send_times and dispatch_done_times:
    dispatch_start = min(dispatch_send_times)
    dispatch_end = max(dispatch_done_times)
    dispatch_time = (dispatch_end - dispatch_start) / 1e6
    print(f"Single Layer Dispatch Time: {dispatch_time:.3f} ms")
    print(f"  (from first dispatch send to last dispatch done)")
    
    if attn_ar_times and combine_sync_times:
        print(f"\nDispatch is {100*dispatch_time/layer_time:.1f}% of layer time")

# Get wall time from log
print(f"\n{'='*60}")
print("Wall Time (from log footer)")
print(f"{'='*60}")

import subprocess
result = subprocess.run(['grep', 'Wall time:', log_file], capture_output=True, text=True)
wall_times = re.findall(r'Wall time: (\d+)', result.stdout)
if wall_times:
    max_wall = max(int(w) for w in wall_times)
    print(f"Wall Time: {max_wall/1e9:.3f} s ({max_wall/1e6:.3f} ms)")
PY
```

## Batch Analysis (Multiple Log Files)

Analyze all topology/batch combinations:

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
for topo in switch expander reconfig; do
  for batch in 1x 2x 4x; do
    case "${topo}_${batch}" in
      switch_1x) f="switch_1d.log" ;;
      switch_2x) f="switch_2xbatch.log" ;;
      switch_4x) f="switch_4xbatch.log" ;;
      expander_1x) f="1xbatch_expander.log" ;;
      expander_2x) f="2xbatch_expander.log" ;;
      expander_4x) f="4xbatch_expander.log" ;;
      reconfig_1x) f="expander_reconfig_1xbatch.log" ;;
      reconfig_2x) f="expander_reconfig_2xbatch.log" ;;
      reconfig_4x) f="expander_reconfig_4xbatch.log" ;;
    esac
    echo "=== ${topo} ${batch} ==="
    LOG_FILE="/tmp/good_logs/$f" python3 /tmp/analyze_correct.py 2>/dev/null | grep -E "(Layer Time|Dispatch Time)" | head -2
  done
done
```

## Full Analysis Script

Save this as `/tmp/analyze_correct.py` for reuse:

```bash
cat > /tmp/analyze_correct.py << 'PY'
import re
import sys
from collections import defaultdict

def analyze_log(log_file):
    """Analyze single MoE layer timing correctly."""
    
    # PP stage 0 GPUs (for 4DP x 4PP x 4TP = 64 GPUs)
    # PP0: GPUs where (gpu_id // 4) % 4 == 0
    pp0_gpus = set([0,1,2,3,16,17,18,19,32,33,34,35,48,49,50,51])
    
    events_by_gpu = defaultdict(dict)
    
    print(f"Parsing {log_file}...")
    
    with open(log_file, 'r') as f:
        for line in f:
            if 'Issue node' not in line or '_FWD_b0_' not in line:
                continue
            
            sys_match = re.search(r'sys\[(\d+)\]', line)
            if not sys_match:
                continue
            gpu = int(sys_match.group(1))
            
            if gpu not in pp0_gpus:
                continue
            
            tick_match = re.search(r'at tick (\d+)', line)
            if not tick_match:
                continue
            tick = int(tick_match.group(1))
            
            name_match = re.search(r"'([^']+)'", line)
            if not name_match:
                continue
            name = name_match.group(1)
            
            if 'attention_allreduce' in name:
                if 'attn_ar' not in events_by_gpu[gpu]:
                    events_by_gpu[gpu]['attn_ar'] = []
                events_by_gpu[gpu]['attn_ar'].append(tick)
            elif 'ep_dispatch_send' in name:
                if 'dispatch_send' not in events_by_gpu[gpu]:
                    events_by_gpu[gpu]['dispatch_send'] = []
                events_by_gpu[gpu]['dispatch_send'].append(tick)
            elif 'routed_expert_compute' in name:
                if 'dispatch_done' not in events_by_gpu[gpu]:
                    events_by_gpu[gpu]['dispatch_done'] = []
                events_by_gpu[gpu]['dispatch_done'].append(tick)
            elif 'ep_combine_sync' in name:
                if 'combine_sync' not in events_by_gpu[gpu]:
                    events_by_gpu[gpu]['combine_sync'] = []
                events_by_gpu[gpu]['combine_sync'].append(tick)
    
    # Analyze layer 0 (first MoE layer)
    layer_idx = 0
    
    attn_ar_times = []
    dispatch_send_times = []
    dispatch_done_times = []
    combine_sync_times = []
    
    for gpu in pp0_gpus:
        events = events_by_gpu[gpu]
        
        if 'attn_ar' in events and len(events['attn_ar']) > layer_idx:
            attn_ar_times.append(events['attn_ar'][layer_idx])
        if 'dispatch_send' in events and len(events['dispatch_send']) > layer_idx:
            dispatch_send_times.append(events['dispatch_send'][layer_idx])
        if 'dispatch_done' in events and len(events['dispatch_done']) > layer_idx:
            dispatch_done_times.append(events['dispatch_done'][layer_idx])
        if 'combine_sync' in events and len(events['combine_sync']) > layer_idx:
            combine_sync_times.append(events['combine_sync'][layer_idx])
    
    print(f"\nLayer 0 (first MoE layer), Microbatch 0:")
    print(f"  GPUs analyzed: {len(attn_ar_times)}")
    
    if attn_ar_times and combine_sync_times:
        layer_start = min(attn_ar_times)
        layer_end = max(combine_sync_times)
        layer_time = (layer_end - layer_start) / 1e6
        print(f"  Layer Time (all GPUs): {layer_time:.3f} ms")
        print(f"    (from tick {layer_start} to {layer_end})")
    
    if dispatch_send_times and dispatch_done_times:
        dispatch_start = min(dispatch_send_times)
        dispatch_end = max(dispatch_done_times)
        dispatch_time = (dispatch_end - dispatch_start) / 1e6
        print(f"  Dispatch Time (all GPUs): {dispatch_time:.3f} ms")
        print(f"    (from tick {dispatch_start} to {dispatch_end})")
        
        if attn_ar_times:
            print(f"  Dispatch starts {(dispatch_start - min(attn_ar_times))/1e6:.3f} ms after layer start")
        if combine_sync_times:
            print(f"  Dispatch ends {(max(combine_sync_times) - dispatch_end)/1e6:.3f} ms before layer end")

if __name__ == '__main__':
    analyze_log(sys.argv[1])
PY
```

## Metrics Definitions

| Metric | Definition |
|--------|------------|
| **Wall Time** | Total simulation time from start to finish (all GPUs) |
| **Single Layer Time** | Time for 1 MoE layer: from first TP AllReduce (any GPU in PP stage) to last Combine Sync (any GPU in PP stage) |
| **Single Layer Dispatch Time** | Time for EP dispatch: from first dispatch send (any GPU) to last dispatch done (any GPU) |

## Key Events in MoE Layer

```
TP AllReduce (attention_allreduce)
    ↓
Gating Compute
    ↓
EP Dispatch Send (ep_dispatch_send) ──┐
    ↓                                 │ Dispatch Time
Routed Expert Compute ←───────────────┘
    ↓
EP Combine Send/Recv
    ↓
Combine Sync (ep_combine_sync)
```

**Single Layer Time** = Combine Sync - TP AllReduce (across all GPUs in PP stage)
**Dispatch Time** = Routed Expert Compute - Dispatch Send (across all GPUs)

## PP Stage GPU Mapping

For 4DP × 4PP × 4TP (64 GPUs):
- **PP Stage 0**: GPUs 0-3, 16-19, 32-35, 48-51 (16 GPUs)
- **PP Stage 1**: GPUs 4-7, 20-23, 36-39, 52-55 (16 GPUs)
- **PP Stage 2**: GPUs 8-11, 24-27, 40-43, 56-59 (16 GPUs)
- **PP Stage 3**: GPUs 12-15, 28-31, 44-47, 60-63 (16 GPUs)

Formula: `pp_stage = (gpu_id // 4) % 4`

## Example Output

```
Parsing /tmp/good_logs/switch_1d.log...

Layer 0 (first MoE layer), Microbatch 0:
  GPUs analyzed: 16
  Layer Time (all GPUs): 37.724 ms
    (from tick 601295 to 38325008)
  Dispatch Time (all GPUs): 21.220 ms
    (from tick 4081334 to 25301691)
  Dispatch starts 3.480 ms after layer start
  Dispatch ends 13.023 ms before layer end
```

## Notes

- Always measure from **first event across all GPUs** to **last event across all GPUs** in the PP stage
- Dispatch time should be **less than** layer time (dispatch is part of the layer)
- Use microbatch 0 (b0) for consistent measurements
- 1 tick = 1 nanosecond in simulation
