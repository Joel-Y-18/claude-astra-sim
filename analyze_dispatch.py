#!/usr/bin/env python3
"""Analyze EP dispatch data sizes from Chakra trace."""

import sys
sys.path.insert(0, '/workspace')
sys.path.insert(0, '/workspace/extern/graph_frontend/chakra/schema/protobuf')

from oric.trace_generation.pytorch_trace_generation.chakra_utils import read_chakra_trace

trace_file = "/workspace/extern/MLSynth/output/mixtral-moe_16dp_4pp_1tp_8ep_256B_8192S_32000V_4096d_2b_100scale/stage9_single_switch/mixtral-moe_16dp_4pp_1tp_8ep_256B_8192S_32000V_4096d_2b_100scale.0.et"

print(f"Reading trace: {trace_file}")
nodes = read_chakra_trace(trace_file)

print(f"Total nodes: {len(nodes)}")
print()

# Find first layer dispatch sends (FWD_b0, first occurrence)
dispatch_sends = []
for node in nodes:
    name = node.name
    if 'FWD_b0' in name and 'ep_dispatch_send_to_' in name:
        dispatch_sends.append(node)
        # Only get first layer (first 7 sends)
        if len(dispatch_sends) >= 7:
            break

print("=" * 70)
print("LAYER 0 - EP DISPATCH SENDS FROM sys[0] (Expert 0)")
print("=" * 70)
print()

# EP group mapping: sys[0] is in EP group with GPUs 0, 4, 8, 12, 16, 20, 24, 28
# Each GPU hosts one expert
ep_gpus = [0, 4, 8, 12, 16, 20, 24, 28]
expert_map = {gpu: f"Expert {i}" for i, gpu in enumerate(ep_gpus)}

total_bytes = 0
print(f"{'Destination':<15} {'Expert':<12} {'Comm Size (bytes)':<20} {'Size (MB)':<12}")
print("-" * 60)

for node in dispatch_sends:
    # Extract destination GPU from name
    dest_gpu = int(node.name.split('_to_')[-1])
    expert_name = expert_map.get(dest_gpu, f"GPU {dest_gpu}")

    # Get comm_size for SEND nodes
    comm_size = node.comm_size if hasattr(node, 'comm_size') else 0

    total_bytes += comm_size
    print(f"GPU {dest_gpu:<10} {expert_name:<12} {comm_size:>18,} {comm_size/1e6:>10.2f}")

print("-" * 60)
print(f"{'TOTAL SENT':<28} {total_bytes:>18,} {total_bytes/1e6:>10.2f}")
print()

# Calculate what stays local (tokens routed to Expert 0 on GPU 0)
# Find routed_expert_compute to see local expert input size
for node in nodes:
    if 'FWD_b0' in node.name and 'routed_expert_compute' in node.name:
        print(f"Routed Expert Compute (local Expert 0):")
        print(f"  tensor_size: {node.tensor_size:,} bytes ({node.tensor_size/1e6:.2f} MB)")
        break

print()
print("=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"Data sent to 7 remote experts: {total_bytes:,} bytes ({total_bytes/1e6:.2f} MB)")
if total_bytes > 0:
    print(f"Average per remote expert: {total_bytes/7:,.0f} bytes ({total_bytes/7/1e6:.2f} MB)")
