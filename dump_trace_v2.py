#!/usr/bin/env python3
"""Verify dispatch data sizes - count nodes and check if sizes are per-node or cumulative."""
import sys
sys.path.insert(0, '/workspace/extern/graph_frontend/chakra/schema/protobuf')

import et_def_pb2

gpu_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0
# Use new traces with 8-expert distribution
trace_file = f"/workspace/extern/MLSynth/output/mixtral-moe_16dp_4pp_1tp_8ep_256B_8192S_32000V_4096d_2b_100scale/stage9_single_switch/mixtral-moe_16dp_4pp_1tp_8ep_256B_8192S_32000V_4096d_2b_100scale.{gpu_id}.et"

print(f"Reading: {trace_file}")

# Read the trace file
with open(trace_file, 'rb') as f:
    data = f.read()

def read_varint(data, pos):
    result = 0
    shift = 0
    while True:
        if pos >= len(data):
            return None, pos
        b = data[pos]
        result |= (b & 0x7f) << shift
        pos += 1
        if (b & 0x80) == 0:
            break
        shift += 7
    return result, pos

pos = 0
nodes = []

# First message is GlobalMetadata
size, pos = read_varint(data, pos)
if size:
    gm = et_def_pb2.GlobalMetadata()
    gm.ParseFromString(data[pos:pos+size])
    pos += size

# Rest are nodes
while pos < len(data):
    size, pos = read_varint(data, pos)
    if size is None or size == 0:
        break
    node = et_def_pb2.Node()
    node.ParseFromString(data[pos:pos+size])
    pos += size
    nodes.append(node)

print(f"Total nodes: {len(nodes)}")
print()

def get_attr(node, attr_name):
    """Get attribute value from node's attr list."""
    for attr in node.attr:
        if attr.name == attr_name:
            if attr.HasField('int64_val'):
                return attr.int64_val
            elif attr.HasField('int32_val'):
                return attr.int32_val
    return 0

# Count ALL dispatch_send nodes to each destination
send_counts = {}
send_sizes = {}

for node in nodes:
    if 'ep_dispatch_send_to_' in node.name:
        dest = int(node.name.split('_to_')[-1])
        size = get_attr(node, 'comm_size')

        if dest not in send_counts:
            send_counts[dest] = []
            send_sizes[dest] = []
        send_counts[dest].append(node.name)
        send_sizes[dest].append(size)

print("=" * 80)
print(f"ALL EP DISPATCH SENDS FROM GPU {gpu_id}")
print("=" * 80)
print()

for dest in sorted(send_counts.keys()):
    count = len(send_counts[dest])
    sizes = send_sizes[dest]

    # Check if all sizes are the same
    unique_sizes = set(sizes)

    print(f"To GPU {dest}:")
    print(f"  Total send nodes: {count}")
    print(f"  Unique sizes: {len(unique_sizes)}")

    if len(unique_sizes) <= 5:
        # Show all unique sizes
        for s in sorted(unique_sizes):
            cnt = sizes.count(s)
            print(f"    Size {s:,} bytes ({s/1e6:.3f} MB) - {cnt} nodes")
    else:
        # Show min/max/avg
        print(f"    Min: {min(sizes):,} bytes")
        print(f"    Max: {max(sizes):,} bytes")
        print(f"    Avg: {sum(sizes)/len(sizes):,.0f} bytes")

    total = sum(sizes)
    print(f"  Total data: {total:,} bytes ({total/1e6:.2f} MB)")
    print()

# Now specifically look at FWD_b0 layer 0 (first attention -> first combine_sync)
print("=" * 80)
print(f"FIRST LAYER (FWD_b0) DISPATCH SENDS FROM GPU {gpu_id}")
print("=" * 80)
print()

# Find first layer sends - they should be the first 7 dispatch_send nodes for FWD_b0
first_layer_sends = []
for node in nodes:
    if 'FWD_b0' in node.name and 'ep_dispatch_send_to_' in node.name:
        first_layer_sends.append(node)
        if len(first_layer_sends) >= 7:
            break

print(f"{'Dest GPU':<12} {'Node ID':<10} {'Comm Size (bytes)':<20} {'Size (KB)':<12}")
print("-" * 60)

total = 0
for node in first_layer_sends:
    dest = int(node.name.split('_to_')[-1])
    size = get_attr(node, 'comm_size')
    total += size
    print(f"{dest:<12} {node.id:<10} {size:>18,} {size/1e3:>10.2f}")

print("-" * 60)
print(f"{'TOTAL':<23} {total:>18,} {total/1e3:>10.2f}")
