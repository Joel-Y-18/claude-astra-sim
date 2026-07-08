#!/usr/bin/env python3
"""Dump dispatch send nodes from Chakra trace."""
import sys
sys.path.insert(0, '/workspace/extern/graph_frontend/chakra/schema/protobuf')

import et_def_pb2

gpu_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0
trace_file = f"/workspace/extern/MLSynth/output/mixtral-moe_16dp_4pp_1tp_8ep_256B_8192S_32000V_4096d_2b_100scale/stage9_single_switch/mixtral-moe_16dp_4pp_1tp_8ep_256B_8192S_32000V_4096d_2b_100scale.{gpu_id}.et"

print(f"Reading: {trace_file}")

# Read the trace file
with open(trace_file, 'rb') as f:
    data = f.read()

# Parse nodes - the file format has GlobalMetadata first, then nodes
# Each message is prefixed with its size (varint)
import struct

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
    print(f"GlobalMetadata: version={gm.version}")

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

# Find first layer dispatch sends
ep_gpus = [0, 4, 8, 12, 16, 20, 24, 28]
expert_map = {gpu: f"Expert {i}" for i, gpu in enumerate(ep_gpus)}

print("=" * 70)
print("LAYER 0 - EP DISPATCH SENDS FROM sys[0]")
print("=" * 70)
print()

dispatch_sends = []
for node in nodes:
    if 'FWD_b0' in node.name and 'ep_dispatch_send_to_' in node.name:
        dispatch_sends.append(node)
        if len(dispatch_sends) >= 7:
            break

def get_attr(node, attr_name):
    """Get attribute value from node's attr list."""
    for attr in node.attr:
        if attr.name == attr_name:
            if attr.HasField('int64_val'):
                return attr.int64_val
            elif attr.HasField('int32_val'):
                return attr.int32_val
    return 0

print(f"{'Dest GPU':<12} {'Expert':<12} {'Comm Size (bytes)':<20} {'Size (MB)':<12}")
print("-" * 60)

total = 0
for node in dispatch_sends:
    dest = int(node.name.split('_to_')[-1])
    expert = expert_map.get(dest, f"GPU {dest}")
    size = get_attr(node, 'comm_size')
    total += size
    print(f"{dest:<12} {expert:<12} {size:>18,} {size/1e6:>10.2f}")

print("-" * 60)
print(f"{'TOTAL':<25} {total:>18,} {total/1e6:>10.2f}")
print()

# Also show receive sizes (what sys[0] receives from others)
print("=" * 70)
print("LAYER 0 - EP DISPATCH RECEIVES TO sys[0]")
print("=" * 70)
print()

dispatch_recvs = []
for node in nodes:
    if 'FWD_b0' in node.name and 'ep_dispatch_recv_from_' in node.name:
        dispatch_recvs.append(node)
        if len(dispatch_recvs) >= 7:
            break

# Debug first recv node
if dispatch_recvs:
    n = dispatch_recvs[0]
    print(f"DEBUG: First recv node attrs:")
    for attr in n.attr:
        print(f"  {attr.name}: {attr}")
    print()

print(f"{'From GPU':<12} {'Expert':<12} {'Comm Size (bytes)':<20} {'Size (MB)':<12}")
print("-" * 60)

total_recv = 0
for node in dispatch_recvs:
    src = int(node.name.split('_from_')[-1])
    expert = expert_map.get(src, f"GPU {src}")
    size = get_attr(node, 'comm_size')
    total_recv += size
    print(f"{src:<12} {expert:<12} {size:>18,} {size/1e6:>10.2f}")

print("-" * 60)
print(f"{'TOTAL':<25} {total_recv:>18,} {total_recv/1e6:>10.2f}")
