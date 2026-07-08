#!/usr/bin/env python3
"""Check Llama4 Maverick trace comm_size values."""
import sys
sys.path.insert(0, '/workspace/extern/graph_frontend/chakra/schema/protobuf')
import et_def_pb2

# Llama4 Maverick: EP=32, so sends go to 31 other GPUs within EP group
gpu_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0
trace_base = "/workspace/extern/MLSynth/output/llama4-maverick-file-dist_16ddp_4mdp_8pp_8tp_32ep_1024B_4096S_202048V_5120d_2b_100scale"
trace_file = f"{trace_base}/et/llama4-maverick-file-dist_16ddp_4mdp_8pp_8tp_32ep_1024B_4096S_202048V_5120d_2b_100scale.{gpu_id}.et"

print(f"Reading Llama4 trace: GPU {gpu_id}")
print(f"Config: EP=32, 128 experts, top-1 routing")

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

def get_attr(node, attr_name):
    for attr in node.attr:
        if attr.name == attr_name:
            if attr.HasField('int64_val'):
                return attr.int64_val
            elif attr.HasField('int32_val'):
                return attr.int32_val
    return 0

with open(trace_file, 'rb') as f:
    data = f.read()

pos = 0
nodes = []

# Skip GlobalMetadata
size, pos = read_varint(data, pos)
if size:
    pos += size

# Read nodes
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

# Find first MoE layer dispatch sends (look for layer_0 or first ep_dispatch_send)
first_sends = []
for node in nodes:
    # Look for FWD_b0 (first microbatch) and ep_dispatch_send
    if 'FWD_b0' in node.name and 'ep_dispatch_send_to_' in node.name:
        first_sends.append(node)
        if len(first_sends) >= 31:  # EP=32 means 31 destinations
            break

print(f"FIRST MoE LAYER (FWD_b0) DISPATCH SENDS FROM GPU {gpu_id}")
print("=" * 80)
print(f"{'Dest GPU':<12} {'Comm Size (bytes)':<20} {'Size (KB)':<12} {'Notes'}")
print("-" * 80)

total = 0
bug_count = 0
for node in first_sends:
    dest = int(node.name.split('_to_')[-1])
    size = get_attr(node, 'comm_size')
    total += size
    notes = ""
    if size > 10_000_000:  # > 10 MB is suspicious
        notes = "<-- BUG!"
        bug_count += 1
    elif size == 0:
        notes = "<-- ZERO"
    print(f"{dest:<12} {size:>18,} {size/1e3:>10.2f}   {notes}")

print("-" * 80)
print(f"{'TOTAL':<12} {total:>18,} {total/1e3:>10.2f}")
print()
if bug_count > 0:
    print(f"WARNING: {bug_count} suspicious large values detected!")
else:
    print("All comm_size values look reasonable.")
