#!/usr/bin/env python3
"""Check raw MLSynth ET trace (before preprocessing)."""
import sys
sys.path.insert(0, '/workspace/extern/graph_frontend/chakra/schema/protobuf')
import et_def_pb2

# Check the RAW et/ directory (before preprocessing)
gpu_id = int(sys.argv[1]) if len(sys.argv) > 1 else 4
trace_file = f"/workspace/extern/MLSynth/output/mixtral-moe_16dp_4pp_1tp_8ep_256B_8192S_32000V_4096d_2b_100scale/et/mixtral-moe_16dp_4pp_1tp_8ep_256B_8192S_32000V_4096d_2b_100scale.{gpu_id}.et"

print(f"Reading RAW trace: {trace_file}")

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

# Find first layer dispatch sends
first_sends = []
for node in nodes:
    if 'FWD_b0' in node.name and 'ep_dispatch_send_to_' in node.name:
        first_sends.append(node)
        if len(first_sends) >= 7:
            break

print(f"FIRST LAYER (FWD_b0) DISPATCH SENDS FROM GPU {gpu_id} (RAW TRACE)")
print("=" * 70)
print(f"{'Dest GPU':<12} {'Comm Size (bytes)':<20} {'Size (KB)':<12}")
print("-" * 50)

for node in first_sends:
    dest = int(node.name.split('_to_')[-1])
    size = get_attr(node, 'comm_size')
    marker = " <-- BUG!" if size > 1000000 else ""
    print(f"{dest:<12} {size:>18,} {size/1e3:>10.2f}{marker}")
