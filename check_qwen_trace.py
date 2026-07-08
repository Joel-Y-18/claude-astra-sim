#!/usr/bin/env python3
"""Check Qwen2 traces for the same comm_size bug."""
import sys
sys.path.insert(0, '/workspace/extern/graph_frontend/chakra/schema/protobuf')
import et_def_pb2

trace_base = '/workspace/extern/MLSynth/output/qwen2-moe-ep16-p2p-file-dist-tp1-dp16-4xbatch_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale/stage9_single_switch/qwen2-moe-ep16-p2p-file-dist-tp1-dp16-4xbatch_16dp_4pp_1tp_16ep_256B_4096S_151936V_3584d_2b_100scale'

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

def read_trace(gpu_id):
    trace_file = f'{trace_base}.{gpu_id}.et'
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

    return nodes

# EP group for Qwen2 with EP=16
print("=" * 80)
print("QWEN2-MOE EP16 - FIRST LAYER DISPATCH ANALYSIS")
print("=" * 80)
print()

# Read GPU 0 trace
nodes = read_trace(0)
print(f"GPU 0 trace: {len(nodes)} nodes")

# Find first layer dispatch sends from GPU 0
first_sends = []
for node in nodes:
    if 'FWD_b0' in node.name and 'ep_dispatch_send_to_' in node.name:
        first_sends.append(node)
        if len(first_sends) >= 15:  # EP=16, so 15 other experts
            break

print(f"\nGPU 0 SENDS (first layer FWD_b0):")
print(f"{'Dest GPU':<12} {'Comm Size (bytes)':<20} {'Size (KB)':<12}")
print("-" * 50)

total_send = 0
dest_gpus = []
for node in first_sends:
    dest = int(node.name.split('_to_')[-1])
    dest_gpus.append(dest)
    size = get_attr(node, 'comm_size')
    total_send += size
    print(f"{dest:<12} {size:>18,} {size/1e3:>10.2f}")

print("-" * 50)
print(f"{'TOTAL':<12} {total_send:>18,} {total_send/1e3:>10.2f}")

# Find first layer dispatch recvs to GPU 0
first_recvs = []
for node in nodes:
    if 'FWD_b0' in node.name and 'ep_dispatch_recv_from_' in node.name:
        first_recvs.append(node)
        if len(first_recvs) >= 15:
            break

print(f"\nGPU 0 RECEIVES (first layer FWD_b0):")
print(f"{'From GPU':<12} {'Comm Size (bytes)':<20} {'Size (KB)':<12}")
print("-" * 50)

total_recv = 0
for node in first_recvs:
    src = int(node.name.split('_from_')[-1])
    size = get_attr(node, 'comm_size')
    total_recv += size
    print(f"{src:<12} {size:>18,} {size/1e3:>10.2f}")

print("-" * 50)
print(f"{'TOTAL':<12} {total_recv:>18,} {total_recv/1e3:>10.2f}")

# Now check what GPU 4 sends to GPU 0
print()
print("=" * 80)
print("VERIFICATION: What does GPU 4 send to GPU 0?")
print("=" * 80)

nodes4 = read_trace(4)
print(f"GPU 4 trace: {len(nodes4)} nodes")

first_sends_4 = []
for node in nodes4:
    if 'FWD_b0' in node.name and 'ep_dispatch_send_to_' in node.name:
        first_sends_4.append(node)
        if len(first_sends_4) >= 15:
            break

print(f"\nGPU 4 SENDS (first layer FWD_b0):")
print(f"{'Dest GPU':<12} {'Comm Size (bytes)':<20} {'Size (KB)':<12}")
print("-" * 50)

for node in first_sends_4:
    dest = int(node.name.split('_to_')[-1])
    size = get_attr(node, 'comm_size')
    marker = " <-- TO GPU 0" if dest == 0 else ""
    print(f"{dest:<12} {size:>18,} {size/1e3:>10.2f}{marker}")
