#!/usr/bin/env python3
import os
import sys
import json

base_dir = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(base_dir, '../../../extern/graph_frontend/chakra/schema/protobuf'))
sys.path.insert(0, os.path.join(base_dir, '../../../extern/graph_frontend/chakra/src/third_party/utils'))
from et_def_pb2 import GlobalMetadata, Node, AttributeProto
from protolib import encodeMessage as encode_msg, decodeMessage as decode_msg


def load_pp_peer_map(config_dir):
    """Derive PP peer map from linked_rank*.json process_group:init; fallback to comm_groups.json."""
    peer = {}
    # Scan ALL linked_rank*.json files to collect all PP pairs
    try:
        for fname in sorted(os.listdir(config_dir)):
            if fname.startswith('linked_rank') and fname.endswith('.json'):
                with open(os.path.join(config_dir, fname), 'r') as f:
                    data = json.load(f)
                for n in data.get('nodes', []):
                    if n.get('name') == '## process_group:init ##':
                        vals = n.get('inputs', {}).get('values', [])
                        if not vals:
                            continue
                        # The first entry is a JSON string of all groups
                        groups_json = vals[0]
                        if isinstance(groups_json, list) and groups_json:
                            groups_json = groups_json[0]
                        if isinstance(groups_json, str):
                            try:
                                groups = json.loads(groups_json)
                                for g in groups:
                                    if (
                                        isinstance(g, dict)
                                        and g.get('pg_desc') == 'PIPELINE_MODEL_PARALLEL_GROUP'
                                        and isinstance(g.get('ranks'), list)
                                        and len(g['ranks']) == 2
                                    ):
                                        a, b = g['ranks'][0], g['ranks'][1]
                                        # Add both directions for this PP pair
                                        peer[a] = b
                                        peer[b] = a
                            except Exception:
                                pass
    except Exception:
        pass

    # Fallback: comm_groups.json, use only groups of size 2 (ONLY if peer map is empty)
    if not peer:
        cg_path = os.path.join(config_dir, 'comm_groups.json')
        if os.path.isfile(cg_path):
            try:
                with open(cg_path, 'r') as f:
                    groups = json.load(f)
                for _, ranks in groups.items():
                    if isinstance(ranks, list) and len(ranks) == 2:
                        a, b = ranks[0], ranks[1]
                        peer[a] = b
                        peer[b] = a
            except Exception:
                pass
    return peer


def has_attr(node, name):
    for a in node.attr:
        if a.name == name:
            return True
    return False


def set_int_attr(node, name, value):
    attr = node.attr.add()
    attr.name = name
    attr.uint32_val = int(value)


def set_or_replace_int_attr(node, name, value):
    for a in node.attr:
        if a.name == name:
            a.ClearField('uint32_val')
            a.uint32_val = int(value)
            return
    set_int_attr(node, name, value)


def topological_sort(nodes):
    """Sort nodes by dependencies using Kahn's algorithm.
    
    Returns list of node IDs in topological order (execution order).
    """
    from collections import deque
    
    node_map = {n.id: n for n in nodes}
    in_degree = {n.id: 0 for n in nodes}
    children = {n.id: [] for n in nodes}
    
    for n in nodes:
        for dep_id in n.data_deps:
            if dep_id in node_map:
                children[dep_id].append(n.id)
                in_degree[n.id] += 1
    
    # Start with nodes that have no dependencies
    queue = deque([nid for nid, deg in in_degree.items() if deg == 0])
    topo_order = []
    
    while queue:
        nid = queue.popleft()
        topo_order.append(nid)
        for child_id in children[nid]:
            in_degree[child_id] -= 1
            if in_degree[child_id] == 0:
                queue.append(child_id)
    
    return topo_order


def process_config_dir(config_dir):
    cfg = os.path.basename(config_dir)
    peer_map = load_pp_peer_map(config_dir)
    updated = 0
    for f in sorted(os.listdir(config_dir)):
        if not f.endswith('.et'):
            continue
        et_path = os.path.join(config_dir, f)
        # infer rank from filename suffix cfg.RANK.et
        try:
            rank_str = f.split('.')[-2]
            rank = int(rank_str)
        except Exception:
            continue

        # Build direction/peer/size queue from linked json SendRecv nodes (after our splitting)
        linked_path = os.path.join(config_dir, f"linked_rank{rank}.json")
        dir_queue = []  # entries: {dir:'send'|'recv', peer:int, size:int}
        lj_data = None
        
        if os.path.isfile(linked_path):
            try:
                with open(linked_path, 'r') as lj:
                    lj_data = json.load(lj)
            except Exception as e:
                print(f"  Warning: failed to load linked JSON for rank {rank}: {e}")
        
        if lj_data:
            for n in lj_data.get('nodes', []):
                name = n.get('name', '')
                if 'ncclDevKernel_SendRecv' in name:
                    vals = n.get('inputs', {}).get('values', [])
                    shapes = n.get('inputs', {}).get('shapes', [])
                    # Layout: [Tensor, [pg_id,is_p2p], [pg_name,pg_desc], peer(int), dir(str), ...]
                    peer_val = None
                    dir_val = None
                    if isinstance(vals, list) and len(vals) >= 5:
                        peer_val = vals[3]
                        dir_val = vals[4]
                    if isinstance(peer_val, list) and len(peer_val) > 0:
                        peer_val = peer_val[0]
                    if isinstance(dir_val, list) and len(dir_val) > 0:
                        dir_val = dir_val[0]
                    try:
                        peer_val = int(peer_val)
                    except Exception:
                        peer_val = None
                    if isinstance(dir_val, str):
                        dir_str = 'recv' if 'recv' in dir_val.lower() else 'send'
                    else:
                        dir_str = None
                    
                    # Calculate comm_size from tensor shapes (vals[0] has tensor info)
                    comm_size = None
                    if isinstance(vals, list) and len(vals) > 0:
                        tensor_info = vals[0]
                        if isinstance(tensor_info, list) and len(tensor_info) > 0:
                            # vals[0] format: [[num_elems, ptr, device_idx, device_type, dtype, device_str]]
                            # OR from shapes[0]: [[dim1, dim2, dim3]]
                            if shapes and isinstance(shapes[0], list) and len(shapes[0]) > 0:
                                try:
                                    num_elements = 1
                                    for dim in shapes[0][0]:  # shapes[0] is a list of tensor shapes
                                        num_elements *= dim
                                    comm_size = num_elements * 2  # Assuming fp16
                                except:
                                    pass
                    
                    # Include ALL SendRecv nodes (even those that were marked "init")
                    if dir_str and peer_val is not None:
                        dir_queue.append({'dir': dir_str, 'peer': peer_val, 'size': comm_size, 'node_id': n['id']})
        
        # Build mapping from linked JSON node IDs to queue entries
        id_to_queue_idx = {}
        for i, entry in enumerate(dir_queue):
            if 'node_id' in entry:
                id_to_queue_idx[entry['node_id']] = i

        # Read ALL nodes into memory first
        nodes = []
        with open(et_path, 'rb') as fin:
            meta = GlobalMetadata()
            decode_msg(fin, meta)
            while True:
                node = Node()
                if not decode_msg(fin, node):
                    break
                nodes.append(node)
        
        # Compute topological order for correct tag assignment
        topo_order = topological_sort(nodes)
        node_map = {n.id: n for n in nodes}
        
        # Assign tags in TOPOLOGICAL order (execution order)
        send_tag_counter = {}  # peer_rank -> next send tag
        recv_tag_counter = {}  # peer_rank -> next recv tag
        id_offset = 0  # No shift yet (this runs BEFORE fix_chakra_traces)
        
        for nid in topo_order:
            node = node_map[nid]
            
            # Inject comm endpoints for ALL NCCL SendRecv comm nodes
            if 'SendRecv' in node.name and node.type in [5, 6, 7]:
                # Find this node in the queue by ID (accounting for shift)
                original_id = node.id - id_offset
                if original_id in id_to_queue_idx:
                    entry = dir_queue[id_to_queue_idx[original_id]]
                    direction = entry.get('dir')
                    comm_size = entry.get('size')
                    peer = entry.get('peer')  # Use peer from linked JSON directly
                else:
                    # Fallback
                    direction = 'send'
                    comm_size = None
                    peer = None
                
                # Use peer_map if available, otherwise use peer from linked JSON
                if peer_map and rank in peer_map:
                    peer = peer_map.get(rank, peer)
                elif peer is None:
                    peer = rank  # Last resort fallback
                
                # Set src/dst based on direction
                if direction == 'recv':
                    src_val, dst_val = peer, rank
                    # Tag: sequential counter for recv operations with this peer
                    tag = int(recv_tag_counter.get(peer, 0))
                    recv_tag_counter[peer] = tag + 1
                else:
                    src_val, dst_val = rank, peer
                    # Tag: sequential counter for send operations to this peer
                    tag = int(send_tag_counter.get(peer, 0))
                    send_tag_counter[peer] = tag + 1

                # Always overwrite to ensure correctness
                set_or_replace_int_attr(node, 'comm_src', src_val)
                set_or_replace_int_attr(node, 'comm_dst', dst_val)
                set_or_replace_int_attr(node, 'comm_tag', tag)
                updated += 3
                
                # Add comm_size if we have it from c10d
                if comm_size is not None:
                    # Check if already exists
                    found = False
                    for attr in node.attr:
                        if attr.name == 'comm_size':
                            attr.uint64_val = comm_size
                            found = True
                            break
                    if not found:
                        attr = node.attr.add()
                        attr.name = 'comm_size'
                        attr.uint64_val = comm_size
                    updated += 1
        
        # Write nodes back in ORIGINAL order (preserves file structure)
        tmp_path = et_path + '.tmp'
        with open(tmp_path, 'wb') as fout:
            encode_msg(fout, meta)
            for node in nodes:
                encode_msg(fout, node)

        os.replace(tmp_path, et_path)
    return updated


def main():
    if len(sys.argv) < 2:
        print('Usage: add_comm_src_dst_for_sendrecv.py <final_config_dir> [<final_config_dir> ...]')
        sys.exit(1)
    total = 0
    for d in sys.argv[1:]:
        if not os.path.isdir(d):
            print(f'Skip {d} (not a directory)')
            continue
        print(f'Injecting comm_src/comm_dst in {d} ...')
        n = process_config_dir(d)
        print(f'  updated {n} attributes')
        total += n
    print(f'Done. Total attributes updated: {total}')


if __name__ == '__main__':
    main()
