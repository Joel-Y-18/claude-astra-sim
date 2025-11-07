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
        if os.path.isfile(linked_path):
            try:
                with open(linked_path, 'r') as lj:
                    lj_data = json.load(lj)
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
                            dir_queue.append({'dir': dir_str, 'peer': peer_val, 'size': comm_size})
            except Exception as e:
                print(f"  Warning: failed to parse linked JSON for rank {rank}: {e}")
        
        # Build mapping from linked JSON node IDs to queue entries
        # (ET nodes may be in different order than linked JSON)
        lj_sendrecv_ids = []
        for n in lj_data.get('nodes', []):
            if 'ncclDevKernel_SendRecv' in n.get('name', ''):
                vals = n.get('inputs', {}).get('values', [])
                if len(vals) >= 5:
                    peer_val = vals[3]
                    dir_val = vals[4]
                    if isinstance(peer_val, list) and len(peer_val) > 0:
                        peer_val = peer_val[0]
                    try:
                        int(peer_val)  # Valid peer
                        lj_sendrecv_ids.append(n['id'])
                    except:
                        pass
        
        # Map: linked_json_node_id -> queue_index
        id_to_queue_idx = {}
        for i, node_id in enumerate(lj_sendrecv_ids):
            if i < len(dir_queue):
                id_to_queue_idx[node_id] = i

        tmp_path = et_path + '.tmp'
        with open(et_path, 'rb') as fin, open(tmp_path, 'wb') as fout:
            meta = GlobalMetadata()
            decode_msg(fin, meta)
            encode_msg(fout, meta)

            send_tag_counter = {}  # peer_rank -> next send tag
            recv_tag_counter = {}  # peer_rank -> next recv tag
            id_offset = 0  # No shift yet (this runs on 4gpu_traces_with_dimensions, before fix_chakra_traces)
            
            while True:
                node = Node()
                if not decode_msg(fin, node):
                    break

                # Inject comm endpoints for ALL NCCL SendRecv comm nodes
                if 'SendRecv' in node.name and node.type in [5, 6, 7]:
                    # Find this node in the queue by ID (accounting for shift)
                    original_id = node.id - id_offset
                    if original_id in id_to_queue_idx:
                        entry = dir_queue[id_to_queue_idx[original_id]]
                        direction = entry.get('dir')
                        comm_size = entry.get('size')
                    else:
                        # Fallback
                        direction = 'send'
                        comm_size = None
                    
                    # ALWAYS use peer_map for correct global peer rank
                    peer = peer_map.get(rank, rank)
                    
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
                    # Reset marker after handling a comm node
                    last_dir = None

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
