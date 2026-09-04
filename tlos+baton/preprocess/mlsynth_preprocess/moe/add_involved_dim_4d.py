#!/usr/bin/env python3
"""
Stage 4 (MoE): Add involved_dim attribute to MLSynth-generated Chakra ET files.

This is the 4D version that supports Expert Parallelism (EP) in addition to DP, PP, TP.
For MoE models, EP operations are detected by:
- COLL nodes with "ep_a2a" in name -> EP All-to-All
- SEND/RECV nodes with is_ep_comm=True attribute -> EP P2P communication
- COMP nodes with is_baton_wait=True -> empirical BATON EP wait

Mapping:
- SEND/RECV nodes with is_ep_comm=True -> [False, False, False, True] (EP)
- SEND/RECV nodes without is_ep_comm -> [False, True, False, False] (PP)
- COLL nodes with "ep_a2a" in name -> [False, False, False, True] (EP)
- COLL nodes with pg_name "tp_*" -> [False, False, True, False] (TP)
- Other COLL nodes -> [True, False, False, False] (DP)
"""

import sys
import os
from pathlib import Path
from multiprocessing import Pool, cpu_count

# Add Chakra protobuf paths
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "extern/graph_frontend/chakra/schema/protobuf"))
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent / "extern/graph_frontend/chakra/src/third_party/utils"))

from et_def_pb2 import GlobalMetadata, Node, NodeType, AttributeProto
from protolib import encodeMessage as encode_msg, decodeMessage as decode_msg


def get_involved_dim_4d(pg_name, node_name):
    """Map pg_name and node_name to involved_dim [DP, PP, TP, EP] boolean array.
    
    For MoE models:
    - EP All-to-All detected by "ep_a2a" in node name -> EP dimension
    - TP AllReduce detected by "tp_" pg_name prefix -> TP dimension
    - DP AllReduce (other patterns) -> DP dimension
    
    Args:
        pg_name: Process group name string (e.g., "tp_0", "pp_0_tp_1")
        node_name: Node name string (e.g., "COMP_NODE_FWD_b0_ep_a2a_dispatch")
    
    Returns:
        4-element boolean list [DP, PP, TP, EP]
    """
    # Check for EP All-to-All first (by node name pattern)
    if node_name and "ep_a2a" in node_name:
        return [False, False, False, True]   # EP (index 3)
    
    # Check for TP AllReduce (by pg_name pattern)
    if pg_name and pg_name.startswith("tp_"):
        return [False, False, True, False]   # TP (index 2)
    
    # Default to DP
    return [True, False, False, False]       # DP (index 0)


def add_involved_dim_to_et(et_file):
    """Add involved_dim attribute to Chakra ET nodes based on pg_name and node_name."""
    temp_file = et_file + '.tmp'
    nodes_updated = 0
    ep_nodes = 0
    tp_nodes = 0
    dp_nodes = 0
    pp_nodes = 0
    
    with open(et_file, 'rb') as f_in, open(temp_file, 'wb') as f_out:
        # Copy metadata
        metadata = GlobalMetadata()
        decode_msg(f_in, metadata)
        encode_msg(f_out, metadata)
        
        # Process nodes
        while True:
            node = Node()
            if not decode_msg(f_in, node):
                break
            
            # Handle SEND/RECV nodes (Pipeline Parallel or EP P2P)
            if node.type == NodeType.COMM_SEND_NODE or node.type == NodeType.COMM_RECV_NODE:
                # Check if already has involved_dim and if is_ep_comm is set
                has_involved_dim = False
                is_ep_comm = False
                
                for attr in node.attr:
                    if attr.name == 'involved_dim':
                        has_involved_dim = True
                    elif attr.name == 'is_ep_comm':
                        is_ep_comm = attr.bool_val
                
                if not has_involved_dim:
                    attr = node.attr.add()
                    attr.name = 'involved_dim'
                    if is_ep_comm:
                        # EP P2P communication
                        attr.bool_list.values.append(False)  # DP
                        attr.bool_list.values.append(False)  # PP
                        attr.bool_list.values.append(False)  # TP
                        attr.bool_list.values.append(True)   # EP
                        ep_nodes += 1
                    else:
                        # Pipeline Parallel SEND/RECV
                        attr.bool_list.values.append(False)  # DP
                        attr.bool_list.values.append(True)   # PP
                        attr.bool_list.values.append(False)  # TP
                        attr.bool_list.values.append(False)  # EP
                        pp_nodes += 1
                    nodes_updated += 1
            
            # Handle COLL nodes (TP, EP, or DP based on pg_name and node_name)
            elif node.type == NodeType.COMM_COLL_NODE:
                # Check if already has involved_dim
                has_involved_dim = False
                pg_name = None
                
                for attr in node.attr:
                    if attr.name == 'involved_dim':
                        has_involved_dim = True
                    elif attr.name == 'pg_name':
                        pg_name = attr.string_val
                
                if not has_involved_dim:
                    involved_dim = get_involved_dim_4d(pg_name, node.name)
                    
                    attr = node.attr.add()
                    attr.name = 'involved_dim'
                    for val in involved_dim:
                        attr.bool_list.values.append(val)
                    nodes_updated += 1
                    
                    # Track counts
                    if involved_dim[3]:  # EP
                        ep_nodes += 1
                    elif involved_dim[2]:  # TP
                        tp_nodes += 1
                    elif involved_dim[0]:  # DP
                        dp_nodes += 1

            # BATON wait nodes deliberately carry no network traffic, but they
            # are still EP boundaries for stage-8a reconfiguration.
            elif node.type == NodeType.COMP_NODE:
                has_involved_dim = any(attr.name == 'involved_dim' for attr in node.attr)
                is_baton_wait = any(
                    attr.name == 'is_baton_wait' and attr.bool_val for attr in node.attr
                )
                if is_baton_wait and not has_involved_dim:
                    attr = node.attr.add()
                    attr.name = 'involved_dim'
                    attr.bool_list.values.extend([False, False, False, True])
                    nodes_updated += 1
                    ep_nodes += 1
            
            # Write node
            encode_msg(f_out, node)
    
    # Replace original
    os.replace(temp_file, et_file)
    return nodes_updated, dp_nodes, pp_nodes, tp_nodes, ep_nodes


def process_single_file(et_file_path):
    """Process a single .et file (for multiprocessing)."""
    et_file = Path(et_file_path)
    updated, dp, pp, tp, ep = add_involved_dim_to_et(str(et_file))
    return (et_file.name, updated, dp, pp, tp, ep)


def process_directory(trace_dir, num_workers=None):
    """Process all .et files in a directory using multiprocessing."""
    trace_dir = Path(trace_dir)
    
    if not trace_dir.is_dir():
        print(f"Error: {trace_dir} is not a directory")
        sys.exit(1)
    
    et_files = sorted(trace_dir.glob("*.et"))
    
    if not et_files:
        print(f"No .et files found in {trace_dir}")
        sys.exit(1)
    
    # Use all CPUs by default
    if num_workers is None:
        num_workers = cpu_count()
    
    print(f"Processing {len(et_files)} trace files in {trace_dir}")
    print(f"Using {num_workers} parallel workers")
    print("=" * 80)
    
    # Process files in parallel
    with Pool(num_workers) as pool:
        results = pool.map(process_single_file, [str(f) for f in et_files])
    
    # Aggregate results
    total_updated = 0
    total_dp = 0
    total_pp = 0
    total_tp = 0
    total_ep = 0
    
    for name, updated, dp, pp, tp, ep in results:
        print(f"  {name}: added involved_dim to {updated} nodes (DP={dp}, PP={pp}, TP={tp}, EP={ep})")
        total_updated += updated
        total_dp += dp
        total_pp += pp
        total_tp += tp
        total_ep += ep
    
    print("=" * 80)
    print(f"✓ Total: added involved_dim to {total_updated} nodes")
    print(f"  Breakdown: DP={total_dp}, PP={total_pp}, TP={total_tp}, EP={total_ep}")
    return total_updated


def main():
    if len(sys.argv) != 2:
        print("Usage: python add_involved_dim_4d.py <trace_directory>")
        print()
        print("Adds 4D involved_dim attribute [DP, PP, TP, EP] to MLSynth MoE traces.")
        print()
        print("Detection logic:")
        print("  - SEND/RECV nodes with is_ep_comm=True -> [False, False, False, True] (EP)")
        print("  - SEND/RECV nodes without is_ep_comm -> [False, True, False, False] (PP)")
        print("  - COLL nodes with 'ep_a2a' in name -> [False, False, False, True] (EP)")
        print("  - COLL nodes with pg_name 'tp_*' -> [False, False, True, False] (TP)")
        print("  - Other COLL nodes -> [True, False, False, False] (DP)")
        sys.exit(1)
    
    trace_dir = sys.argv[1]
    process_directory(trace_dir)


if __name__ == '__main__':
    main()
