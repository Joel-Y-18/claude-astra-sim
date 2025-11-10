#!/usr/bin/env python3
"""
Add parallelism metadata (involved_dim) to Chakra ET files.

Reads linked_rank*.json to extract pg_desc from communication nodes,
maps pg_desc to involved_dim [DP, PP, TP] boolean array,
and adds this attribute to the corresponding Chakra ET protobuf files.
"""

import json
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../../extern/graph_frontend/chakra/schema/protobuf'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../../extern/graph_frontend/chakra/src/third_party/utils'))

from et_def_pb2 import GlobalMetadata, Node, AttributeProto
from protolib import encodeMessage as encode_msg, decodeMessage as decode_msg


def extract_pg_desc_mapping(linked_json_file):
    """Extract mapping from node ID to pg_desc from linked JSON."""
    with open(linked_json_file, 'r') as f:
        data = json.load(f)
    
    node_to_pg_desc = {}
    
    for node in data.get('nodes', []):
        node_id = node.get('id')
        node_name = node.get('name', '')
        
        # Check if this is a communication node (NCCL kernel or c10d operation)
        if 'ncclDevKernel' in node_name or 'c10d::send' in node_name or 'c10d::recv' in node_name:
            # Extract pg_desc from inputs.values[2][1]
            try:
                inputs = node.get('inputs', {})
                values = inputs.get('values', [])
                if len(values) > 2 and isinstance(values[2], list) and len(values[2]) > 1:
                    pg_desc = values[2][1]  # e.g., "TENSOR_MODEL_PARALLEL_GROUP"
                    node_to_pg_desc[node_id] = pg_desc
            except Exception:
                pass
    
    return node_to_pg_desc


def pg_desc_to_involved_dim(pg_desc):
    """Map pg_desc string to involved_dim [DP, PP, TP] boolean array."""
    if not pg_desc:
        return None
    
    pg_desc_lower = pg_desc.lower()
    
    # DP patterns
    if 'data_parallel' in pg_desc_lower:
        return [True, False, False]  # DP
    
    # PP patterns
    elif 'pipeline' in pg_desc_lower:
        return [False, True, False]  # PP
    
    # TP patterns
    elif 'tensor' in pg_desc_lower or 'model_parallel' in pg_desc_lower:
        return [False, False, True]  # TP
    
    return None


def add_involved_dim_to_et(et_file, node_to_pg_desc):
    """Add involved_dim attribute to Chakra ET nodes based on pg_desc mapping."""
    temp_file = et_file + '.tmp'
    nodes_updated = 0
    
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
            
            # Handle SendRecv nodes specially (always PP, may not have pg_desc)
            # Skip "init" SendRecv nodes (they're setup, not actual communication)
            if 'SendRecv' in node.name:
                # Check if this is a real send/recv (has comm_size) or just init
                has_comm_size = False
                for attr in node.attr:
                    if attr.name == 'comm_size':
                        has_comm_size = True
                        break
                
                if has_comm_size:
                    # Real SendRecv - add PP involved_dim
                    attr = node.attr.add()
                    attr.name = 'involved_dim'
                    attr.bool_list.values.append(False)  # DP
                    attr.bool_list.values.append(True)   # PP
                    attr.bool_list.values.append(False)  # TP
                    nodes_updated += 1
                # Skip init SendRecv nodes
            # If this node has pg_desc info, add involved_dim from mapping
            elif node.id in node_to_pg_desc:
                pg_desc = node_to_pg_desc[node.id]
                involved_dim = pg_desc_to_involved_dim(pg_desc)
                
                if involved_dim:
                    # Add involved_dim attribute
                    attr = node.attr.add()
                    attr.name = 'involved_dim'
                    for val in involved_dim:
                        attr.bool_list.values.append(val)
                    nodes_updated += 1
            
            # Write node
            encode_msg(f_out, node)
    
    # Replace original
    os.replace(temp_file, et_file)
    return nodes_updated


def process_trace_directory(trace_dir):
    """Process all ranks in a trace directory."""
    print(f"\nProcessing: {trace_dir}")
    print("="*80)
    
    ranks_processed = 0
    total_nodes_updated = 0
    
    # Find all linked_rank*.json files
    linked_files = []
    for f in sorted(os.listdir(trace_dir)):
        if f.startswith('linked_rank') and f.endswith('.json'):
            rank = f.replace('linked_rank', '').replace('.json', '')
            linked_files.append((rank, os.path.join(trace_dir, f)))
    
    if not linked_files:
        print("  No linked_rank*.json files found")
        return
    
    for rank, linked_file in linked_files:
        # Find the corresponding ET file (search for *.{rank}.et pattern)
        et_pattern = os.path.join(trace_dir, f"*.{rank}.et")
        import glob
        et_files = glob.glob(et_pattern)
        
        if not et_files:
            print(f"  Rank {rank}: ET file not found (pattern: {et_pattern})")
            continue
        
        et_file = et_files[0]  # Use first match
        
        # Extract pg_desc mapping
        node_to_pg_desc = extract_pg_desc_mapping(linked_file)
        
        # Add involved_dim to ET file
        nodes_updated = add_involved_dim_to_et(et_file, node_to_pg_desc)
        
        print(f"  Rank {rank}: Added involved_dim to {nodes_updated} nodes")
        ranks_processed += 1
        total_nodes_updated += nodes_updated
    
    print(f"✓ Processed {ranks_processed} ranks, updated {total_nodes_updated} total nodes")


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Add parallelism metadata to Chakra ET traces')
    parser.add_argument('trace_dirs', nargs='+', help='Trace directories to process')
    args = parser.parse_args()
    
    print("="*80)
    print("Adding involved_dim metadata to Chakra ET traces")
    print("="*80)
    
    for trace_dir in args.trace_dirs:
        if not os.path.isdir(trace_dir):
            print(f"\nError: {trace_dir} is not a directory")
            continue
        
        process_trace_directory(trace_dir)
    
    print("\n" + "="*80)
    print("✓ All trace directories processed")
    print("="*80)


if __name__ == '__main__':
    main()

