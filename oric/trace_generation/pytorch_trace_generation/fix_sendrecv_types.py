#!/usr/bin/env python3
"""
Fix SendRecv node types in ET files based on linked JSON direction field.

The chakra_converter sometimes assigns incorrect node types (SEND/RECV/COLL)
that don't match the direction field in the linked JSON inputs. This script
corrects the node types to match the actual direction.

Must run AFTER chakra_converter but BEFORE other ET modifications.
"""

import sys
import os
import json

sys.path.insert(0, '/home/ori.cohen/astra-sim-pytorch/extern/graph_frontend/chakra/schema/protobuf')
sys.path.insert(0, '/home/ori.cohen/astra-sim-pytorch/extern/graph_frontend/chakra/src/third_party/utils')

from et_def_pb2 import GlobalMetadata, Node, NodeType, COMM_SEND_NODE, COMM_RECV_NODE, COMM_COLL_NODE
from protolib import encodeMessage as encode_msg, decodeMessage as decode_msg


def fix_sendrecv_types(config_dir):
    """Fix SendRecv node types in ET files based on linked JSON."""
    
    updated = 0
    
    for filename in sorted(os.listdir(config_dir)):
        if not filename.endswith('.et'):
            continue
        
        et_path = os.path.join(config_dir, filename)
        
        # Extract rank from filename: config.RANK.et
        try:
            rank = int(filename.split('.')[-2])
        except (ValueError, IndexError):
            continue
        
        # Load corresponding linked JSON to get direction mappings
        linked_path = os.path.join(config_dir, f'linked_rank{rank}.json')
        if not os.path.isfile(linked_path):
            print(f"  Warning: No linked JSON found for {filename}, skipping")
            continue
        
        # Build mapping: node_id -> direction from linked JSON
        direction_map = {}
        with open(linked_path, 'r') as f:
            linked_data = json.load(f)
            for node in linked_data.get('nodes', []):
                if 'SendRecv' in node.get('name', ''):
                    vals = node.get('inputs', {}).get('values', [])
                    if len(vals) >= 5:
                        node_id = node['id']
                        dir_val = vals[4]
                        if isinstance(dir_val, str):
                            direction_map[node_id] = 'recv' if 'recv' in dir_val.lower() else 'send'
        
        if not direction_map:
            continue
        
        # Process ET file
        tmp_path = et_path + '.tmp'
        corrections = 0
        
        with open(et_path, 'rb') as fin, open(tmp_path, 'wb') as fout:
            # Copy metadata
            meta = GlobalMetadata()
            decode_msg(fin, meta)
            encode_msg(fout, meta)
            
            # Process nodes
            while True:
                node = Node()
                if not decode_msg(fin, node):
                    break
                
                # Check if this is a SendRecv node that needs fixing
                if 'SendRecv' in node.name and node.id in direction_map:
                    direction = direction_map[node.id]
                    
                    # Determine correct type based on direction
                    if direction == 'send':
                        correct_type = COMM_SEND_NODE
                        correct_type_name = 'SEND'
                    else:  # recv
                        correct_type = COMM_RECV_NODE
                        correct_type_name = 'RECV'
                    
                    # Fix if incorrect
                    if node.type != correct_type:
                        type_map = {5: 'COLL', 6: 'RECV', 7: 'SEND'}
                        old_type_name = type_map.get(node.type, f'TYPE{node.type}')
                        
                        node.type = correct_type
                        corrections += 1
                        
                        if corrections <= 5:  # Only print first few
                            print(f"    Node {node.id}: {old_type_name} -> {correct_type_name} (dir={direction})")
                
                encode_msg(fout, node)
        
        # Replace original file
        os.replace(tmp_path, et_path)
        
        if corrections > 0:
            print(f"  ✓ {filename}: Fixed {corrections} node types")
            updated += corrections
    
    return updated


def main():
    if len(sys.argv) < 2:
        print("Usage: fix_sendrecv_types.py <config_dir> [<config_dir2> ...]")
        print()
        print("Fixes SendRecv node types in ET files to match linked JSON direction field.")
        print("Must have both .et files and linked_rank*.json in the same directory.")
        sys.exit(1)
    
    total = 0
    for config_dir in sys.argv[1:]:
        if not os.path.isdir(config_dir):
            print(f"Skip: {config_dir} (not a directory)")
            continue
        
        print(f"\nProcessing: {config_dir}")
        n = fix_sendrecv_types(config_dir)
        total += n
    
    print(f"\n✓ Total: Fixed {total} node types")


if __name__ == '__main__':
    main()


