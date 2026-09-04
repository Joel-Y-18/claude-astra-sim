#!/usr/bin/env python3
"""
Stage 4: Add involved_dim attribute to MLSynth-generated Chakra ET files.

MLSynth sets pg_name on collective nodes but NOT involved_dim.
This script maps pg_name to involved_dim [DP, PP, TP] boolean array.

Mapping:
- pg_name starting with "tp_" -> [False, False, True] (TP)
- Other pg_name patterns (DP groups like "pp_0_tp_0", "", "_tp_0") -> [True, False, False] (DP)
- SEND/RECV nodes -> [False, True, False] (PP)
"""

import sys
import os
from pathlib import Path

# Add Chakra protobuf paths
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "extern/graph_frontend/chakra/schema/protobuf"))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "extern/graph_frontend/chakra/src/third_party/utils"))

from et_def_pb2 import GlobalMetadata, Node, NodeType, AttributeProto
from protolib import encodeMessage as encode_msg, decodeMessage as decode_msg


def pg_name_to_involved_dim(pg_name):
    """Map pg_name string to involved_dim [DP, PP, TP] boolean array.
    
    MLSynth pg_name patterns:
    - "tp_0", "tp_1", ... -> TP (tensor parallel AllReduce)
    - "pp_0_tp_0", "_tp_0", "" -> DP (data parallel AllReduce)
    """
    if pg_name and pg_name.startswith("tp_"):
        return [False, False, True]   # TP
    else:
        return [True, False, False]   # DP


def add_involved_dim_to_et(et_file):
    """Add involved_dim attribute to Chakra ET nodes based on pg_name or node type."""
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
            
            # Handle SEND/RECV nodes (Pipeline Parallel)
            if node.type == NodeType.COMM_SEND_NODE or node.type == NodeType.COMM_RECV_NODE:
                # Check if already has involved_dim
                has_involved_dim = any(attr.name == 'involved_dim' for attr in node.attr)
                
                if not has_involved_dim:
                    attr = node.attr.add()
                    attr.name = 'involved_dim'
                    attr.bool_list.values.append(False)  # DP
                    attr.bool_list.values.append(True)   # PP
                    attr.bool_list.values.append(False)  # TP
                    nodes_updated += 1
            
            # Handle COLL nodes (TP or DP based on pg_name)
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
                    involved_dim = pg_name_to_involved_dim(pg_name)
                    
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


def process_directory(trace_dir):
    """Process all .et files in a directory."""
    trace_dir = Path(trace_dir)
    
    if not trace_dir.is_dir():
        print(f"Error: {trace_dir} is not a directory")
        sys.exit(1)
    
    et_files = sorted(trace_dir.glob("*.et"))
    
    if not et_files:
        print(f"No .et files found in {trace_dir}")
        sys.exit(1)
    
    print(f"Processing {len(et_files)} trace files in {trace_dir}")
    print("=" * 80)
    
    total_updated = 0
    for et_file in et_files:
        updated = add_involved_dim_to_et(str(et_file))
        print(f"  {et_file.name}: added involved_dim to {updated} nodes")
        total_updated += updated
    
    print("=" * 80)
    print(f"✓ Total: added involved_dim to {total_updated} nodes")
    return total_updated


def main():
    if len(sys.argv) != 2:
        print("Usage: python add_involved_dim.py <trace_directory>")
        print()
        print("Adds involved_dim attribute to MLSynth-generated Chakra ET files.")
        print("  - SEND/RECV nodes -> [False, True, False] (PP)")
        print("  - COLL nodes with pg_name 'tp_*' -> [False, False, True] (TP)")
        print("  - Other COLL nodes -> [True, False, False] (DP)")
        sys.exit(1)
    
    trace_dir = sys.argv[1]
    process_directory(trace_dir)


if __name__ == '__main__':
    main()
