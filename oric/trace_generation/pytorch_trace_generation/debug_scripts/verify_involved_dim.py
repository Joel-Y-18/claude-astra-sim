#!/usr/bin/env python3
"""
Verify involved_dim attributes in Chakra ET files.
Prints all nodes showing parallelism classification.
"""

import sys
import os

sys.path.insert(0, 'extern/graph_frontend/chakra/schema/protobuf')
sys.path.insert(0, 'extern/graph_frontend/chakra/src/third_party/utils')

from et_def_pb2 import GlobalMetadata, Node
from protolib import decodeMessage as decode_msg


def analyze_et_file(et_file):
    """Analyze a Chakra ET file and print parallelism info."""
    print(f"\n{'='*80}")
    print(f"File: {et_file}")
    print(f"{'='*80}")
    
    with open(et_file, 'rb') as f:
        # Skip metadata
        metadata = GlobalMetadata()
        decode_msg(f, metadata)
        
        total_nodes = 0
        comm_nodes = 0
        dp_nodes = 0
        pp_nodes = 0
        tp_nodes = 0
        unknown_comm = 0
        
        while True:
            node = Node()
            if not decode_msg(f, node):
                break
            
            total_nodes += 1
            node_type_name = {1: "COMP", 7: "COLL", 8: "SEND", 9: "RECV"}.get(node.type, f"TYPE_{node.type}")
            
            # Check if communication node
            if node.type in [7, 8, 9]:  # COMM_COLL, COMM_SEND, COMM_RECV
                comm_nodes += 1
                
                # Extract involved_dim
                has_involved = False
                involved_dim = None
                for attr in node.attr:
                    if attr.name == 'involved_dim' and attr.HasField('bool_list'):
                        has_involved = True
                        involved_dim = list(attr.bool_list.values)
                        break
                
                # Classify
                if involved_dim:
                    dp, pp, tp = involved_dim
                    if dp:
                        classification = "DP"
                        dp_nodes += 1
                    elif pp:
                        classification = "PP"
                        pp_nodes += 1
                    elif tp:
                        classification = "TP"
                        tp_nodes += 1
                    else:
                        classification = "NONE?"
                        unknown_comm += 1
                else:
                    classification = "NO_INVOLVED_DIM"
                    unknown_comm += 1
                
                # Print first 30 comm nodes
                if comm_nodes <= 30:
                    print(f"Node {node.id:4d} ({node_type_name:4s}): {node.name[:50]:50s} -> {classification}")
        
        print(f"\n{'Summary':-^80}")
        print(f"Total nodes:        {total_nodes}")
        print(f"Communication:      {comm_nodes}")
        print(f"  DP collectives:   {dp_nodes}")
        print(f"  PP communications: {pp_nodes}")
        print(f"  TP collectives:   {tp_nodes}")
        print(f"  Unknown/missing:  {unknown_comm}")


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Verify involved_dim in Chakra ET traces')
    parser.add_argument('et_files', nargs='+', help='Chakra ET files to analyze')
    args = parser.parse_args()
    
    for et_file in args.et_files:
        if not os.path.exists(et_file):
            print(f"Error: {et_file} not found")
            continue
        
        analyze_et_file(et_file)


if __name__ == '__main__':
    main()



