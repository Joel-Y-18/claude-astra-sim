#!/usr/bin/env python3
"""Analyze node types in Chakra ET file - with correct type mapping"""
import sys
import os

# Add paths
sys.path.insert(0, "/workspace/astra-sim/extern/graph_frontend/chakra/schema/protobuf")
sys.path.insert(0, "/workspace/astra-sim/extern/graph_frontend/chakra/src/third_party/utils")

from protolib import decodeMessage
import et_def_pb2 as pb

def get_node_type_string(raw_type):
    """Convert raw type value to readable string based on actual data"""
    # Based on the debug output, we see:
    # Type 1 appears once (special node)
    # Type 4 is COMP_NODE (all the aten:: operations)
    # We'll need to find communication nodes to see their type value
    
    if raw_type == 1:
        return "METADATA_NODE"  # First node seems to be metadata/header
    elif raw_type == 4:
        return "COMP_NODE"      # Computation nodes
    elif raw_type == 2:
        return "COMM_SEND_NODE" # Likely communication send
    elif raw_type == 3:
        return "COMM_RECV_NODE" # Likely communication receive
    elif raw_type == 5:
        return "COMM_COLL_NODE" # Likely collective communication
    else:
        return f"TYPE_{raw_type}"

def analyze_trace(filepath, output_file, sample_size=1000000):
    print(f"Analyzing: {filepath}")
    print(f"Output will be written to: {output_file}")
    
    with open(filepath, "rb") as f, open(output_file, "w") as out:
        # Skip metadata
        md = pb.GlobalMetadata()
        ok = decodeMessage(f, md)
        if not ok:
            print("Failed to decode metadata")
            return
        
        print(f"Version: {md.version}")
        out.write(f"# Chakra Trace Analysis - Fixed Type Mapping\n")
        out.write(f"# File: {filepath}\n")
        out.write(f"# Version: {md.version}\n")
        out.write(f"# Format: ID | Raw_Type | Type_Name | Node_Name\n")
        out.write(f"{'='*80}\n")
        
        # Count node types
        type_counts = {}
        total_nodes = 0
        
        # Write first sample_size nodes to file, but count all
        print("Reading nodes...")
        while True:
            node = pb.Node()
            if not decodeMessage(f, node):
                break
            
            raw_type = node.type
            node_type_str = get_node_type_string(raw_type)
            
            # Get node name if available
            node_name = node.name if hasattr(node, 'name') and node.name else ""
            
            # Write first sample_size entries to file
            if total_nodes < sample_size:
                out.write(f"{node.id:8d} | {raw_type:8d} | {node_type_str:20s} | {node_name}\n")
            
            # Update counts
            type_counts[raw_type] = type_counts.get(raw_type, 0) + 1
            total_nodes += 1
            
            if total_nodes % 50000 == 0:
                print(f"  Processed {total_nodes} nodes...")
        
        # Write summary
        out.write(f"\n{'='*80}\n")
        out.write(f"# SUMMARY\n")
        out.write(f"# Total nodes: {total_nodes}\n")
        out.write(f"# Node type distribution by raw type value:\n")
        
        for raw_type, count in sorted(type_counts.items()):
            percentage = (count / total_nodes * 100) if total_nodes > 0 else 0
            type_name = get_node_type_string(raw_type)
            out.write(f"#   Type {raw_type} ({type_name:20s}): {count:8d} ({percentage:6.2f}%)\n")
        
        print(f"\nAnalysis complete!")
        print(f"Total nodes analyzed: {total_nodes}")
        print("\nNode type distribution:")
        for raw_type, count in sorted(type_counts.items()):
            percentage = (count / total_nodes * 100) if total_nodes > 0 else 0
            type_name = get_node_type_string(raw_type)
            print(f"  Type {raw_type} ({type_name:20s}): {count:8d} ({percentage:6.2f}%)")
        
        # Check if we found communication nodes
        comm_types = [2, 3, 5]  # Expected communication type values
        found_comm = any(t in type_counts for t in comm_types)
        if not found_comm:
            print("\nNote: No communication nodes found in first part of trace.")
            print("Communication nodes may appear later in the file.")

if __name__ == "__main__":
    if len(sys.argv) > 2:
        analyze_trace(sys.argv[1], sys.argv[2])
    else:
        # Default paths
        input_file = "/workspace/astra-sim/examples/workload/eth/MoE8x13B_TP4_PP4_DP8/chakra.0.et"
        output_file = "/workspace/astra-sim/oric/nodes_fixed.txt"
        print(f"Using defaults: {input_file} -> {output_file}")
        analyze_trace(input_file, output_file, sample_size=1000)
