#!/usr/bin/env python3
"""
Shared utilities for Chakra trace processing.

This module provides common functions for reading, writing, and analyzing
Chakra execution traces.
"""

import sys
from pathlib import Path
from collections import defaultdict, deque

# Import chakra protobuf definitions and utilities
# Path: oric/mlsynth_preprocess/chakra_utils.py -> parent.parent.parent = astra-sim-pytorch/
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "extern/graph_frontend/chakra/schema/protobuf"))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "extern/graph_frontend/chakra/src/third_party/utils"))
from et_def_pb2 import GlobalMetadata, Node, NodeType
from protolib import encodeMessage as encode_msg, decodeMessage as decode_msg


def read_chakra_trace(filepath):
    """Read a Chakra trace file and return nodes as a list."""
    nodes = []
    with open(filepath, 'rb') as f:
        metadata = GlobalMetadata()
        decode_msg(f, metadata)
        
        while True:
            node = Node()
            if not decode_msg(f, node):
                break
            nodes.append(node)
    
    return nodes


def write_chakra_trace(filepath, nodes, original_filepath):
    """Write nodes to a Chakra trace file, preserving global metadata."""
    metadata = GlobalMetadata()
    with open(original_filepath, 'rb') as f:
        decode_msg(f, metadata)
    
    with open(filepath, 'wb') as f:
        encode_msg(f, metadata)
        for node in nodes:
            encode_msg(f, node)


def get_node_dimension(node):
    """Determine the parallelism dimension of a communication node.
    
    Returns:
        1: DP (Data Parallel)
        2: PP (Pipeline Parallel)
        3: TP (Tensor Parallel)
        4: EP (Expert Parallel)
        0: Unknown/Not a comm node
    """
    # BATON waits are COMP nodes with no network traffic, but are EP
    # boundaries for reconfiguration sequencing.
    is_baton_wait = node.type == NodeType.COMP_NODE and any(
        attr.name == "is_baton_wait" and attr.bool_val for attr in node.attr
    )

    # Check involved_dim attribute for comm nodes and BATON waits.
    if node.type in (NodeType.COMM_SEND_NODE, NodeType.COMM_RECV_NODE, NodeType.COMM_COLL_NODE) or is_baton_wait:
        for attr in node.attr:
            if attr.name == "involved_dim":
                if attr.HasField("bool_list"):
                    for i, val in enumerate(attr.bool_list.values):
                        if val:
                            return i + 1
        
        # Fallback for SEND/RECV without involved_dim: assume PP
        if node.type in (NodeType.COMM_SEND_NODE, NodeType.COMM_RECV_NODE):
            return 2  # PP
        return 0
    
    return 0


def build_dependency_graph(nodes):
    """Build forward and backward dependency graphs.
    
    Returns:
        tuple: (forward_deps, backward_deps, node_map)
            - forward_deps: dict[node_id -> set of child node_ids]
            - backward_deps: dict[node_id -> set of parent node_ids]
            - node_map: dict[node_id -> node]
    """
    forward_deps = defaultdict(set)
    backward_deps = defaultdict(set)
    node_map = {}
    
    for node in nodes:
        node_map[node.id] = node
        
        for parent_id in node.data_deps:
            forward_deps[parent_id].add(node.id)
            backward_deps[node.id].add(parent_id)
        
        for parent_id in node.ctrl_deps:
            forward_deps[parent_id].add(node.id)
            backward_deps[node.id].add(parent_id)
    
    return forward_deps, backward_deps, node_map


def topological_sort_comm_nodes(nodes):
    """Get comm nodes in execution order using topological sort.
    
    Returns list of (node_id, dimension, node) tuples in execution order.
    """
    forward_deps, backward_deps, node_map = build_dependency_graph(nodes)
    
    in_degree = {node.id: len(backward_deps[node.id]) for node in nodes}
    queue = deque([node.id for node in nodes if in_degree[node.id] == 0])
    
    comm_nodes_ordered = []
    while queue:
        node_id = queue.popleft()
        node = node_map[node_id]
        
        node_dim = get_node_dimension(node)
        if node_dim != 0:
            comm_nodes_ordered.append((node_id, node_dim, node))
        
        for child_id in forward_deps[node_id]:
            in_degree[child_id] -= 1
            if in_degree[child_id] == 0:
                queue.append(child_id)
    
    return comm_nodes_ordered


def get_node_type_name(node):
    """Get human-readable node type name."""
    return {
        NodeType.COMM_COLL_NODE: "COLL",
        NodeType.COMM_SEND_NODE: "SEND",
        NodeType.COMM_RECV_NODE: "RECV",
        NodeType.COMP_NODE: "WAIT",
    }.get(node.type, "?")
