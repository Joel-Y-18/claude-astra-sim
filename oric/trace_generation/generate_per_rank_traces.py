#!/usr/bin/env python3
"""
Generate per-rank Chakra ET traces from configuration and communication data
"""

import json
import argparse
from pathlib import Path

# Import compute configuration
from compute_config import ComputeConfig

# Try to import the protobuf modules
try:
    import et_def_pb2 as pb
    from protolib import encodeMessage
except ImportError:
    print("Error: Could not import Chakra modules. Make sure Chakra is installed.")
    print("Error details: No module named 'protolib'")
    exit(1)

def generate_trace_for_rank(rank, config, comm_info, output_path, num_iterations=3):
    """Generate a trace file for a specific rank"""
    
    # Extract dimensions
    tp_size = config['tensor_parallel_size']
    pp_size = config['pipeline_parallel_size'] 
    dp_size = config['data_parallel_size']
    
    # Calculate position in 3D mesh
    pp_rank = rank // (tp_size * dp_size)
    tp_rank = (rank % (tp_size * dp_size)) // dp_size
    dp_rank = rank % dp_size
    
    print(f"Generating trace for Rank {rank}: PP={pp_rank}, TP={tp_rank}, DP={dp_rank}")
    
    # Create nodes list
    nodes = []
    
    # Add metadata node
    metadata_node = pb.Node()
    metadata_node.id = 0
    metadata_node.name = "metadata"
    metadata_node.type = pb.NodeType.METADATA_NODE
    nodes.append(metadata_node)
    
    node_id = 1  # Start actual nodes from ID 1
    last_comp_id = -1
    
    # Number of layers per pipeline stage
    layers_per_stage = config['num_layers'] // pp_size
    stage_start = pp_rank * layers_per_stage
    stage_end = stage_start + layers_per_stage
    
    # Number of micro-batches
    num_microbatches = config['global_batch_size'] // config['micro_batch_size']
    
    # Generate traces for multiple training iterations
    for iteration in range(num_iterations):
        # Process microbatches for this iteration
        for mb in range(num_microbatches):
            # Pipeline recv from previous stage
            if pp_rank > 0:
                node = pb.Node()
                node.id = node_id
                node.name = f"pp_recv_iter{iteration}_mb{mb}_from_stage{pp_rank-1}"
                node.type = pb.NodeType.COMM_RECV_NODE
                
                attr = pb.AttributeProto()
                attr.name = "comm_size"
                attr.int64_val = comm_info['pipeline_parallel']['volume_per_comm_bytes']
                node.attr.append(attr)
                
                attr = pb.AttributeProto()
                attr.name = "comm_src"
                attr.int64_val = rank - (tp_size * dp_size)  # Previous pipeline stage
                node.attr.append(attr)
                
                attr = pb.AttributeProto()
                attr.name = "comm_tag"
                attr.int64_val = iteration * num_microbatches + mb  # Unique tag per iteration and mb
                node.attr.append(attr)
                
                # Note: P2P operations don't need involved_dim
                
                if last_comp_id >= 0:
                    node.data_deps.append(last_comp_id)
                
                nodes.append(node)
                last_comp_id = node_id
                node_id += 1
            
            # Process layers: run all forward computes first (with TP attention AR),
            # then start backward only after the full forward chain completes. Backward
            # runs in reverse layer order (with TP MLP AR) and is chained only to the
            # previous backward (first backward depends on the final forward).

            # Forward chain across all layers in this stage
            forward_tail_id = last_comp_id
            for layer_idx in range(stage_start, stage_end):
                # Forward compute
                node = pb.Node()
                node.id = node_id
                node.name = f"layer_{layer_idx}_iter{iteration}_mb{mb}_compute"
                node.type = pb.NodeType.COMP_NODE
                # Divide compute time by number of layers in this pipeline stage
                layers_per_stage = (stage_end - stage_start)
                node.duration_micros = ComputeConfig.FORWARD_US // layers_per_stage

                if forward_tail_id >= 0:
                    node.data_deps.append(forward_tail_id)

                nodes.append(node)
                forward_tail_id = node_id
                node_id += 1

                # Tensor parallel AllReduce for attention (after forward)
                if tp_size > 1:
                    node = pb.Node()
                    node.id = node_id
                    node.name = f"tp_allreduce_attention_layer{layer_idx}_iter{iteration}_mb{mb}"
                    node.type = pb.NodeType.COMM_COLL_NODE

                    attr = pb.AttributeProto()
                    attr.name = "comm_type"
                    attr.int64_val = 0  # ALL_REDUCE = 0
                    node.attr.append(attr)

                    attr = pb.AttributeProto()
                    attr.name = "comm_size"
                    attr.int64_val = comm_info['tensor_parallel']['volume_per_comm_bytes']
                    node.attr.append(attr)

                    # Add tensor parallel group info
                    attr = pb.AttributeProto()
                    attr.name = "comm_group_size"
                    attr.int64_val = tp_size
                    node.attr.append(attr)

                    # Add process group name (TP groups are 0-3)
                    tp_group_id = pp_rank * dp_size + dp_rank
                    attr = pb.AttributeProto()
                    attr.name = "pg_name"
                    attr.string_val = str(tp_group_id)
                    node.attr.append(attr)

                    # Add involved_dim for TP (dimension 2: [false, false, true])
                    attr = pb.AttributeProto()
                    attr.name = "involved_dim"
                    attr.bool_list.values.append(False)  # dim 0 (DP)
                    attr.bool_list.values.append(False)  # dim 1 (PP)
                    attr.bool_list.values.append(True)   # dim 2 (TP)
                    node.attr.append(attr)

                    node.data_deps.append(forward_tail_id)
                    nodes.append(node)
                    forward_tail_id = node_id
                    node_id += 1

            # Backward chain across all layers in reverse order
            last_bwd_id = -1
            for layer_idx in range(stage_end - 1, stage_start - 1, -1):
                # Backward compute
                node = pb.Node()
                node.id = node_id
                node.name = f"mlp_{layer_idx}_iter{iteration}_mb{mb}_compute"
                node.type = pb.NodeType.COMP_NODE
                # Divide compute time by number of layers in this pipeline stage
                layers_per_stage = (stage_end - stage_start)
                node.duration_micros = ComputeConfig.BACKWARD_US // layers_per_stage

                # First backward depends on final forward; subsequent on previous backward
                dep_id = forward_tail_id if last_bwd_id == -1 else last_bwd_id
                if dep_id >= 0:
                    node.data_deps.append(dep_id)

                nodes.append(node)
                last_bwd_id = node_id
                node_id += 1

                # Tensor parallel AllReduce for MLP (after backward compute)
                if tp_size > 1:
                    node = pb.Node()
                    node.id = node_id
                    node.name = f"tp_allreduce_mlp_layer{layer_idx}_iter{iteration}_mb{mb}"
                    node.type = pb.NodeType.COMM_COLL_NODE

                    attr = pb.AttributeProto()
                    attr.name = "comm_type"
                    attr.int64_val = 0  # ALL_REDUCE = 0
                    node.attr.append(attr)

                    attr = pb.AttributeProto()
                    attr.name = "comm_size"
                    attr.int64_val = comm_info['tensor_parallel']['volume_per_comm_bytes']
                    node.attr.append(attr)

                    attr = pb.AttributeProto()
                    attr.name = "comm_group_size"
                    attr.int64_val = tp_size
                    node.attr.append(attr)

                    # Add process group name (TP groups are 0-3)
                    tp_group_id = pp_rank * dp_size + dp_rank
                    attr = pb.AttributeProto()
                    attr.name = "pg_name"
                    attr.string_val = str(tp_group_id)
                    node.attr.append(attr)

                    # Add involved_dim for TP (dimension 2: [false, false, true])
                    attr = pb.AttributeProto()
                    attr.name = "involved_dim"
                    attr.bool_list.values.append(False)  # dim 0 (DP)
                    attr.bool_list.values.append(False)  # dim 1 (PP)
                    attr.bool_list.values.append(True)   # dim 2 (TP)
                    node.attr.append(attr)

                    node.data_deps.append(last_bwd_id)
                    nodes.append(node)
                    last_bwd_id = node_id
                    node_id += 1

            # Update last_comp_id to the tail of backward chain (or forward if no backward)
            last_comp_id = last_bwd_id if last_bwd_id != -1 else forward_tail_id
            
            # Pipeline send to next stage
            if pp_rank < pp_size - 1:
                node = pb.Node()
                node.id = node_id
                node.name = f"pp_send_iter{iteration}_mb{mb}_to_stage{pp_rank+1}"
                node.type = pb.NodeType.COMM_SEND_NODE
                
                attr = pb.AttributeProto()
                attr.name = "comm_size"
                attr.int64_val = comm_info['pipeline_parallel']['volume_per_comm_bytes']
                node.attr.append(attr)
                
                attr = pb.AttributeProto()
                attr.name = "comm_dst"
                attr.int64_val = rank + (tp_size * dp_size)  # Next pipeline stage
                node.attr.append(attr)
                
                attr = pb.AttributeProto()
                attr.name = "comm_tag"
                attr.int64_val = iteration * num_microbatches + mb  # Unique tag per iteration and mb
                node.attr.append(attr)
                
                # Note: P2P operations don't need involved_dim
                
                node.data_deps.append(last_comp_id)
                nodes.append(node)
                last_comp_id = node_id
                node_id += 1
        
        # Data parallel gradient AllReduce at the end of each iteration
        if dp_size > 1:
            node = pb.Node()
            node.id = node_id
            node.name = f"dp_allreduce_gradients_iter{iteration}"
            node.type = pb.NodeType.COMM_COLL_NODE
            
            attr = pb.AttributeProto()
            attr.name = "comm_type"
            attr.int64_val = 0  # ALL_REDUCE = 0
            node.attr.append(attr)
            
            attr = pb.AttributeProto()
            attr.name = "comm_size"
            attr.int64_val = comm_info['data_parallel']['volume_per_comm_bytes']
            node.attr.append(attr)
            
            attr = pb.AttributeProto()
            attr.name = "comm_group_size"
            attr.int64_val = dp_size
            node.attr.append(attr)
            
            # Add process group name (DP groups are 8-11)
            dp_group_id = 8 + pp_rank * tp_size + tp_rank
            attr = pb.AttributeProto()
            attr.name = "pg_name"
            attr.string_val = str(dp_group_id)
            node.attr.append(attr)
            
            # Add involved_dim for DP (dimension 0: [true, false, false])
            attr = pb.AttributeProto()
            attr.name = "involved_dim"
            attr.bool_list.values.append(True)   # dim 0 (DP)
            attr.bool_list.values.append(False)  # dim 1 (PP)
            attr.bool_list.values.append(False)  # dim 2 (TP)
            node.attr.append(attr)
            
            if last_comp_id >= 0:
                node.data_deps.append(last_comp_id)
            
            nodes.append(node)
            last_comp_id = node_id
            node_id += 1
        
        # Add optimizer step at the end of each iteration
        node = pb.Node()
        node.id = node_id
        node.name = f"optimizer_step_iter{iteration}"
        node.type = pb.NodeType.COMP_NODE
        # Set duration directly on the node, not as an attribute!
        node.duration_micros = ComputeConfig.OPTIMIZER_US
        
        if last_comp_id >= 0:
            node.data_deps.append(last_comp_id)
        
        nodes.append(node)
        last_comp_id = node_id
        node_id += 1
    
    # Write trace to file
    output_path = Path(output_path)
    if not output_path.parent.exists():
        output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'wb') as f:
        for node in nodes:
            encodeMessage(f, node)
    
    print(f"  Wrote {len(nodes)} nodes to {output_path}")
    
    # Count different types
    comp_count = sum(1 for n in nodes if n.type == pb.NodeType.COMP_NODE)
    coll_count = sum(1 for n in nodes if n.type == pb.NodeType.COMM_COLL_NODE)
    p2p_count = sum(1 for n in nodes if n.type in [pb.NodeType.COMM_SEND_NODE, pb.NodeType.COMM_RECV_NODE])
    print(f"  Compute: {comp_count}, Collective: {coll_count}, P2P: {p2p_count}")

def generate_comm_groups(config, output_dir):
    """Generate comm_groups.json file for process groups"""
    tp_size = config['tensor_parallel_size']
    pp_size = config['pipeline_parallel_size']
    dp_size = config['data_parallel_size']
    world_size = tp_size * pp_size * dp_size
    
    comm_groups = {}
    
    # Tensor parallel groups (groups 0-3)
    for pp_rank in range(pp_size):
        for dp_rank in range(dp_size):
            group_id = pp_rank * dp_size + dp_rank
            ranks = []
            for tp_rank in range(tp_size):
                rank = pp_rank * (tp_size * dp_size) + tp_rank * dp_size + dp_rank
                ranks.append(rank)
            comm_groups[str(group_id)] = ranks
    
    # Pipeline parallel groups (groups 4-7)
    for tp_rank in range(tp_size):
        for dp_rank in range(dp_size):
            group_id = 4 + tp_rank * dp_size + dp_rank
            ranks = []
            for pp_rank in range(pp_size):
                rank = pp_rank * (tp_size * dp_size) + tp_rank * dp_size + dp_rank
                ranks.append(rank)
            comm_groups[str(group_id)] = ranks
    
    # Data parallel groups (groups 8-11)
    for pp_rank in range(pp_size):
        for tp_rank in range(tp_size):
            group_id = 8 + pp_rank * tp_size + tp_rank
            ranks = []
            for dp_rank in range(dp_size):
                rank = pp_rank * (tp_size * dp_size) + tp_rank * dp_size + dp_rank
                ranks.append(rank)
            comm_groups[str(group_id)] = ranks
    
    output_path = Path(output_dir) / "comm_groups.json"
    with open(output_path, 'w') as f:
        json.dump(comm_groups, f, indent=2)
    
    print(f"✓ Generated process groups: {output_path}")
    return comm_groups

def main():
    # Print compute configuration summary
    print(ComputeConfig.get_summary())
    
    parser = argparse.ArgumentParser(description='Generate per-rank Chakra ET traces')
    parser.add_argument('--config', required=True, help='Path to config JSON file')
    parser.add_argument('--comm', required=True, help='Path to communication JSON file')
    parser.add_argument('--output-prefix', required=True, help='Output file prefix (e.g., 8gpu_traces/chakra_8gpu)')
    parser.add_argument('--iterations', type=int, default=3, help='Number of training iterations (default: 3)')
    args = parser.parse_args()
    
    # Load configuration
    with open(args.config, 'r') as f:
        config = json.load(f)
    
    # Load communication info
    with open(args.comm, 'r') as f:
        comm_info = json.load(f)
    
    # Extract dimensions from config
    world_size = config['world_size']
    pp_size = config['pipeline_parallel_size']
    tp_size = config['tensor_parallel_size'] 
    dp_size = config['data_parallel_size']
    
    print(f"\nGenerating per-rank traces for {world_size} ranks with {args.iterations} training iterations")
    print(f"Configuration: PP={pp_size}, TP={tp_size}, DP={dp_size}")
    print(f"Model: {config['num_layers']} layers, {config['num_attention_heads']} heads")
    print(f"Batch: Global={config['global_batch_size']}, Micro={config['micro_batch_size']}")
    
    # Print process group info
    print("\nParallelism Groups:")
    
    # Tensor parallel groups
    tp_groups = []
    for pp_rank in range(pp_size):
        for dp_rank in range(dp_size):
            group = []
            for tp_rank in range(tp_size):
                rank = pp_rank * (tp_size * dp_size) + tp_rank * dp_size + dp_rank
                group.append(rank)
            tp_groups.append(group)
    print(f"  Tensor Parallel groups: {tp_groups}")
    
    # Pipeline parallel groups  
    pp_groups = []
    for tp_rank in range(tp_size):
        for dp_rank in range(dp_size):
            group = []
            for pp_rank in range(pp_size):
                rank = pp_rank * (tp_size * dp_size) + tp_rank * dp_size + dp_rank
                group.append(rank)
            pp_groups.append(group)
    print(f"  Pipeline Parallel groups: {pp_groups}")
    
    # Data parallel groups
    dp_groups = []
    for pp_rank in range(pp_size):
        for tp_rank in range(tp_size):
            group = []
            for dp_rank in range(dp_size):
                rank = pp_rank * (tp_size * dp_size) + tp_rank * dp_size + dp_rank
                group.append(rank)
            dp_groups.append(group)
    print(f"  Data Parallel groups: {dp_groups}")
    
    # Generate traces for each rank
    print()
    total_nodes = 0
    for rank in range(world_size):
        output_path = f"{args.output_prefix}.{rank}.et"
        generate_trace_for_rank(rank, config, comm_info, output_path, args.iterations)
        
        # Count nodes in generated file
        with open(output_path, 'rb') as f:
            node_count = 0
            while True:
                try:
                    # Try to read a node
                    data = f.read(4)  # Read message size
                    if not data:
                        break
                    size = int.from_bytes(data, byteorder='little')
                    f.read(size)  # Skip the actual message
                    node_count += 1
                except:
                    break
            total_nodes += node_count
    
    # Generate comm_groups.json
    output_dir = Path(args.output_prefix).parent
    generate_comm_groups(config, output_dir)
    
    print(f"\n✓ Generated {world_size} trace files")
    print(f"✓ Total nodes across all ranks: {total_nodes}")
    print(f"\nTraces ready for AstraSim simulation!")
    print(f"Use prefix: {args.output_prefix}")
    
if __name__ == '__main__':
    main()