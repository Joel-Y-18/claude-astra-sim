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

# ----------------------------------------
# Helper functions for node construction
# ----------------------------------------
def add_comp_node(nodes, node_id, name, duration_us, deps=None):
    node = pb.Node()
    node.id = node_id
    node.name = name
    node.type = pb.NodeType.COMP_NODE
    node.duration_micros = duration_us
    if deps:
        for d in deps:
            if d >= 0:
                node.data_deps.append(d)
    nodes.append(node)
    return node_id + 1

def add_tp_allreduce(nodes, node_id, name, comm_size_bytes, tp_size, pg_name, deps=None):
    node = pb.Node()
    node.id = node_id
    node.name = name
    node.type = pb.NodeType.COMM_COLL_NODE

    attr = pb.AttributeProto()
    attr.name = "comm_type"
    attr.int64_val = 0  # ALL_REDUCE
    node.attr.append(attr)

    attr = pb.AttributeProto()
    attr.name = "comm_size"
    attr.int64_val = comm_size_bytes
    node.attr.append(attr)

    attr = pb.AttributeProto()
    attr.name = "comm_group_size"
    attr.int64_val = tp_size
    node.attr.append(attr)

    attr = pb.AttributeProto()
    attr.name = "pg_name"
    attr.string_val = str(pg_name)
    node.attr.append(attr)

    # involved_dim for TP: [False, False, True]
    attr = pb.AttributeProto()
    attr.name = "involved_dim"
    attr.bool_list.values.append(False)
    attr.bool_list.values.append(False)
    attr.bool_list.values.append(True)
    node.attr.append(attr)

    if deps:
        for d in deps:
            if d >= 0:
                node.data_deps.append(d)
    nodes.append(node)
    return node_id + 1

def add_pp_recv(nodes, node_id, name, comm_size_bytes, src_rank, tag, deps=None):
    node = pb.Node()
    node.id = node_id
    node.name = name
    node.type = pb.NodeType.COMM_RECV_NODE

    attr = pb.AttributeProto()
    attr.name = "comm_size"
    attr.int64_val = comm_size_bytes
    node.attr.append(attr)

    attr = pb.AttributeProto()
    attr.name = "comm_src"
    attr.int64_val = src_rank
    node.attr.append(attr)

    attr = pb.AttributeProto()
    attr.name = "comm_tag"
    attr.int64_val = tag
    node.attr.append(attr)

    if deps:
        for d in deps:
            if d >= 0:
                node.data_deps.append(d)
    nodes.append(node)
    return node_id + 1

def add_pp_send(nodes, node_id, name, comm_size_bytes, dst_rank, tag, deps=None):
    node = pb.Node()
    node.id = node_id
    node.name = name
    node.type = pb.NodeType.COMM_SEND_NODE

    attr = pb.AttributeProto()
    attr.name = "comm_size"
    attr.int64_val = comm_size_bytes
    node.attr.append(attr)

    attr = pb.AttributeProto()
    attr.name = "comm_dst"
    attr.int64_val = dst_rank
    node.attr.append(attr)

    attr = pb.AttributeProto()
    attr.name = "comm_tag"
    attr.int64_val = tag
    node.attr.append(attr)

    if deps:
        for d in deps:
            if d >= 0:
                node.data_deps.append(d)
    nodes.append(node)
    return node_id + 1

def add_dp_allreduce(nodes, node_id, name, comm_size_bytes, dp_size, pg_name, deps=None):
    node = pb.Node()
    node.id = node_id
    node.name = name
    node.type = pb.NodeType.COMM_COLL_NODE

    attr = pb.AttributeProto()
    attr.name = "comm_type"
    attr.int64_val = 0  # ALL_REDUCE
    node.attr.append(attr)

    attr = pb.AttributeProto()
    attr.name = "comm_size"
    attr.int64_val = comm_size_bytes
    node.attr.append(attr)

    attr = pb.AttributeProto()
    attr.name = "comm_group_size"
    attr.int64_val = dp_size
    node.attr.append(attr)

    attr = pb.AttributeProto()
    attr.name = "pg_name"
    attr.string_val = str(pg_name)
    node.attr.append(attr)

    # involved_dim for DP: [True, False, False]
    attr = pb.AttributeProto()
    attr.name = "involved_dim"
    attr.bool_list.values.append(True)
    attr.bool_list.values.append(False)
    attr.bool_list.values.append(False)
    node.attr.append(attr)

    if deps:
        for d in deps:
            if d >= 0:
                node.data_deps.append(d)
    nodes.append(node)
    return node_id + 1

def add_metadata_node(nodes):
    node = pb.Node()
    node.id = 0
    node.name = "metadata"
    node.type = pb.NodeType.METADATA_NODE
    nodes.append(node)

def get_rank_coords(rank, tp_size, dp_size):
    pp_rank = rank // (tp_size * dp_size)
    tp_rank = (rank % (tp_size * dp_size)) // dp_size
    dp_rank = rank % dp_size
    return pp_rank, tp_rank, dp_rank

def get_stage_bounds(pp_rank, num_layers, pp_size):
    layers_per_stage = num_layers // pp_size
    stage_start = pp_rank * layers_per_stage
    stage_end = stage_start + layers_per_stage
    return layers_per_stage, stage_start, stage_end

def generate_trace_for_rank(rank, config, comm_info, output_path, num_iterations=3):
    """Generate a trace file for a specific rank"""

    # Extract dimensions
    tp_size = config['tensor_parallel_size']
    pp_size = config['pipeline_parallel_size']
    dp_size = config['data_parallel_size']

    # Calculate position in 3D mesh
    pp_rank, tp_rank, dp_rank = get_rank_coords(rank, tp_size, dp_size)

    print(f"Generating trace for Rank {rank}: PP={pp_rank}, TP={tp_rank}, DP={dp_rank}")

    # Create nodes list and metadata
    nodes = []
    add_metadata_node(nodes)

    node_id = 1  # Start actual nodes from ID 1
    last_comp_id = -1

    # Stage bounds
    layers_per_stage, stage_start, stage_end = get_stage_bounds(pp_rank, config['num_layers'], pp_size)

    # Number of micro-batches
    num_microbatches = config['global_batch_size'] // config['micro_batch_size']

    # Generate traces for multiple training iterations
    for iteration in range(num_iterations):
        # Track per-microbatch tails to allow DP/optimizer to depend on all
        mb_backward_tails = []
        # Serialize forward passes across micro-batches within this stage
        prev_mb_forward_tail_id = -1

        # Process microbatches for this iteration
        for mb in range(num_microbatches):
            # Pipeline recv from previous stage
            if pp_rank > 0:
                pp_recv_id = node_id
                node_id = add_pp_recv(
                    nodes,
                    node_id,
                    f"pp_recv_iter{iteration}_mb{mb}_from_stage{pp_rank-1}",
                    comm_info['pipeline_parallel']['volume_per_comm_bytes'],
                    src_rank=rank - (tp_size * dp_size),
                    tag=iteration * num_microbatches + mb,
                )
            
            # Forward chain across all layers in this stage
            forward_tail_id = pp_recv_id if pp_rank > 0 else -1
            last_forward_compute_id = -1
            for layer_idx in range(stage_start, stage_end):
                # Forward compute
                forward_compute_id = node_id
                deps = []
                if forward_tail_id >= 0:
                    deps.append(forward_tail_id)
                if prev_mb_forward_tail_id >= 0 and layer_idx == stage_start:
                    deps.append(prev_mb_forward_tail_id)
                node_id = add_comp_node(
                    nodes,
                    node_id,
                    f"layer_{layer_idx}_iter{iteration}_mb{mb}_compute",
                    ComputeConfig.FORWARD_US // layers_per_stage,
                    deps=deps,
                )
                forward_tail_id = forward_compute_id
                last_forward_compute_id = forward_compute_id

                # Tensor parallel AllReduce for attention (after forward)
                if tp_size > 1:
                    tp_group_id = pp_rank * dp_size + dp_rank
                    tp_ar_id = node_id
                    node_id = add_tp_allreduce(
                        nodes,
                        node_id,
                        f"tp_allreduce_attention_layer{layer_idx}_iter{iteration}_mb{mb}",
                        comm_info['tensor_parallel']['volume_per_comm_bytes'],
                        tp_size,
                        pg_name=tp_group_id,
                        deps=[forward_tail_id],
                    )
                    forward_tail_id = tp_ar_id

            # Insert a single gradient recv barrier before backward (from next stage)
            grad_barrier_id = -1
            if pp_rank < pp_size - 1:
                grad_barrier_id = node_id
                node_id = add_pp_recv(
                    nodes,
                    node_id,
                    f"pp_grad_recv_iter{iteration}_mb{mb}_from_stage{pp_rank+1}",
                    comm_info['pipeline_parallel']['volume_per_comm_bytes'],
                    src_rank=rank + (tp_size * dp_size),
                    tag=(iteration * num_microbatches + mb) + 100000,
                )

            # Backward chain across all layers in reverse order
            last_bwd_id = -1
            for layer_idx in range(stage_end - 1, stage_start - 1, -1):
                # Backward compute
                dep_id = forward_tail_id if last_bwd_id == -1 else last_bwd_id
                deps = []
                if dep_id >= 0:
                    deps.append(dep_id)
                if grad_barrier_id >= 0 and last_bwd_id == -1:
                    deps.append(grad_barrier_id)

                bwd_compute_id = node_id
                node_id = add_comp_node(
                    nodes,
                    node_id,
                    f"mlp_{layer_idx}_iter{iteration}_mb{mb}_compute",
                    ComputeConfig.BACKWARD_US // layers_per_stage,
                    deps=deps,
                )
                last_bwd_id = bwd_compute_id

                # Tensor parallel AllReduce for MLP (after backward compute)
                if tp_size > 1:
                    tp_group_id = pp_rank * dp_size + dp_rank
                    tp_ar_mlp_id = node_id
                    node_id = add_tp_allreduce(
                        nodes,
                        node_id,
                        f"tp_allreduce_mlp_layer{layer_idx}_iter{iteration}_mb{mb}",
                        comm_info['tensor_parallel']['volume_per_comm_bytes'],
                        tp_size,
                        pg_name=tp_group_id,
                        deps=[last_bwd_id],
                    )
                    last_bwd_id = tp_ar_mlp_id

            # Single gradient send to previous stage after backward completes
            if pp_rank > 0:
                dep = last_bwd_id if last_bwd_id >= 0 else forward_tail_id
                node_id = add_pp_send(
                    nodes,
                    node_id,
                    f"pp_grad_send_iter{iteration}_mb{mb}_to_stage{pp_rank-1}",
                    comm_info['pipeline_parallel']['volume_per_comm_bytes'],
                    dst_rank=rank - (tp_size * dp_size),
                    tag=(iteration * num_microbatches + mb) + 100000,
                    deps=[dep],
                )

            # Forward pipeline send to next stage, immediately after forward chain
            if pp_rank < pp_size - 1:
                node_id = add_pp_send(
                    nodes,
                    node_id,
                    f"pp_send_iter{iteration}_mb{mb}_to_stage{pp_rank+1}",
                    comm_info['pipeline_parallel']['volume_per_comm_bytes'],
                    dst_rank=rank + (tp_size * dp_size),
                    tag=iteration * num_microbatches + mb,
                    deps=[forward_tail_id],
                )

            # Record this micro-batch tail for iteration-level synchronization
            mb_backward_tails.append(last_bwd_id if last_bwd_id != -1 else forward_tail_id)
            # Update previous micro-batch forward tail for next micro-batch
            prev_mb_forward_tail_id = last_forward_compute_id if last_forward_compute_id >= 0 else forward_tail_id

        # Data parallel gradient AllReduce at the end of each iteration
        if dp_size > 1:
            dp_group_id = 8 + pp_rank * tp_size + tp_rank
            # Depend on all micro-batch tails on this rank
            deps = [tid for tid in mb_backward_tails if tid >= 0]
            node_id = add_dp_allreduce(
                nodes,
                node_id,
                f"dp_allreduce_gradients_iter{iteration}",
                comm_info['data_parallel']['volume_per_comm_bytes'],
                dp_size,
                dp_group_id,
                deps=deps,
            )
            # Update last_comp_id to dp allreduce node id - 1 (just created)
            last_comp_id = node_id - 1

        # Add optimizer step at the end of each iteration
        optimizer_deps = [last_comp_id] if dp_size > 1 else [d for d in mb_backward_tails]
        node_id = add_comp_node(
            nodes,
            node_id,
            f"optimizer_step_iter{iteration}",
            ComputeConfig.OPTIMIZER_US,
            deps=optimizer_deps,
        )
    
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