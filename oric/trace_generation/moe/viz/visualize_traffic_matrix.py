#!/usr/bin/env python3
"""
Visualize expert-to-expert traffic matrix as a heatmap.

This shows the All-to-All communication pattern: how many tokens from each
source rank/expert go to each destination expert.

Usage:
    # Step 1: Extract traffic matrix PER ITERATION (requires torch)
    # Use --num-layers to specify MoE layers per iteration
    docker run --rm -v $(pwd):/workspace -v /data:/data -w /workspace \
        registry.gitlab.com/ori9000/my-astra-sim/megatron-trace:v3 \
        python3 oric/trace_generation/moe/viz/visualize_traffic_matrix.py \
        <traffic_dir> --extract --num-layers 4

    # Step 2: Visualize (requires matplotlib)
    docker run --rm -v $(pwd):/workspace -v /data:/data -w /workspace \
        astra-sim:viz \
        python3 oric/trace_generation/moe/viz/visualize_traffic_matrix.py \
        <trace_dir> --visualize --all-buckets

Output files:
    With --num-layers:           traffic_matrix_per_iteration.json (iteration_1, ..., all_iterations)
    With --num-layers --per-layer: also traffic_matrix_per_layer.json (iteration/layer nested)
    Without:                     traffic_matrix.json (step_1, steps_1_5, steps_1_100, all_steps)
"""
import argparse
import json
import os
import sys
import math
import numpy as np


def extract_traffic_matrix(traffic_dir: str, output_dir: str, num_experts_per_rank: int = None, 
                           num_layers: int = None, per_layer: bool = False):
    """
    Extract traffic matrix from .pt files showing source->destination token counts.
    
    With --num-layers specified, generates per-iteration matrices:
    - iteration_1, iteration_2, ... (each aggregates num_layers steps)
    - all_iterations: sum of all iterations
    
    Without --num-layers, generates step-based buckets (legacy):
    - step_1: first step only
    - steps_1_5: sum of first 5 steps
    - steps_1_100: sum of first 100 steps  
    - all_steps: sum of all steps
    
    The matrix[src_rank][dst_expert] = count of tokens from src_rank going to dst_expert
    """
    import torch
    
    # Check if traffic/ subdirectory exists
    if os.path.isdir(os.path.join(traffic_dir, 'traffic')):
        traffic_dir = os.path.join(traffic_dir, 'traffic')
    
    files = sorted(os.listdir(traffic_dir))
    
    # Check for consolidated format
    rank_files = [f for f in files if f.startswith('traffic_rank') and f.endswith('.pt') and f.count('_') == 1]
    
    if not rank_files:
        print("Error: No consolidated traffic files found. Run consolidate_traffic.py first.")
        sys.exit(1)
    
    print(f"Found {len(rank_files)} consolidated traffic files")
    
    # Load data one rank at a time to save memory
    num_ranks = len(rank_files)
    num_experts = None
    all_steps = None
    
    # First pass: get metadata
    first_file = sorted(rank_files)[0]
    data = torch.load(os.path.join(traffic_dir, first_file), map_location='cpu')
    num_experts = data['num_experts']
    all_steps = sorted(data['steps'])
    num_steps = len(all_steps)
    del data
    
    print(f"  {num_ranks} ranks, {num_steps} steps, {num_experts} total experts")
    
    # Determine experts per rank
    if num_experts_per_rank is None:
        num_experts_per_rank = num_experts // num_ranks
    
    print(f"  Experts per rank: {num_experts_per_rank}")
    
    # Define aggregation buckets based on mode
    if num_layers is not None:
        # Per-iteration mode: group steps by iteration
        num_iterations = num_steps // num_layers
        remainder = num_steps % num_layers
        if remainder != 0:
            print(f"  Warning: {num_steps} steps not evenly divisible by {num_layers} layers "
                  f"({remainder} extra steps will be in last iteration)")
            num_iterations += 1
        
        print(f"  Per-iteration mode: {num_layers} layers/iter, {num_iterations} iterations")
        
        buckets = {}
        for iter_idx in range(num_iterations):
            start_step = iter_idx * num_layers
            end_step = min((iter_idx + 1) * num_layers, num_steps)
            buckets[f'iteration_{iter_idx + 1}'] = list(range(start_step, end_step))
        
        # Also add all_iterations (same as all_steps but with better naming)
        buckets['all_iterations'] = list(range(num_steps))
        
        output_filename = 'traffic_matrix_per_iteration.json'
    else:
        # Legacy step-based mode
        buckets = {
            'step_1': [0],  # First step only (index 0)
            'steps_1_5': list(range(min(5, num_steps))),
            'steps_1_100': list(range(min(100, num_steps))),
            'all_steps': list(range(num_steps)),
        }
        num_iterations = None
        output_filename = 'traffic_matrix.json'
    
    # Initialize matrices for each bucket
    traffic_matrices = {name: np.zeros((num_ranks, num_experts), dtype=np.int64) 
                       for name in buckets}
    
    # Per-layer matrices: one matrix per individual step
    per_layer_matrices = None
    if per_layer and num_layers is not None:
        per_layer_matrices = np.zeros((num_steps, num_ranks, num_experts), dtype=np.int64)
    
    # Process each rank file
    for f in sorted(rank_files):
        print(f"  Processing {f}...", flush=True)
        data = torch.load(os.path.join(traffic_dir, f), map_location='cpu')
        rank = data['rank']
        indices = data['indices'].numpy()  # [num_steps, seq_len, topk]
        
        # For each bucket, sum the relevant steps using fast numpy bincount
        for bucket_name, step_indices in buckets.items():
            valid_steps = [i for i in step_indices if i < len(indices)]
            if not valid_steps:
                continue
            
            # Get all indices for these steps and flatten
            bucket_indices = indices[valid_steps].flatten()
            
            # Filter valid expert indices and count with bincount
            valid_mask = (bucket_indices >= 0) & (bucket_indices < num_experts)
            valid_indices = bucket_indices[valid_mask]
            
            counts = np.bincount(valid_indices, minlength=num_experts)
            traffic_matrices[bucket_name][rank, :] += counts
        
        # Per-layer: compute matrix for each individual step
        if per_layer_matrices is not None:
            for step_idx in range(min(num_steps, len(indices))):
                step_indices = indices[step_idx].flatten()
                valid_mask = (step_indices >= 0) & (step_indices < num_experts)
                valid_indices = step_indices[valid_mask]
                counts = np.bincount(valid_indices, minlength=num_experts)
                per_layer_matrices[step_idx, rank, :] += counts
        
        del data, indices  # Free memory
        print(f"    Done with {f}", flush=True)
    
    # Save per-iteration JSON (same as before)
    result = {
        'num_ranks': num_ranks,
        'num_experts': num_experts,
        'num_experts_per_rank': num_experts_per_rank,
        'total_steps': num_steps,
        'buckets': {name: {'step_indices': indices, 'num_steps': len(indices)} 
                   for name, indices in buckets.items()},
        'traffic_matrices': {name: matrix.tolist() for name, matrix in traffic_matrices.items()},
        'description': 'traffic_matrices[bucket][src_rank][dst_expert] = token count',
    }
    
    if num_layers is not None:
        result['num_layers'] = num_layers
        result['num_iterations'] = num_iterations
    
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, output_filename)
    with open(output_path, 'w') as f:
        json.dump(result, f, indent=2)
    
    print(f"Saved traffic matrix to: {output_path}")
    
    # Print summary
    for name, matrix in traffic_matrices.items():
        print(f"  {name}: total={matrix.sum():,}, mean={matrix.mean():.1f}")
    
    # Save per-layer JSON
    if per_layer_matrices is not None:
        _save_per_layer_json(per_layer_matrices, traffic_matrices, num_ranks, num_experts,
                             num_experts_per_rank, num_steps, num_layers, num_iterations,
                             output_dir)
    
    return result


def _save_per_layer_json(per_layer_matrices, traffic_matrices, num_ranks, num_experts,
                         num_experts_per_rank, num_steps, num_layers, num_iterations,
                         output_dir):
    """
    Save a per-layer JSON with nested iteration/layer structure.
    
    Output structure:
        traffic_matrices:
            iteration_1:
                layer_1: [src_rank x dst_expert]
                layer_2: ...
                all_layers: [summed across layers in this iteration]
            iteration_2: ...
            all_iterations:
                layer_1: [layer 1 summed across all iterations]
                layer_2: ...
                all_layers: [grand total]
    """
    nested = {}

    # Build per-iteration, per-layer matrices
    for iter_idx in range(num_iterations):
        iter_key = f'iteration_{iter_idx + 1}'
        nested[iter_key] = {}
        start_step = iter_idx * num_layers
        end_step = min((iter_idx + 1) * num_layers, num_steps)
        layers_in_iter = end_step - start_step

        for layer_offset in range(layers_in_iter):
            step_idx = start_step + layer_offset
            layer_key = f'layer_{layer_offset + 1}'
            nested[iter_key][layer_key] = per_layer_matrices[step_idx].tolist()

        nested[iter_key]['all_layers'] = traffic_matrices[iter_key].tolist()

    # Aggregate per-layer across all iterations
    all_iters = {}
    for layer_offset in range(num_layers):
        layer_key = f'layer_{layer_offset + 1}'
        layer_sum = np.zeros((num_ranks, num_experts), dtype=np.int64)
        for iter_idx in range(num_iterations):
            step_idx = iter_idx * num_layers + layer_offset
            if step_idx < num_steps:
                layer_sum += per_layer_matrices[step_idx]
        all_iters[layer_key] = layer_sum.tolist()

    all_iters['all_layers'] = traffic_matrices['all_iterations'].tolist()
    nested['all_iterations'] = all_iters

    result = {
        'num_ranks': num_ranks,
        'num_experts': num_experts,
        'num_experts_per_rank': num_experts_per_rank,
        'total_steps': num_steps,
        'num_layers_per_iteration': num_layers,
        'num_iterations': num_iterations,
        'traffic_matrices': nested,
        'description': (
            'traffic_matrices[iteration][layer][src_rank][dst_expert] = token count. '
            'layer keys are layer_1..layer_N within each iteration. '
            'all_layers aggregates across layers, all_iterations aggregates across iterations.'
        ),
    }

    output_path = os.path.join(output_dir, 'traffic_matrix_per_layer.json')
    with open(output_path, 'w') as f:
        json.dump(result, f, indent=2)

    print(f"Saved per-layer traffic matrix to: {output_path}")

    # Print per-layer summary for all_iterations
    for layer_offset in range(num_layers):
        layer_key = f'layer_{layer_offset + 1}'
        m = np.array(all_iters[layer_key])
        print(f"  all_iterations/{layer_key}: total={m.sum():,}, mean={m.mean():.1f}")


def visualize_traffic_matrix(json_path: str, bucket: str, output_path: str = None, grid_size: int = 16):
    """
    Visualize the traffic matrix as a heatmap.
    
    If we have fewer ranks than grid_size, we expand by showing expert-to-expert traffic.
    """
    import matplotlib.pyplot as plt
    import matplotlib.colors as mcolors
    
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    num_ranks = data['num_ranks']
    num_experts = data['num_experts']
    num_experts_per_rank = data['num_experts_per_rank']
    available_buckets = list(data['traffic_matrices'].keys())
    
    if bucket not in available_buckets:
        print(f"Error: Bucket '{bucket}' not found. Available: {available_buckets}")
        sys.exit(1)
    
    # Get the traffic matrix for this bucket
    matrix = np.array(data['traffic_matrices'][bucket])  # [num_ranks, num_experts]
    bucket_info = data['buckets'][bucket]
    
    print(f"Traffic matrix shape: {matrix.shape} (ranks x experts)")
    print(f"  Bucket: {bucket} ({bucket_info['num_steps']} steps)")
    print(f"  Total tokens: {matrix.sum():,}")
    
    # Expand to expert-to-expert if needed (grid_size x grid_size)
    # Each rank has num_experts_per_rank local experts
    # Source expert i is on rank (i // num_experts_per_rank)
    
    if grid_size == num_experts:
        # Create expert-to-expert matrix
        # expert_matrix[src_expert, dst_expert] = tokens from src_expert to dst_expert
        # Since all tokens from a rank contribute equally, divide by experts per rank
        expert_matrix = np.zeros((num_experts, num_experts), dtype=np.float64)
        
        for src_expert in range(num_experts):
            src_rank = src_expert // num_experts_per_rank
            for dst_expert in range(num_experts):
                # Tokens from src_rank going to dst_expert, divided among local experts
                expert_matrix[src_expert, dst_expert] = matrix[src_rank, dst_expert] / num_experts_per_rank
        
        display_matrix = expert_matrix
        xlabel = 'Destination Expert'
        ylabel = 'Source Expert'
        title = f'Expert-to-Expert Traffic Matrix\n{bucket} ({bucket_info["num_steps"]} steps)'
    else:
        display_matrix = matrix
        xlabel = 'Destination Expert'
        ylabel = 'Source Rank'
        title = f'Rank-to-Expert Traffic Matrix\n{bucket} ({bucket_info["num_steps"]} steps)'
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 10))
    
    # Create colormap: white -> red
    cmap = mcolors.LinearSegmentedColormap.from_list('WhiteRed', ['white', 'red'])
    
    vmin = display_matrix.min()
    vmax = display_matrix.max() if display_matrix.max() > vmin else vmin + 1
    
    im = ax.imshow(display_matrix, cmap=cmap, vmin=vmin, vmax=vmax, aspect='equal')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Token Count', fontsize=12)
    
    # Add grid lines
    rows, cols = display_matrix.shape
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5)
    
    # Add value annotations if grid is small enough
    if rows * cols <= 256:
        for i in range(rows):
            for j in range(cols):
                value = int(display_matrix[i, j])
                text_color = 'white' if display_matrix[i, j] > vmax * 0.6 else 'black'
                fontsize = 6 if rows > 8 else 8
                ax.text(j, i, str(value), ha='center', va='center', 
                       fontsize=fontsize, color=text_color)
    
    # Labels
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=14)
    
    # Set tick labels
    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))
    ax.set_xticklabels(range(cols), fontsize=8)
    ax.set_yticklabels(range(rows), fontsize=8)
    
    # Stats
    total = int(display_matrix.sum())
    mean = display_matrix.mean()
    std = display_matrix.std()
    stats_text = f'Total: {total:,} | Mean: {mean:.1f} | Std: {std:.1f}'
    fig.text(0.5, 0.02, stats_text, ha='center', fontsize=10)
    
    plt.tight_layout()
    
    if output_path is None:
        output_path = os.path.join(os.path.dirname(json_path), f'traffic_matrix_{bucket}.svg')
    
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved traffic matrix heatmap to: {output_path}")
    print(f"  Grid: {rows}x{cols}")
    print(f"  Stats: {stats_text}")


def main():
    parser = argparse.ArgumentParser(
        description='Extract and visualize expert-to-expert traffic matrix'
    )
    parser.add_argument('input_path', help='Traffic dir (for --extract) or JSON file (for --visualize)')
    parser.add_argument('--extract', action='store_true', help='Extract traffic matrix from .pt files')
    parser.add_argument('--visualize', action='store_true', help='Visualize traffic matrix from JSON')
    parser.add_argument('--bucket', type=str, default=None,
                       help='Which bucket to visualize (default: all_iterations or all_steps)')
    parser.add_argument('--output', '-o', type=str, default=None, help='Output path')
    parser.add_argument('--grid', type=int, default=None, 
                       help='Grid size (default: num_experts for expert-to-expert matrix)')
    parser.add_argument('--all-buckets', action='store_true', help='Generate SVGs for all buckets')
    parser.add_argument('--num-layers', type=int, default=None,
                       help='Number of MoE layers per iteration (enables per-iteration extraction)')
    parser.add_argument('--per-layer', action='store_true',
                       help='Also produce traffic_matrix_per_layer.json with per-layer breakdown '
                            '(requires --num-layers)')
    
    args = parser.parse_args()
    
    if args.extract:
        if args.per_layer and args.num_layers is None:
            print("Error: --per-layer requires --num-layers")
            sys.exit(1)
        
        # Determine output directory
        trace_dir = args.input_path.rstrip('/')
        if trace_dir.endswith('/traffic'):
            trace_dir = os.path.dirname(trace_dir)
        output_dir = os.path.join(trace_dir, 'viz')
        
        extract_traffic_matrix(args.input_path, output_dir, num_layers=args.num_layers,
                               per_layer=args.per_layer)
        
    elif args.visualize:
        json_path = args.input_path
        if os.path.isdir(json_path):
            # Try per-iteration first, fall back to legacy
            per_iter_path = os.path.join(json_path, 'viz', 'traffic_matrix_per_iteration.json')
            legacy_path = os.path.join(json_path, 'viz', 'traffic_matrix.json')
            if os.path.exists(per_iter_path):
                json_path = per_iter_path
            else:
                json_path = legacy_path
        
        if not os.path.exists(json_path):
            print(f"Error: File not found: {json_path}")
            print("  Run with --extract first")
            sys.exit(1)
        
        # Load to get num_experts for default grid size
        with open(json_path, 'r') as f:
            data = json.load(f)
        grid_size = args.grid if args.grid else data['num_experts']
        
        # Determine default bucket based on file format
        if args.bucket is None:
            if 'all_iterations' in data['traffic_matrices']:
                default_bucket = 'all_iterations'
            else:
                default_bucket = 'all_steps'
        else:
            default_bucket = args.bucket
        
        if args.all_buckets:
            for bucket in data['traffic_matrices'].keys():
                visualize_traffic_matrix(json_path, bucket, None, grid_size)
        else:
            visualize_traffic_matrix(json_path, default_bucket, args.output, grid_size)
    else:
        print("Error: Specify --extract or --visualize")
        sys.exit(1)


if __name__ == '__main__':
    main()
