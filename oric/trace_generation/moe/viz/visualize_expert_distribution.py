#!/usr/bin/env python3
"""
Visualize expert access distribution as a heatmap.

Two-step usage:
  1. Extract data (requires torch, use astra-sim:latest):
     docker run --rm -v $(pwd):/workspace -w /workspace astra-sim:latest \
         python3 oric/trace_generation/moe/viz/extract_expert_data.py <traffic_dir>

  2. Visualize (requires matplotlib, use astra-sim:viz):
     docker run --rm -v $(pwd):/workspace -w /workspace astra-sim:viz \
         python3 oric/trace_generation/moe/viz/visualize_expert_distribution.py \
         <expert_data.json> --layer 1

The script displays a NxN grid (e.g., 8x8 for 64 experts) where each cell shows
how many tokens were routed to that expert. Color: white (few) -> red (many).
"""
import argparse
import json
import os
import sys
import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors


def load_expert_data(json_path: str) -> dict:
    """
    Load expert data from JSON file (created by extract_expert_data.py).
    
    Returns:
        dict with keys:
            'ranks': list of rank numbers
            'steps': list of step/layer numbers  
            'tokens_per_expert': dict[rank][step] -> numpy array of token counts
            'num_experts': int
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # Convert tokens_per_expert values to numpy arrays
    result = {
        'ranks': data['ranks'],
        'steps': data['steps'],
        'num_experts': data['num_experts'],
        'tokens_per_expert': {},
    }
    
    for rank_str, steps_dict in data['tokens_per_expert'].items():
        rank = int(rank_str)
        result['tokens_per_expert'][rank] = {}
        for step_str, tokens_list in steps_dict.items():
            step = int(step_str)
            result['tokens_per_expert'][rank][step] = np.array(tokens_list)
    
    return result


def compute_grid_dimensions(num_experts: int) -> tuple:
    """Compute grid dimensions for the heatmap (prefer square-ish)."""
    sqrt = int(math.sqrt(num_experts))
    
    # Try to find factors close to square root
    for cols in range(sqrt, 0, -1):
        if num_experts % cols == 0:
            rows = num_experts // cols
            return rows, cols
    
    # Fallback: use square and pad
    side = int(math.ceil(math.sqrt(num_experts)))
    return side, side


def plot_expert_heatmap(
    tokens_per_expert: np.ndarray,
    num_experts: int,
    layer: int,
    output_path: str,
    title_suffix: str = "",
    grid_size: tuple = None,
):
    """
    Create a heatmap showing expert access distribution.
    
    Args:
        tokens_per_expert: 1D array of token counts per expert
        num_experts: Number of experts (for grid sizing)
        layer: Layer number (for title)
        output_path: Where to save the plot
        title_suffix: Additional text for title
        grid_size: Optional (rows, cols) for grid. If None, auto-computed.
    """
    if grid_size is None:
        rows, cols = compute_grid_dimensions(num_experts)
    else:
        rows, cols = grid_size
    
    # Pad if necessary
    total_cells = rows * cols
    if len(tokens_per_expert) < total_cells:
        padded = np.zeros(total_cells)
        padded[:len(tokens_per_expert)] = tokens_per_expert
        tokens_per_expert = padded
    
    # Reshape to grid
    grid = tokens_per_expert[:total_cells].reshape(rows, cols)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(10, 10))
    
    # Create colormap: white -> red
    cmap = mcolors.LinearSegmentedColormap.from_list('WhiteRed', ['white', 'red'])
    
    # Plot heatmap
    vmin = 0
    vmax = grid.max() if grid.max() > 0 else 1
    
    im = ax.imshow(grid, cmap=cmap, vmin=vmin, vmax=vmax, aspect='equal')
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax, shrink=0.8)
    cbar.set_label('Token Count', fontsize=12)
    
    # Add grid lines
    ax.set_xticks(np.arange(-0.5, cols, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, rows, 1), minor=True)
    ax.grid(which='minor', color='gray', linestyle='-', linewidth=0.5)
    
    # Add value annotations (if grid is not too large)
    if rows * cols <= 64:
        for i in range(rows):
            for j in range(cols):
                expert_idx = i * cols + j
                if expert_idx < num_experts:
                    value = int(grid[i, j])
                    text_color = 'white' if grid[i, j] > vmax * 0.6 else 'black'
                    ax.text(j, i, str(value), ha='center', va='center', 
                           fontsize=8, color=text_color)
    
    # Labels
    ax.set_xlabel('Expert Column', fontsize=12)
    ax.set_ylabel('Expert Row', fontsize=12)
    
    title = f'Expert Access Distribution - Layer {layer}'
    if title_suffix:
        title += f'\n{title_suffix}'
    ax.set_title(title, fontsize=14)
    
    # Set tick labels to show expert indices
    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))
    
    # Stats text
    total_tokens = int(tokens_per_expert[:num_experts].sum())
    mean_tokens = tokens_per_expert[:num_experts].mean()
    std_tokens = tokens_per_expert[:num_experts].std()
    min_tokens = int(tokens_per_expert[:num_experts].min())
    max_tokens = int(tokens_per_expert[:num_experts].max())
    
    stats_text = (f'Total: {total_tokens:,} | Mean: {mean_tokens:.1f} | '
                  f'Std: {std_tokens:.1f} | Min: {min_tokens} | Max: {max_tokens}')
    fig.text(0.5, 0.02, stats_text, ha='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved heatmap to: {output_path}")
    print(f"  Grid: {rows}x{cols} = {rows*cols} cells ({num_experts} experts)")
    print(f"  Stats: {stats_text}")


def aggregate_across_ranks(data: dict, layer: int) -> np.ndarray:
    """Sum token counts across all ranks for a given layer."""
    total = None
    for rank in data['ranks']:
        if layer in data['tokens_per_expert'][rank]:
            tokens = data['tokens_per_expert'][rank][layer]
            if total is None:
                total = tokens.astype(np.float64).copy()
            else:
                total += tokens
    return total


def main():
    parser = argparse.ArgumentParser(
        description='Visualize expert access distribution as a heatmap'
    )
    parser.add_argument('json_file', help='JSON file from extract_expert_data.py (or trace dir with viz/expert_data.json)')
    parser.add_argument('--num-experts', type=int, default=None,
                       help='Number of experts (auto-detected if not specified)')
    parser.add_argument('--layer', type=int, default=1,
                       help='Layer/step number to visualize (default: 1)')
    parser.add_argument('--output', '-o', type=str, default=None,
                       help='Output path for plot (default: expert_dist_layer{N}.svg)')
    parser.add_argument('--grid', type=str, default=None,
                       help='Grid dimensions as ROWSxCOLS (e.g., 8x8). Auto if not specified.')
    parser.add_argument('--rank', type=int, default=None,
                       help='Specific rank to plot (default: aggregate all ranks)')
    parser.add_argument('--all-layers', action='store_true',
                       help='Generate plots for all layers')
    
    args = parser.parse_args()
    
    # Handle input: can be JSON file or trace directory
    json_path = args.json_file
    if os.path.isdir(json_path):
        # Assume it's a trace directory, look for viz/expert_data.json
        json_path = os.path.join(json_path, 'viz', 'expert_data.json')
    
    if not os.path.exists(json_path):
        print(f"Error: File not found: {json_path}")
        print("  Run extract_expert_data.py first to create the JSON file")
        sys.exit(1)
    
    # Load data from JSON
    data = load_expert_data(json_path)
    
    if not data['ranks']:
        print("Error: No data in JSON file")
        sys.exit(1)
    
    print(f"Loaded data: {len(data['ranks'])} ranks, {len(data['steps'])} layers/steps")
    print(f"  Ranks: {data['ranks']}")
    print(f"  Layers: {data['steps']}")
    print(f"  Detected {data['num_experts']} experts")
    
    # Determine number of experts
    num_experts = args.num_experts if args.num_experts else data['num_experts']
    
    # Parse grid dimensions
    grid_size = None
    if args.grid:
        parts = args.grid.lower().split('x')
        grid_size = (int(parts[0]), int(parts[1]))
    
    # Determine layers to plot
    if args.all_layers:
        layers_to_plot = data['steps']
    else:
        if args.layer not in data['steps']:
            print(f"Error: Layer {args.layer} not found. Available: {data['steps']}")
            sys.exit(1)
        layers_to_plot = [args.layer]
    
    # Determine base viz directory from JSON path
    viz_dir = os.path.dirname(json_path)
    
    # Generate plots
    for layer in layers_to_plot:
        # Get token counts
        if args.rank is not None:
            if args.rank not in data['ranks']:
                print(f"Error: Rank {args.rank} not found. Available: {data['ranks']}")
                sys.exit(1)
            tokens = data['tokens_per_expert'][args.rank][layer]
            title_suffix = f"Rank {args.rank}"
        else:
            tokens = aggregate_across_ranks(data, layer)
            title_suffix = f"Aggregated across {len(data['ranks'])} ranks"
        
        if tokens is None:
            print(f"Warning: No data for layer {layer}")
            continue
        
        # Determine output path (default to SVG in same viz/ dir as JSON)
        if args.output and not args.all_layers:
            output_path = args.output
        else:
            if args.rank is not None:
                output_path = os.path.join(viz_dir, f'expert_dist_rank{args.rank}_layer{layer}.svg')
            else:
                output_path = os.path.join(viz_dir, f'expert_dist_layer{layer}.svg')
        
        plot_expert_heatmap(
            tokens_per_expert=tokens,
            num_experts=num_experts,
            layer=layer,
            output_path=output_path,
            title_suffix=title_suffix,
            grid_size=grid_size,
        )


if __name__ == '__main__':
    main()
