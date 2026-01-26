#!/usr/bin/env python3
"""
Extract expert distribution data from traffic .pt files to JSON.

Usage (run with astra-sim:latest which has torch):
    docker run --rm -v $(pwd):/workspace -w /workspace astra-sim:latest \
        python3 oric/trace_generation/moe/viz/extract_expert_data.py \
        <traffic_dir> --output expert_data.json

This creates a JSON file that can be visualized with visualize_expert_distribution.py
"""
import argparse
import json
import os
import sys
import torch


def load_traffic_data(traffic_dir: str) -> dict:
    """
    Load traffic data from either consolidated or per-step format.
    """
    # Check if traffic/ subdirectory exists
    if os.path.isdir(os.path.join(traffic_dir, 'traffic')):
        traffic_dir = os.path.join(traffic_dir, 'traffic')
    
    files = sorted(os.listdir(traffic_dir))
    
    # Check for consolidated format (traffic_rank{r}.pt with only one underscore)
    rank_files = [f for f in files if f.startswith('traffic_rank') and f.endswith('.pt') and f.count('_') == 1]
    
    result = {
        'ranks': [],
        'steps': [],
        'tokens_per_expert': {},
        'num_experts': None,
    }
    
    if rank_files:
        # Consolidated format
        print(f"Found {len(rank_files)} consolidated traffic files")
        steps_set = set()
        for f in sorted(rank_files):
            data = torch.load(os.path.join(traffic_dir, f), map_location='cpu')
            rank = data['rank']
            result['ranks'].append(rank)
            result['tokens_per_expert'][str(rank)] = {}
            
            for step_idx, step in enumerate(data['steps']):
                steps_set.add(step)
                result['tokens_per_expert'][str(rank)][str(step)] = data['tokens_per_expert'][step_idx].tolist()
            
            if result['num_experts'] is None:
                result['num_experts'] = data['num_experts']
        result['steps'] = sorted(steps_set)
    else:
        # Per-step format (traffic_rank{r}_step{s}.pt)
        step_files = [f for f in files if f.startswith('traffic_rank') and '_step' in f and f.endswith('.pt')]
        print(f"Found {len(step_files)} per-step traffic files")
        
        steps_set = set()
        for f in sorted(step_files):
            # Parse rank and step: traffic_rank{r}_step{s}.pt
            parts = f.replace('.pt', '').split('_')
            rank = int(parts[1].replace('rank', ''))
            step = int(parts[2].replace('step', ''))
            
            data = torch.load(os.path.join(traffic_dir, f), map_location='cpu')
            
            if rank not in result['ranks']:
                result['ranks'].append(rank)
            if str(rank) not in result['tokens_per_expert']:
                result['tokens_per_expert'][str(rank)] = {}
            
            steps_set.add(step)
            result['tokens_per_expert'][str(rank)][str(step)] = data['tokens_per_expert'].tolist()
            
            if result['num_experts'] is None:
                result['num_experts'] = len(data['tokens_per_expert'])
        
        result['ranks'] = sorted(result['ranks'])
        result['steps'] = sorted(steps_set)
    
    return result


def main():
    parser = argparse.ArgumentParser(
        description='Extract expert distribution data from traffic .pt files to JSON'
    )
    parser.add_argument('traffic_dir', help='Directory containing traffic .pt files')
    parser.add_argument('--output', '-o', type=str, default=None,
                       help='Output JSON path (default: <trace_dir>/viz/expert_data.json)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.traffic_dir):
        print(f"Error: Directory not found: {args.traffic_dir}")
        sys.exit(1)
    
    # Load data
    data = load_traffic_data(args.traffic_dir)
    
    if not data['ranks']:
        print("Error: No traffic files found")
        sys.exit(1)
    
    print(f"Loaded data: {len(data['ranks'])} ranks, {len(data['steps'])} layers/steps")
    print(f"  Ranks: {data['ranks']}")
    print(f"  Layers: {data['steps']}")
    print(f"  Detected {data['num_experts']} experts")
    
    # Determine output path
    if args.output:
        output_path = args.output
    else:
        trace_dir = args.traffic_dir.rstrip('/')
        if trace_dir.endswith('/traffic'):
            trace_dir = os.path.dirname(trace_dir)
        viz_dir = os.path.join(trace_dir, 'viz')
        os.makedirs(viz_dir, exist_ok=True)
        output_path = os.path.join(viz_dir, 'expert_data.json')
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Save to JSON
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"Saved expert data to: {output_path}")


if __name__ == '__main__':
    main()
