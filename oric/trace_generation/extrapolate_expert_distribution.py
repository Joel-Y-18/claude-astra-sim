#!/usr/bin/env python3
"""
Extrapolate a 64-expert token distribution to 128 experts.

Strategy: Duplicate the distribution pattern. Each expert in the 64-expert model
maps to 2 experts in the 128-expert model with the same distribution.
This preserves the load imbalance characteristics.

Usage:
    python extrapolate_expert_distribution.py <input_file> <output_file> [--target-experts 128]
"""

import json
import argparse
import numpy as np
from pathlib import Path


def extrapolate_matrix(matrix: list, source_experts: int, target_experts: int) -> list:
    """
    Extrapolate a traffic matrix from source_experts to target_experts.
    Expands BOTH dimensions (rows=source ranks/experts, cols=destination experts).
    
    Args:
        matrix: 2D list [source_experts x source_experts] with token counts
        source_experts: Number of experts in source (e.g., 64)
        target_experts: Number of experts in target (e.g., 128)
    
    Returns:
        2D list [target_experts x target_experts] with extrapolated token counts
    """
    matrix = np.array(matrix)
    num_rows, num_cols = matrix.shape
    
    assert num_rows == source_experts and num_cols == source_experts, \
        f"Matrix has shape {num_rows}x{num_cols}, expected {source_experts}x{source_experts}"
    
    # Calculate expansion factor
    factor = target_experts // source_experts
    remainder = target_experts % source_experts
    
    if remainder != 0:
        raise ValueError(f"target_experts ({target_experts}) must be a multiple of source_experts ({source_experts})")
    
    # Create expanded matrix [target_experts x target_experts]
    # Each source expert i maps to experts i, i+source, i+2*source, ...
    # Each destination expert j maps to experts j, j+source, j+2*source, ...
    # Traffic is split evenly: divide by factor^2 (once for source split, once for dest split)
    expanded = np.zeros((target_experts, target_experts), dtype=np.float64)
    
    for src_i in range(source_experts):
        for dst_j in range(source_experts):
            # Original traffic from expert src_i to expert dst_j
            original_traffic = matrix[src_i, dst_j]
            
            # Split across factor source experts and factor destination experts
            traffic_per_pair = original_traffic / (factor * factor)
            
            # Map to all combinations of expanded source/dest experts
            for src_k in range(factor):
                for dst_k in range(factor):
                    new_src = src_i + src_k * source_experts
                    new_dst = dst_j + dst_k * source_experts
                    expanded[new_src, new_dst] = traffic_per_pair
    
    return expanded.astype(np.int64).tolist()


def extrapolate_distribution_file(input_path: str, output_path: str, target_experts: int = 128):
    """
    Extrapolate a token distribution file from 64 to 128 experts.
    
    Args:
        input_path: Path to input traffic_matrix_per_iteration.json
        output_path: Path to output file
        target_experts: Target number of experts
    """
    with open(input_path, 'r') as f:
        data = json.load(f)
    
    source_experts = data['num_experts']
    source_ranks = data['num_ranks']
    
    print(f"Input: {source_ranks} ranks x {source_experts} experts")
    print(f"Output: {source_ranks} ranks x {target_experts} experts")
    
    # Update metadata
    data['num_ranks'] = target_experts  # Now rows represent source experts
    data['num_experts'] = target_experts
    data['num_experts_per_rank'] = 1  # Each row is one source expert
    data['description'] = (data.get('description', '') + 
                          f" | Extrapolated from {source_experts}x{source_experts} to {target_experts}x{target_experts}")
    
    # Extrapolate all traffic matrices
    if 'traffic_matrices' in data:
        for key, matrix in data['traffic_matrices'].items():
            print(f"  Extrapolating {key}...")
            data['traffic_matrices'][key] = extrapolate_matrix(matrix, source_experts, target_experts)
    
    # Write output
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"Saved extrapolated distribution to {output_path}")
    
    # Verify
    with open(output_path, 'r') as f:
        verify = json.load(f)
    
    first_key = list(verify['traffic_matrices'].keys())[0]
    matrix = verify['traffic_matrices'][first_key]
    print(f"Verification - {first_key}:")
    print(f"  Shape: {len(matrix)} x {len(matrix[0])}")
    print(f"  Row 0 sum: {sum(matrix[0])}")


def main():
    parser = argparse.ArgumentParser(description='Extrapolate expert distribution')
    parser.add_argument('input_file', help='Input traffic matrix JSON file')
    parser.add_argument('output_file', help='Output traffic matrix JSON file')
    parser.add_argument('--target-experts', type=int, default=128,
                       help='Target number of experts (default: 128)')
    
    args = parser.parse_args()
    
    extrapolate_distribution_file(args.input_file, args.output_file, args.target_experts)


if __name__ == '__main__':
    main()
