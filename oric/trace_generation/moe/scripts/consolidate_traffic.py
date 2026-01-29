#!/usr/bin/env python3
"""Consolidate traffic files into one file per rank."""
import torch
import os
import sys
import json
from collections import defaultdict


def consolidate_traffic(traffic_dir: str, output_dir: str = None):
    """
    Consolidate individual traffic_rank{r}_step{s}.pt files into one file per rank.
    
    Output structure per rank:
    {
        'rank': int,
        'num_steps': int,
        'num_experts': int,
        'steps': [step1, step2, ...],  # sorted step numbers
        'indices': tensor of shape [num_steps, seq_len, topk],
        'tokens_per_expert': tensor of shape [num_steps, num_experts],
        'probs': tensor of shape [num_steps, seq_len, topk],
    }
    """
    if output_dir is None:
        output_dir = os.path.dirname(traffic_dir)
    
    # Group files by rank
    files_by_rank = defaultdict(list)
    for f in os.listdir(traffic_dir):
        if f.startswith('traffic_rank') and f.endswith('.pt'):
            # Parse rank and step from filename: traffic_rank{r}_step{s}.pt
            parts = f.replace('.pt', '').split('_')
            rank = int(parts[1].replace('rank', ''))
            step = int(parts[2].replace('step', ''))
            files_by_rank[rank].append((step, f))
    
    print(f"Found {len(files_by_rank)} ranks")
    
    # Process each rank
    for rank in sorted(files_by_rank.keys()):
        files = sorted(files_by_rank[rank], key=lambda x: x[0])  # Sort by step
        steps = [s for s, _ in files]
        
        # Load all data for this rank
        all_indices = []
        all_tokens_per_expert = []
        all_probs = []
        
        for step, fname in files:
            data = torch.load(os.path.join(traffic_dir, fname))
            all_indices.append(data['indices'])
            all_tokens_per_expert.append(data['tokens_per_expert'])
            if data['probs'] is not None:
                all_probs.append(data['probs'])
        
        # Stack into tensors
        consolidated = {
            'rank': rank,
            'num_steps': len(steps),
            'num_experts': all_tokens_per_expert[0].shape[0],
            'steps': steps,
            'indices': torch.stack(all_indices),  # [num_steps, seq_len, topk]
            'tokens_per_expert': torch.stack(all_tokens_per_expert),  # [num_steps, num_experts]
        }
        
        if all_probs:
            consolidated['probs'] = torch.stack(all_probs)  # [num_steps, seq_len, topk]
        
        # Save consolidated file
        output_file = os.path.join(output_dir, f'traffic_rank{rank}.pt')
        torch.save(consolidated, output_file)
        
        print(f"  Rank {rank}: {len(steps)} steps -> {output_file}")
        print(f"    indices shape: {consolidated['indices'].shape}")
        print(f"    tokens_per_expert shape: {consolidated['tokens_per_expert'].shape}")
    
    # Also create a summary JSON
    summary = {
        'num_ranks': len(files_by_rank),
        'ranks': sorted(files_by_rank.keys()),
        'steps_per_rank': {r: len(files_by_rank[r]) for r in sorted(files_by_rank.keys())},
        'file_format': {
            'indices': '[num_steps, seq_len, topk] - which experts each token goes to',
            'tokens_per_expert': '[num_steps, num_experts] - count of tokens per expert',
            'probs': '[num_steps, seq_len, topk] - routing probabilities (if available)',
            'steps': 'list of step numbers in order',
        }
    }
    
    summary_file = os.path.join(output_dir, 'traffic_consolidated_summary.json')
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to: {summary_file}")
    
    return consolidated


def main():
    if len(sys.argv) < 2:
        print("Usage: python consolidate_traffic.py <traffic_dir> [output_dir]")
        print("  traffic_dir: directory containing traffic_rank*_step*.pt files")
        print("  output_dir: where to save consolidated files (default: parent of traffic_dir)")
        sys.exit(1)
    
    traffic_dir = sys.argv[1]
    output_dir = sys.argv[2] if len(sys.argv) > 2 else None
    
    if not os.path.isdir(traffic_dir):
        print(f"Error: {traffic_dir} is not a directory")
        sys.exit(1)
    
    print(f"Consolidating traffic files from: {traffic_dir}")
    consolidate_traffic(traffic_dir, output_dir)
    print("\nDone!")


if __name__ == '__main__':
    main()
