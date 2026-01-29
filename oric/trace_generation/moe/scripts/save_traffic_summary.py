#!/usr/bin/env python3
"""Save traffic distribution summary to JSON."""
import torch
import os
import sys
import json


def main():
    if len(sys.argv) < 2:
        print("Usage: python save_traffic_summary.py <output_dir> [iterations] [warmup] [num_layers] [num_gpus]")
        sys.exit(1)
    
    output_dir = sys.argv[1]
    iterations = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    warmup = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    num_layers = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    num_gpus = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    
    traffic_dir = os.path.join(output_dir, 'traffic')
    
    if not os.path.exists(traffic_dir):
        print(f"Traffic directory not found: {traffic_dir}")
        sys.exit(1)
    
    # Check if we have new format (one file per rank) or old format (one file per rank/step)
    files = sorted(os.listdir(traffic_dir))
    
    # New format: traffic_rank{r}.pt (one per rank)
    rank_files = [f for f in files if f.startswith('traffic_rank') and f.count('_') == 1]
    
    if rank_files:
        # New consolidated format
        print(f'Found {len(rank_files)} consolidated traffic files (one per rank)')
        
        distributions = []
        for f in sorted(rank_files):
            data = torch.load(os.path.join(traffic_dir, f))
            
            # Get stats for each step
            for step_idx, step in enumerate(data['steps']):
                tokens = data['tokens_per_expert'][step_idx]
                dist_entry = {
                    'file': f,
                    'rank': data['rank'],
                    'step': step,
                    'step_idx': step_idx,
                    'tokens_per_expert': tokens.tolist(),
                    'total_assignments': int(tokens.sum()),
                    'num_experts': len(tokens),
                    'min_tokens': int(tokens.min()),
                    'max_tokens': int(tokens.max()),
                    'mean_tokens': float(tokens.float().mean()),
                    'std_tokens': float(tokens.float().std()),
                }
                distributions.append(dist_entry)
        
        # Save summary
        summary = {
            'model': 'Qwen1.5-MoE-A2.7B',
            'format': 'consolidated',
            'num_ranks': len(rank_files),
            'num_experts': 60,
            'topk': 4,
            'iterations': iterations,
            'warmup': warmup,
            'num_layers': num_layers,
            'num_gpus': num_gpus,
            'file_structure': {
                'indices': '[num_steps, seq_len, topk]',
                'tokens_per_expert': '[num_steps, num_experts]',
                'probs': '[num_steps, seq_len, topk]',
            },
            'distributions': distributions,
        }
    else:
        # Old format: traffic_rank{r}_step{s}.pt (one per rank/step)
        step_files = [f for f in files if f.startswith('traffic_rank') and '_step' in f]
        print(f'Found {len(step_files)} traffic files (old format)')
        
        distributions = []
        for f in sorted(step_files):
            data = torch.load(os.path.join(traffic_dir, f))
            tokens = data['tokens_per_expert']
            dist_entry = {
                'file': f,
                'step': data['step'],
                'indices_shape': list(data['indices'].shape),
                'tokens_per_expert': tokens.tolist(),
                'total_assignments': int(tokens.sum()),
                'num_experts': len(tokens),
                'min_tokens': int(tokens.min()),
                'max_tokens': int(tokens.max()),
                'mean_tokens': float(tokens.float().mean()),
                'std_tokens': float(tokens.float().std()),
            }
            distributions.append(dist_entry)
        
        summary = {
            'model': 'Qwen1.5-MoE-A2.7B',
            'format': 'per_step',
            'num_files': len(step_files),
            'num_experts': 60,
            'topk': 4,
            'iterations': iterations,
            'warmup': warmup,
            'num_layers': num_layers,
            'num_gpus': num_gpus,
            'distributions': distributions,
        }
    
    summary_file = os.path.join(output_dir, 'traffic_distribution_summary.json')
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    
    print(f'Saved distribution summary to: {summary_file}')
    
    # Print sample distributions
    print('\nSample distributions (tokens_per_expert):')
    for entry in distributions[:4]:
        print(f"  rank={entry.get('rank', '?')}, step={entry['step']}: "
              f"min={entry['min_tokens']}, max={entry['max_tokens']}, "
              f"mean={entry['mean_tokens']:.1f}, std={entry['std_tokens']:.1f}")


if __name__ == '__main__':
    main()
