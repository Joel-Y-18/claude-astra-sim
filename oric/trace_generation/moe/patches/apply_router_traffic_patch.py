#!/usr/bin/env python3
"""
Apply traffic logging patch to Megatron-Core router.py

Usage:
    python apply_router_traffic_patch.py

This patches megatron/core/transformer/moe/router.py to accumulate routing decisions
(which tokens go to which experts) in memory, then save consolidated files per rank.

Output: One file per rank (traffic_rank{rank}.pt) containing:
    - indices: [num_steps, num_tokens, topk] - which experts each token routes to
    - tokens_per_expert: [num_steps, num_experts] - count of tokens per expert  
    - probs: [num_steps, num_tokens, topk] - routing probabilities
    - steps: list of step numbers
"""
import re
import sys
import os

def find_router_path():
    """Find megatron-core router.py path."""
    try:
        import megatron.core
        base = os.path.dirname(megatron.core.__file__)
        return os.path.join(base, 'transformer', 'moe', 'router.py')
    except ImportError:
        # Default path in our Docker image
        return '/usr/local/lib/python3.10/dist-packages/megatron/core/transformer/moe/router.py'

def apply_patch(router_path=None):
    if router_path is None:
        router_path = find_router_path()
    
    print(f"Patching: {router_path}")
    
    with open(router_path, 'r') as f:
        content = f.read()
    
    if 'TRAFFIC LOGGING PATCH' in content:
        print("Patch already applied!")
        return True
    
    # Add imports and accumulator after TransformerConfig import
    import_addition = '''
# === TRAFFIC LOGGING PATCH ===
import os as _patch_os
from collections import defaultdict as _defaultdict

# Global accumulator for traffic data per rank
_moe_routing_step_count = 0
_moe_traffic_data = _defaultdict(lambda: {'steps': [], 'indices': [], 'tokens_per_expert': [], 'probs': []})
_moe_traffic_save_path = _patch_os.environ.get('MOE_TRAFFIC_SAVE_PATH', '/tmp/moe_traffic')

def save_moe_traffic():
    """Save accumulated traffic data - one file per rank."""
    import torch
    import torch.distributed as dist
    if not dist.is_initialized():
        return
    
    rank = dist.get_rank()
    data = _moe_traffic_data[rank]
    
    if not data['steps']:
        print(f"[rank {rank}] No traffic data to save")
        return
    
    _patch_os.makedirs(_moe_traffic_save_path, exist_ok=True)
    
    consolidated = {
        'rank': rank,
        'num_steps': len(data['steps']),
        'num_experts': data['tokens_per_expert'][0].shape[0] if data['tokens_per_expert'] else 0,
        'steps': data['steps'],
        'indices': torch.stack(data['indices']),
        'tokens_per_expert': torch.stack(data['tokens_per_expert']),
    }
    if data['probs'] and data['probs'][0] is not None:
        consolidated['probs'] = torch.stack(data['probs'])
    
    save_file = _patch_os.path.join(_moe_traffic_save_path, f'traffic_rank{rank}.pt')
    torch.save(consolidated, save_file)
    print(f"[rank {rank}] Saved traffic: {len(data['steps'])} steps -> {save_file}")
    print(f"  indices shape: {consolidated['indices'].shape}")
    print(f"  tokens_per_expert shape: {consolidated['tokens_per_expert'].shape}")

def clear_moe_traffic():
    """Clear accumulated traffic data."""
    global _moe_routing_step_count
    _moe_routing_step_count = 0
    _moe_traffic_data.clear()
# === END IMPORT PATCH ===
'''
    pattern = r'(from megatron\.core\.transformer\.transformer_config import TransformerConfig\n)'
    content = re.sub(pattern, r'\1' + import_addition, content)
    
    # Add traffic accumulation before return statement
    traffic_logging = '''
        # === TRAFFIC LOGGING PATCH ===
        global _moe_routing_step_count
        _moe_routing_step_count += 1
        try:
            import torch.distributed as dist
            if dist.is_initialized():
                rank = dist.get_rank()
                _moe_traffic_data[rank]['steps'].append(_moe_routing_step_count)
                _moe_traffic_data[rank]['indices'].append(indices.detach().cpu())
                _moe_traffic_data[rank]['tokens_per_expert'].append(
                    tokens_per_expert.detach().cpu() if tokens_per_expert is not None else None
                )
                _moe_traffic_data[rank]['probs'].append(
                    probs.detach().cpu() if probs is not None else None
                )
        except Exception as e:
            pass
        # === END TRAFFIC LOGGING PATCH ===
'''
    content = content.replace('        return probs, indices\n\n    def apply_load_balancing_loss',
                              traffic_logging + '        return probs, indices\n\n    def apply_load_balancing_loss')
    
    with open(router_path, 'w') as f:
        f.write(content)
    
    print("Patch applied successfully!")
    return True

if __name__ == '__main__':
    sys.exit(0 if apply_patch() else 1)
