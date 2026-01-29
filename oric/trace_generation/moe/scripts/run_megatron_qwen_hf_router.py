#!/usr/bin/env python3
"""
Megatron-Core MoE with HuggingFace Qwen router weights for realistic routing.

This script:
1. Downloads router weights from HuggingFace Qwen1.5-MoE-A2.7B
2. Loads them into Megatron's TopKRouter
3. Runs profiling to capture realistic traffic distribution

Usage:
    # In Docker:
    pip install transformers safetensors huggingface_hub --root-user-action=ignore -q
    python /workspace/oric/trace_generation/moe/patches/apply_router_traffic_patch.py
    
    export MOE_TRAFFIC_SAVE_PATH=/workspace/oric/trace_generation/moe/qwen_realistic/traffic
    torchrun --nproc_per_node=4 /workspace/oric/trace_generation/moe/scripts/run_megatron_qwen_hf_router.py \
      --output-dir /workspace/oric/trace_generation/moe/qwen_realistic
"""

import argparse
import json
import os
import torch
import torch.nn as nn
import torch.distributed as dist

# Qwen1.5-MoE-A2.7B config (must match HF model)
QWEN_MOE_CONFIG = {
    'model': 'Qwen1.5-MoE-A2.7B',
    'hf_model_id': 'Qwen/Qwen1.5-MoE-A2.7B',
    'num_layers': 24,
    'hidden_size': 2048,
    'ffn_hidden_size': 5504,
    'num_attention_heads': 16,
    'num_moe_experts': 60,
    'moe_router_topk': 4,
    'seq_length': 512,
    'micro_batch_size': 1,
}


def get_router_weights(model_id: str, num_layers: int, target_experts: int, target_hidden: int, weights_dir: str = None):
    """Get router weights - load from cache if available, otherwise download from HuggingFace.
    
    If the HF model has different dimensions, weights are adapted:
    - If HF has more experts: take first N experts (slice)
    - If HF has fewer experts: remaining experts use random init
    - If HF has smaller hidden: weights are padded with random
    
    Tries to reuse larger cached weights (e.g., 64 experts) when smaller config requested.
    """
    # Create cache filename based on config
    model_name = model_id.replace('/', '_')
    cache_filename = f"router_weights_{model_name}_{num_layers}layers_{target_experts}experts_{target_hidden}hidden.pt"
    
    if weights_dir is None:
        weights_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'weights')
    
    os.makedirs(weights_dir, exist_ok=True)
    cache_path = os.path.join(weights_dir, cache_filename)
    
    # Check if exact cached weights exist
    if os.path.exists(cache_path):
        print(f"Loading cached router weights from {cache_path}")
        weights = torch.load(cache_path)
        print(f"  Loaded {len(weights)} layer weights")
        return weights
    
    # Check for larger cached weights we can adapt (e.g., 64 experts when we need 16)
    import glob
    pattern = os.path.join(weights_dir, f"router_weights_{model_name}_{num_layers}layers_*experts_{target_hidden}hidden.pt")
    cached_files = glob.glob(pattern)
    
    for cached_file in sorted(cached_files, reverse=True):  # Try larger first
        # Extract expert count from filename
        basename = os.path.basename(cached_file)
        try:
            # Parse: router_weights_..._Xexperts_...
            parts = basename.split('_')
            for p in parts:
                if p.endswith('experts'):
                    cached_experts = int(p.replace('experts', ''))
                    if cached_experts >= target_experts:
                        print(f"Found larger cached weights ({cached_experts} experts), adapting to {target_experts}...")
                        cached_weights = torch.load(cached_file)
                        
                        # Adapt: take first N experts
                        adapted_weights = {}
                        for layer_idx, weight in cached_weights.items():
                            adapted_weights[layer_idx] = weight[:target_experts, :].clone()
                        
                        print(f"  Adapted {len(adapted_weights)} layers: {cached_experts} -> {target_experts} experts")
                        
                        # Save adapted weights for future use
                        print(f"  Saving adapted weights to {cache_path}")
                        torch.save(adapted_weights, cache_path)
                        
                        return adapted_weights
        except (ValueError, IndexError):
            continue
    
    # Download from HuggingFace
    print(f"Downloading router weights from {model_id}...")
    print(f"  Target: {target_experts} experts, {target_hidden} hidden")
    
    try:
        from huggingface_hub import hf_hub_download
        from safetensors import safe_open
        
        # Download index
        index_file = hf_hub_download(model_id, 'model.safetensors.index.json')
        with open(index_file) as f:
            index = json.load(f)
        
        # Find all router weights and their shards
        router_weights = {}
        shards_needed = set()
        
        for layer_idx in range(num_layers):
            router_name = f'model.layers.{layer_idx}.mlp.gate.weight'
            if router_name in index['weight_map']:
                shard = index['weight_map'][router_name]
                router_weights[layer_idx] = {'name': router_name, 'shard': shard}
                shards_needed.add(shard)
        
        print(f"Found {len(router_weights)} router weights in {len(shards_needed)} shards")
        
        # Download one shard at a time, extract router weight, then allow cleanup
        # This minimizes disk space usage
        weights = {}
        
        # Group layers by shard to minimize downloads
        shard_to_layers = {}
        for layer_idx, info in router_weights.items():
            shard = info['shard']
            if shard not in shard_to_layers:
                shard_to_layers[shard] = []
            shard_to_layers[shard].append((layer_idx, info))
        
        for i, (shard, layers) in enumerate(shard_to_layers.items()):
            print(f"  [{i+1}/{len(shard_to_layers)}] Downloading {shard}...")
            shard_file = hf_hub_download(model_id, shard)
            
            # Extract all router weights from this shard
            with safe_open(shard_file, framework='pt') as f:
                for layer_idx, info in layers:
                    hf_weight = f.get_tensor(info['name'])
                    hf_experts, hf_hidden = hf_weight.shape
                    print(f"    Layer {layer_idx}: HF shape {hf_weight.shape} -> target ({target_experts}, {target_hidden})")
                    
                    # Adapt dimensions if needed
                    if hf_experts == target_experts and hf_hidden == target_hidden:
                        weights[layer_idx] = hf_weight.clone()
                    elif hf_experts >= target_experts and hf_hidden >= target_hidden:
                        # HF has more - just slice (no random needed)
                        weights[layer_idx] = hf_weight[:target_experts, :target_hidden].clone()
                        print(f"      Sliced: {hf_experts}x{hf_hidden} -> {target_experts}x{target_hidden}")
                    else:
                        # HF has fewer - need to pad with random
                        adapted = torch.randn(target_experts, target_hidden) * 0.02
                        copy_experts = min(hf_experts, target_experts)
                        copy_hidden = min(hf_hidden, target_hidden)
                        adapted[:copy_experts, :copy_hidden] = hf_weight[:copy_experts, :copy_hidden]
                        weights[layer_idx] = adapted
                        print(f"      Adapted: copied {copy_experts}x{copy_hidden}, padded rest with random")
            
            # Delete the shard from HF cache to save space
            try:
                os.remove(shard_file)
                print(f"    Deleted shard to save space")
            except:
                pass  # Don't fail if we can't delete
        
        # Save to cache
        print(f"Saving router weights to {cache_path}")
        torch.save(weights, cache_path)
        
        return weights
        
    except Exception as e:
        print(f"Warning: Could not download HF weights: {e}")
        print("Using random initialization for all router weights")
        return {}


def initialize_distributed():
    """Initialize distributed training."""
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    torch.cuda.set_device(local_rank)
    
    dist.init_process_group(backend='nccl')
    
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    
    from megatron.core import parallel_state
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_model_parallel_size=world_size,
    )
    
    print(f"[rank {rank}] Initialized: world_size={world_size}, EP={world_size}")
    return rank, world_size


def create_model_with_hf_routers(cfg: dict, hf_router_weights: dict, rank: int):
    """Create model with HuggingFace router weights loaded."""
    from megatron.core.transformer.transformer_config import TransformerConfig
    from megatron.core.transformer.moe.router import TopKRouter
    
    config = TransformerConfig(
        num_layers=cfg['num_layers'],
        hidden_size=cfg['hidden_size'],
        ffn_hidden_size=cfg['ffn_hidden_size'],
        num_attention_heads=cfg['num_attention_heads'],
        num_moe_experts=cfg['num_moe_experts'],
        moe_router_topk=cfg['moe_router_topk'],
        moe_token_dispatcher_type='alltoall',
        moe_router_load_balancing_type='aux_loss',
        moe_aux_loss_coeff=0.01,
        use_cpu_initialization=True,
        perform_initialization=False,  # Don't init - we'll load weights
    )
    
    class QwenMoEModel(nn.Module):
        def __init__(self, config, cfg, hf_weights):
            super().__init__()
            self.hidden_size = cfg['hidden_size']
            self.num_layers = cfg['num_layers']
            
            # Embedding - use Qwen2 vocab size (151936)
            self.embed = nn.Embedding(151936, cfg['hidden_size'])
            
            # Routers with HF weights
            self.routers = nn.ModuleList()
            for layer_idx in range(cfg['num_layers']):
                router = TopKRouter(config)
                # Load HF weights
                if layer_idx in hf_weights:
                    with torch.no_grad():
                        router.weight.copy_(hf_weights[layer_idx])
                    if rank == 0:
                        print(f"  Loaded HF router weights for layer {layer_idx}")
                self.routers.append(router)
            
            # Simple FFN (we only care about routing)
            self.ffns = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(cfg['hidden_size'], cfg['ffn_hidden_size'], bias=False),
                    nn.SiLU(),
                    nn.Linear(cfg['ffn_hidden_size'], cfg['hidden_size'], bias=False),
                ) for _ in range(cfg['num_layers'])
            ])
            
            self.output = nn.Linear(cfg['hidden_size'], 151936, bias=False)
        
        def forward(self, input_ids):
            hidden = self.embed(input_ids)
            batch, seq, hidden_size = hidden.shape
            
            for layer_idx in range(self.num_layers):
                hidden_flat = hidden.view(-1, hidden_size)
                
                # Router with HF weights (triggers traffic logging)
                probs, indices = self.routers[layer_idx](hidden_flat)
                
                # FFN
                ffn_out = self.ffns[layer_idx](hidden_flat)
                hidden = hidden + ffn_out.view(batch, seq, hidden_size)
            
            return self.output(hidden)
    
    model = QwenMoEModel(config, cfg, hf_router_weights).cuda()
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[rank {rank}] Model: {cfg['num_layers']} layers, {cfg['num_moe_experts']} experts, "
          f"top-{cfg['moe_router_topk']}, {total_params/1e6:.1f}M params")
    
    return model


def load_tokenized_inputs(cfg, rank):
    """Load pre-generated tokenized inputs or fall back to random. Returns CPU tensors."""
    # Look for rank-specific pre-generated tokens
    script_dir = os.path.dirname(os.path.abspath(__file__))
    weights_dir = os.path.join(os.path.dirname(script_dir), 'weights')
    
    # Try rank-specific file first, then fall back to shared file
    rank_tokens_file = os.path.join(weights_dir, f'tokenized_inputs_rank{rank}.pt')
    shared_tokens_file = os.path.join(weights_dir, 'tokenized_inputs.pt')
    
    tokens_file = None
    if os.path.exists(rank_tokens_file):
        tokens_file = rank_tokens_file
    elif os.path.exists(shared_tokens_file):
        tokens_file = shared_tokens_file
    
    if tokens_file:
        # Load to CPU only - will move individual samples to GPU as needed
        data = torch.load(tokens_file, map_location='cpu', weights_only=True)
        input_ids_all = data['input_ids']
        num_samples = data['num_samples']
        
        if rank == 0:
            is_rank_specific = 'rank' in os.path.basename(tokens_file)
            print(f"Loaded {'rank-specific' if is_rank_specific else 'shared'} tokens: "
                  f"{num_samples} samples, seq_len={data['seq_length']}")
        
        # Check sequence length matches
        if data['seq_length'] != cfg['seq_length']:
            if rank == 0:
                print(f"  WARNING: Token seq_length ({data['seq_length']}) != config ({cfg['seq_length']})")
                print(f"  Truncating/padding to {cfg['seq_length']}")
            
            # Adjust sequence length
            if data['seq_length'] > cfg['seq_length']:
                input_ids_all = input_ids_all[:, :cfg['seq_length']]
            else:
                # Pad with zeros (will be treated as padding tokens)
                pad_size = cfg['seq_length'] - data['seq_length']
                padding = torch.zeros(input_ids_all.shape[0], pad_size, dtype=input_ids_all.dtype)
                input_ids_all = torch.cat([input_ids_all, padding], dim=1)
        
        # Keep on CPU - will transfer individual samples to GPU during profiling
        return input_ids_all, True
    else:
        if rank == 0:
            print(f"WARNING: Pre-generated tokens not found")
            print(f"  Looked for: {rank_tokens_file}")
            print(f"  Using random token IDs (may produce unrealistic routing patterns)")
            print(f"  Run 'sbatch pregenerate_tokens.sbatch' to generate real tokens")
        
        # Fall back to random (on CPU)
        vocab_size = 151936  # Qwen2 vocab size
        input_ids = torch.randint(0, vocab_size, (10, cfg['seq_length']))
        return input_ids, False


def run_profiling(model, cfg, num_iters, num_warmup, output_dir, rank):
    """Run profiling."""
    device = torch.cuda.current_device()
    
    # Import traffic functions from patched router
    from megatron.core.transformer.moe.router import save_moe_traffic, clear_moe_traffic
    
    # Load pre-generated tokens or fall back to random (stays on CPU)
    input_ids_all, using_real_tokens = load_tokenized_inputs(cfg, rank)
    num_samples = input_ids_all.shape[0]
    
    total_iters = num_warmup + num_iters
    print(f"[rank {rank}] Profiling: {num_warmup} warmup + {num_iters} active, "
          f"{'real' if using_real_tokens else 'random'} tokens ({num_samples} samples)")
    
    # Run warmup iterations (traffic will be accumulated)
    for i in range(num_warmup):
        # Use different sample for each iteration, move to GPU
        sample_idx = i % num_samples
        input_ids = input_ids_all[sample_idx:sample_idx+1].to(device)  # Shape: [1, seq_len]
        
        with torch.no_grad():
            logits = model(input_ids)
    
    # Clear warmup traffic data - we only want active iterations
    clear_moe_traffic()
    
    from torch.profiler import ExecutionTraceObserver
    et_file = os.path.join(output_dir, f"pytorch_et_rank{rank}.json")
    et = ExecutionTraceObserver()
    et.register_callback(et_file)
    et.start()
    
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True,
        with_stack=True,
        execution_trace_observer=et,
        schedule=torch.profiler.schedule(wait=0, warmup=0, active=num_iters, repeat=1),
    ) as prof:
        for i in range(num_iters):
            # Use different sample for each iteration (offset by warmup count), move to GPU
            sample_idx = (num_warmup + i) % num_samples
            input_ids = input_ids_all[sample_idx:sample_idx+1].to(device)  # Shape: [1, seq_len]
            
            with torch.profiler.record_function(f"ProfilerStep#{i}"):
                logits = model(input_ids)
                loss = logits.mean()
                loss.backward()
                
                print(f"[rank {rank}] Active {i + 1}: loss={loss.item():.4f}, sample={sample_idx}")
                
                model.zero_grad()
            prof.step()
    
    trace_file = os.path.join(output_dir, f"pytorch_trace_rank{rank}.json")
    prof.export_chrome_trace(trace_file)
    
    et.stop()
    et.unregister_callback()
    
    # Save consolidated traffic (one file per rank)
    save_moe_traffic()
    
    dist.barrier()


def save_metadata(cfg, output_dir, rank, world_size):
    if rank == 0:
        with open(os.path.join(output_dir, 'metadata.json'), 'w') as f:
            json.dump({'model': cfg['model'], 'config': cfg, 'world_size': world_size}, f, indent=2)
        with open(os.path.join(output_dir, 'comm_groups.json'), 'w') as f:
            json.dump({"0": list(range(world_size))}, f, indent=2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=str, required=True)
    parser.add_argument('--iterations', type=int, default=1)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--num-layers', type=int, default=4, help="Number of layers to use")
    parser.add_argument('--num-experts', type=int, default=60, help="Number of MoE experts")
    parser.add_argument('--topk', type=int, default=4, help="Top-k routing")
    parser.add_argument('--hidden-size', type=int, default=2048, help="Hidden size")
    parser.add_argument('--seq-length', type=int, default=512, help="Sequence length")
    parser.add_argument('--hf-model', type=str, default='Qwen/Qwen1.5-MoE-A2.7B', 
                        help="HuggingFace model for router weights")
    args = parser.parse_args()
    
    cfg = QWEN_MOE_CONFIG.copy()
    cfg['num_layers'] = args.num_layers
    cfg['num_moe_experts'] = args.num_experts
    cfg['moe_router_topk'] = args.topk
    cfg['hidden_size'] = args.hidden_size
    cfg['seq_length'] = args.seq_length
    cfg['hf_model_id'] = args.hf_model
    
    # Adjust ffn_hidden_size based on hidden_size (approximate ratio from Qwen)
    cfg['ffn_hidden_size'] = int(args.hidden_size * 2.6875)  # ~5504/2048
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    if 'MOE_TRAFFIC_SAVE_PATH' not in os.environ:
        os.environ['MOE_TRAFFIC_SAVE_PATH'] = os.path.join(args.output_dir, 'traffic')
    
    rank, world_size = initialize_distributed()
    
    # Get router weights (from cache or download) - only on rank 0, then broadcast via file
    # Use file-based sync to avoid barrier timeout during long downloads
    # Use output_dir (shared filesystem) instead of /tmp (node-local)
    weights_file = os.path.join(args.output_dir, '.hf_router_weights.pt')
    weights_ready_file = os.path.join(args.output_dir, '.hf_router_weights.ready')
    
    if rank == 0:
        # Ensure output dir exists
        os.makedirs(args.output_dir, exist_ok=True)
        
        # Clean up any stale files
        for f in [weights_file, weights_ready_file]:
            if os.path.exists(f):
                os.remove(f)
        
        print(f"\n=== Getting router weights ===")
        hf_weights = get_router_weights(
            cfg['hf_model_id'], 
            cfg['num_layers'],
            cfg['num_moe_experts'],
            cfg['hidden_size']
        )
        
        # Save weights and signal ready
        torch.save(hf_weights, weights_file)
        with open(weights_ready_file, 'w') as f:
            f.write('ready')
        print(f"Router weights saved to {weights_file}")
    else:
        # Wait for rank 0 to finish (poll every 10 seconds, up to 60 minutes)
        import time
        max_wait = 3600  # 60 minutes
        wait_interval = 10
        waited = 0
        print(f"[rank {rank}] Waiting for rank 0 to download router weights...")
        while not os.path.exists(weights_ready_file):
            time.sleep(wait_interval)
            waited += wait_interval
            if waited >= max_wait:
                raise RuntimeError(f"Timeout waiting for router weights after {max_wait}s")
            if waited % 60 == 0:
                print(f"[rank {rank}] Still waiting... ({waited}s)")
        
        print(f"[rank {rank}] Router weights ready, loading...")
        hf_weights = torch.load(weights_file)
    
    # All ranks now have weights - quick barrier to sync
    dist.barrier()
    
    print(f"\n[rank {rank}] Creating model with HF router weights...")
    model = create_model_with_hf_routers(cfg, hf_weights, rank)
    
    run_profiling(model, cfg, args.iterations, args.warmup, args.output_dir, rank)
    save_metadata(cfg, args.output_dir, rank, world_size)
    
    # Ensure all ranks have saved their files before any rank exits
    dist.barrier()
    
    # Show traffic distribution
    traffic_dir = os.environ['MOE_TRAFFIC_SAVE_PATH']
    if rank == 0 and os.path.exists(traffic_dir):
        files = [f for f in os.listdir(traffic_dir) if f.startswith('traffic_rank') and f.endswith('.pt')]
        print(f"\n=== Traffic files: {len(files)} (one per rank) ===")
        if files:
            data = torch.load(os.path.join(traffic_dir, sorted(files)[0]))
            print(f"Sample: {sorted(files)[0]}")
            print(f"  num_steps: {data['num_steps']}")
            print(f"  indices shape: {data['indices'].shape}")
            print(f"  tokens_per_expert shape: {data['tokens_per_expert'].shape}")
            # Show first step distribution
            print(f"  tokens_per_expert[0]: {data['tokens_per_expert'][0].tolist()}")
    
    # Final synchronization before exit
    dist.barrier()
    
    # Clean up temp weight files
    if rank == 0:
        for f in [weights_file, weights_ready_file]:
            if os.path.exists(f):
                try:
                    os.remove(f)
                except:
                    pass
    
    print(f"[rank {rank}] Done!")


if __name__ == '__main__':
    import traceback
    import sys
    try:
        main()
    except Exception as e:
        rank = int(os.environ.get('RANK', os.environ.get('LOCAL_RANK', -1)))
        print(f"\n{'='*60}", file=sys.stderr, flush=True)
        print(f"[RANK {rank}] FATAL ERROR: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        print(f"{'='*60}", file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        raise
