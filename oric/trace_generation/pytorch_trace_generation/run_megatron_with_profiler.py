#!/usr/bin/env python3
"""
Run a real Megatron-Core GPT model with PyTorch Profiler to capture execution traces.

This script:
1. Initializes a real Megatron-Core GPT model with 3D parallelism (TP/PP/DP)
2. Runs training iterations with PyTorch Profiler enabled
3. Exports Chrome trace format for later conversion to Chakra ET

The key difference from the previous approach: PyTorch Profiler automatically
captures dependencies between operations, avoiding manual dependency tracking.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
import torch.distributed as dist


@dataclass
class ModelConfig:
    """Configuration for the Megatron GPT model."""
    # Model architecture
    num_layers: int = 2  # Tiny for quick debugging
    hidden_size: int = 512
    num_attention_heads: int = 4
    ffn_hidden_size: int = 2048  # 4x hidden_size is standard
    vocab_size: int = 1024
    max_position_embeddings: int = 512
    
    # Training config
    seq_length: int = 128
    micro_batch_size: int = 2
    global_batch_size: int = 8
    
    # Parallelism
    tensor_parallel_size: int = 2
    pipeline_parallel_size: int = 2
    data_parallel_size: int = 2
    
    @classmethod
    def from_json(cls, config_path: str) -> ModelConfig:
        """Load config from JSON file."""
        with open(config_path, 'r') as f:
            data = json.load(f)
        return cls(
            num_layers=data.get('num_layers', 2),
            hidden_size=data.get('hidden_size', 512),
            num_attention_heads=data.get('num_attention_heads', 4),
            ffn_hidden_size=data.get('ffn_hidden_size', 2048),
            vocab_size=data.get('vocab_size', 1024),
            max_position_embeddings=data.get('max_position_embeddings', 512),
            seq_length=data.get('seq_length', 128),
            micro_batch_size=data.get('micro_batch_size', 2),
            global_batch_size=data.get('global_batch_size', 8),
            tensor_parallel_size=data.get('tensor_parallel_size', 2),
            pipeline_parallel_size=data.get('pipeline_parallel_size', 2),
            data_parallel_size=data.get('data_parallel_size', 2),
        )


def initialize_distributed(config: ModelConfig, backend: str = 'nccl') -> tuple[int, int, int, int]:
    """
    Initialize torch.distributed and calculate rank coordinates.
    
    Args:
        backend: 'nccl' for multi-GPU, 'gloo' for single-GPU multi-process simulation
    
    Returns:
        (rank, pp_rank, tp_rank, dp_rank)
    """
    # Set device for NCCL before initializing process group
    if backend == 'nccl':
        local_rank = int(os.environ.get('LOCAL_RANK', 0))
        torch.cuda.set_device(local_rank)
    
    dist.init_process_group(backend=backend)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    
    tp_size = config.tensor_parallel_size
    pp_size = config.pipeline_parallel_size
    dp_size = config.data_parallel_size
    
    expected_world_size = tp_size * pp_size * dp_size
    if world_size != expected_world_size:
        raise ValueError(
            f"World size {world_size} doesn't match parallelism config: "
            f"TP={tp_size} * PP={pp_size} * DP={dp_size} = {expected_world_size}"
        )
    
    # Calculate rank coordinates: rank = pp_rank * (tp_size * dp_size) + dp_rank * tp_size + tp_rank
    tp_rank = rank % tp_size
    dp_rank = (rank // tp_size) % dp_size
    pp_rank = rank // (tp_size * dp_size)
    
    print(f"[rank {rank}] PP={pp_rank}, TP={tp_rank}, DP={dp_rank}")
    
    return rank, pp_rank, tp_rank, dp_rank


def initialize_megatron_parallel_state(config: ModelConfig):
    """
    Initialize Megatron-Core's parallel state (required for GPTModel).
    
    This replaces manual process group creation and uses Megatron's official API.
    """
    from megatron.core import parallel_state
    from megatron.core.tensor_parallel import random as tp_random
    
    # Initialize Megatron's parallel state
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=config.tensor_parallel_size,
        pipeline_model_parallel_size=config.pipeline_parallel_size,
        context_parallel_size=1,  # default, no context parallelism
    )
    
    # Initialize CUDA RNG tracker for tensor parallel operations
    tp_random.get_cuda_rng_tracker().add('model-parallel-rng', 1234)
    
    # Get the initialized groups from Megatron
    tp_group = parallel_state.get_tensor_model_parallel_group()
    dp_group = parallel_state.get_data_parallel_group()
    
    # Calculate group IDs for comm_groups.json (same logic as before)
    rank = dist.get_rank()
    tp_size = config.tensor_parallel_size
    pp_size = config.pipeline_parallel_size
    dp_size = config.data_parallel_size
    
    tp_rank = rank % tp_size
    dp_rank = (rank // tp_size) % dp_size
    pp_rank = rank // (tp_size * dp_size)
    
    # Group IDs: TP groups come first (0 to pp_size*dp_size-1), then DP groups
    tp_pg_id = pp_rank * dp_size + dp_rank
    num_tp_groups = pp_size * dp_size
    dp_pg_id = num_tp_groups + pp_rank * tp_size + tp_rank
    
    print(f"[rank {rank}] Using Megatron parallel state: TP_PG={tp_pg_id}, DP_PG={dp_pg_id}")
    
    # Build group lists for comm_groups.json generation
    tp_groups = []
    for pp_r in range(pp_size):
        for dp_r in range(dp_size):
            ranks = []
            for tp_r in range(tp_size):
                r = pp_r * (tp_size * dp_size) + dp_r * tp_size + tp_r
                ranks.append(r)
            tp_groups.append((ranks, None))  # group object not needed for JSON
    
    dp_groups = []
    for pp_r in range(pp_size):
        for tp_r in range(tp_size):
            ranks = []
            for dp_r in range(dp_size):
                r = pp_r * (tp_size * dp_size) + dp_r * tp_size + tp_r
                ranks.append(r)
            dp_groups.append((ranks, None))
    
    return tp_group, dp_group, tp_pg_id, dp_pg_id, tp_groups, dp_groups


def create_megatron_model(config: ModelConfig, tp_group, dp_group, pp_rank: int):
    """
    Create a real Megatron-Core GPT model for GPU.
    """
    from megatron.core.models.gpt import GPTModel
    from megatron.core.transformer import TransformerConfig
    from megatron.core.transformer.spec_utils import ModuleSpec
    from megatron.core.transformer.transformer_layer import TransformerLayer, TransformerLayerSubmodules
    from megatron.core.transformer.attention import SelfAttention, SelfAttentionSubmodules
    from megatron.core.transformer.mlp import MLP, MLPSubmodules
    from megatron.core.transformer.enums import AttnMaskType
    from megatron.core.transformer.dot_product_attention import DotProductAttention
    from megatron.core.transformer.identity_op import IdentityOp
    from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
    from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear
    from megatron.core import parallel_state

    # GPU configuration - no CPU patches needed
    transformer_config = TransformerConfig(
        num_layers=config.num_layers,
        hidden_size=config.hidden_size,
        num_attention_heads=config.num_attention_heads,
        ffn_hidden_size=config.ffn_hidden_size,
        use_cpu_initialization=False,  # Use GPU initialization
        params_dtype=torch.float32,
        gated_linear_unit=True,  # standard GPT-3 style
        bf16=False,  # use fp32 for compatibility
        fp16=False,
        apply_query_key_layer_scaling=True,
        tensor_model_parallel_size=config.tensor_parallel_size,
        pipeline_model_parallel_size=config.pipeline_parallel_size,
        pipeline_dtype=torch.float32,
    )

    transformer_layer_spec = ModuleSpec(
        module=TransformerLayer,
        submodules=TransformerLayerSubmodules(
            self_attention=ModuleSpec(
                module=SelfAttention,
                params={"attn_mask_type": AttnMaskType.causal},
                submodules=SelfAttentionSubmodules(
                    linear_qkv=ColumnParallelLinear,
                    core_attention=DotProductAttention,
                    linear_proj=RowParallelLinear,
                    q_layernorm=IdentityOp,
                    k_layernorm=IdentityOp,
                ),
            ),
            self_attn_bda=get_bias_dropout_add,
            mlp=ModuleSpec(
                module=MLP,
                submodules=MLPSubmodules(
                    linear_fc1=ColumnParallelLinear,
                    linear_fc2=RowParallelLinear,
                ),
            ),
            mlp_bda=get_bias_dropout_add,
        ),
    )

    # Determine which layers this PP stage should have
    # GPTModel automatically handles layer distribution based on parallel_state
    # pre_process=True for first PP stage (has embedding), post_process=True for last PP stage (has output layer)
    pp_rank_in_group = parallel_state.get_pipeline_model_parallel_rank()
    pp_world_size = parallel_state.get_pipeline_model_parallel_world_size()
    is_first_stage = (pp_rank_in_group == 0)
    is_last_stage = (pp_rank_in_group == pp_world_size - 1)
    
    model = GPTModel(
        config=transformer_config,
        transformer_layer_spec=transformer_layer_spec,
        vocab_size=config.vocab_size,
        max_sequence_length=config.max_position_embeddings,
        pre_process=is_first_stage,  # Only first stage has embedding layer
        post_process=is_last_stage,  # Only last stage has output layer
    )

    print(f"[rank {dist.get_rank()}] Created real Megatron-Core GPT model")
    return model


# Simplified model removed per strict requirement


def run_training_with_profiler(
    model,
    config: ModelConfig,
    tp_group,
    dp_group,
    pp_rank: int,
    num_iterations: int,
    output_dir: str,
    rank: int
):
    """Run training iterations with PyTorch Profiler enabled.
    
    Simplified version that:
    - Lets PyTorch Profiler automatically capture all operations
    - Uses Megatron's pipeline schedule for proper PP execution
    - Relies on DDP wrapper for automatic DP allreduce (no manual loop)
    """
    
    # Prepare dummy input on GPU
    device = torch.cuda.current_device()
    batch_size = config.micro_batch_size
    seq_len = config.seq_length
    input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device)
    position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(batch_size, -1)
    attention_mask = torch.ones(batch_size, 1, seq_len, seq_len, dtype=torch.bool, device=device)
    
    # Calculate number of microbatches
    num_microbatches = config.global_batch_size // (config.micro_batch_size * config.data_parallel_size)
    if config.pipeline_parallel_size > 1:
        # Minimum microbatches for PP = pipeline size, limit to 2 for faster profiling
        num_microbatches = max(min(num_microbatches, 2), config.pipeline_parallel_size)
    else:
        num_microbatches = max(num_microbatches, 1)
    
    print(f"[rank {rank}] Using num_microbatches={num_microbatches}")
    
    # Import pipeline schedule
    from megatron.core.pipeline_parallel.schedules import get_forward_backward_func
    
    # Get appropriate forward-backward function based on PP configuration
    forward_backward_func = get_forward_backward_func()
    
    def forward_step_func(data_iterator, model):
        """Forward step for pipeline schedule.
        
        Critical: Do NOT catch StopIteration - Megatron expects it to propagate.
        Do NOT return (None, None) - it signals premature data exhaustion.
        """
        # Let StopIteration propagate - Megatron handles it
        data = next(data_iterator)
        
        input_ids = data['input_ids']
        position_ids = data['position_ids']
        attention_mask = data['attention_mask']
        
        # Handle model being a list (PP case) or single module
        if isinstance(model, list):
            model_module = model[0]
        else:
            model_module = model
        
        output_tensor = model_module(input_ids, position_ids, attention_mask)
        
        # Define loss function for backward pass
        def loss_func(output_tensor):
            if output_tensor is None:
                # Non-last stages don't compute loss
                return torch.zeros(1, device=device, dtype=torch.float32), {}
            # Last stage computes loss
            loss = output_tensor.float().mean()
            return loss, {'lm_loss': loss}
        
        return output_tensor, loss_func
    
    print(f"[rank {rank}] Starting profiled iterations...")
    
    # Set up ExecutionTraceObserver for dependency tracking
    from torch.profiler import ExecutionTraceObserver
    
    et_file = os.path.join(output_dir, f"pytorch_et_rank{rank}.json")
    et = ExecutionTraceObserver()
    et.register_callback(et_file)
    et.start()
    
    # Profile training iterations - profiler captures everything automatically
    with torch.profiler.profile(
        activities=[
            torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA
        ],
        record_shapes=True,
        with_stack=True,
        execution_trace_observer=et,
        schedule=torch.profiler.schedule(
            wait=0,
            warmup=0, 
            active=num_iterations,
            repeat=1
        ),
    ) as prof:
        for iteration in range(num_iterations):
            print(f"[rank {rank}] Iteration {iteration + 1}/{num_iterations}")
            
            if config.pipeline_parallel_size > 1:
                # Use pipeline schedule - handles send/recv automatically
                # Create proper iterator that yields exactly num_microbatches times
                class MicroBatchIterator:
                    """Iterator that yields data exactly num_microbatches times."""
                    def __init__(self, data_dict, count):
                        self.data_dict = data_dict
                        self.count = count
                        self.idx = 0
                    
                    def __iter__(self):
                        return self
                    
                    def __next__(self):
                        if self.idx < self.count:
                            self.idx += 1
                            return self.data_dict
                        raise StopIteration
                
                data_dict = {
                    'input_ids': input_ids,
                    'position_ids': position_ids,
                    'attention_mask': attention_mask
                }
                data_iter = MicroBatchIterator(data_dict, num_microbatches)
                
                print(f"[rank {rank}] Calling forward_backward_func...")
                # Wrap model in list for PP - Megatron expects this format
                model_list = [model] if not isinstance(model, list) else model
                
                # Call with all explicit parameters for clarity and correctness
                losses_reduced = forward_backward_func(
                    forward_step_func=forward_step_func,
                    data_iterator=data_iter,
                    model=model_list,  # Must be a list for PP
                    num_microbatches=num_microbatches,
                    seq_length=seq_len,
                    micro_batch_size=batch_size,
                    decoder_seq_length=None,  # Explicit None for single-stack (GPT)
                    forward_only=False,  # We want backward pass for gradients
                    collect_non_loss_data=False,  # Don't collect extra data
                )
                print(f"[rank {rank}] Completed forward_backward_func")
            else:
                # Non-PP path with optional DDP grad sync
                with torch.profiler.record_function(f"ProfilerStep#{iteration}"):
                    if hasattr(model, 'zero_grad_buffer'):
                        model.zero_grad_buffer()
                    output = model(input_ids, position_ids, attention_mask)
                    if output is not None:
                        loss = output.mean()
                        loss.backward()
                        if hasattr(model, 'finish_grad_sync'):
                            model.finish_grad_sync()
            
            # Step profiler for schedule
            prof.step()
    
    # Export Kineto trace
    trace_file = os.path.join(output_dir, f"pytorch_trace_rank{rank}.json")
    prof.export_chrome_trace(trace_file)
    print(f"[rank {rank}] Exported Kineto trace to {trace_file}")
    
    # Stop ExecutionTraceObserver
    et.stop()
    et.unregister_callback()
    print(f"[rank {rank}] Exported PyTorch ET trace to {et_file}")
    
    # CRITICAL: Barrier to prevent early exits causing deadlocks
    # All ranks must reach this point before any can proceed
    dist.barrier()
    print(f"[rank {rank}] All ranks completed profiling - synchronized")
    
    return trace_file


def save_metadata(
    config: ModelConfig,
    output_dir: str,
    rank: int,
    pp_rank: int,
    tp_rank: int,
    dp_rank: int,
    tp_pg_id: int,
    dp_pg_id: int,
    tp_groups: List,
    dp_groups: List,
):
    """Save metadata about the run for later conversion."""
    metadata = {
        'rank': rank,
        'pp_rank': pp_rank,
        'tp_rank': tp_rank,
        'dp_rank': dp_rank,
        'tp_pg_id': tp_pg_id,
        'dp_pg_id': dp_pg_id,
        'config': {
            'num_layers': config.num_layers,
            'hidden_size': config.hidden_size,
            'tensor_parallel_size': config.tensor_parallel_size,
            'pipeline_parallel_size': config.pipeline_parallel_size,
            'data_parallel_size': config.data_parallel_size,
        }
    }
    
    metadata_file = os.path.join(output_dir, f"metadata_rank{rank}.json")
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    
    # Rank 0 saves comm_groups
    if rank == 0:
        comm_groups = {}
        # TP groups
        for i, (ranks, _) in enumerate(tp_groups):
            comm_groups[str(i)] = ranks
        # DP groups
        for i, (ranks, _) in enumerate(dp_groups):
            comm_groups[str(i + len(tp_groups))] = ranks
        
        comm_groups_file = os.path.join(output_dir, "comm_groups.json")
        with open(comm_groups_file, 'w') as f:
            json.dump(comm_groups, f, indent=2)
        print(f"[rank {rank}] Saved comm_groups.json")


def main():
    parser = argparse.ArgumentParser(description="Run Megatron with PyTorch Profiler")
    parser.add_argument('--config', type=str, required=True, help="Path to model config JSON")
    parser.add_argument('--output-dir', type=str, required=True, help="Output directory for traces")
    parser.add_argument('--iterations', type=int, default=1, help="Number of training iterations to profile")
    parser.add_argument('--backend', type=str, default='nccl', choices=['nccl', 'gloo'], 
                        help="Distributed backend: 'nccl' for multi-GPU, 'gloo' for single-GPU multi-process")
    args = parser.parse_args()
    
    # Load config
    config = ModelConfig.from_json(args.config)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Initialize distributed
    rank, pp_rank, tp_rank, dp_rank = initialize_distributed(config, backend=args.backend)
    
    # Initialize Megatron's parallel state (required for GPTModel)
    tp_group, dp_group, tp_pg_id, dp_pg_id, tp_groups, dp_groups = initialize_megatron_parallel_state(
        config
    )
    
    # Create model (strict, no fallback)
    model = create_megatron_model(config, tp_group, dp_group, pp_rank)
    
    # Move model to GPU (use local_rank for multi-GPU)
    local_rank = rank % torch.cuda.device_count()
    torch.cuda.set_device(local_rank)
    model = model.cuda(local_rank)
    
    # Wrap with MegatronDDP for any DP>1 (works with or without PP)
    if config.data_parallel_size > 1:
        from megatron.core.distributed import DistributedDataParallel as MegatronDDP
        from megatron.core.distributed import DistributedDataParallelConfig
        from megatron.core.distributed.finalize_model_grads import finalize_model_grads
        ddp_config = DistributedDataParallelConfig(
            grad_reduce_in_fp32=False,
            overlap_grad_reduce=(config.pipeline_parallel_size == 1),
            use_distributed_optimizer=False,
            average_in_collective=True,
        )
        model = MegatronDDP(
            config=model.config if hasattr(model, 'config') else None,
            ddp_config=ddp_config,
            module=model,
        )
        print(f"[rank {rank}] Wrapped model with MegatronDDP for DP gradient sync")

        # Wire Megatron pipeline schedule callbacks for DP grad/param sync
        # so that 1F1B triggers DP allreduces correctly under PP.
        cfg = getattr(model, 'config', None)
        if cfg is None and hasattr(model, 'module') and hasattr(model.module, 'config'):
            cfg = model.module.config
        if cfg is not None:
            # Disable grad sync by default within microbatches; schedule will re-enable at the boundary
            cfg.no_sync_func = model.no_sync
            # Provide start functions; finalize_model_grads() will call finish_grad_sync()
            cfg.grad_sync_func = lambda *args, **kwargs: model.start_grad_sync()
            cfg.param_sync_func = lambda *args, **kwargs: model.start_param_sync()
            cfg.finalize_model_grads_func = finalize_model_grads
            print(f"[rank {rank}] Configured pipeline grad/param sync callbacks")
    
    # Run training with profiler
    trace_file = run_training_with_profiler(
        model, config, tp_group, dp_group, pp_rank, args.iterations, args.output_dir, rank
    )
    
    # Save metadata
    save_metadata(
        config, args.output_dir, rank, pp_rank, tp_rank, dp_rank,
        tp_pg_id, dp_pg_id, tp_groups, dp_groups
    )
    
    print(f"[rank {rank}] Complete!")


if __name__ == '__main__':
    main()

