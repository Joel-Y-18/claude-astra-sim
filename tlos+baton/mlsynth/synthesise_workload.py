# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import json
import os
import sys
from pathlib import Path
import argparse

# Ensure local imports work without modifying system-wide settings
#PROJECT_ROOT = Path(__file__).resolve().parents[1]
#sys.path.insert(0, str(PROJECT_ROOT))

from Wrapper.ComputeWrapper import ComputeWrapper
from Orchestrator.MegatronLM import MegatronLM
from Orchestrator.InterleavedMegatronLM import InterleavedMegatronLM
from Model.Transformer import Transformer
from Model.TransformerMoe import TransformerMoe
from Model.InterleavedMoeModel import InterleavedMoeModel
from chakra.src.third_party.utils.protolib import encodeMessage as encode_message
import yaml


def write_comm_groups(comm_groups, path=""):
    with open(path + "comm_groups.json", "w") as f:
        json.dump(comm_groups, f, indent=2, sort_keys=True)

def write_nodes(nodes, name, path=""):
    for npu_id in nodes.keys():
        write_rank_nodes(npu_id, nodes[npu_id], name, path)


def write_rank_nodes(npu_id, nodes, name, path=""):
    """Serialize one complete rank trace without retaining other ranks."""
    with open(path + f"{name}.{npu_id}.et", "wb") as et:
        for node in nodes:
            encode_message(et, node)

def validate_config(cfg):
    model_cfg = cfg["model"]
    par = cfg["parallelism"]
    
    # For interleaved models, use dense_dp_size
    if model_cfg.get("model_type") == "interleaved_moe":
        dp_size = par.get("dense_dp_size", par.get("dp_size", 1))
    else:
        dp_size = par.get("dp_size", 1)
    
    if model_cfg["batch_size"] < dp_size:
        raise ValueError(f"num batches (batch_size={model_cfg['batch_size']}) must be greater than num dp groups (dp_size={dp_size})!")
    batch_size = model_cfg["batch_size"] // dp_size

    if batch_size < model_cfg["num_microbatches"]:
        raise ValueError(f"num batches (batch_size={model_cfg['batch_size']}) must be greater than num microbatches (num_microbatches={model_cfg['num_microbatches']})!")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Synthesize workload from YAML config")
    parser.add_argument("-c", "--config", default="input.yaml", help="Path to input YAML config file")
    args = parser.parse_args(argv)

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    validate_config(cfg)

    model_cfg = cfg["model"]
    par = cfg["parallelism"]
    
    # Detect model type
    is_interleaved = (
        model_cfg.get("model_type") == "interleaved_moe" or
        cfg.get("workload", {}).get("trace_type") == "interleaved_moe"
    )
    
    is_moe = (
        cfg.get("workload", {}).get("trace_type") == "moe" or
        "moe" in model_cfg or
        par.get("ep", 1) > 1
    )
    
    # Generate output name based on model type
    if is_interleaved:
        # Interleaved model: include both TP and EP parallelism in name
        name = (f"{model_cfg['name']}_"
                f"{par.get('dense_dp_size', 16)}ddp_"
                f"{par.get('moe_dp_size', 4)}mdp_"
                f"{par['pp_size']}pp_"
                f"{par.get('dense_tp_size', 8)}tp_"
                f"{par.get('moe_ep_size', 32)}ep_"
                f"{model_cfg['batch_size']}B_"
                f"{model_cfg['sequence_len']}S_"
                f"{model_cfg['vocab_size']}V_"
                f"{model_cfg['hidden_size']}d_"
                f"{model_cfg['bytes_per_val']}b_"
                f"{int(model_cfg.get('scale', 1)*100)}scale")
    elif is_moe:
        ep_size = par.get("ep", 1)
        name = f"{model_cfg['name']}_{par['dp_size']}dp_{par['pp_size']}pp_{par['tp_size']}tp_{ep_size}ep_{model_cfg['batch_size']}B_{model_cfg['sequence_len']}S_{model_cfg['vocab_size']}V_{model_cfg['hidden_size']}d_{model_cfg['bytes_per_val']}b_{int(model_cfg['scale']*100)}scale"
    else:
        name = f"{model_cfg['name']}_{par['dp_size']}dp_{par['pp_size']}pp_{par['tp_size']}tp_{model_cfg['batch_size']}B_{model_cfg['sequence_len']}S_{model_cfg['vocab_size']}V_{model_cfg['hidden_size']}d_{model_cfg['bytes_per_val']}b_{int(model_cfg['scale']*100)}scale"
    
    os.makedirs(f"output", exist_ok=True)
    # make name directory
    os.makedirs(f"output/{name}", exist_ok=True)
    os.makedirs(f"output/{name}/et", exist_ok=True)

    # Create appropriate model type
    if is_interleaved:
        # Interleaved Dense + MoE model (Llama 4 Maverick style)
        moe_cfg = model_cfg.get("moe", {})
        attn_cfg = model_cfg.get("attention", {})
        dense_cfg = model_cfg.get("dense", {})
        
        model = InterleavedMoeModel(
            num_dense_layers=model_cfg["num_dense_layers"],
            num_moe_layers=model_cfg["num_moe_layers"],
            hidden_size=model_cfg["hidden_size"],
            sequence_len=model_cfg["sequence_len"],
            vocab_size=model_cfg["vocab_size"],
            batch_size=model_cfg["batch_size"],
            bytes_per_val=model_cfg["bytes_per_val"],
            # Dense parallelism
            dense_tp_size=par.get("dense_tp_size", 8),
            # MoE parallelism
            moe_ep_size=par.get("moe_ep_size", 32),
            moe_tp_size=par.get("moe_tp_size", 1),
            # Dense FFN parameters (for SwiGLU etc.)
            dense_intermediate_size=dense_cfg.get("intermediate_size", model_cfg.get("intermediate_size_mlp", None)),
            dense_num_ffn_projections=dense_cfg.get("num_ffn_projections", 2),
            # MoE parameters
            num_experts=moe_cfg.get("num_experts", 128),
            num_experts_per_tok=moe_cfg.get("num_experts_per_tok", 1),
            num_shared_experts=moe_cfg.get("num_shared_experts", 0),
            moe_intermediate_size=moe_cfg.get("moe_intermediate_size", None),
            capacity_factor=moe_cfg.get("capacity_factor", 1.25),
            ep_comm_type=moe_cfg.get("ep_comm_type", "p2p"),
            # Token distribution
            token_distribution=moe_cfg.get("token_distribution", "uniform"),
            token_distribution_file=moe_cfg.get("token_distribution_file", None),
            token_distribution_alpha=moe_cfg.get("token_distribution_alpha", 100.0),
            # EP routing
            ep_routing=moe_cfg.get("ep_routing", "direct"),
            ep_routes_file=moe_cfg.get("ep_routes_file", None),
            # Attention
            num_attention_heads=attn_cfg.get("num_attention_heads", None),
            num_kv_heads=attn_cfg.get("num_kv_heads", None),
            # Common
            scale=model_cfg.get("scale", 1),
            name=model_cfg["name"]
        )
        
        # Print interleaved model summary
        print(f"Creating Interleaved Dense + MoE model:")
        print(f"  - {model_cfg['num_dense_layers']} Dense layers (TP={par.get('dense_tp_size', 8)})")
        print(f"  - {model_cfg['num_moe_layers']} MoE layers (EP={par.get('moe_ep_size', 32)})")
        print(f"  - PP={par['pp_size']}, Dense DP={par.get('dense_dp_size', 16)}, MoE DP={par.get('moe_dp_size', 4)}")
        print(f"  - num_experts={moe_cfg.get('num_experts', 128)}, top_k={moe_cfg.get('num_experts_per_tok', 1)}")
        dense_int_size = dense_cfg.get("intermediate_size", model_cfg.get("intermediate_size_mlp", "4*hidden"))
        dense_proj = dense_cfg.get("num_ffn_projections", 2)
        print(f"  - Dense FFN: intermediate_size={dense_int_size}, num_projections={dense_proj}")
        
        # Use InterleavedMegatronLM orchestrator
        orchestrator = InterleavedMegatronLM(model, cfg)
        
    elif is_moe:
        ep_size = par.get("ep", 1)
        
        # Parse MoE-specific config
        moe_cfg = model_cfg.get("moe", {})
        attn_cfg = model_cfg.get("attention", {})
        
        # Extract MoE parameters with defaults
        num_experts = moe_cfg.get("num_experts", 64)
        num_experts_per_tok = moe_cfg.get("num_experts_per_tok", moe_cfg.get("top_k", 8))
        num_shared_experts = moe_cfg.get("num_shared_experts", 0)
        moe_intermediate_size = moe_cfg.get("moe_intermediate_size", None)
        capacity_factor = moe_cfg.get("capacity_factor", 1.25)
        ep_comm_type = moe_cfg.get("ep_comm_type", "alltoall")  # "alltoall" or "p2p"
        
        # Extract token distribution parameters
        token_distribution = moe_cfg.get("token_distribution", "uniform")  # "uniform" or "file"
        token_distribution_file = moe_cfg.get("token_distribution_file", None)
        token_distribution_alpha = moe_cfg.get("token_distribution_alpha", 100.0)
        routing_seed = moe_cfg.get("routing_seed", 0)
        
        # Extract EP routing parameters
        ep_routing = moe_cfg.get("ep_routing", "direct")  # "direct", "multi_hop", or "direct_piggyback"
        ep_routes_file = moe_cfg.get("ep_routes_file", None)  # Pre-computed routes JSON
        ep_fwd_combine_reduce = moe_cfg.get("ep_fwd_combine_reduce", False)  # In-network reduce on FWD combine
        baton_exact_token_coalescing = moe_cfg.get("baton_exact_token_coalescing", 8)
        baton_exact_link_costs_file = moe_cfg.get("baton_exact_link_costs_file", None)
        baton_exact_seed = moe_cfg.get("baton_exact_seed", 0xDEADBEEF)
        baton_wait_profile = moe_cfg.get("baton_wait_profile", None)
        baton_wait_stat = moe_cfg.get("baton_wait_stat", "sample")
        baton_wait_seed = moe_cfg.get("baton_wait_seed", 0)
        baton_wait_peak_tflops = moe_cfg.get("baton_wait_peak_tflops", 800.0)
        
        # Extract attention parameters for GQA
        num_attention_heads = attn_cfg.get("num_attention_heads", None)
        num_kv_heads = attn_cfg.get("num_kv_heads", None)
        attention_layer_types = attn_cfg.get("layer_types", None)
        
        model = TransformerMoe(
            num_layers=model_cfg["num_layers"],
            hidden_size=model_cfg["hidden_size"],
            sequence_len=model_cfg["sequence_len"],
            vocab_size=model_cfg["vocab_size"],
            batch_size=model_cfg["batch_size"],
            bytes_per_val=model_cfg["bytes_per_val"],
            ep_size=ep_size,
            tp_size=par["tp_size"],
            # MoE parameters
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            num_shared_experts=num_shared_experts,
            moe_intermediate_size=moe_intermediate_size,
            capacity_factor=capacity_factor,
            ep_comm_type=ep_comm_type,
            # Token distribution parameters
            token_distribution=token_distribution,
            token_distribution_file=token_distribution_file,
            token_distribution_alpha=token_distribution_alpha,
            routing_seed=routing_seed,
            # EP routing parameters
            ep_routing=ep_routing,
            ep_routes_file=ep_routes_file,
            ep_fwd_combine_reduce=ep_fwd_combine_reduce,
            baton_exact_token_coalescing=baton_exact_token_coalescing,
            baton_exact_link_costs_file=baton_exact_link_costs_file,
            baton_exact_seed=baton_exact_seed,
            baton_wait_profile=baton_wait_profile,
            baton_wait_stat=baton_wait_stat,
            baton_wait_seed=baton_wait_seed,
            baton_wait_peak_tflops=baton_wait_peak_tflops,
            # Attention parameters
            num_attention_heads=num_attention_heads,
            num_kv_heads=num_kv_heads,
            attention_layer_types=attention_layer_types,
            # Common parameters
            scale=model_cfg.get("scale", 1),
            name=model_cfg["name"]
        )
        
        # Print MoE configuration summary
        print(f"Creating MoE model:")
        print(f"  - ep_size={ep_size}, tp_size={par['tp_size']}, ep_comm_type={ep_comm_type}")
        print(f"  - num_experts={num_experts}, num_experts_per_tok={num_experts_per_tok}")
        print(f"  - num_shared_experts={num_shared_experts}")
        print(f"  - moe_intermediate_size={moe_intermediate_size or '4*hidden_size (default)'}")
        if token_distribution == "file":
            print(f"  - token_distribution=file ({token_distribution_file})")
        else:
            print(f"  - token_distribution=uniform (alpha={token_distribution_alpha})")
        print(f"  - routing_seed={routing_seed}")
        print(f"  - ep_routing={ep_routing}")
        if ep_routing == "multi_hop":
            print(f"    routes_file={ep_routes_file}")
        if ep_fwd_combine_reduce:
            print(f"  - ep_fwd_combine_reduce=True (FWD combine uses in-network reduction)")
        if ep_comm_type == "baton_wait":
            print(f"  - BATON wait profile={baton_wait_profile} ({baton_wait_stat}, seed={baton_wait_seed})")
        if num_kv_heads:
            print(f"  - GQA: num_attention_heads={num_attention_heads}, num_kv_heads={num_kv_heads}")
    else:
        model = Transformer(cfg)
    
    if "wrapper" in cfg:
        model = ComputeWrapper(model, cfg)
    
    # Create orchestrator (if not already created for interleaved models)
    if not is_interleaved:
        # Normalize ep -> ep_size for orchestrator compatibility
        if "ep" in par and "ep_size" not in par:
            par["ep_size"] = par["ep"]
        
        orchestrator = MegatronLM(model, cfg)

    comm_groups = orchestrator.generate_comm_groups()
    write_comm_groups(comm_groups, path=f"output/{name}/")

    trace_path = f"output/{name}/et/"
    # A full exact BATON packet tree is intentionally large.  Its rank-local
    # dependency graph can be written as soon as that rank is complete,
    # avoiding a 64-rank in-memory accumulation.
    if getattr(model, "ep_routing", None) == "exact_baton":
        nodes = orchestrator.exec(
            node_writer=lambda npu_id, rank_nodes: write_rank_nodes(
                npu_id, rank_nodes, name, path=trace_path))
    else:
        nodes = orchestrator.exec()
        write_nodes(nodes, name, path=trace_path)
    
    print(f"\nOutput written to: output/{name}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
