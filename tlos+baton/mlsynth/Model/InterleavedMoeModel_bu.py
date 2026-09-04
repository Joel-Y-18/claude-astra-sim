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

"""
Interleaved Dense + MoE Model for Llama 4 Maverick-style architectures.

This model alternates between Dense (TransformerLayer) and MoE (TransformerMoeLayer):
- Dense layers: Use TP AllReduce (no EP)
- MoE layers: Use EP dispatch/combine (no TP AllReduce on experts)

The different layer types may use different parallelism strategies:
- Dense: TP=8, DP=16 (within the orchestrator)
- MoE: EP=32, DP=4 (within the orchestrator)

Layer ordering: Dense -> MoE -> Dense -> MoE -> ... -> MoE
- First layer is always Dense
- Last layer is always MoE (for interleave_step=2)
"""

from typing import List, Tuple, Optional
from Model.Model import Model
from Layer.TransformerLayer import TransformerLayer
from Layer.TransformerMoeLayer import TransformerMoeLayer
from chakra.schema.protobuf.et_def_pb2 import (
    Node as ChakraNode,
    NodeType as ChakraNodeType,
    AttributeProto as ChakraAttr
)


class InterleavedMoeModel(Model):
    """A model with interleaved Dense and MoE layers.
    
    Supports Llama 4 Maverick-style architecture where Dense and MoE layers
    alternate. Different parallelism can be applied to each layer type.
    """
    
    def __init__(self, 
        # Basic model params
        num_dense_layers: int,
        num_moe_layers: int,
        hidden_size: int,
        sequence_len: int,
        vocab_size: int,
        batch_size: int,
        bytes_per_val: int,
        # Dense layer parallelism
        dense_tp_size: int = 8,
        # Dense FFN architecture
        dense_intermediate_size: int = None,      # FFN hidden dim (default: 4 * hidden_size)
        dense_num_ffn_projections: int = 2,       # 2 for standard FFN, 3 for SwiGLU
        # MoE layer parallelism  
        moe_ep_size: int = 32,
        moe_tp_size: int = 1,  # Usually 1 for MoE layers
        # MoE-specific parameters
        num_experts: int = 128,
        num_experts_per_tok: int = 1,  # Top-k routing
        num_shared_experts: int = 0,
        moe_intermediate_size: int = None,
        capacity_factor: float = 1.25,
        # EP communication type
        ep_comm_type: str = "p2p",  # "alltoall" or "p2p"
        # Token distribution parameters
        token_distribution: str = "uniform",
        token_distribution_file: str = None,
        token_distribution_alpha: float = 100.0,
        # EP routing parameters
        ep_routing: str = "direct",
        ep_routes_file: str = None,
        # Attention parameters for GQA
        num_attention_heads: int = None,
        num_kv_heads: int = None,
        # Common parameters
        scale: float = 1,
        name: str = "interleaved-moe"):
        
        self.name = name
        self.num_dense_layers = num_dense_layers
        self.num_moe_layers = num_moe_layers
        self.num_layers = num_dense_layers + num_moe_layers  # Total layers
        self.hidden_size = hidden_size
        self.sequence_len = sequence_len
        self.vocab_size = vocab_size
        self.batch_size = batch_size
        self.bytes_per_val = bytes_per_val
        self.scale = scale
        
        # Parallelism settings per layer type
        self.dense_tp_size = dense_tp_size
        self.moe_ep_size = moe_ep_size
        self.moe_tp_size = moe_tp_size
        
        # Dense FFN architecture
        self.dense_intermediate_size = dense_intermediate_size if dense_intermediate_size is not None else 4 * hidden_size
        self.dense_num_ffn_projections = dense_num_ffn_projections
        
        # MoE parameters
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.num_shared_experts = num_shared_experts
        self.moe_intermediate_size = moe_intermediate_size if moe_intermediate_size is not None else 4 * hidden_size
        self.capacity_factor = capacity_factor
        self.ep_comm_type = ep_comm_type
        
        # Token distribution parameters
        self.token_distribution = token_distribution
        self.token_distribution_file = token_distribution_file
        self.token_distribution_alpha = token_distribution_alpha
        
        # EP routing parameters
        self.ep_routing = ep_routing
        self.ep_routes_file = ep_routes_file
        
        # Attention parameters
        self.num_attention_heads = num_attention_heads
        self.num_kv_heads = num_kv_heads
        
        # Parameter estimation
        # Dense: attention + FFN = 12 * H^2 per layer
        # MoE: attention + (num_experts * 3 * H * moe_intermediate)
        dense_params = num_dense_layers * 12 * hidden_size * hidden_size
        expert_params = num_moe_layers * (
            4 * hidden_size * hidden_size +  # Attention (Q,K,V,O)
            num_experts * 3 * hidden_size * self.moe_intermediate_size  # Experts
        )
        self.num_params = dense_params + expert_params
        
        # Create layer type mapping: layer_index -> "dense" or "moe"
        # Pattern: Dense, MoE, Dense, MoE, ...
        self.layer_types = []
        dense_idx = 0
        moe_idx = 0
        for i in range(self.num_layers):
            if i % 2 == 0:  # Even index = Dense
                if dense_idx < num_dense_layers:
                    self.layer_types.append("dense")
                    dense_idx += 1
                else:
                    self.layer_types.append("moe")
                    moe_idx += 1
            else:  # Odd index = MoE
                if moe_idx < num_moe_layers:
                    self.layer_types.append("moe")
                    moe_idx += 1
                else:
                    self.layer_types.append("dense")
                    dense_idx += 1
        
        # Create the layer objects
        # Dense layers - one instance, reused (same weights conceptually)
        self.dense_layer = TransformerLayer(
            num_layers=num_dense_layers,
            hidden_size=hidden_size,
            sequence_len=sequence_len,
            vocab_size=vocab_size,
            tp_size=dense_tp_size,
            bytes_per_val=bytes_per_val,
            scale=scale,
            intermediate_size=self.dense_intermediate_size,
            num_ffn_projections=self.dense_num_ffn_projections
        )
        
        # MoE layers - one instance, reused
        self.moe_layer = TransformerMoeLayer(
            num_layers=num_moe_layers,
            hidden_size=hidden_size,
            sequence_len=sequence_len,
            vocab_size=vocab_size,
            ep_size=moe_ep_size,
            tp_size=moe_tp_size,
            num_experts=num_experts,
            num_experts_per_tok=num_experts_per_tok,
            num_shared_experts=num_shared_experts,
            moe_intermediate_size=self.moe_intermediate_size,
            capacity_factor=capacity_factor,
            ep_comm_type=ep_comm_type,
            token_distribution=token_distribution,
            token_distribution_file=token_distribution_file,
            token_distribution_alpha=token_distribution_alpha,
            ep_routing=ep_routing,
            ep_routes_file=ep_routes_file,
            num_attention_heads=num_attention_heads,
            num_kv_heads=num_kv_heads,
            bytes_per_val=bytes_per_val,
            scale=scale
        )
    
    def is_dense_layer(self, layer: int) -> bool:
        """Check if a layer is Dense or MoE."""
        return self.layer_types[layer] == "dense"
    
    def is_moe_layer(self, layer: int) -> bool:
        """Check if a layer is MoE."""
        return self.layer_types[layer] == "moe"
    
    def fwd(self, name: str, npu_id: int, layer: int, num_batches: int,
            pg_name: str = None, ep_group: List[int] = None) -> Tuple[List[ChakraNode], List[ChakraNode]]:
        """Forward pass dispatching to correct layer type.
        
        Args:
            name: Name prefix for generated nodes
            npu_id: GPU ID
            layer: Global layer index (0 to num_layers-1)
            num_batches: Number of batches
            pg_name: TP process group name (for Dense layers)
            ep_group: EP group (for MoE layers)
        """
        if self.is_dense_layer(layer):
            # Dense layer uses TP
            return self.dense_layer.fwd(
                name=f"{name}_dense_L{layer}",
                num_batches=num_batches,
                pg_name=pg_name,
                npu_id=npu_id,
                ep_group=None  # Dense doesn't use EP
            )
        else:
            # MoE layer uses EP
            return self.moe_layer.fwd(
                name=f"{name}_moe_L{layer}",
                num_batches=num_batches,
                pg_name=None,  # MoE doesn't use TP all-reduce on experts
                npu_id=npu_id,
                ep_group=ep_group,
                layer=layer
            )
    
    def bckwd(self, name: str, npu_id: int, layer: int, num_batches: int,
              pg_name: str = None, ep_group: List[int] = None) -> Tuple[List[ChakraNode], List[ChakraNode]]:
        """Backward pass dispatching to correct layer type.
        
        Args:
            name: Name prefix for generated nodes
            npu_id: GPU ID
            layer: Global layer index (0 to num_layers-1)
            num_batches: Number of batches
            pg_name: TP process group name (for Dense layers)
            ep_group: EP group (for MoE layers)
        """
        if self.is_dense_layer(layer):
            # Dense layer uses TP
            return self.dense_layer.bckwd(
                name=f"{name}_dense_L{layer}",
                num_batches=num_batches,
                pg_name=pg_name,
                npu_id=npu_id,
                ep_group=None  # Dense doesn't use EP
            )
        else:
            # MoE layer uses EP
            return self.moe_layer.bckwd(
                name=f"{name}_moe_L{layer}",
                num_batches=num_batches,
                pg_name=None,  # MoE doesn't use TP all-reduce on experts
                npu_id=npu_id,
                ep_group=ep_group,
                layer=layer
            )

    # Getter methods for orchestrator compatibility
    def get_num_params(self) -> int:
        return self.num_params
    
    def get_num_layers(self) -> int:
        return self.num_layers

    def get_name(self) -> str:
        return self.name

    def get_hidden_size(self) -> int:
        return self.hidden_size

    def get_sequence_len(self) -> int:
        return self.sequence_len

    def get_vocab_size(self) -> int:
        return self.vocab_size

    def get_batch_size(self) -> int:
        return self.batch_size

    def get_bytes_per_val(self) -> int:
        return self.bytes_per_val

    def get_scale(self) -> float:
        return self.scale
    
    # Dense layer parallelism
    def get_dense_tp_size(self) -> int:
        return self.dense_tp_size
    
    # MoE layer parallelism
    def get_moe_ep_size(self) -> int:
        return self.moe_ep_size
    
    def get_moe_tp_size(self) -> int:
        return self.moe_tp_size
    
    # Legacy compatibility (orchestrator may check these)
    def get_tp_size(self) -> int:
        """Return Dense TP size for backward compatibility."""
        return self.dense_tp_size
    
    def get_ep_size(self) -> int:
        """Return MoE EP size for backward compatibility."""
        return self.moe_ep_size
    
    # MoE-specific getters
    def get_num_experts(self) -> int:
        return self.num_experts
    
    def get_num_experts_per_tok(self) -> int:
        return self.num_experts_per_tok
    
    def get_num_shared_experts(self) -> int:
        return self.num_shared_experts
    
    def get_moe_intermediate_size(self) -> int:
        return self.moe_intermediate_size
    
    def get_layer_type(self, layer: int) -> str:
        """Return layer type: 'dense' or 'moe'."""
        return self.layer_types[layer]
