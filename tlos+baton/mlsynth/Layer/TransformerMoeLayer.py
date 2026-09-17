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

from Layer.Layer import Layer
from utils import allreduce, alltoall, compute, send, receive, next_id
from chakra.schema.protobuf.et_def_pb2 import (
    Node as ChakraNode,
    AttributeProto as ChakraAttr,
)
from typing import List, Optional, Dict, Tuple
import copy
import hashlib
import numpy as np
import json
import math
import os
import importlib.util
import sys
from pathlib import Path


class TransformerMoeLayer(Layer):
    """An implementation of a Transformer Mixture of Experts Layer.
    
    Supports:
    - Qwen2-style MoE with routed experts + shared experts
    - GQA (Grouped Query Attention) for reduced KV projection
    - Configurable expert intermediate size (for SwiGLU FFN)
    - Top-k expert selection (num_experts_per_tok)
    """

    # Exact routing is rank-local.  Every EP group uses the same input model,
    # and translates those local ranks to its own global GPU IDs afterwards.
    _exact_baton_route_cache: Dict[Tuple, object] = {}
    
    def __init__(self, 
        num_layers: int,
        hidden_size: int,
        sequence_len: int,
        vocab_size: int,
        ep_size: int,
        tp_size: int,
        # MoE-specific parameters
        num_experts: int = 64,              # Total number of routed experts
        num_experts_per_tok: int = 8,       # Top-k experts selected per token
        num_shared_experts: int = 0,        # Number of shared experts (always active)
        moe_intermediate_size: int = None,  # Expert FFN hidden dim (None = 4*H)
        capacity_factor: float = 1.25,
        # EP communication type
        ep_comm_type: str = "alltoall",     # "alltoall" or "p2p"
        # Token distribution parameters
        token_distribution: str = "uniform",      # "uniform" or "file"
        token_distribution_file: str = None,      # Path to traffic_matrix.json
        token_distribution_alpha: float = 100.0,  # Dirichlet alpha for "uniform" (higher = less variance)
        routing_seed: int = 0,                    # Reproducible cross-run routing realization
        # EP routing parameters
        ep_routing: str = "direct",               # "direct" (default), "multi_hop", or "direct_piggyback"
        ep_routes_file: str = None,               # Path to pre-computed routes JSON (required if ep_routing!="direct")
        # FWD-combine in-network reduction (opt-in, requires ep_routing="direct_piggyback")
        # When True, FWD combine fuses forwarded expert outputs into the mid->root
        # direct send (transpose of dispatch piggyback, same f_pig savings). BWD
        # grad_dispatch is unaffected and stays plain multi-hop (router gradient
        # needs the individual expert outputs, so no reduction possible there).
        ep_fwd_combine_reduce: bool = False,
        # Exact token-level BATON trace mode.  This delegates routing to the
        # same generalized microbenchmark implementation and is intentionally
        # only enabled for the DeepSeek audit workload.
        baton_exact_token_coalescing: int = 8,
        baton_exact_link_costs_file: str = None,
        baton_exact_seed: int = 0xDEADBEEF,
        # BATON empirical EP model.  This replaces an EP all-to-all with a
        # compute wait sampled from a microbenchmark profile.  It is intended
        # for fast end-to-end sensitivity runs, not as a replacement for the
        # packet-level BATON microbenchmark itself.
        baton_wait_profile: str = None,
        baton_wait_stat: str = "sample",
        baton_wait_seed: int = 0,
        baton_wait_peak_tflops: float = 800.0,
        # Attention parameters
        num_kv_heads: int = None,           # For GQA (None = MHA, same as num_heads)
        num_attention_heads: int = None,    # Number of query heads
        attention_mode: str = "full",       # "full" (quadratic) or "linear" (projection-only proxy)
        # Legacy parameter (mapped to num_experts_per_tok)
        top_k: int = None,
        # Common parameters
        bytes_per_val: int = 2,
        scale: float = 1):
        
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.sequence_len = sequence_len
        self.vocab_size = vocab_size
        self.bytes_per_val = bytes_per_val
        self.ep_size = ep_size
        self.tp_size = tp_size
        self.scale = scale
        
        # MoE parameters
        self.num_experts = num_experts
        # Support legacy top_k parameter
        self.num_experts_per_tok = top_k if top_k is not None else num_experts_per_tok
        self.num_shared_experts = num_shared_experts
        # Default moe_intermediate_size to 4*hidden_size (standard FFN ratio)
        self.moe_intermediate_size = moe_intermediate_size if moe_intermediate_size is not None else 4 * hidden_size
        self.capacity_factor = capacity_factor
        
        # EP communication type: "alltoall" (collective) or "p2p" (point-to-point)
        self.ep_comm_type = ep_comm_type
        
        # Token distribution parameters
        self.token_distribution = token_distribution
        self.token_distribution_alpha = token_distribution_alpha
        self.routing_seed = int(routing_seed)
        self.external_matrix = None
        
        # Load external distribution file if specified
        if token_distribution == "file" and token_distribution_file:
            self._load_distribution_file(token_distribution_file)
        
        # EP routing mode
        # "direct"           -> one send(A, dst) per destination; backend resolves multi-hop
        # "multi_hop"        -> MLSynth unrolls multi-hop routes into per-hop sends (legacy, huge traces)
        # "direct_piggyback" -> direct mode + reuse direct destinations as forwarders for multi-hop
        self.ep_routing = ep_routing
        self.ep_routes = None  # Pre-computed routes from external file
        self.ep_adjacency = None  # neighbors[X] -> set of direct neighbors, built from ep_routes
        # Opt-in FWD combine reduction. Only meaningful with direct_piggyback; a
        # no-op otherwise. See _generate_ep_p2p_combine_reduce.
        self.ep_fwd_combine_reduce = bool(ep_fwd_combine_reduce)
        if self.ep_fwd_combine_reduce and self.ep_routing != "direct_piggyback":
            print(f"Warning: ep_fwd_combine_reduce=True but ep_routing='{self.ep_routing}'; ignored.")
            self.ep_fwd_combine_reduce = False

        self.baton_exact_token_coalescing = int(baton_exact_token_coalescing)
        self.baton_exact_link_costs_file = baton_exact_link_costs_file
        self.baton_exact_seed = int(baton_exact_seed)
        self._baton_exact_router = None
        self._baton_exact_link_costs = None

        self.baton_wait_profile = baton_wait_profile
        self.baton_wait_stat = baton_wait_stat
        self.baton_wait_seed = int(baton_wait_seed)
        self.baton_wait_peak_tflops = float(baton_wait_peak_tflops)
        self.baton_wait_samples = {}
        if self.ep_comm_type == "baton_wait":
            if not baton_wait_profile:
                raise ValueError("ep_comm_type='baton_wait' requires moe.baton_wait_profile")
            if baton_wait_stat not in ("sample", "median", "mean", "max"):
                raise ValueError("baton_wait_stat must be one of sample, median, mean, max")
            if self.baton_wait_peak_tflops <= 0:
                raise ValueError("baton_wait_peak_tflops must be positive")
            with open(baton_wait_profile, "r") as f:
                profile = json.load(f)
            collectives = profile.get("collectives", profile)
            for phase in ("dispatch", "combine"):
                entry = collectives.get(phase, {})
                samples = entry.get("samples_ns", entry if isinstance(entry, list) else [])
                samples = [int(x) for x in samples if int(x) > 0]
                if not samples:
                    raise ValueError(f"BATON wait profile has no positive {phase} samples: {baton_wait_profile}")
                self.baton_wait_samples[phase] = samples

        # Load routes if using a mode that needs them
        if ep_routing in ("multi_hop", "direct_piggyback", "exact_baton"):
            if ep_routes_file:
                self._load_ep_routes(ep_routes_file)
                if self.ep_routes is not None:
                    self.ep_adjacency = self._build_adjacency(self.ep_routes)
            else:
                print(f"Warning: ep_routing='{ep_routing}' but no ep_routes_file specified, falling back to direct")
                self.ep_routing = "direct"

        # Optional JSONL instrumentation for auditing a full Chakra BATON
        # trace against the token-precise microbenchmark.  It is intentionally
        # opt-in so normal workload synthesis remains quiet and unchanged.
        self.baton_route_debug_path = os.environ.get("TLOS_BATON_ROUTE_DEBUG_PATH")
        self._baton_route_debug_seen = set()

        # Attention parameters for GQA
        # Default num_attention_heads to hidden_size // 128 (common head_dim)
        self.num_attention_heads = num_attention_heads if num_attention_heads is not None else hidden_size // 128
        # Default num_kv_heads to num_attention_heads (MHA)
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else self.num_attention_heads
        # Head dimension
        self.head_dim = hidden_size // self.num_attention_heads if self.num_attention_heads > 0 else 128
        if attention_mode not in ("full", "linear"):
            raise ValueError("attention_mode must be 'full' or 'linear'")
        self.attention_mode = attention_mode

    def _baton_wait(self, phase: str, name: str,
                    parents: Optional[List[ChakraNode]] = None) -> ChakraNode:
        """Emit a peak-compute wait for one empirical BATON EP collective.

        Microbenchmark samples are maximum-rank walls, so every EP rank uses
        the same selected sample.  That preserves collective synchronization
        while allowing a deterministic per-(microbatch, layer, phase) draw.
        ``is_baton_wait`` lets the isolated ASTRA/preprocess overlay treat the
        node as an EP boundary for reconfiguration without injecting traffic.
        """
        samples = self.baton_wait_samples[phase]
        if self.baton_wait_stat == "median":
            wait_ns = int(round(float(np.median(samples))))
        elif self.baton_wait_stat == "mean":
            wait_ns = int(round(float(np.mean(samples))))
        elif self.baton_wait_stat == "max":
            wait_ns = max(samples)
        else:
            key = f"{self.baton_wait_seed}:{phase}:{name}".encode("utf-8")
            index = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % len(samples)
            wait_ns = samples[index]

        # 1 TFLOP/s executes 1,000 ops/ns.  tensor_size=1 forces this wait
        # into the compute-bound roofline regime, so ASTRA runs it at peak.
        flops = max(1, math.ceil(wait_ns * self.baton_wait_peak_tflops * 1000.0))
        node = compute(flops, 1, parents=parents, name=f"{name}_ep_a2a_wait_{phase}")
        node.attr.append(ChakraAttr(name="is_baton_wait", bool_val=True))
        node.attr.append(ChakraAttr(name="baton_wait_ns", int64_val=wait_ns))
        return node
    
    def _compute_attention_flops(self, num_batches: int) -> int:
        """Compute attention FLOPs with GQA support.
        
        Components:
        - Q projection: 2 * B * S * H * H
        - K projection: 2 * B * S * H * kv_dim (smaller with GQA)
        - V projection: 2 * B * S * H * kv_dim (smaller with GQA)
        - O projection: 2 * B * S * H * H
        - Q @ K^T: 2 * B * S * S * H (per head, summed)
        - attn @ V: 2 * B * S * S * H (per head, summed)
        """
        B = num_batches
        S = self.sequence_len
        H = self.hidden_size
        
        # KV dimension for GQA
        kv_dim = self.num_kv_heads * self.head_dim
        
        # Projection FLOPs: Q, K, V, O
        # Q: H -> H, K: H -> kv_dim, V: H -> kv_dim, O: H -> H
        proj_flops = 2 * B * S * (H * H + H * kv_dim + H * kv_dim + H * H)
        
        # GatedDeltaNet-style linear attention has no quadratic token-token
        # interaction.  We retain the Q/K/V/O projection work as a conservative
        # proxy, since MLSynth does not model the recurrent state update itself.
        if self.attention_mode == "linear":
            total_flops = int(self.scale * proj_flops)
            if self.tp_size > 1:
                total_flops = total_flops // self.tp_size
            return total_flops

        # Attention mechanism FLOPs: Q@K^T and attn@V
        # Each head does: 2*S*S*head_dim for Q@K^T and 2*S*S*head_dim for attn@V
        # Total: num_attention_heads * 2 * 2 * S * S * head_dim = 4 * S * S * H
        attn_flops = 4 * B * S * S * H
        
        total_flops = int(self.scale * (proj_flops + attn_flops))
        
        # In Tensor Parallelism, the work is split across GPUs
        if self.tp_size > 1:
            total_flops = total_flops // self.tp_size
            
        return total_flops
    
    def _compute_router_flops(self, num_batches: int) -> int:
        """Compute router/gating FLOPs.
        
        Router: linear projection from hidden_size to num_experts
        FLOPs = 2 * B * S * H * num_experts
        """
        B = num_batches
        S = self.sequence_len
        H = self.hidden_size
        
        return int(self.scale * 2 * B * S * H * self.num_experts)
    
    def _compute_expert_flops(self, num_batches: int, num_active_experts: int) -> int:
        """Compute expert FFN FLOPs for SwiGLU.
        
        SwiGLU FFN per expert:
        - Gate projection: 2 * tokens * H * intermediate
        - Up projection: 2 * tokens * H * intermediate  
        - Down projection: 2 * tokens * intermediate * H
        Total per expert: 6 * tokens * H * intermediate
        
        Args:
            num_batches: Number of microbatches
            num_active_experts: Number of experts to compute (routed or shared)
        """
        B = num_batches
        S = self.sequence_len
        H = self.hidden_size
        I = self.moe_intermediate_size
        
        # SwiGLU: 6 * tokens * H * intermediate per expert
        flops_per_expert = 6 * B * S * H * I
        
        return int(self.scale * num_active_experts * flops_per_expert)
    
    def _load_distribution_file(self, filepath: str) -> None:
        """Load external token distribution matrix from traffic_matrix.json.
        
        The file format is:
        {
            "traffic_matrices": {
                "all_steps": [[src_rank][dst_expert] = token_count, ...],
                ...
            }
        }
        
        Args:
            filepath: Path to traffic_matrix.json file
        """
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            # Try different bucket names in order of preference
            traffic_matrices = data["traffic_matrices"]
            bucket_names = ["all_iterations", "all_steps", "steps_1_100"]
            matrix = None
            used_bucket = None
            
            for bucket in bucket_names:
                if bucket in traffic_matrices:
                    matrix = np.array(traffic_matrices[bucket], dtype=np.float64)
                    used_bucket = bucket
                    break
            
            # Fall back to first available bucket if none of the preferred ones exist
            if matrix is None:
                first_bucket = next(iter(traffic_matrices.keys()))
                matrix = np.array(traffic_matrices[first_bucket], dtype=np.float64)
                used_bucket = first_bucket
            
            file_num_ranks = matrix.shape[0]
            file_num_experts = matrix.shape[1]
            
            # Handle size mismatches
            if file_num_experts != self.num_experts:
                print(f"Warning: Distribution file has {file_num_experts} experts, "
                      f"but model has {self.num_experts}. Will tile/truncate.")
                # Tile or truncate to match num_experts
                if file_num_experts < self.num_experts:
                    # Tile columns to match
                    repeats = (self.num_experts + file_num_experts - 1) // file_num_experts
                    matrix = np.tile(matrix, (1, repeats))[:, :self.num_experts]
                else:
                    # Truncate columns
                    matrix = matrix[:, :self.num_experts]
            
            self.external_matrix = matrix
            print(f"Loaded distribution from {filepath} (bucket: {used_bucket}): {file_num_ranks} ranks x {file_num_experts} experts")
            
        except Exception as e:
            print(f"Error loading distribution file {filepath}: {e}")
            print("Falling back to uniform distribution")
            self.token_distribution = "uniform"
            self.external_matrix = None
    
    def _load_ep_routes(self, filepath: str) -> None:
        """Load pre-computed EP routes from JSON file.
        
        The file format (generated by compute_ep_routes.py with --top-k):
        {
            "routes": {
                "0": {
                    "1": [
                        {"path": [0, 1], "hops": 1, "weight": 0.26},
                        {"path": [0, 2, 1], "hops": 2, "weight": 0.13},
                        ...
                    ],
                    ...
                },
                ...
            },
            "metadata": {"top_k": 8, "weight_formula": "1/hops, normalized per pair", ...}
        }
        
        Args:
            filepath: Path to routes JSON file
        """
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            # Convert string keys to int (JSON only supports string keys)
            self.ep_routes = {}
            for src_str, dst_dict in data["routes"].items():
                src = int(src_str)
                self.ep_routes[src] = {}
                for dst_str, routes_list in dst_dict.items():
                    dst = int(dst_str)
                    # Each routes_list is a list of {path, hops, weight}
                    self.ep_routes[src][dst] = routes_list
            
            meta = data.get("metadata", {})
            print(f"Loaded EP routes from {filepath}: {meta.get('node_count', '?')} nodes")
            print(f"  Direct: {meta.get('direct_routes', '?')}, Multi-hop: {meta.get('multi_hop_routes', '?')}")
            print(f"  Top-k: {meta.get('top_k', 1)}, Weight formula: {meta.get('weight_formula', 'N/A')}")
            
        except Exception as e:
            print(f"Error loading EP routes {filepath}: {e}")
            print("Falling back to direct routing")
            self.ep_routes = None
    
    def _get_ep_routes(self, src_local: int, dst_local: int) -> List[Dict]:
        """Get all routes from src to dst with their weights.
        
        Args:
            src_local: Source node index (0-based within EP group)
            dst_local: Destination node index (0-based within EP group)
            
        Returns:
            List of route dicts, each with "path" (List[int]) and "weight" (float)
            e.g., [{"path": [0, 1], "weight": 0.26}, {"path": [0, 2, 1], "weight": 0.13}, ...]
        """
        if self.ep_routes is None:
            # Direct route fallback
            return [{"path": [src_local, dst_local], "weight": 1.0}]
        
        routes = self.ep_routes.get(src_local, {}).get(dst_local, None)
        if routes is None:
            return [{"path": [src_local, dst_local], "weight": 1.0}]
        return routes

    @staticmethod
    def _build_adjacency(ep_routes: Dict[int, Dict[int, List[Dict]]]) -> Dict[int, set]:
        """Derive a 1-hop adjacency map from the loaded routes table.

        A pair (X, Y) is considered a direct neighbor iff its shortest recorded
        route has hops == 1 (i.e., the path is just [X, Y]). Used by the
        direct_piggyback mode to find eligible forwarders.
        """
        adj: Dict[int, set] = {}
        for src, dst_map in ep_routes.items():
            adj.setdefault(src, set())
            for dst, routes in dst_map.items():
                if routes and routes[0].get("hops") == 1:
                    adj.setdefault(src, set()).add(dst)
                    adj.setdefault(dst, set()).add(src)
        return adj

    @staticmethod
    def _f_pig_fraction(p_C: float, p_F: float, K: int) -> float:
        """Closed-form fraction of A->C bytes that ride for free on A->D sends.

        Given per-GPU expert-mass `p_C` for the multi-hop destination C,
        combined mass `p_F` across eligible forwarders F(A, C), and top-K
        routing depth K, returns
            f_pig = P(token hits C AND at least one D in F)
                    / P(token hits C)
                  = (1 - (1-p_C)^K - (1-p_F)^K + max(1-p_C-p_F, 0)^K)
                    / (1 - (1-p_C)^K)

        Clamped to [0, 1] for FP safety. Returns 0.0 if p_C or p_F is
        non-positive or if C is never hit (P_C = 0).
        """
        if p_C <= 0.0 or p_F <= 0.0:
            return 0.0
        q_C = (1.0 - p_C) ** K
        P_C = 1.0 - q_C
        if P_C <= 0.0:
            return 0.0
        q_F = (1.0 - p_F) ** K
        q_CF = max(1.0 - p_C - p_F, 0.0) ** K
        P_CandF = 1.0 - q_C - q_F + q_CF
        return max(0.0, min(1.0, P_CandF / P_C))

    def _load_exact_baton_router(self):
        """Load the microbenchmark router lazily, without duplicating it."""
        if self._baton_exact_router is not None:
            return self._baton_exact_router
        repo_root = Path(__file__).resolve().parents[3]
        router_path = repo_root / "oric/microbench/generalized_expander/gen_microbench_generalized.py"
        module_name = "tlos_exact_baton_micro_router"
        spec = importlib.util.spec_from_file_location(module_name, router_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load exact BATON router: {router_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        self._baton_exact_router = module
        if not self.baton_exact_link_costs_file:
            raise ValueError("ep_routing='exact_baton' requires baton_exact_link_costs_file")
        self._baton_exact_link_costs = module.load_link_costs(
            self.baton_exact_link_costs_file)
        return module

    @staticmethod
    def _full_id_generator():
        while True:
            yield next_id()

    @staticmethod
    def _translate_exact_nodes_to_global(
        nodes: List[ChakraNode], ep_group: List[int]
    ) -> None:
        """Map the microbenchmark's local EP ranks onto the E2E rank IDs."""
        for node in nodes:
            for attr in node.attr:
                if attr.name == "comm_src":
                    attr.int32_val = ep_group[attr.int32_val]
                elif attr.name == "comm_dst":
                    attr.int32_val = ep_group[attr.int32_val]

    def _compute_exact_baton_routing(
        self, ep_group: List[int], num_batches: int
    ):
        """Return the exact token tree used by the paired microbenchmark."""
        if self.ep_adjacency is None or self.external_matrix is None:
            raise ValueError("exact_baton requires file distribution and an EP routes file")
        coalescing = self.baton_exact_token_coalescing
        if coalescing <= 0:
            raise ValueError("baton_exact_token_coalescing must be positive")
        capacity_tokens = int(round(
            num_batches * self.sequence_len * self.capacity_factor))
        if capacity_tokens % coalescing:
            raise ValueError(
                f"exact BATON token count {capacity_tokens} is not divisible by "
                f"coalescing factor {coalescing}")

        cache_key = (
            len(ep_group),
            self.num_experts,
            self.num_experts_per_tok,
            self.hidden_size,
            self.bytes_per_val,
            capacity_tokens,
            coalescing,
            self.baton_exact_seed,
            str(self.baton_exact_link_costs_file),
        )
        cached_routing = self._exact_baton_route_cache.get(cache_key)
        if cached_routing is not None:
            return cached_routing

        router = self._load_exact_baton_router()
        routing_samples = capacity_tokens // coalescing
        link_offsets = router.load_link_load_offsets(
            self.baton_exact_link_costs_file, routing_samples)
        routing = router.compute_per_token_routing(
            ep_size=len(ep_group),
            num_experts=self.num_experts,
            top_k=self.num_experts_per_tok,
            tokens_per_rank=routing_samples,
            bytes_per_token=self.hidden_size * self.bytes_per_val * coalescing,
            adjacency=self.ep_adjacency,
            distribution="file",
            external_matrix=self.external_matrix,
            dirichlet_alpha=self.token_distribution_alpha,
            mid_policy="uniform",
            seed=self.baton_exact_seed,
            exp_dispatch_mode="piggyback_generalized",
            staged_path_policy="source_local_weighted_edge_balance_lookahead",
            max_hops=3,
            link_costs=self._baton_exact_link_costs,
            link_load_offsets=link_offsets,
            expert_placement_seed=None,
        )
        self._exact_baton_route_cache[cache_key] = routing
        return routing

    def _generate_exact_baton_dispatch(
        self, npu_id: int, ep_group: List[int], routing, parents, name_prefix: str
    ) -> tuple[List[ChakraNode], List[ChakraNode], List[ChakraNode]]:
        router = self._load_exact_baton_router()
        local_rank = sorted(ep_group).index(npu_id)
        starter = compute(1, 1, parents=parents, name=f"{name_prefix}_exact_baton_start")
        sends, recvs = router.emit_dispatch_generalized_tree(
            self._full_id_generator(), local_rank, len(ep_group), routing, starter, name_prefix)
        self._translate_exact_nodes_to_global(sends + recvs, sorted(ep_group))
        return [starter] + sends + recvs, sends, recvs

    def _generate_exact_baton_combine(
        self, npu_id: int, ep_group: List[int], routing, parents, name_prefix: str
    ) -> tuple[List[ChakraNode], List[ChakraNode], List[ChakraNode]]:
        router = self._load_exact_baton_router()
        local_rank = sorted(ep_group).index(npu_id)
        starter = compute(1, 1, parents=parents, name=f"{name_prefix}_exact_baton_start")
        sends, recvs = router.emit_combine_generalized(
            self._full_id_generator(), local_rank, len(ep_group), routing, starter, name_prefix)
        self._translate_exact_nodes_to_global(sends + recvs, sorted(ep_group))
        return [starter] + sends + recvs, sends, recvs

    def _compute_ep_routing(self, ep_group: List[int], ep_comm_size: int, layer_seed: int) -> Tuple[Dict[int, Dict[int, int]], List[np.ndarray]]:
        """Pre-compute routing for EP P2P communication.
        
        Uses a two-step algorithm:
        1. Token → Expert: Distribute tokens to experts using distribution (uniform/file)
        2. Expert → GPU: Coalesce tokens to GPUs based on fixed expert→GPU mapping
        
        For "file" mode: shuffles which distribution column maps to which expert per layer.
        Both modes use multinomial sampling for realistic random variance.
        
        Args:
            ep_group: List of GPU IDs in the EP group
            ep_comm_size: Total communication size (bytes) - the total data each GPU dispatches
            layer_seed: Seed for reproducible random routing per layer

        Returns:
            (routing, per_source_probs) where
              routing[src_gpu][dst_gpu] -> bytes to send from src to dst
              per_source_probs[src_idx] -> np.ndarray of expert probabilities
                  actually used to sample that source's multinomial (shape
                  `num_experts`). The piggyback pass consumes these directly
                  so its f_pig computation is consistent with the sampled
                  byte counts even in Dirichlet mode.
        """
        rng = np.random.default_rng(layer_seed)
        routing: Dict[int, Dict[int, int]] = {}
        per_source_probs: List[np.ndarray] = []

        sorted_ep_group = sorted(ep_group)
        num_gpus = len(ep_group)
        experts_per_gpu = self.num_experts // num_gpus

        total_tokens = max(1, int(ep_comm_size / self.bytes_per_val))

        # For file mode: create shuffle permutation for distribution columns
        # This determines which distribution pattern each expert uses this layer
        dist_permutation = None
        if self.token_distribution == "file" and self.external_matrix is not None:
            dist_permutation = rng.permutation(self.num_experts)

        for src_idx, src_gpu in enumerate(sorted_ep_group):
            if self.token_distribution == "file" and self.external_matrix is not None:
                # File mode: use external distribution with shuffle
                # Handle case where external matrix has fewer rows than ep_size
                matrix_src_idx = src_idx % self.external_matrix.shape[0]
                original_ratios = self.external_matrix[matrix_src_idx].copy()
                shuffled_ratios = original_ratios[dist_permutation]
                probs = shuffled_ratios / shuffled_ratios.sum()
            else:
                # Uniform mode: Dirichlet with configurable alpha (high alpha = near-uniform).
                probs = rng.dirichlet([self.token_distribution_alpha] * self.num_experts)

            per_source_probs.append(probs)

            expert_tokens = rng.multinomial(total_tokens, probs)

            # Coalesce experts → GPUs (FIXED mapping: experts 0..experts_per_gpu-1 → GPU 0, etc.)
            gpu_tokens = []
            for dst_gpu_idx in range(num_gpus):
                start_expert = dst_gpu_idx * experts_per_gpu
                end_expert = start_expert + experts_per_gpu
                gpu_tokens.append(int(np.sum(expert_tokens[start_expert:end_expert])))

            sizes = [tokens * self.bytes_per_val for tokens in gpu_tokens]

            # Add rounding remainder to first bucket so the per-source total is exact.
            remainder = ep_comm_size - sum(sizes)
            if remainder > 0 and sizes:
                sizes[0] += remainder

            routing[src_gpu] = {
                dst_gpu: sizes[i]
                for i, dst_gpu in enumerate(sorted_ep_group)
            }

        return routing, per_source_probs

    def _compute_ep_routing_direct_piggyback(
        self, ep_group: List[int], ep_comm_size: int, layer_seed: int,
        debug_name: str = "", debug_phase: str = "",
    ) -> Tuple[
        Dict[int, Dict[int, int]],
        Dict[int, Dict[int, int]],
        Dict[int, Dict[Tuple[int, int], int]],
    ]:
        """Compute direct-mode routing + (asymmetric) multi-hop decomposition.

        For DISPATCH-direction phases (FWD dispatch, BWD grad_combine) we
        decompose every multi-hop pair (A, C) into eligible forwarders D
        (A-D direct AND D-C direct in the expander). `f_pig` is the
        fraction of those bytes that get a free ride on the existing A->D
        direct send (tokens that naturally land on both D and C as part of
        top-K routing); the `(1 - f_pig)` residual costs extra A->D bytes
        (tokens that only land on C and must be explicitly carried to D
        first). The formulas:

            p_X        = sum(probs[e] for e in experts_on(X))
            P_C        = 1 - (1 - p_C) ** K
            P_{C and F}= 1 - (1-p_C)^K - (1-p_F)^K + (1 - p_C - p_F) ** K
            f_pig      = P_{C and F} / P_C

        Bytes moved onto forwarders are split across F(A, C) proportional to
        p_D / p_F (mass-weighted). After this step `source_sends[A][C]` is
        zero for every multi-hop pair.

        For COMBINE-direction phases (FWD combine, BWD grad_dispatch) the
        same decomposition does not pay: the many-to-one flow inherently
        needs a 3-leg structure (C->D relay + D->A-fwd relay + D->A direct)
        which does not save wire bytes and lets residual augmentation
        double-count D->A bytes. We therefore return the UNAUGMENTED
        source_sends too, so those phases can fall back to plain
        `_generate_ep_p2p` and let the simulator do the 2-hop routing.

        Requires `self.ep_adjacency` (populated from `ep_routes_file` at init).
        If adjacency is missing, the augmented and original routings are
        identical and `piggyback_forwards` is empty.

        Args:
            ep_group: List of GPU IDs in the EP group.
            ep_comm_size: Total dispatch bytes per rank (same as direct mode).
            layer_seed: Seed for the per-layer RNG.

        Returns:
            source_sends_augmented[src_gpu][dst_gpu] -> bytes  (multi-hop decomposed; A->D includes residual)
            source_sends_original[src_gpu][dst_gpu]  -> bytes  (pre-decomposition; still has A->C multi-hop entries)
            piggyback_forwards[mid_gpu][(src_gpu, final_dst_gpu)] -> bytes
        """
        # Run the sampler first; per-source probs come back so that the
        # f_pig computation is consistent with the exact bytes the sampler
        # produced (matters in Dirichlet mode, where re-seeding would draw
        # different probs per source).
        source_sends, per_source_probs = self._compute_ep_routing(
            ep_group, ep_comm_size, layer_seed)

        # Keep a pristine copy of the pre-decomposition routing for
        # combine-direction phases (they skip piggyback).
        source_sends_original = copy.deepcopy(source_sends)

        piggyback_forwards: Dict[int, Dict[Tuple[int, int], int]] = {}
        if self.ep_adjacency is None:
            return source_sends, source_sends_original, piggyback_forwards

        sorted_ep_group = sorted(ep_group)
        num_gpus = len(sorted_ep_group)
        experts_per_gpu = self.num_experts // num_gpus
        K = self.num_experts_per_tok

        # Fixed expert -> local-GPU-index mapping: experts 0..experts_per_gpu-1
        # live on local 0; the next block on local 1; etc. Matches the
        # aggregation inside `_compute_ep_routing`.
        expert_to_local_gpu = np.repeat(np.arange(num_gpus), experts_per_gpu)

        for src_idx, src_gpu in enumerate(sorted_ep_group):
            probs = per_source_probs[src_idx]
            # Aggregate expert probs to per-GPU mass in LOCAL index space
            # (matches adjacency map keys). Shape (num_gpus,).
            p = np.bincount(expert_to_local_gpu, weights=probs, minlength=num_gpus)

            neighbors_A = self.ep_adjacency.get(src_idx, set())

            for C_local in range(num_gpus):
                if C_local == src_idx or C_local in neighbors_A:
                    # Self, or direct pair — nothing to piggyback.
                    continue
                neighbors_C = self.ep_adjacency.get(C_local, set())
                F = neighbors_A & neighbors_C
                if not F:
                    # No eligible forwarder; leave the A->C send in place
                    # (simulator will resolve multi-hop for this pair).
                    continue

                C_gpu = sorted_ep_group[C_local]
                S_AC = source_sends[src_gpu].get(C_gpu, 0)
                if S_AC <= 0:
                    continue

                p_C = float(p[C_local])
                p_F = float(sum(p[D] for D in F))
                f_pig = self._f_pig_fraction(p_C, p_F, K)
                if f_pig <= 0.0 and p_C <= 0.0:
                    # Degenerate (e.g., zero mass on C): nothing to redistribute.
                    continue

                self._redistribute_multi_hop_pair(
                    src_gpu=src_gpu,
                    C_gpu=C_gpu,
                    S_AC=S_AC,
                    f_pig=f_pig,
                    forwarders_local=F,
                    sorted_ep_group=sorted_ep_group,
                    p=p,
                    p_F=p_F,
                    source_sends=source_sends,
                    piggyback_forwards=piggyback_forwards,
                )

        self._write_baton_route_debug(
            name=debug_name,
            phase=debug_phase,
            ep_group=ep_group,
            layer_seed=layer_seed,
            ep_comm_size=ep_comm_size,
            source_sends_original=source_sends_original,
            source_sends_augmented=source_sends,
            piggyback_forwards=piggyback_forwards,
        )
        return source_sends, source_sends_original, piggyback_forwards

    def _write_baton_route_debug(
        self,
        *,
        name: str,
        phase: str,
        ep_group: List[int],
        layer_seed: int,
        ep_comm_size: int,
        source_sends_original: Dict[int, Dict[int, int]],
        source_sends_augmented: Dict[int, Dict[int, int]],
        piggyback_forwards: Dict[int, Dict[Tuple[int, int], int]],
    ) -> None:
        """Append one physical-edge accounting record for a BATON collective.

        The record exposes exactly the quantities that distinguish the
        aggregate MLSynth mapping from the microbenchmark: direct wire bytes,
        relay wire bytes, residual first-hop bytes, and load spread over all
        directed expander edges.
        """
        if not self.baton_route_debug_path:
            return
        key = (phase, name, tuple(ep_group))
        if key in self._baton_route_debug_seen:
            return
        self._baton_route_debug_seen.add(key)

        sorted_group = sorted(ep_group)
        global_to_local = {gpu: index for index, gpu in enumerate(sorted_group)}
        adjacency = self.ep_adjacency or {}
        edge_bytes = {
            (src, dst): 0
            for src, neighbors in adjacency.items()
            for dst in neighbors
        }
        original_remote_bytes = 0
        original_direct_bytes = 0
        original_multihop_bytes = 0
        augmented_first_hop_bytes = 0
        unresolved_first_hop_bytes = 0

        for src_gpu, destinations in source_sends_original.items():
            src_local = global_to_local[src_gpu]
            neighbors = adjacency.get(src_local, set())
            for dst_gpu, size in destinations.items():
                if src_gpu == dst_gpu or size <= 0:
                    continue
                dst_local = global_to_local[dst_gpu]
                original_remote_bytes += size
                if dst_local in neighbors:
                    original_direct_bytes += size
                else:
                    original_multihop_bytes += size

        for src_gpu, destinations in source_sends_augmented.items():
            src_local = global_to_local[src_gpu]
            neighbors = adjacency.get(src_local, set())
            for dst_gpu, size in destinations.items():
                if src_gpu == dst_gpu or size <= 0:
                    continue
                dst_local = global_to_local[dst_gpu]
                augmented_first_hop_bytes += size
                if dst_local not in neighbors:
                    unresolved_first_hop_bytes += size
                edge_bytes[(src_local, dst_local)] = edge_bytes.get((src_local, dst_local), 0) + size

        relay_bytes = 0
        for mid_gpu, flows in piggyback_forwards.items():
            mid_local = global_to_local[mid_gpu]
            for (_, final_dst_gpu), size in flows.items():
                if size <= 0:
                    continue
                final_dst_local = global_to_local[final_dst_gpu]
                relay_bytes += size
                edge_bytes[(mid_local, final_dst_local)] = (
                    edge_bytes.get((mid_local, final_dst_local), 0) + size
                )

        residual_first_hop_bytes = max(0, augmented_first_hop_bytes - original_direct_bytes)
        values = list(edge_bytes.values())
        mean_edge_bytes = (sum(values) / len(values)) if values else 0.0
        max_edge_bytes = max(values) if values else 0
        free_ride_fraction = (
            (relay_bytes - residual_first_hop_bytes) / relay_bytes
            if relay_bytes else 0.0
        )
        hot_edges = sorted(edge_bytes.items(), key=lambda item: item[1], reverse=True)[:8]
        record = {
            "name": name,
            "phase": phase,
            "ep_group": sorted_group,
            "layer_seed": layer_seed,
            "ep_comm_size_per_rank": ep_comm_size,
            "original_remote_bytes": original_remote_bytes,
            "original_direct_bytes": original_direct_bytes,
            "original_multihop_bytes": original_multihop_bytes,
            "augmented_first_hop_bytes": augmented_first_hop_bytes,
            "relay_bytes": relay_bytes,
            "physical_wire_bytes": augmented_first_hop_bytes + relay_bytes,
            "residual_first_hop_bytes": residual_first_hop_bytes,
            "effective_free_ride_fraction": free_ride_fraction,
            "unresolved_first_hop_bytes": unresolved_first_hop_bytes,
            "edge_count": len(values),
            "mean_edge_bytes": mean_edge_bytes,
            "max_edge_bytes": max_edge_bytes,
            "max_over_mean_edge_load": (max_edge_bytes / mean_edge_bytes) if mean_edge_bytes else 0.0,
            "hot_edges": [
                {"edge": f"{src}->{dst}", "bytes": size}
                for ((src, dst), size) in hot_edges
            ],
        }
        os.makedirs(os.path.dirname(self.baton_route_debug_path), exist_ok=True)
        with open(self.baton_route_debug_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        if len(self._baton_route_debug_seen) <= 8:
            print(
                "[BATON_ROUTE_DEBUG] "
                f"{phase} {name}: wire={record['physical_wire_bytes']} "
                f"free_ride={record['effective_free_ride_fraction']:.3f} "
                f"max/mean={record['max_over_mean_edge_load']:.3f}"
            )

    @staticmethod
    def _redistribute_multi_hop_pair(
        src_gpu: int,
        C_gpu: int,
        S_AC: int,
        f_pig: float,
        forwarders_local: set,
        sorted_ep_group: List[int],
        p: np.ndarray,
        p_F: float,
        source_sends: Dict[int, Dict[int, int]],
        piggyback_forwards: Dict[int, Dict[Tuple[int, int], int]],
    ) -> None:
        """Re-route all S_AC multi-hop bytes for (A=src_gpu, C=C_gpu) through
        eligible forwarders F.

        - Split S_AC across F proportional to per-forwarder mass (p[D] / p_F).
        - Absorb integer-rounding remainder into the largest forwarder share
          so `source_sends[A][C]` ends up deleted (no sub-KB multi-hop send
          that would crash the simulator during packet spraying with
          chunk_size=0).
        - For each forwarder D:
            * Emit a piggyback forward D->C of size D_share (the f_pig
              portion rides for free on A's existing A->D direct send).
            * Bill the `(1 - f_pig)` residual as EXTRA bytes on source_sends[A][D]
              (those are tokens that only land on C, so A has to push them
              to D explicitly before D forwards them on).

        Mutates `source_sends` and `piggyback_forwards` in place.
        """
        S_extra_AD = int(S_AC * (1.0 - f_pig))

        shares: List[Tuple[int, int]] = []
        if p_F > 0.0:
            for D_local in forwarders_local:
                shares.append((D_local, int(S_AC * (float(p[D_local]) / p_F))))

        # Absorb rounding remainder into the largest share. Always delete the
        # A->C entry so no residual multi-hop send leaks into the trace.
        allocated = sum(s for _, s in shares)
        remainder = S_AC - allocated
        if C_gpu in source_sends[src_gpu]:
            del source_sends[src_gpu][C_gpu]
        if remainder != 0 and shares:
            shares.sort(key=lambda s: s[1], reverse=True)
            biggest_D, biggest_share = shares[0]
            shares[0] = (biggest_D, biggest_share + remainder)

        for D_local, D_share in shares:
            if D_share <= 0:
                continue
            D_gpu = sorted_ep_group[D_local]
            per_mid = piggyback_forwards.setdefault(D_gpu, {})
            key = (src_gpu, C_gpu)
            per_mid[key] = per_mid.get(key, 0) + D_share

            # Extra A->D bytes for the residual fraction of D's share.
            if S_extra_AD > 0 and S_AC > 0:
                extra_for_D = int(S_extra_AD * D_share / S_AC)
                if extra_for_D > 0:
                    source_sends[src_gpu][D_gpu] = (
                        source_sends[src_gpu].get(D_gpu, 0) + extra_for_D
                    )
    
    def _generate_ep_p2p(self, npu_id: int, ep_group: List[int], 
                          send_parents: Optional[List[ChakraNode]], 
                          recv_parents: Optional[List[ChakraNode]],
                          name_prefix: str,
                          routing: Dict[int, Dict[int, int]],
                          invert: bool = False) -> tuple[List[ChakraNode], List[ChakraNode], List[ChakraNode]]:
        """Generate P2P sends and receives for EP communication.
        
        Supports both direct routing and expander-based multi-hop routing.
        For expander topology, routes through intermediate GPUs when not directly connected.
        
        Args:
            npu_id: Current GPU ID
            ep_group: List of GPU IDs in the EP group
            send_parents: Parent nodes for send operations
            recv_parents: Parent nodes for receive operations
            name_prefix: Prefix for node names
            routing: Pre-computed routing from _compute_ep_routing
                     routing[src][dst] = bytes from src to dst
            invert: If True, invert the routing (for combine phase)
            
        Returns:
            Tuple of (all_nodes, send_nodes, recv_nodes)
        """
        all_nodes = []
        send_nodes = []
        recv_nodes = []
        
        sorted_ep_group = sorted(ep_group)
        gpu_to_local = {gpu: idx for idx, gpu in enumerate(sorted_ep_group)}
        local_to_gpu = {idx: gpu for idx, gpu in enumerate(sorted_ep_group)}
        npu_local = gpu_to_local[npu_id]
        
        # Check if using multi-hop routing
        use_multi_hop = (self.ep_routing == "multi_hop" and self.ep_routes is not None)
        
        if use_multi_hop:
            return self._generate_ep_p2p_multi_hop(
                npu_id, ep_group, send_parents, recv_parents, 
                name_prefix, routing, invert,
                gpu_to_local, local_to_gpu, npu_local)
        
        # Direct routing (original implementation)
        if invert:
            # Combine phase: invert the routing
            for dst_gpu in sorted_ep_group:
                if dst_gpu != npu_id:
                    size = routing.get(dst_gpu, {}).get(npu_id, 0)
                    if size > 0:
                        snd = send(npu_id, dst_gpu, size, 
                                  name=f"{name_prefix}_send_to_{dst_gpu}",
                                  parents=send_parents,
                                  is_ep_comm=True)
                        send_nodes.append(snd)
                        all_nodes.append(snd)
            
            for src_gpu in sorted_ep_group:
                if src_gpu != npu_id:
                    size = routing.get(npu_id, {}).get(src_gpu, 0)
                    if size > 0:
                        rcv = receive(src_gpu, npu_id, size,
                                     name=f"{name_prefix}_recv_from_{src_gpu}",
                                     parents=recv_parents,
                                     is_ep_comm=True)
                        recv_nodes.append(rcv)
                        all_nodes.append(rcv)
        else:
            # Dispatch phase: normal routing
            for dst_gpu in sorted_ep_group:
                if dst_gpu != npu_id:
                    size = routing.get(npu_id, {}).get(dst_gpu, 0)
                    if size > 0:
                        snd = send(npu_id, dst_gpu, size, 
                                  name=f"{name_prefix}_send_to_{dst_gpu}",
                                  parents=send_parents,
                                  is_ep_comm=True)
                        send_nodes.append(snd)
                        all_nodes.append(snd)
            
            for src_gpu in sorted_ep_group:
                if src_gpu != npu_id:
                    size = routing.get(src_gpu, {}).get(npu_id, 0)
                    if size > 0:
                        rcv = receive(src_gpu, npu_id, size,
                                     name=f"{name_prefix}_recv_from_{src_gpu}",
                                     parents=recv_parents,
                                     is_ep_comm=True)
                        recv_nodes.append(rcv)
                        all_nodes.append(rcv)
        
        return all_nodes, send_nodes, recv_nodes
    
    def _generate_ep_p2p_multi_hop(self, npu_id: int, ep_group: List[int],
                                    send_parents: Optional[List[ChakraNode]],
                                    recv_parents: Optional[List[ChakraNode]],
                                    name_prefix: str,
                                    routing: Dict[int, Dict[int, int]],
                                    invert: bool,
                                    gpu_to_local: Dict[int, int],
                                    local_to_gpu: Dict[int, int],
                                    npu_local: int) -> tuple[List[ChakraNode], List[ChakraNode], List[ChakraNode]]:
        """Generate P2P nodes with multi-hop routing (e.g., expander topology).
        
        For each data flow (src → dst), splits the traffic across multiple
        weighted routes. Each route gets a portion of the data based on its weight.
        
        Dependency structure for A→B with routes [A→C→B (50%), A→D→B (50%)]:
        - send_parents → A sends to C (50%)
        - send_parents → A sends to D (50%)
        - C recv from A → C sends to B
        - D recv from A → D sends to B
        - B recv from C ─┬→ (returned in recv_nodes for next node to depend on)
        - B recv from D ─┘
        
        This GPU may participate in a flow as:
        - Source: send to first hop (depends on send_parents)
        - Destination: receive from last hop (returned in recv_nodes)
        - Intermediate: receive from prev hop → send to next hop (forwarding chain)
        """
        all_nodes = []
        send_nodes = []  # Sends originating from this GPU (not forwards)
        recv_nodes = []  # Recvs destined for this GPU (not forwards) - for next node dependency
        
        sorted_ep_group = sorted(ep_group)
        
        # Process all data flows
        for src_gpu in sorted_ep_group:
            for dst_gpu in sorted_ep_group:
                if src_gpu == dst_gpu:
                    continue
                
                # Get total size for this flow (considering invert for combine phase)
                if invert:
                    # Combine: src sends back to dst what dst originally sent
                    total_size = routing.get(dst_gpu, {}).get(src_gpu, 0)
                else:
                    # Dispatch: src sends to dst
                    total_size = routing.get(src_gpu, {}).get(dst_gpu, 0)
                
                if total_size <= 0:
                    continue
                
                src_local = gpu_to_local[src_gpu]
                dst_local = gpu_to_local[dst_gpu]
                
                # Get all pre-computed routes with their weights
                routes = self._get_ep_routes(src_local, dst_local)
                
                # Process each route, splitting traffic by weight
                for route_idx, route_info in enumerate(routes):
                    route = route_info["path"]
                    weight = route_info["weight"]
                    
                    # Split size by weight
                    route_size = int(total_size * weight)
                    if route_size <= 0:
                        continue
                    
                    # Find this GPU's position in the route
                    try:
                        my_pos = route.index(npu_local)
                    except ValueError:
                        # This GPU is not in this route
                        continue
                    
                    is_source = (my_pos == 0)
                    is_dest = (my_pos == len(route) - 1)
                    is_intermediate = not is_source and not is_dest
                    
                    # Route suffix for naming (to distinguish multiple routes)
                    route_suffix = f"_r{route_idx}" if len(routes) > 1 else ""
                    
                    if is_source:
                        # Send to first hop (next in route)
                        next_local = route[1]
                        next_gpu = local_to_gpu[next_local]
                        
                        hop_suffix = "" if len(route) == 2 else f"_via_{next_gpu}"
                        snd = send(npu_id, next_gpu, route_size,
                                  name=f"{name_prefix}_send_to_{dst_gpu}{hop_suffix}{route_suffix}",
                                  parents=send_parents,
                                  is_ep_comm=True)
                        send_nodes.append(snd)
                        all_nodes.append(snd)
                        
                    elif is_dest:
                        # Receive from last hop (prev in route)
                        prev_local = route[-2]
                        prev_gpu = local_to_gpu[prev_local]
                        
                        hop_suffix = "" if len(route) == 2 else f"_via_{prev_gpu}"
                        rcv = receive(prev_gpu, npu_id, route_size,
                                     name=f"{name_prefix}_recv_from_{src_gpu}{hop_suffix}{route_suffix}",
                                     parents=recv_parents,
                                     is_ep_comm=True)
                        recv_nodes.append(rcv)
                        all_nodes.append(rcv)
                        
                    elif is_intermediate:
                        # Forwarding: receive from prev hop, send to next hop
                        prev_local = route[my_pos - 1]
                        next_local = route[my_pos + 1]
                        prev_gpu = local_to_gpu[prev_local]
                        next_gpu = local_to_gpu[next_local]
                        
                        # Receive from previous hop
                        fwd_rcv = receive(prev_gpu, npu_id, route_size,
                                         name=f"{name_prefix}_fwd_recv_{src_gpu}_to_{dst_gpu}{route_suffix}",
                                         parents=recv_parents,
                                         is_ep_comm=True)
                        all_nodes.append(fwd_rcv)
                        
                        # Send to next hop (depends on receiving first - the key dependency!)
                        fwd_snd = send(npu_id, next_gpu, route_size,
                                      name=f"{name_prefix}_fwd_send_{src_gpu}_to_{dst_gpu}{route_suffix}",
                                      parents=[fwd_rcv],
                                      is_ep_comm=True)
                        all_nodes.append(fwd_snd)
        
        return all_nodes, send_nodes, recv_nodes

    def _generate_ep_p2p_direct_piggyback(
        self,
        npu_id: int,
        ep_group: List[int],
        send_parents: Optional[List[ChakraNode]],
        recv_parents: Optional[List[ChakraNode]],
        name_prefix: str,
        source_sends: Dict[int, Dict[int, int]],
        piggyback_forwards: Dict[int, Dict[Tuple[int, int], int]],
        invert: bool = False,
    ) -> tuple[List[ChakraNode], List[ChakraNode], List[ChakraNode]]:
        """Generate P2P nodes for the direct_piggyback mode.

        Works like the direct branch of `_generate_ep_p2p` (one send per
        destination, backend resolves multi-hop), plus an extra pass that
        emits `send(mid, final_dst)` forwarding nodes for every piggyback
        flow. Each forwarding send depends on the matching recv generated
        during the direct pass (in dispatch) or on a freshly generated
        intermediate recv (in combine, where the forwarder must pull bytes
        from the final destination first).

        Dependency structure under invert=False (dispatch):
          A: send(A, D, source_sends[A][D])            deps: send_parents
          D: recv(A, D, source_sends[A][D])            deps: recv_parents     (cached)
          D: send(D, C, piggyback_forwards[D][(A,C)])  deps: [above recv]
          C: recv(D, C, piggyback_forwards[D][(A,C)])  deps: recv_parents

        Dependency structure under invert=True (combine):
          D: send(D, A, source_sends[A][D])             deps: send_parents
          A: recv(D, A, source_sends[A][D])             deps: recv_parents
          C: send(C, D, piggyback_forwards[D][(A,C)])   deps: send_parents
          D: recv(C, D, piggyback_forwards[D][(A,C)])   deps: recv_parents
          D: send(D, A, piggyback_forwards[D][(A,C)])   deps: [above recv]
          A: recv(D, A, piggyback_forwards[D][(A,C)])   deps: recv_parents
        """
        all_nodes: List[ChakraNode] = []
        send_nodes: List[ChakraNode] = []
        recv_nodes: List[ChakraNode] = []

        sorted_ep_group = sorted(ep_group)

        # Cache direct-pass recvs keyed by (src, dst). Used by dispatch piggyback
        # forwarding to attach `parents=[recv]` so forward sends wait for data.
        direct_recv_cache: Dict[Tuple[int, int], ChakraNode] = {}

        # Every send/recv emitted below is a 1-hop neighbor pair by construction
        # (piggyback decomposes A->C multi-hop into A->D + D->C where D is in
        # neighbors_A intersect neighbors_C). We tag them ep_direct_route=True
        # so the simulator bypasses the per-layer permutation + multi-route
        # packet-spraying and takes the hops==1 entry straight from the routes
        # file -- otherwise the permutation turns these "neighbor" sends into
        # random non-neighbor pairs and routes them 2-hop, defeating the
        # decomposition.

        # --- Step A: direct sends and recvs (same shape as direct mode) ---
        if not invert:
            # Dispatch: src actively sends to dst.
            for src_gpu in sorted_ep_group:
                for dst_gpu, size in source_sends.get(src_gpu, {}).items():
                    if size <= 0 or src_gpu == dst_gpu:
                        continue
                    if src_gpu == npu_id:
                        snd = send(npu_id, dst_gpu, size,
                                   name=f"{name_prefix}_send_to_{dst_gpu}",
                                   parents=send_parents,
                                   is_ep_comm=True,
                                   ep_direct_route=True)
                        send_nodes.append(snd)
                        all_nodes.append(snd)
                    if dst_gpu == npu_id:
                        rcv = receive(src_gpu, npu_id, size,
                                      name=f"{name_prefix}_recv_from_{src_gpu}",
                                      parents=recv_parents,
                                      is_ep_comm=True,
                                      ep_direct_route=True)
                        recv_nodes.append(rcv)
                        all_nodes.append(rcv)
                        direct_recv_cache[(src_gpu, npu_id)] = rcv
        else:
            # Combine: bytes that went src -> dst in dispatch now go dst -> src.
            for src_gpu in sorted_ep_group:
                for dst_gpu, size in source_sends.get(src_gpu, {}).items():
                    if size <= 0 or src_gpu == dst_gpu:
                        continue
                    if dst_gpu == npu_id:
                        snd = send(npu_id, src_gpu, size,
                                   name=f"{name_prefix}_send_to_{src_gpu}",
                                   parents=send_parents,
                                   is_ep_comm=True,
                                   ep_direct_route=True)
                        send_nodes.append(snd)
                        all_nodes.append(snd)
                    if src_gpu == npu_id:
                        rcv = receive(dst_gpu, npu_id, size,
                                      name=f"{name_prefix}_recv_from_{dst_gpu}",
                                      parents=recv_parents,
                                      is_ep_comm=True,
                                      ep_direct_route=True)
                        recv_nodes.append(rcv)
                        all_nodes.append(rcv)

        # --- Step B: piggyback forwarding nodes ---
        for mid_gpu, flows in piggyback_forwards.items():
            for (a_gpu, c_gpu), size in flows.items():
                if size <= 0:
                    continue
                if not invert:
                    # Dispatch piggyback: A -> mid -> C.
                    if mid_gpu == npu_id:
                        # Forwarder: a relay packet can leave as soon as its
                        # matching A->mid packet arrives.  Do not wait for the
                        # relay's unrelated direct sends: that artificial
                        # barrier over-serializes the packet graph and is not
                        # present in the token-precise microbenchmark emitter.
                        deps = []
                        dep_recv = direct_recv_cache.get((a_gpu, npu_id))
                        if dep_recv is not None:
                            deps.append(dep_recv)
                        parents = deps if deps else send_parents
                        fwd_snd = send(npu_id, c_gpu, size,
                                       name=f"{name_prefix}_piggyback_send_{a_gpu}_to_{c_gpu}",
                                       parents=parents,
                                       is_ep_comm=True,
                                       ep_direct_route=True)
                        all_nodes.append(fwd_snd)
                    if c_gpu == npu_id:
                        rcv = receive(mid_gpu, npu_id, size,
                                      name=f"{name_prefix}_piggyback_recv_from_{a_gpu}_via_{mid_gpu}",
                                      parents=recv_parents,
                                      is_ep_comm=True,
                                      ep_direct_route=True)
                        recv_nodes.append(rcv)
                        all_nodes.append(rcv)
                else:
                    # Combine piggyback: reverse of dispatch, C -> mid -> A.
                    if c_gpu == npu_id:
                        snd = send(npu_id, mid_gpu, size,
                                   name=f"{name_prefix}_piggyback_send_{c_gpu}_to_{a_gpu}_via_{mid_gpu}",
                                   parents=send_parents,
                                   is_ep_comm=True,
                                   ep_direct_route=True)
                        send_nodes.append(snd)
                        all_nodes.append(snd)
                    if mid_gpu == npu_id:
                        fwd_rcv = receive(c_gpu, npu_id, size,
                                          name=f"{name_prefix}_piggyback_fwd_recv_{c_gpu}_to_{a_gpu}",
                                          parents=recv_parents,
                                          is_ep_comm=True,
                                          ep_direct_route=True)
                        all_nodes.append(fwd_rcv)
                        fwd_snd = send(npu_id, a_gpu, size,
                                       name=f"{name_prefix}_piggyback_fwd_send_{c_gpu}_to_{a_gpu}",
                                       parents=[fwd_rcv],
                                       is_ep_comm=True,
                                       ep_direct_route=True)
                        all_nodes.append(fwd_snd)
                    if a_gpu == npu_id:
                        rcv = receive(mid_gpu, npu_id, size,
                                      name=f"{name_prefix}_piggyback_recv_combined_{c_gpu}_via_{mid_gpu}",
                                      parents=recv_parents,
                                      is_ep_comm=True,
                                      ep_direct_route=True)
                        recv_nodes.append(rcv)
                        all_nodes.append(rcv)

        return all_nodes, send_nodes, recv_nodes

    def _generate_ep_p2p_combine_reduce(
        self,
        npu_id: int,
        ep_group: List[int],
        send_parents: Optional[List[ChakraNode]],
        recv_parents: Optional[List[ChakraNode]],
        name_prefix: str,
        source_sends: Dict[int, Dict[int, int]],
        piggyback_forwards: Dict[int, Dict[Tuple[int, int], int]],
    ) -> tuple[List[ChakraNode], List[ChakraNode], List[ChakraNode]]:
        """Generate FWD-combine P2P nodes with in-network reduction.

        Structural transpose of `_generate_ep_p2p_direct_piggyback(invert=False)`:
        instead of the mid emitting a separate forward send for the piggyback
        bytes, the mid FUSES the leaf's contribution into its own direct
        mid->root send. For the `f_pig` portion of the leaf's output (tokens
        that landed on both the mid and the leaf) this rides for free on the
        mid->root vector (one scaled-add per token, no extra wire bytes).
        For the `(1 - f_pig)` residual (tokens landing only on the leaf), the
        mid has no partner to reduce with so those bytes must travel as extra
        payload on mid->root -- identical residual accounting as dispatch
        piggyback's A->mid residual.

        Byte accounting per multi-hop pair (root=A, mid=D, leaf=C):
          C -> D wire: piggyback_forwards[D][(A, C)]                       (== D_share)
          D -> A wire: source_sends[A][D] (already contains residual)
                       == S_DA_original + (1 - f_pig) * D_share

        vs. baseline multi-hop combine (D_share + D_share for C->D and D->A,
        plus S_DA_original for D's own output): saves `f_pig * D_share` on
        the D->A link per pair.

        Dependency structure:
          C: send(C, D, D_share)                       deps: send_parents
          D: recv(C, D, D_share)                       deps: recv_parents
          D: send(D, A, source_sends[A][D])            deps: send_parents +
                                                             all recvs from C
                                                             where (A, C) is
                                                             a piggyback flow
                                                             handled by D
          A: recv(D, A, source_sends[A][D])            deps: recv_parents

        NO separate D->A forward send (transpose of dispatch Step B).
        NO explicit "reduce" compute node -- the reduce is modelled purely as
        a data dependency from the incoming leaf recvs to the outgoing fused
        send. Per-token scaled-add latency is negligible vs MoE compute.

        This decomposition is valid ONLY for FWD combine. BWD grad_dispatch
        cannot use it: the root (gating) needs each expert's o_i separately
        to compute `dL/dr_i = dL/dy . o_i`, so we cannot fuse at the mid.
        """
        all_nodes: List[ChakraNode] = []
        send_nodes: List[ChakraNode] = []
        recv_nodes: List[ChakraNode] = []

        sorted_ep_group = sorted(ep_group)

        # For this rank (if it is a mid for any flow): recvs from leaves
        # grouped by the root they fuse into. Fed as data_deps of the mid's
        # outgoing fused send below.
        fused_leaf_recvs_at_mid: Dict[int, List[ChakraNode]] = {}

        # --- Step A: leaf -> mid sends and mid recvs -------------------------
        # Emit these first so the mid's fused outgoing send can depend on
        # the matching recvs. Keys: piggyback_forwards[mid][(root, leaf)]=bytes.
        for mid_gpu, flows in piggyback_forwards.items():
            for (root_gpu, leaf_gpu), size in flows.items():
                if size <= 0:
                    continue
                if leaf_gpu == npu_id:
                    snd = send(npu_id, mid_gpu, size,
                               name=f"{name_prefix}_piggyback_send_{leaf_gpu}_to_{root_gpu}_via_{mid_gpu}",
                               parents=send_parents,
                               is_ep_comm=True,
                               ep_direct_route=True)
                    send_nodes.append(snd)
                    all_nodes.append(snd)
                if mid_gpu == npu_id:
                    fwd_rcv = receive(leaf_gpu, npu_id, size,
                                      name=f"{name_prefix}_piggyback_fwd_recv_{leaf_gpu}_to_{root_gpu}",
                                      parents=recv_parents,
                                      is_ep_comm=True,
                                      ep_direct_route=True)
                    all_nodes.append(fwd_rcv)
                    fused_leaf_recvs_at_mid.setdefault(root_gpu, []).append(fwd_rcv)

        # --- Step B: direct mid -> root (fused) sends and root recvs --------
        # source_sends[root][mid] already contains S_mid_root + residual for
        # every leaf whose (root, leaf) flow routes through this mid.
        for root_gpu in sorted_ep_group:
            for mid_gpu, size in source_sends.get(root_gpu, {}).items():
                if size <= 0 or root_gpu == mid_gpu:
                    continue
                if mid_gpu == npu_id:
                    deps = list(send_parents) if send_parents else []
                    deps.extend(fused_leaf_recvs_at_mid.get(root_gpu, []))
                    snd = send(npu_id, root_gpu, size,
                               name=f"{name_prefix}_send_to_{root_gpu}",
                               parents=deps if deps else send_parents,
                               is_ep_comm=True,
                               ep_direct_route=True)
                    send_nodes.append(snd)
                    all_nodes.append(snd)
                if root_gpu == npu_id:
                    rcv = receive(mid_gpu, npu_id, size,
                                  name=f"{name_prefix}_recv_from_{mid_gpu}",
                                  parents=recv_parents,
                                  is_ep_comm=True,
                                  ep_direct_route=True)
                    recv_nodes.append(rcv)
                    all_nodes.append(rcv)

        return all_nodes, send_nodes, recv_nodes

    def fwd(self, name="node_fwd", pg_name=None, num_batches=1, 
            npu_id: int = None, ep_group: List[int] = None, layer: int = 0) -> list[ChakraNode]:
        """Forward pass for MoE Transformer layer.
        
        Flow:
        1. Attention (with GQA) -> TP AllReduce
        2. Router/Gating
        3. [If EP > 1] EP All-to-All or P2P Dispatch
        4. Routed Expert FFN
        5. [If shared experts] Shared Expert FFN (parallel, no EP comm)
        6. [If EP > 1] EP All-to-All or P2P Combine
        
        Args:
            name: Name prefix for generated nodes
            pg_name: Process group name for collective operations
            num_batches: Number of batches to process
            npu_id: GPU ID (required for P2P EP communication)
            ep_group: List of GPU IDs in the EP group (required for P2P EP communication)
            layer: Layer index within the model (used for unique random routing per layer)
        """
        # Validate P2P requirements
        if self.ep_comm_type == "p2p" and self.ep_size > 1:
            if npu_id is None or ep_group is None:
                raise ValueError("npu_id and ep_group are required for P2P EP communication")
        
        # Tensor sizes for memory estimation
        weight_size = int(12 * self.hidden_size * self.hidden_size * self.bytes_per_val * self.scale)
        activation_size = int(num_batches * self.sequence_len * self.hidden_size * self.bytes_per_val * self.scale)
        tensor_size = weight_size + activation_size

        # ------------------------------------------------------------------
        # 1. Attention block (with GQA support)
        # ------------------------------------------------------------------
        attention_flops = self._compute_attention_flops(num_batches)
        attention_compute = compute(attention_flops, tensor_size, name=f"{name}_attention_compute")

        # ------------------------------------------------------------------
        # 2. TP AllReduce after attention (tensor parallelism for attention)
        # ------------------------------------------------------------------
        attention_allreduce = None
        if self.tp_size > 1:
            tp_comm_size = int(self.scale * self.bytes_per_val * self.sequence_len * num_batches * self.hidden_size)
            attention_allreduce = allreduce(tp_comm_size, pg_name=pg_name, parents=[attention_compute], name=f"{name}_attention_allreduce")

        # ------------------------------------------------------------------
        # 3. Router/Gating (token -> expert assignment)
        # ------------------------------------------------------------------
        gating_flops = self._compute_router_flops(num_batches)
        gating_tensor = int(self.scale * self.bytes_per_val * num_batches * self.sequence_len * self.num_experts)
        gating_parents = [attention_allreduce] if attention_allreduce is not None else [attention_compute]
        gating_compute = compute(gating_flops, gating_tensor, parents=gating_parents, name=f"{name}_gating_compute")
        
        # ------------------------------------------------------------------
        # 4. EP DISPATCH (tokens -> experts)
        # ------------------------------------------------------------------
        ep_dispatch_nodes = []
        ep_dispatch_recv_nodes = []  # Track recv nodes separately for dependencies
        # Reused in the combine block below. Populated only by the p2p branch.
        piggyback_forwards = None
        routing_original = None  # Pre-decomposition routing, used by combine in direct_piggyback.
        exact_baton_routing = None
        if self.ep_size > 1:
            tokens_per_rank = num_batches * self.sequence_len * self.capacity_factor * self.num_experts_per_tok
            ep_comm_size = int(self.scale * self.bytes_per_val * tokens_per_rank * self.hidden_size)
            
            if self.ep_comm_type == "baton_wait":
                ep_dispatch_last = self._baton_wait(
                    "dispatch", f"{name}_l{layer}", parents=[gating_compute])
                ep_dispatch_nodes = [ep_dispatch_last]
                ep_dispatch_recv_nodes = [ep_dispatch_last]
            elif self.ep_comm_type == "p2p":
                # P2P mode: compute routing and generate send/recv nodes
                # Use layer index in seed for unique random routing per layer
                # Combine name hash (microbatch) + layer index for full uniqueness
                # Python's built-in hash is intentionally process-randomized;
                # using it here made regenerated full traces sample different
                # EP traffic for identical model configurations.  Keep the
                # per-(microbatch, layer) variation, but derive it stably.
                seed_input = (
                    f"{name}:{layer}" if self.routing_seed == 0
                    else f"{self.routing_seed}:{name}:{layer}"
                ).encode("utf-8")
                layer_seed = int.from_bytes(
                    hashlib.blake2s(seed_input, digest_size=4).digest(),
                    byteorder="little",
                )

                if self.ep_routing == "exact_baton":
                    exact_baton_routing = self._compute_exact_baton_routing(
                        ep_group, num_batches)
                    ep_dispatch_nodes, _, ep_dispatch_recv_nodes = self._generate_exact_baton_dispatch(
                        npu_id, ep_group, exact_baton_routing, [gating_compute],
                        f"{name}_ep_dispatch")
                elif self.ep_routing == "direct_piggyback":
                    routing, routing_original, piggyback_forwards = self._compute_ep_routing_direct_piggyback(
                        ep_group, ep_comm_size, layer_seed,
                        debug_name=name, debug_phase="fwd_dispatch")
                    ep_dispatch_nodes, _, ep_dispatch_recv_nodes = self._generate_ep_p2p_direct_piggyback(
                        npu_id, ep_group,
                        send_parents=[gating_compute],
                        recv_parents=[gating_compute],
                        name_prefix=f"{name}_ep_dispatch",
                        source_sends=routing,
                        piggyback_forwards=piggyback_forwards)
                else:
                    routing, _ = self._compute_ep_routing(ep_group, ep_comm_size, layer_seed)
                    # Dispatch: both sends and recvs depend on gating_compute
                    ep_dispatch_nodes, _, ep_dispatch_recv_nodes = self._generate_ep_p2p(
                        npu_id, ep_group, 
                        send_parents=[gating_compute], 
                        recv_parents=[gating_compute],
                        name_prefix=f"{name}_ep_dispatch", 
                        routing=routing)
            else:
                # AllToAll mode (default)
                ep_dispatch_last = alltoall(ep_comm_size, pg_name=pg_name, parents=[gating_compute], name=f"{name}_ep_a2a_dispatch")
                ep_dispatch_nodes = [ep_dispatch_last]
                ep_dispatch_recv_nodes = [ep_dispatch_last]
        
        # ------------------------------------------------------------------
        # 5. Routed Expert FFN compute
        # Each token activates num_experts_per_tok experts
        # With EP, each GPU's local experts receive tokens from ALL GPUs in the EP group.
        # Since num_batches is already per-GPU, total token-expert pairs landing on this GPU
        # equals num_batches * seq_len * top_k (symmetric: outgoing == incoming per GPU).
        # No division by ep_size needed.
        # Depends on ALL dispatch recv nodes (must receive all tokens before computing)
        # ------------------------------------------------------------------
        routed_expert_flops = self._compute_expert_flops(num_batches, self.num_experts_per_tok)
        # Routed expert depends on ALL dispatch recv nodes
        routed_expert_parents = ep_dispatch_recv_nodes if ep_dispatch_recv_nodes else [gating_compute]
        routed_expert_compute = compute(routed_expert_flops, tensor_size, parents=routed_expert_parents, name=f"{name}_routed_expert_compute")
        
        # ------------------------------------------------------------------
        # 6. Shared Expert FFN compute (always active, no EP communication)
        # Shared experts process ALL tokens, run in parallel with routed experts
        # If TP > 1, shared experts are typically Tensor Parallel
        # ------------------------------------------------------------------
        shared_expert_compute = None
        if self.num_shared_experts > 0:
            shared_expert_flops = self._compute_expert_flops(num_batches, self.num_shared_experts)
            if self.tp_size > 1:
                shared_expert_flops = shared_expert_flops // self.tp_size
            
            # Shared experts depend on gating (for input) but don't need EP dispatch
            shared_expert_compute = compute(shared_expert_flops, tensor_size, parents=[gating_compute], name=f"{name}_shared_expert_compute")
        
        # ------------------------------------------------------------------
        # 7. EP COMBINE (results -> original ranks)
        # NOTE: Experts are NOT tensor-parallel, so no TP AllReduce here!
        # Combine sends depend on routed_expert_compute
        # Combine recvs depend on ALL dispatch recv nodes (same as routed_expert)
        # ------------------------------------------------------------------
        ep_combine_nodes = []
        ep_combine_send_nodes = []
        ep_combine_recv_nodes = []
        if self.ep_size > 1:
            tokens_per_rank = num_batches * self.sequence_len * self.capacity_factor * self.num_experts_per_tok
            ep_comm_size = int(self.scale * self.bytes_per_val * tokens_per_rank * self.hidden_size)
            
            if self.ep_comm_type == "baton_wait":
                ep_combine_last = self._baton_wait(
                    "combine", f"{name}_l{layer}", parents=[routed_expert_compute])
                ep_combine_nodes = [ep_combine_last]
                ep_combine_recv_nodes = [ep_combine_last]
            elif self.ep_comm_type == "p2p":
                # P2P mode: generate individual send/recv nodes
                # Combine is INVERSE of dispatch:
                # - Sends go to GPUs that sent to us in dispatch (return their processed tokens)
                # - Recvs come from GPUs we sent to in dispatch (get our tokens back)
                # Sends depend on routed_expert_compute (we computed, now send results)
                # Recvs depend on ALL dispatch recv nodes (can start receiving once dispatch done)
                if self.ep_routing == "exact_baton":
                    ep_combine_nodes, ep_combine_send_nodes, ep_combine_recv_nodes = self._generate_exact_baton_combine(
                        npu_id, ep_group, exact_baton_routing,
                        [routed_expert_compute], f"{name}_ep_combine")
                elif self.ep_routing == "direct_piggyback" and self.ep_fwd_combine_reduce:
                    # In-network reduction at mids: leaf expert outputs fuse
                    # into the mid->root direct send (see
                    # _generate_ep_p2p_combine_reduce). Saves f_pig * D_share
                    # per multi-hop pair, same formula as dispatch piggyback
                    # but on the combine direction.
                    ep_combine_nodes, ep_combine_send_nodes, ep_combine_recv_nodes = self._generate_ep_p2p_combine_reduce(
                        npu_id, ep_group,
                        send_parents=[routed_expert_compute],
                        recv_parents=ep_dispatch_recv_nodes if ep_dispatch_recv_nodes else [gating_compute],
                        name_prefix=f"{name}_ep_combine",
                        source_sends=routing,
                        piggyback_forwards=piggyback_forwards or {})
                elif self.ep_routing == "direct_piggyback":
                    # Asymmetric piggyback: combine is a many-to-one gather
                    # where naive piggyback decomposition doesn't save wire
                    # bytes (mid->A would carry the forward leg on top of
                    # mid's own send). Fall back to plain multi-hop sends
                    # over the min-hops routes file the simulator loaded.
                    ep_combine_nodes, ep_combine_send_nodes, ep_combine_recv_nodes = self._generate_ep_p2p(
                        npu_id, ep_group,
                        send_parents=[routed_expert_compute],
                        recv_parents=ep_dispatch_recv_nodes if ep_dispatch_recv_nodes else [gating_compute],
                        name_prefix=f"{name}_ep_combine",
                        routing=routing_original,
                        invert=True)
                else:
                    ep_combine_nodes, ep_combine_send_nodes, ep_combine_recv_nodes = self._generate_ep_p2p(
                        npu_id, ep_group, 
                        send_parents=[routed_expert_compute], 
                        recv_parents=ep_dispatch_recv_nodes if ep_dispatch_recv_nodes else [gating_compute],
                        name_prefix=f"{name}_ep_combine",
                        routing=routing,
                        invert=True)  # Combine uses inverted routing
            else:
                # AllToAll mode (default)
                ep_combine_last = alltoall(ep_comm_size, pg_name=pg_name, parents=[routed_expert_compute], name=f"{name}_ep_a2a_combine")
                ep_combine_nodes = [ep_combine_last]
                ep_combine_recv_nodes = [ep_combine_last]

        # Assemble node list in dependency order
        nodes = [attention_compute]
        if attention_allreduce is not None:
            nodes.append(attention_allreduce)
        nodes.append(gating_compute)
        # Add EP dispatch nodes
        nodes.extend(ep_dispatch_nodes)
        nodes.append(routed_expert_compute)
        if shared_expert_compute is not None:
            nodes.append(shared_expert_compute)
        # Add EP combine nodes
        nodes.extend(ep_combine_nodes)
        
        # Track last compute nodes for inter-batch overlap
        # (next batch can start compute while this batch's combine comm is in progress)
        last_compute_nodes = [routed_expert_compute]
        if shared_expert_compute is not None:
            last_compute_nodes.append(shared_expert_compute)
        
        # Add sync node that depends on ALL combine send AND recv nodes
        # This ensures the next layer (within same batch) depends on all communication completing
        if self.ep_comm_type == "p2p" and (ep_combine_send_nodes or ep_combine_recv_nodes):
            sync_parents = ep_combine_send_nodes + ep_combine_recv_nodes
            # flops=1, tensor_size=1 to ensure non-zero runtime and proper completion
            sync_node = compute(1, 1, parents=sync_parents, name=f"{name}_ep_combine_sync")
            nodes.append(sync_node)

        return nodes, last_compute_nodes


    def bckwd(self, name="node_bckwd", pg_name=None, num_batches=1,
              npu_id: int = None, ep_group: List[int] = None, layer: int = 0) -> list[ChakraNode]:
        """Backward pass for MoE Transformer layer.
        
        Flow (reverse of forward):
        1. [If EP > 1] EP grad through combine (P2P or A2A)
        2. Routed Expert FFN backward
        3. [If shared experts] Shared Expert FFN backward
        4. [If EP > 1] EP grad through dispatch (P2P or A2A)
        5. Router/Gating backward
        6. TP AllReduce for attention gradient
        7. Attention backward
        
        Args:
            name: Name prefix for generated nodes
            pg_name: Process group name for collective operations
            num_batches: Number of batches to process
            npu_id: GPU ID (required for P2P EP communication)
            ep_group: List of GPU IDs in the EP group (required for P2P EP communication)
            layer: Layer index within the model (used for unique random routing per layer)
        """
        # Validate P2P requirements
        if self.ep_comm_type == "p2p" and self.ep_size > 1:
            if npu_id is None or ep_group is None:
                raise ValueError("npu_id and ep_group are required for P2P EP communication")
        
        # Tensor sizes
        weight_size = int(12 * self.hidden_size * self.hidden_size * self.bytes_per_val * self.scale)
        activation_size = int(num_batches * self.sequence_len * self.hidden_size * self.bytes_per_val * self.scale)
        tensor_size = weight_size + activation_size
        
        tokens_per_rank = num_batches * self.sequence_len * self.capacity_factor * self.num_experts_per_tok
        ep_comm_size = int(self.scale * self.bytes_per_val * tokens_per_rank * self.hidden_size)

        # Pre-compute routing for backward (use same seed pattern as forward)
        # Use layer index in seed for unique random routing per layer
        routing = None
        routing_original = None  # Pre-decomposition routing, used by grad_dispatch in direct_piggyback.
        piggyback_forwards = None
        exact_baton_routing = None
        if self.ep_comm_type == "p2p" and self.ep_size > 1:
            seed_input = (
                f"{name}:{layer}" if self.routing_seed == 0
                else f"{self.routing_seed}:{name}:{layer}"
            ).encode("utf-8")
            layer_seed = int.from_bytes(
                hashlib.blake2s(seed_input, digest_size=4).digest(),
                byteorder="little",
            )
            if self.ep_routing == "exact_baton":
                exact_baton_routing = self._compute_exact_baton_routing(
                    ep_group, num_batches)
            elif self.ep_routing == "direct_piggyback":
                routing, routing_original, piggyback_forwards = self._compute_ep_routing_direct_piggyback(
                    ep_group, ep_comm_size, layer_seed,
                    debug_name=name, debug_phase="bwd_grad_combine")
            else:
                routing, _ = self._compute_ep_routing(ep_group, ep_comm_size, layer_seed)
        
        # ------------------------------------------------------------------
        # 0. Create backward start sync node for P2P EP
        # This node has no parents initially - orchestrator will add dependencies.
        # All EP P2P nodes will depend on this, ensuring proper scheduling.
        # ------------------------------------------------------------------
        backward_start_node = None
        if self.ep_comm_type == "p2p" and self.ep_size > 1:
            # flops=1, tensor_size=1 to ensure non-zero runtime and proper completion
            backward_start_node = compute(1, 1, parents=None, name=f"{name}_backward_start")
        
        # ------------------------------------------------------------------
        # 1. EP backward through combine (grad flows back to experts)
        # Gradient flow is reverse of forward combine, so same pattern as forward dispatch
        # P2P nodes depend on backward_start_node (orchestrator sets dependencies there)
        # ------------------------------------------------------------------
        ep_grad_combine_nodes = []
        ep_grad_combine_recv_nodes = []
        if self.ep_size > 1:
            if self.ep_comm_type == "baton_wait":
                ep_grad_combine_last = self._baton_wait("dispatch", f"{name}_l{layer}")
                ep_grad_combine_nodes = [ep_grad_combine_last]
                ep_grad_combine_recv_nodes = [ep_grad_combine_last]
            elif self.ep_comm_type == "p2p":
                if self.ep_routing == "exact_baton":
                    ep_grad_combine_nodes, _, ep_grad_combine_recv_nodes = self._generate_exact_baton_dispatch(
                        npu_id, ep_group, exact_baton_routing,
                        [backward_start_node], f"{name}_ep_grad_combine")
                elif self.ep_routing == "direct_piggyback":
                    ep_grad_combine_nodes, _, ep_grad_combine_recv_nodes = self._generate_ep_p2p_direct_piggyback(
                        npu_id, ep_group,
                        send_parents=[backward_start_node],
                        recv_parents=[backward_start_node],
                        name_prefix=f"{name}_ep_grad_combine",
                        source_sends=routing,
                        piggyback_forwards=piggyback_forwards or {},
                        invert=False)
                else:
                    ep_grad_combine_nodes, _, ep_grad_combine_recv_nodes = self._generate_ep_p2p(
                        npu_id, ep_group, 
                        send_parents=[backward_start_node],
                        recv_parents=[backward_start_node],
                        name_prefix=f"{name}_ep_grad_combine",
                        routing=routing,
                        invert=False)  # Same pattern as forward dispatch
            else:
                ep_grad_combine_last = alltoall(ep_comm_size, pg_name=pg_name, name=f"{name}_ep_a2a_grad_combine")
                ep_grad_combine_nodes = [ep_grad_combine_last]
                ep_grad_combine_recv_nodes = [ep_grad_combine_last]

        # ------------------------------------------------------------------
        # 2. Routed Expert FFN backward (2x forward FLOPs for gradient computation)
        # With EP, each GPU's local experts receive tokens from ALL GPUs in the EP group.
        # No division by ep_size needed (same reasoning as forward).
        # Depends on ALL grad_combine recv nodes
        # ------------------------------------------------------------------
        routed_expert_flops = self._compute_expert_flops(num_batches, self.num_experts_per_tok)
        # Fall back to backward_start_node if no recv nodes (routing sent nothing to this GPU)
        routed_grad_parents = ep_grad_combine_recv_nodes if ep_grad_combine_recv_nodes else ([backward_start_node] if backward_start_node else None)
        routed_expert_compute = compute(2 * routed_expert_flops, tensor_size, parents=routed_grad_parents, name=f"{name}_routed_expert_compute")

        # ------------------------------------------------------------------
        # 3. Shared Expert FFN backward (2x forward FLOPs)
        # Depends on ALL grad_combine recv nodes (same as routed)
        # ------------------------------------------------------------------
        shared_expert_compute = None
        if self.num_shared_experts > 0:
            shared_expert_flops = self._compute_expert_flops(num_batches, self.num_shared_experts)
            if self.tp_size > 1:
                shared_expert_flops = shared_expert_flops // self.tp_size
                
            # Shared experts backward runs in parallel with routed backward
            # Fall back to backward_start_node if no recv nodes
            shared_grad_parents = ep_grad_combine_recv_nodes if ep_grad_combine_recv_nodes else ([backward_start_node] if backward_start_node else None)
            shared_expert_compute = compute(2 * shared_expert_flops, tensor_size, parents=shared_grad_parents, name=f"{name}_shared_expert_compute")

        # ------------------------------------------------------------------
        # 4. EP backward through dispatch (grad flows back to original ranks)
        # Gradient flow is reverse of forward dispatch, so same pattern as forward combine
        # Sends depend on routed_expert_compute
        # Recvs depend on ALL grad_combine recv nodes
        # ------------------------------------------------------------------
        ep_grad_dispatch_nodes = []
        ep_grad_dispatch_recv_nodes = []
        if self.ep_size > 1:
            if self.ep_comm_type == "baton_wait":
                ep_grad_dispatch_last = self._baton_wait(
                    "combine", f"{name}_l{layer}", parents=[routed_expert_compute])
                ep_grad_dispatch_nodes = [ep_grad_dispatch_last]
                ep_grad_dispatch_recv_nodes = [ep_grad_dispatch_last]
            elif self.ep_comm_type == "p2p":
                # Fall back to backward_start_node if no recv nodes
                dispatch_recv_parents = ep_grad_combine_recv_nodes if ep_grad_combine_recv_nodes else ([backward_start_node] if backward_start_node else None)
                if self.ep_routing == "exact_baton":
                    ep_grad_dispatch_nodes, _, ep_grad_dispatch_recv_nodes = self._generate_exact_baton_combine(
                        npu_id, ep_group, exact_baton_routing,
                        [routed_expert_compute], f"{name}_ep_grad_dispatch")
                elif self.ep_routing == "direct_piggyback":
                    # Asymmetric piggyback (see fwd() combine): grad_dispatch
                    # mirrors FWD combine (many-to-one gather). Use plain
                    # multi-hop sends over the simulator's min-hops routes.
                    ep_grad_dispatch_nodes, _, ep_grad_dispatch_recv_nodes = self._generate_ep_p2p(
                        npu_id, ep_group,
                        send_parents=[routed_expert_compute],
                        recv_parents=dispatch_recv_parents,
                        name_prefix=f"{name}_ep_grad_dispatch",
                        routing=routing_original,
                        invert=True)
                else:
                    ep_grad_dispatch_nodes, _, ep_grad_dispatch_recv_nodes = self._generate_ep_p2p(
                        npu_id, ep_group, 
                        send_parents=[routed_expert_compute],
                        recv_parents=dispatch_recv_parents,
                        name_prefix=f"{name}_ep_grad_dispatch",
                        routing=routing,
                        invert=True)  # Same pattern as forward combine (inverted from dispatch)
            else:
                ep_grad_dispatch_last = alltoall(ep_comm_size, pg_name=pg_name, parents=[routed_expert_compute], name=f"{name}_ep_a2a_grad_dispatch")
                ep_grad_dispatch_nodes = [ep_grad_dispatch_last]
                ep_grad_dispatch_recv_nodes = [ep_grad_dispatch_last]

        # ------------------------------------------------------------------
        # 5. Router/Gating backward (2x forward FLOPs)
        # Gating grad must wait for both routed and shared expert gradients.
        # ------------------------------------------------------------------
        gating_flops = self._compute_router_flops(num_batches)
        if ep_grad_dispatch_recv_nodes:
            # EP case: wait for ALL dispatch recv nodes and shared experts if present
            gating_grad_parents = list(ep_grad_dispatch_recv_nodes)
            if shared_expert_compute is not None:
                gating_grad_parents.append(shared_expert_compute)
        elif shared_expert_compute is not None:
            # No EP but has shared experts
            gating_grad_parents = [routed_expert_compute, shared_expert_compute]
        else:
            # No EP, no shared experts
            gating_grad_parents = [routed_expert_compute]
        gating_grad_compute = compute(2 * gating_flops, tensor_size, parents=gating_grad_parents, name=f"{name}_gating_grad")

        # ------------------------------------------------------------------
        # 6. TP AllReduce for attention gradient
        # ------------------------------------------------------------------
        attention_allreduce = None
        if self.tp_size > 1:
            tp_comm_size = int(self.scale * self.bytes_per_val * self.sequence_len * num_batches * self.hidden_size)
            attention_allreduce = allreduce(tp_comm_size, pg_name=pg_name, parents=[gating_grad_compute], name=f"{name}_attention_allreduce")

        # ------------------------------------------------------------------
        # 7. Attention backward (2x forward FLOPs)
        # ------------------------------------------------------------------
        attention_flops = self._compute_attention_flops(num_batches)
        attention_grad_parents = [attention_allreduce] if attention_allreduce is not None else [gating_grad_compute]
        attention_compute = compute(2 * attention_flops, tensor_size=tensor_size, parents=attention_grad_parents, name=f"{name}_attention_compute")

        # Assemble node list in dependency order
        nodes = []
        # Add backward start sync node first (for P2P EP)
        # This is the node the orchestrator adds dependencies to
        if backward_start_node is not None:
            nodes.append(backward_start_node)
        # Add EP grad combine nodes
        nodes.extend(ep_grad_combine_nodes)
        nodes.append(routed_expert_compute)
        if shared_expert_compute is not None:
            nodes.append(shared_expert_compute)
        # Add EP grad dispatch nodes
        nodes.extend(ep_grad_dispatch_nodes)
        nodes.append(gating_grad_compute)
        if attention_allreduce is not None:
            nodes.append(attention_allreduce)
        nodes.append(attention_compute)

        # For backward, last compute is attention_compute (end of backward pass)
        last_compute_nodes = [attention_compute]

        return nodes, last_compute_nodes
