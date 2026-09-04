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
Interleaved MegatronLM Orchestrator for Llama 4 Maverick-style architectures.

This orchestrator handles models with alternating Dense and MoE layers,
where each layer type uses different parallelism:
- Dense layers: TP=8, DP=16, PP=8
- MoE layers: EP=32, DP=4, PP=8 (TP=1)

Key differences from standard MegatronLM:
1. Different communication groups per layer type
2. Layer-type-aware dependency tracking (TP vs EP as "first/last comm")
3. Two separate DP all-reduces at the end (one for Dense weights, one for MoE weights)
"""

from collections import defaultdict
from typing import Dict, List, Optional
from Model.InterleavedMoeModel import InterleavedMoeModel
from Orchestrator.Orchestrator import Orchestrator
from utils import add_dependencies, allreduce, receive, send
from chakra.schema.protobuf.et_def_pb2 import (
    GlobalMetadata,
)


class InterleavedMegatronLM(Orchestrator):
    """Orchestrator for interleaved Dense + MoE models.
    
    Parallelism configuration:
    - Dense layers: TP (tensor parallel), DP (data parallel), PP (pipeline parallel)
    - MoE layers: EP (expert parallel), DP (data parallel), PP (pipeline parallel)
    
    GPU Layout (example with TP=8, EP=32, DP_dense=16, DP_moe=4, PP=8):
    - Total GPUs: 1024 (8*16*8 = 32*4*8 = 1024)
    - TP groups (size 8) are subsets of EP groups (size 32)
    - Each EP group contains 4 TP groups
    """
    
    def __init__(self, model: InterleavedMoeModel, config: dict):
        self.model = model
        
        # Pipeline parallelism (shared by both layer types)
        self.pp_size = config["parallelism"]["pp_size"]
        
        # Dense layer parallelism
        self.dense_tp_size = config["parallelism"].get("dense_tp_size", 8)
        self.dense_dp_size = config["parallelism"].get("dense_dp_size", 16)
        
        # MoE layer parallelism
        self.moe_ep_size = config["parallelism"].get("moe_ep_size", 32)
        self.moe_dp_size = config["parallelism"].get("moe_dp_size", 4)
        self.moe_tp_size = config["parallelism"].get("moe_tp_size", 1)  # Usually 1
        
        # Verify GPU count consistency
        dense_gpus = self.dense_tp_size * self.dense_dp_size * self.pp_size
        moe_gpus = self.moe_ep_size * self.moe_dp_size * self.pp_size
        assert dense_gpus == moe_gpus, f"GPU count mismatch: Dense={dense_gpus}, MoE={moe_gpus}"
        
        self.num_npus = dense_gpus
        self.num_microbatches = config["model"]["num_microbatches"]
        self.scale = config["model"]["scale"]
        
        # Compute group mappings
        self._compute_tp_groups()
        self._compute_ep_groups()
    
    def _compute_tp_groups(self) -> None:
        """Compute TP group membership for Dense layers.
        
        TP groups are contiguous chunks of dense_tp_size GPUs.
        """
        self.tp_groups = {}  # npu_id -> tp_group_id
        self.tp_group_members = {}  # tp_group_id -> list of npu_ids
        
        num_tp_groups = self.num_npus // self.dense_tp_size
        for tp_group_id in range(num_tp_groups):
            base = tp_group_id * self.dense_tp_size
            members = list(range(base, base + self.dense_tp_size))
            self.tp_group_members[tp_group_id] = members
            for npu_id in members:
                self.tp_groups[npu_id] = tp_group_id
    
    def _compute_ep_groups(self) -> None:
        """Compute EP group membership for MoE layers.
        
        EP groups span TP dimension and potentially part of DP dimension.
        For EP=16 with TP=4, DP=4, each EP group contains all 16 GPUs in a PP stage.
        
        GPU layout: npu_id = dp_group * (pp_size * tp_size) + pp_stage * tp_size + tp_shard
        """
        self.ep_groups = {}  # npu_id -> list of npu_ids in EP group
        
        # Collect GPUs for each PP stage using the correct layout
        pp_stage_gpus = {pp: [] for pp in range(self.pp_size)}
        for npu_id in range(self.num_npus):
            pp_stage = self._get_pp_stage(npu_id)
            pp_stage_gpus[pp_stage].append(npu_id)
        
        # For each PP stage, form EP groups
        for pp_stage in range(self.pp_size):
            gpus_in_stage = sorted(pp_stage_gpus[pp_stage])
            
            # Form EP groups from GPUs in this stage
            # Each EP group has moe_ep_size GPUs
            for i in range(0, len(gpus_in_stage), self.moe_ep_size):
                ep_group = gpus_in_stage[i:i + self.moe_ep_size]
                for npu_id in ep_group:
                    self.ep_groups[npu_id] = ep_group
    
    def generate_comm_groups(self) -> Dict[str, List[int]]:
        """Generate communication groups for both Dense and MoE layers.
        
        Creates:
        - TP groups for Dense layers: tp_{id}_dense
        - DP groups for Dense layers: dp_pp{pp}_tp{tp}_dense (size = dense_dp_size)
        - DP groups for MoE layers: dp_pp{pp}_ep{ep}_moe (size = moe_dp_size)
        
        Note: EP groups are NOT in comm_groups.json (computed at runtime).
        
        GPU layout: npu_id = dp_group * (pp_size * tp_size) + pp_stage * tp_size + tp_shard
        """
        comm_groups = {}
        
        # 1. TP groups for Dense layers (size = dense_tp_size)
        # TP groups are contiguous chunks - same as MegatronLM
        for tp_group_id, members in self.tp_group_members.items():
            comm_groups[f"tp_{tp_group_id}_dense"] = sorted(members)
        
        # 2. DP groups for Dense layers (size = dense_dp_size)
        # GPUs that share the same PP stage and TP shard but different DP ranks
        # Following MegatronLM's layout: npu_id = dp * (pp_size * tp_size) + pp * tp_size + tp_shard
        for pp_stage in range(self.pp_size):
            for tp_shard in range(self.dense_tp_size):
                dp_group_members = []
                for dp_rank in range(self.dense_dp_size):
                    npu_id = dp_rank * (self.pp_size * self.dense_tp_size) + pp_stage * self.dense_tp_size + tp_shard
                    dp_group_members.append(npu_id)
                comm_groups[f"dp_pp{pp_stage}_tp{tp_shard}_dense"] = sorted(dp_group_members)
        
        # 3. DP groups for MoE layers (size = moe_dp_size)
        # GPUs that share the same PP stage and EP position but different MoE DP ranks
        # EP position is the local position within the PP stage
        for pp_stage in range(self.pp_size):
            for ep_idx in range(self.moe_ep_size):
                dp_group_members = []
                for moe_dp_rank in range(self.moe_dp_size):
                    # Find GPU with this PP stage and EP position at this MoE DP rank
                    # ep_idx = dp_rank * tp_size + tp_shard (local position in PP stage)
                    # So: dp_rank = ep_idx // tp_size, tp_shard = ep_idx % tp_size
                    # But we need to consider moe_dp_rank as well
                    # For moe_dp_size > 1, multiple EP groups exist per PP stage
                    base_local_idx = moe_dp_rank * self.moe_ep_size + ep_idx
                    dense_dp_rank = base_local_idx // self.dense_tp_size
                    tp_shard = base_local_idx % self.dense_tp_size
                    npu_id = dense_dp_rank * (self.pp_size * self.dense_tp_size) + pp_stage * self.dense_tp_size + tp_shard
                    dp_group_members.append(npu_id)
                comm_groups[f"dp_pp{pp_stage}_ep{ep_idx}_moe"] = sorted(dp_group_members)
        
        return comm_groups
    
    def _get_pp_stage(self, npu_id: int) -> int:
        """Get PP stage for a given GPU.
        
        GPU layout: npu_id = dp_group * (pp_size * tp_size) + pp_stage * tp_size + tp_shard
        """
        return (npu_id // self.dense_tp_size) % self.pp_size
    
    def _get_dense_dp_rank(self, npu_id: int) -> int:
        """Get Dense DP rank for a given GPU.
        
        GPU layout: npu_id = dp_group * (pp_size * tp_size) + pp_stage * tp_size + tp_shard
        """
        return npu_id // (self.pp_size * self.dense_tp_size)
    
    def _get_dense_tp_shard(self, npu_id: int) -> int:
        """Get Dense TP shard for a given GPU."""
        return npu_id % self.dense_tp_size
    
    def _get_moe_dp_rank(self, npu_id: int) -> int:
        """Get MoE DP rank for a given GPU.
        
        MoE DP rank = which EP group within the PP stage this GPU belongs to.
        GPU layout: npu_id = dp_group * (pp_size * tp_size) + pp_stage * tp_size + tp_shard
        """
        # First get local position within PP stage
        dp_rank = npu_id // (self.pp_size * self.dense_tp_size)
        tp_shard = npu_id % self.dense_tp_size
        local_id_in_stage = dp_rank * self.dense_tp_size + tp_shard
        return local_id_in_stage // self.moe_ep_size
    
    def _get_moe_ep_position(self, npu_id: int) -> int:
        """Get position within EP group for a given GPU.
        
        GPU layout: npu_id = dp_group * (pp_size * tp_size) + pp_stage * tp_size + tp_shard
        """
        # First get local position within PP stage
        dp_rank = npu_id // (self.pp_size * self.dense_tp_size)
        tp_shard = npu_id % self.dense_tp_size
        local_id_in_stage = dp_rank * self.dense_tp_size + tp_shard
        return local_id_in_stage % self.moe_ep_size
    
    def exec(self) -> Dict[int, List]:
        """Execute the interleaved model, generating traces for all GPUs.
        
        This implements 1F1B scheduling with layer-type-aware dependency tracking:
        - Dense layers: last comm = ffwd_allreduce (FWD) or attention_allreduce (BWD)
        - MoE layers: last comm = ep_combine_sync (FWD) or attention_compute (BWD)
        """
        num_params = self.model.num_params
        B = self.model.get_batch_size()
        S = self.model.get_sequence_len()
        d = self.model.get_hidden_size()
        b = self.model.get_bytes_per_val()
        
        layers_per_pipeline_stage = self.model.get_num_layers() // self.pp_size
        pp_comm_size = int((B * S * d * b * self.scale) / self.num_microbatches)
        
        # Separate DP comm sizes for Dense and MoE
        # Dense params are split across TP
        dense_dp_comm_size = int(self.scale * num_params * b / self.dense_tp_size / self.pp_size / 2)  # Approx half params
        # MoE params are split across EP (experts)
        moe_dp_comm_size = int(self.scale * num_params * b / self.moe_ep_size / self.pp_size / 2)  # Approx half params
        
        nodes = defaultdict(list)
        # PP stride is tp_size (GPUs in adjacent PP stages differ by tp_size)
        pp_stride = self.dense_tp_size
        
        # Iterate over all GPUs
        for npu_id in range(self.num_npus):
            pp_stage = self._get_pp_stage(npu_id)
            dense_dp_rank = self._get_dense_dp_rank(npu_id)
            dense_tp_shard = self._get_dense_tp_shard(npu_id)
            moe_dp_rank = self._get_moe_dp_rank(npu_id)
            moe_ep_position = self._get_moe_ep_position(npu_id)
            tp_group_id = self.tp_groups[npu_id]
            ep_group = self.ep_groups.get(npu_id)
            
            nodes[npu_id].append(GlobalMetadata(version="0.0.4"))
            
            # Dependency trackers
            fwd_rcv_nodes = {}
            bwd_rcv_nodes = {}
            fwd_snd_nodes = {}
            bwd_snd_nodes = {}
            fwd_first_comm_nodes = {}  # First comm (TP for Dense, EP for MoE)
            bwd_first_comm_nodes = {}  # First comm in backward
            fwd_first_comp_nodes = {}
            bwd_last_nonpp_comm_nodes = {}  # Last non-PP comm (TP allreduce or EP dispatch)
            fwd_last_comp_per_microbatch = {}
            fwd_full_completion_per_microbatch = {}  # Sync node (all comm done)
            bwd_last_comp_per_microbatch = {}
            
            # 1F1B offset
            offset = (self.pp_size - 1 - pp_stage) * 2 + 1
            
            # -------------
            # Forward pass
            # -------------
            prev_rcv = None
            prev_comp = None
            prev_inter_batch_compute = None
            
            for mb in range(self.num_microbatches):
                rcv_node = None
                
                # PP RECV (if not first PP stage)
                if pp_stage != 0:
                    rcv_parents = [p for p in [prev_rcv] if p is not None]
                    if mb > 0 and mb <= offset:
                        # Prefill: depend on previous FWD's full completion
                        prev_fwd_sync = fwd_full_completion_per_microbatch.get(mb - 1)
                        if prev_fwd_sync is not None:
                            rcv_parents.append(prev_fwd_sync)
                    
                    src_npu = npu_id - pp_stride
                    rcv_node = receive(src_npu, npu_id, pp_comm_size,
                                      parents=rcv_parents if rcv_parents else None,
                                      name=f"COMM_RECV_FWD_b{mb}_pp{pp_stage}")
                    nodes[npu_id].append(rcv_node)
                    prev_rcv = rcv_node
                    fwd_rcv_nodes[mb] = rcv_node
                
                prev_last_compute = None
                first_comm_of_batch = None
                
                for layer in range(layers_per_pipeline_stage):
                    current_layer = pp_stage * layers_per_pipeline_stage + layer
                    is_dense = self.model.is_dense_layer(current_layer)
                    
                    # Call model with appropriate parallelism
                    if is_dense:
                        pg_name = f"tp_{tp_group_id}_dense"
                        cmp_nodes, last_compute_nodes = self.model.fwd(
                            name=f"COMP_FWD_b{mb}",
                            npu_id=npu_id,
                            layer=current_layer,
                            num_batches=B / (self.dense_dp_size * self.num_microbatches),
                            pg_name=pg_name,
                            ep_group=None
                        )
                    else:
                        cmp_nodes, last_compute_nodes = self.model.fwd(
                            name=f"COMP_FWD_b{mb}",
                            npu_id=npu_id,
                            layer=current_layer,
                            num_batches=B / (self.moe_dp_size * self.num_microbatches),
                            pg_name=None,
                            ep_group=ep_group
                        )
                    
                    if layer == 0:
                        # First layer: depend on PP RECV + inter-batch compute
                        inter_batch_deps = prev_inter_batch_compute if prev_inter_batch_compute else []
                        add_dependencies(cmp_nodes[0], [rcv_node] + inter_batch_deps)
                        fwd_first_comp_nodes[mb] = cmp_nodes[0]
                        
                        # Track first communication node
                        if is_dense and self.dense_tp_size > 1:
                            # Dense: first TP all-reduce (cmp_nodes[1])
                            first_comm_of_batch = cmp_nodes[1]
                        elif not is_dense and self.moe_ep_size > 1:
                            # MoE: find EP dispatch nodes
                            ep_dispatch_nodes = [n for n in cmp_nodes if "ep_dispatch" in n.name]
                            if ep_dispatch_nodes:
                                first_comm_of_batch = ep_dispatch_nodes  # List of nodes
                        
                        if first_comm_of_batch is not None:
                            fwd_first_comm_nodes[mb] = first_comm_of_batch
                    else:
                        # Subsequent layers: depend on prev layer's sync
                        add_dependencies(cmp_nodes[0], [prev_comp])
                    
                    for node in cmp_nodes:
                        nodes[npu_id].append(node)
                    
                    prev_comp = cmp_nodes[-1]  # Sync node for intra-batch
                    prev_last_compute = last_compute_nodes
                
                fwd_last_comp_per_microbatch[mb] = prev_last_compute
                prev_inter_batch_compute = prev_last_compute
                fwd_full_completion_per_microbatch[mb] = prev_comp
                
                # PP SEND (if not last PP stage)
                if pp_stage != self.pp_size - 1:
                    dst_npu = npu_id + pp_stride
                    snd_node = send(npu_id, dst_npu, pp_comm_size,
                                   parents=[prev_comp],
                                   name=f"COMM_SEND_FWD_b{mb}_pp{pp_stage}")
                    nodes[npu_id].append(snd_node)
                    fwd_snd_nodes[mb] = snd_node
            
            # -------------
            # Backward pass
            # -------------
            prev_bck_comp = None
            prev_bck_rcv = None
            
            for mb in range(self.num_microbatches):
                bck_rcv_node = None
                
                # PP RECV (if not last PP stage)
                if pp_stage != self.pp_size - 1:
                    src_npu = npu_id + pp_stride
                    bck_rcv_node = receive(src_npu, npu_id, pp_comm_size,
                                          parents=[prev_bck_rcv] if prev_bck_rcv else None,
                                          name=f"COMM_RECV_BWD_b{mb}_pp{pp_stage}")
                    nodes[npu_id].append(bck_rcv_node)
                    prev_bck_rcv = bck_rcv_node
                    bwd_rcv_nodes[mb] = bck_rcv_node
                
                first_bwd_comm_of_batch = None
                
                for layer in range(layers_per_pipeline_stage):
                    current_layer = pp_stage * layers_per_pipeline_stage + layer
                    is_dense = self.model.is_dense_layer(current_layer)
                    
                    if is_dense:
                        pg_name = f"tp_{tp_group_id}_dense"
                        bck_cmp_nodes, bck_last_compute = self.model.bckwd(
                            name=f"COMP_BWD_b{mb}",
                            npu_id=npu_id,
                            layer=current_layer,
                            num_batches=B / (self.dense_dp_size * self.num_microbatches),
                            pg_name=pg_name,
                            ep_group=None
                        )
                    else:
                        bck_cmp_nodes, bck_last_compute = self.model.bckwd(
                            name=f"COMP_BWD_b{mb}",
                            npu_id=npu_id,
                            layer=current_layer,
                            num_batches=B / (self.moe_dp_size * self.num_microbatches),
                            pg_name=None,
                            ep_group=ep_group
                        )
                    
                    if layer == 0:
                        # First backward layer
                        fwd_compute_deps = fwd_last_comp_per_microbatch.get(mb, [])
                        if not isinstance(fwd_compute_deps, list):
                            fwd_compute_deps = [fwd_compute_deps] if fwd_compute_deps else []
                        
                        target_fwd = mb + offset - 1
                        fwd_snd_dep = fwd_snd_nodes.get(target_fwd)
                        
                        bck_deps = [bck_rcv_node, fwd_snd_dep] + fwd_compute_deps + [prev_bck_comp]
                        bck_deps = [d for d in bck_deps if d is not None]
                        add_dependencies(bck_cmp_nodes[0], bck_deps)
                        
                        # Track first backward comm
                        # For MoE: first node is backward_start or ep_grad_combine
                        # For Dense with TP>1: find first allreduce
                        if not is_dense and self.moe_ep_size > 1:
                            # MoE: bck_cmp_nodes[0] is backward_start
                            first_bwd_comm_of_batch = bck_cmp_nodes[0]
                        elif is_dense and self.dense_tp_size > 1:
                            # Dense: find first allreduce (ffwd_allreduce)
                            for node in bck_cmp_nodes:
                                if 'allreduce' in node.name:
                                    first_bwd_comm_of_batch = node
                                    break
                        
                        if first_bwd_comm_of_batch is not None:
                            bwd_first_comm_nodes[mb] = first_bwd_comm_of_batch
                    else:
                        add_dependencies(bck_cmp_nodes[0], [prev_bck_comp])
                    
                    for node in bck_cmp_nodes:
                        nodes[npu_id].append(node)
                    
                    prev_bck_comp = bck_cmp_nodes[-1]
                
                bwd_last_comp_per_microbatch[mb] = prev_bck_comp
                
                # Track last non-PP comm (for FWD RECV prefetch dependency)
                # Last backward layer determines this
                last_layer = pp_stage * layers_per_pipeline_stage + (layers_per_pipeline_stage - 1)
                is_last_dense = self.model.is_dense_layer(last_layer)
                
                if is_last_dense and self.dense_tp_size > 1:
                    # Last Dense: find attention_allreduce
                    for node in reversed(bck_cmp_nodes):
                        if 'allreduce' in node.name:
                            bwd_last_nonpp_comm_nodes[mb] = node
                            break
                elif not is_last_dense:
                    # Last MoE: attention_compute (no TP allreduce when TP=1)
                    # Just use the last node as sync point
                    bwd_last_nonpp_comm_nodes[mb] = prev_bck_comp
                
                # PP SEND (if not first PP stage)
                if pp_stage != 0:
                    dst_npu = npu_id - pp_stride
                    bck_snd_node = send(npu_id, dst_npu, pp_comm_size,
                                       parents=[prev_bck_comp],
                                       name=f"COMM_SEND_BWD_b{mb}_pp{pp_stage}")
                    nodes[npu_id].append(bck_snd_node)
                    bwd_snd_nodes[mb] = bck_snd_node
            
            # ------------------------------------------
            # 1F1B Dependency Anchoring
            # ------------------------------------------
            
            # 1. FWD RECV prefetch: depend on BWD's last non-PP comm
            for mb, rcv_node in fwd_rcv_nodes.items():
                if mb > offset:
                    target_b = mb - offset - 1
                    deps = []
                    target_comm = bwd_last_nonpp_comm_nodes.get(target_b)
                    if target_comm is not None:
                        deps.append(target_comm)
                    if deps:
                        add_dependencies(rcv_node, deps)
            
            # 2. BWD RECV: depend on FWD full completion
            for mb, rcv_node in bwd_rcv_nodes.items():
                target_fwd = mb + offset - 1
                if target_fwd < self.num_microbatches:
                    fwd_completion = fwd_full_completion_per_microbatch.get(target_fwd)
                    if fwd_completion:
                        add_dependencies(rcv_node, [fwd_completion])
                elif mb > 0:
                    # Tail phase: depend on prev BWD
                    add_dependencies(rcv_node, [bwd_last_comp_per_microbatch.get(mb - 1)])
            
            # 3. First comm dependencies (TP or EP based on layer type)
            for mb, first_comm in fwd_first_comm_nodes.items():
                deps = []
                if mb < offset:
                    # Prefill: depend on prev FWD SEND
                    if mb > 0:
                        deps.append(fwd_snd_nodes.get(mb - 1))
                else:
                    # Steady state: depend on BWD SEND
                    bwd_idx = mb - offset
                    deps.append(bwd_snd_nodes.get(bwd_idx))
                    deps.append(fwd_rcv_nodes.get(mb + 1))
                
                deps = [d for d in deps if d is not None]
                if deps:
                    if isinstance(first_comm, list):
                        # EP dispatch: multiple nodes
                        for node in first_comm:
                            add_dependencies(node, deps)
                    else:
                        add_dependencies(first_comm, deps)
            
            # 4. First BWD comm dependencies
            for mb, first_comm in bwd_first_comm_nodes.items():
                deps = []
                fwd_idx = mb + offset - 1
                deps.append(fwd_snd_nodes.get(fwd_idx))
                deps.append(fwd_rcv_nodes.get(mb + offset))
                
                deps = [d for d in deps if d is not None]
                if deps:
                    add_dependencies(first_comm, deps)
            
            # 5. FWD compute: depend on BWD completion
            for mb, first_comp in fwd_first_comp_nodes.items():
                if mb >= offset:
                    target_b = mb - offset
                    target_node = bwd_last_comp_per_microbatch.get(target_b)
                    if target_node is not None:
                        add_dependencies(first_comp, [target_node])
            
            # ------------------------------------------
            # DP All-Reduce (two separate ones)
            # ------------------------------------------
            if self.dense_dp_size > 1:
                # Dense DP all-reduce
                dp_dense_name = f"dp_pp{pp_stage}_tp{dense_tp_shard}_dense"
                last_mb = self.num_microbatches - 1
                dp_parents = [prev_bck_comp, bwd_snd_nodes.get(last_mb)]
                dp_parents = [p for p in dp_parents if p is not None]
                dp_dense_node = allreduce(
                    dense_dp_comm_size,
                    parents=dp_parents,
                    pg_name=dp_dense_name,
                    name=f"COMM_DP_AllReduce_dense_pp{pp_stage}"
                )
                nodes[npu_id].append(dp_dense_node)
            
            if self.moe_dp_size > 1:
                # MoE DP all-reduce
                dp_moe_name = f"dp_pp{pp_stage}_ep{moe_ep_position}_moe"
                last_mb = self.num_microbatches - 1
                # MoE DP all-reduce can depend on Dense DP all-reduce if it exists
                if self.dense_dp_size > 1:
                    dp_parents = [dp_dense_node]
                else:
                    dp_parents = [prev_bck_comp, bwd_snd_nodes.get(last_mb)]
                    dp_parents = [p for p in dp_parents if p is not None]
                dp_moe_node = allreduce(
                    moe_dp_comm_size,
                    parents=dp_parents,
                    pg_name=dp_moe_name,
                    name=f"COMM_DP_AllReduce_moe_pp{pp_stage}"
                )
                nodes[npu_id].append(dp_moe_node)
        
        return nodes
