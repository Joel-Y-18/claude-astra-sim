#!/usr/bin/env python3
"""Token-precise EP dispatch + combine microbenchmark trace generator.

Unlike MLSynth (which samples per-(src,dst) bytes from a multinomial and uses
a closed-form f_pig to split multi-hop pairs), this script enumerates every
token, samples its K destination experts, and picks a per-token forwarder for
each multi-hop destination using a greedy "free-ride" rule: prefer a mid that
is already in the token's destination set (so the A->D push exists for D's
own consumption); only fall back to a random pick from F = N(A) ∩ N(C) when
*all* of F is outside the destination set, which is the only case that bills
a residual A->D byte cost.

Each invocation writes Chakra .et traces for two variants under one phase:

  switch    - shared-switch baseline.  Always flat dispatch (A -> C every
              destination) and flat combine (C -> A inverse), regardless of
              --exp-* flags.
  expander  - real degree-8 expander on the 1D-FC network.  Both modes use
              aggregated A -> D direct + D -> C forwards on direct expander
              edges; what changes is the per-token mid selection and the
              A -> D residual billing:
                --exp-dispatch-mode  piggyback = greedy free-ride. Prefer
                                                 D ∈ F(A,C) ∩ dest_set(t) so
                                                 the A->D push already exists
                                                 for D's own consumption; bill
                                                 residual only when D ∉
                                                 dest_set, and dedupe per
                                                 (token, D).
                                     regular   = each (token, C) routed
                                                 independently. Pick D
                                                 uniformly from F(A, C); always
                                                 bill its A->D byte (no greedy,
                                                 no dedup, no buffer sharing
                                                 with D's own direct push).
                --exp-combine-mode   pbfr      = leaf C -> D + fused D -> A
                                                 in-network reduce mirror of
                                                 dispatch piggyback.
                                     regular   = same trace structure, but the
                                                 inflated residuals from the
                                                 regular routing decisions
                                                 carry through to D -> A bytes.

--phase {dispatch, combine, both} controls which collectives appear in the
trace (applies to both variants).

For phase=both, a per-rank `experts` COMP_NODE is inserted between the last
dispatch recv and the first combine send. By default (--experts-compute
sized) this node bills `N_apps[rank] * 6 * hidden_size * intermediate_size`
flops, where `N_apps[rank]` counts every (token, expert-pick) application
that lands on rank's experts (local + remote). The node depends on every
dispatch recv at this rank, and every combine send/recv depends on it — so
the simulator pays the full FFN time AFTER all incoming tokens have arrived
but BEFORE any combine traffic starts. Pass --experts-compute=none for the
historical 1 MFLOP barrier behaviour (collectives in isolation).

Per-rank `.et` files + `comm_groups.json` (single EP group) land in
`<out-dir>/<auto-name>/{switch,expander}/`. A `meta.json` next to those dirs
records the per-(variant, collective) total bytes and the full 16x16 src->dst
matrix, plus per-multi-hop-pair stats and aggregate f_pig per source.

Topology / network YAMLs (under `oric/microbench/configs/`) consumed by
`run_microbench.sh`:

  switch     -> configs/system/1D_16npus.json
                configs/network/1D_16npus_shared_switch{,_200gbps,_400gbps}.yml
  expander   -> same system JSON
                configs/network/1D_16npus_fc{,_200gbps,_400gbps}.yml
                (no --ep-routes-file / --ep-bandwidth: the trace already
                 encodes the expander topology in its sends.)

Run via the MLSynth venv (it has chakra protobufs):

    extern/MLSynth/mlsynth_venv/bin/python \\
        oric/microbench/gen_microbench.py --help
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Dict, Iterator, List, Optional, Set, Tuple

import numpy as np

# Resolve chakra protobuf path (try MLSynth venv layout first, fall back to repo).
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(_REPO_ROOT, "extern/graph_frontend/chakra/schema/protobuf"))
sys.path.insert(0, os.path.join(_REPO_ROOT, "extern/graph_frontend/chakra/src/third_party/utils"))

# pylint: disable=wrong-import-position
from et_def_pb2 import (  # type: ignore
    AttributeProto as ChakraAttr,
    GlobalMetadata,
    Node as ChakraNode,
    COMM_RECV_NODE,
    COMM_SEND_NODE,
    COMP_NODE,
)
from protolib import encodeMessage as encode_message  # type: ignore


# ---------------------------------------------------------------------------
# Chakra node helpers
# ---------------------------------------------------------------------------


# A per-rank monotonic id source; one fresh `itertools.count()` per rank
# emission feeds Chakra node ids. Aliased so signatures read as
# `idgen: IdGen` rather than `idgen: Iterator[int]` everywhere.
IdGen = Iterator[int]


def _attach_parents(node: ChakraNode, parents: Optional[List[ChakraNode]]) -> None:
    if not parents:
        return
    for p in parents:
        if p is not None:
            node.data_deps.append(p.id)


def make_compute(idgen: IdGen, name: str,
                 flops: int = 1_000_000, tensor_size: int = 1_000_000,
                 parents: Optional[List[ChakraNode]] = None) -> ChakraNode:
    """Create a compute node.

    Defaults are deliberately non-zero (1M flops + 1MB tensor) because a
    zero-duration COMP_NODE fired by every rank at tick 0 trips the
    simulator's event-queue assertion (`current_event_list.get_event_time() >
    current_time`). Same constraint the slicer documents for
    `BCKWD_b0_backward_start`.
    """
    n = ChakraNode()
    n.id = next(idgen)
    n.name = f"COMP_NODE_{name}"
    n.type = COMP_NODE
    n.attr.append(ChakraAttr(name="is_cpu_op", bool_val=False))
    n.attr.append(ChakraAttr(name="num_ops", int64_val=flops))
    n.attr.append(ChakraAttr(name="tensor_size", uint64_val=tensor_size))
    _attach_parents(n, parents)
    return n


def make_comm(idgen: IdGen, node_type: int, src: int, dst: int, size: int,
              name: str, parents: Optional[List[ChakraNode]] = None,
              ep_direct_route: bool = False) -> ChakraNode:
    """Create a COMM_SEND_NODE or COMM_RECV_NODE (chosen by node_type)."""
    is_send = node_type == COMM_SEND_NODE
    n = ChakraNode()
    n.id = next(idgen)
    n.name = f"{'COMM_SEND_NODE' if is_send else 'COMM_RECV_NODE'}_{name}"
    n.type = node_type
    n.attr.append(ChakraAttr(name="is_cpu_op", bool_val=False))
    n.attr.append(ChakraAttr(name="comm_size", int64_val=size))
    n.attr.append(ChakraAttr(name="comm_src", int32_val=src))
    n.attr.append(ChakraAttr(name="comm_dst", int32_val=dst))
    n.attr.append(ChakraAttr(name="comm_tag", int32_val=0))
    n.attr.append(ChakraAttr(name="is_ep_comm", bool_val=True))
    if ep_direct_route:
        n.attr.append(ChakraAttr(name="ep_direct_route", bool_val=True))
    # involved_dim=[True] for the 1D 16-NPU networks (both shared-switch and
    # FC-on-expander-edges). The microbench keeps a single dim, so dim 0 is
    # always the active one for EP traffic.
    inv = n.attr.add()
    inv.name = "involved_dim"
    inv.bool_list.values.append(True)
    _attach_parents(n, parents)
    return n


def make_send(idgen: IdGen, src: int, dst: int, size: int, name: str,
              parents: Optional[List[ChakraNode]] = None,
              ep_direct_route: bool = False) -> ChakraNode:
    return make_comm(idgen, COMM_SEND_NODE, src, dst, size, name,
                     parents=parents, ep_direct_route=ep_direct_route)


def make_recv(idgen: IdGen, src: int, dst: int, size: int, name: str,
              parents: Optional[List[ChakraNode]] = None,
              ep_direct_route: bool = False) -> ChakraNode:
    return make_comm(idgen, COMM_RECV_NODE, src, dst, size, name,
                     parents=parents, ep_direct_route=ep_direct_route)


# ---------------------------------------------------------------------------
# Routes / adjacency
# ---------------------------------------------------------------------------


def load_adjacency(routes_file: str, ep_size: int) -> Dict[int, Set[int]]:
    """Parse a routes JSON and return 1-hop adjacency restricted to [0, ep_size).

    Routes file format:
        {"routes": {"<src_local>": {"<dst_local>": [{"path": [...], "hops": N, "weight": w}, ...]}}}
    """
    with open(routes_file, "r") as f:
        data = json.load(f)
    routes = data.get("routes", {})
    adj: Dict[int, Set[int]] = {i: set() for i in range(ep_size)}
    for src_str, dst_map in routes.items():
        src = int(src_str)
        if src >= ep_size:
            continue
        for dst_str, route_list in dst_map.items():
            dst = int(dst_str)
            if dst >= ep_size:
                continue
            if route_list and route_list[0].get("hops") == 1:
                adj[src].add(dst)
                adj[dst].add(src)
    return adj


# ---------------------------------------------------------------------------
# Per-token routing
# ---------------------------------------------------------------------------


@dataclass
class RoutingResult:
    """Aggregated per-(src, dst, mid) byte counts derived from per-token sims.

    All counts are in *tokens* — multiply by `bytes_per_token` for wire size.
    """
    ep_size: int
    bytes_per_token: int
    # direct_count[A][D]: tokens A sends to direct neighbor D for D's own consumption
    direct_count: Dict[int, Dict[int, int]]
    # residual_count[A][D]: extra tokens A sends to D for relay only (D not in token's dest set)
    residual_count: Dict[int, Dict[int, int]]
    # forward_count[A][D][C]: tokens D forwards from A to leaf C
    forward_count: Dict[int, Dict[int, Dict[int, int]]]
    # multi_count[A][C]: tokens A sent destined for non-neighbor C (sum_D forward_count[A][D][C])
    multi_count: Dict[int, Dict[int, int]]
    # total_count[A][C]: tokens A originally targeted C (direct or multi)
    total_count: Dict[int, Dict[int, int]]
    # expert_apps_per_rank[r]: total (token, expert-pick) applications that
    # land on a rank-r expert across ALL sources (incl. r itself). One
    # token routed to two experts at r counts twice. Used to size the FFN
    # COMP_NODE between dispatch and combine in phase=both runs.
    expert_apps_per_rank: Dict[int, int]
    # per-pair stats for meta.json
    pair_stats: Dict[Tuple[int, int], Dict[str, float]]

    def direct_size(self, A: int, D: int) -> int:
        return (self.direct_count[A].get(D, 0) + self.residual_count[A].get(D, 0)) * self.bytes_per_token

    def forward_size(self, A: int, D: int, C: int) -> int:
        return self.forward_count.get(A, {}).get(D, {}).get(C, 0) * self.bytes_per_token

    def total_size(self, A: int, C: int) -> int:
        return self.total_count[A].get(C, 0) * self.bytes_per_token


def _per_source_distribution(
    src_idx: int,
    num_gpus: int,
    num_experts: int,
    distribution: str,
    rng: np.random.Generator,
    external_matrix: Optional[np.ndarray],
    dist_permutation: Optional[np.ndarray],
    dirichlet_alpha: float,
) -> np.ndarray:
    """Return a (num_experts,) probability vector for this source rank."""
    if distribution == "file" and external_matrix is not None:
        matrix_src_idx = src_idx % external_matrix.shape[0]
        original = external_matrix[matrix_src_idx].astype(np.float64)
        shuffled = original[dist_permutation]
        return shuffled / shuffled.sum()
    if distribution == "uniform":
        return rng.dirichlet([dirichlet_alpha] * num_experts)
    raise ValueError(f"unknown distribution: {distribution}")


def compute_per_token_routing(
    ep_size: int,
    num_experts: int,
    top_k: int,
    tokens_per_rank: int,
    bytes_per_token: int,
    adjacency: Dict[int, Set[int]],
    distribution: str,
    external_matrix: Optional[np.ndarray],
    dirichlet_alpha: float,
    mid_policy: str,
    seed: int,
    exp_dispatch_mode: str,
) -> RoutingResult:
    """Run the per-token routing simulation and aggregate counts.

    For each token at source A:
      * sample K experts from the per-source distribution (with replacement; we
        dedupe within a token's destination set)
      * map experts -> destination GPUs (static experts_per_gpu chunking)
      * for each unique destination GPU C in dest_set(t):
          - if C ∈ N(A): direct_count[A][C] += 1
          - else:
              F = N(A) ∩ N(C)
              if F empty: skip (will fall back to plain multi-hop on the wire)
              D = pick_forwarder(F, dest_set, exp_dispatch_mode):
                piggyback   prefer F ∩ dest_set (free ride; A->D push exists
                            for D's own consumption); fall back to F.
                regular     uniform from F (no greedy filter).
              forward_count[A][D][C] += 1
              bill A->D residual:
                piggyback   only when D ∉ dest_set, and deduped per
                            (token, D) so multiple multi-hop C's relayed
                            through the same D collapse into one A->D push.
                regular     always — every (token, C) is routed
                            independently, so the relay's A->D byte is
                            billed separately even when D also happens to
                            be a direct destination of t (no implicit
                            buffer sharing).

    The same per-token decisions feed both dispatch and combine emitters; the
    expander mode chosen here therefore drives both --exp-dispatch-mode and
    --exp-combine-mode. (Mixing across modes would model an unrealistic
    half-optimised system.)
    """
    assert num_experts % ep_size == 0, "num_experts must be divisible by ep_size"
    experts_per_gpu = num_experts // ep_size
    expert_to_gpu = np.repeat(np.arange(ep_size), experts_per_gpu)

    rng = np.random.default_rng(seed)
    py_rng = random.Random(seed ^ 0xA5A5A5A5)

    # File-mode: shuffle which distribution column maps to which expert (per layer).
    dist_permutation = None
    if distribution == "file" and external_matrix is not None:
        dist_permutation = rng.permutation(num_experts)

    direct_count: Dict[int, Dict[int, int]] = {a: defaultdict(int) for a in range(ep_size)}
    residual_count: Dict[int, Dict[int, int]] = {a: defaultdict(int) for a in range(ep_size)}
    forward_count: Dict[int, Dict[int, Dict[int, int]]] = {a: defaultdict(lambda: defaultdict(int)) for a in range(ep_size)}
    total_count: Dict[int, Dict[int, int]] = {a: defaultdict(int) for a in range(ep_size)}
    multi_count: Dict[int, Dict[int, int]] = {a: defaultdict(int) for a in range(ep_size)}
    # Per-rank expert-application count. Includes local picks (A == r) — a
    # rank's FFN compute time covers tokens it received over the wire AND
    # tokens whose source already happened to be itself. Dispatch traffic
    # only carries the remote subset, but the FFN compute block sized by
    # this counter spans both.
    expert_apps_per_rank: Dict[int, int] = {r: 0 for r in range(ep_size)}
    # Per-pair stats: hits=tokens routed to C from A; piggybackable=hit-and-mid-also-in-dest.
    pair_stats: Dict[Tuple[int, int], Dict[str, float]] = {}

    for A in range(ep_size):
        probs = _per_source_distribution(
            A, ep_size, num_experts, distribution, rng,
            external_matrix, dist_permutation, dirichlet_alpha,
        )
        # GPU-level mass for mass-weighted mid policy.
        gpu_mass = np.bincount(expert_to_gpu, weights=probs, minlength=ep_size)
        gpu_mass = gpu_mass / gpu_mass.sum()

        # Sample destinations for all T tokens at once.
        # `expert_picks` shape: (tokens_per_rank, top_k) — top_k samples per token.
        expert_picks = rng.choice(num_experts, size=(tokens_per_rank, top_k), p=probs, replace=True)
        # Per-token destination-GPU sets.
        gpu_picks = expert_to_gpu[expert_picks]  # (T, K)

        # Total (token, expert-pick) applications landing on each rank, for
        # FFN compute sizing. `np.bincount` over the flattened (T*K) array
        # avoids a Python loop and matches "every expert pick = one FFN".
        rank_app_counts = np.bincount(gpu_picks.ravel(), minlength=ep_size)
        for r in range(ep_size):
            expert_apps_per_rank[r] += int(rank_app_counts[r])

        nA = adjacency.get(A, set())
        for t in range(tokens_per_rank):
            dest_set = set(int(g) for g in gpu_picks[t])
            dest_set.discard(A)  # self-routing already lives on A; not on the wire
            if not dest_set:
                continue
            # Per-token tracking of which D's already had a residual A->D billed
            # for this token. A->D residual bytes = A pushing T's hidden vector
            # to D once, regardless of how many multi-hop C's of T relay through
            # the same D. Without this set, residual gets += once per non-direct
            # C using D as forwarder, inflating A->D bytes when a token has
            # multiple multi-hop C's that pick the same forwarder.
            residual_D_seen: Set[int] = set()
            for C in dest_set:
                total_count[A][C] += 1
                if C in nA:
                    direct_count[A][C] += 1
                    continue
                # Multi-hop pair.
                multi_count[A][C] += 1
                F = nA & adjacency.get(C, set())
                if not F:
                    # No forwarder available; let the simulator multi-hop it. We
                    # still bill this as a "direct" A->C send below for the
                    # piggyback variant (caller treats missing forwards as
                    # leftover A->C bytes).
                    continue
                # Mid selection. Piggyback prefers F ∩ dest_set (the A->D push
                # exists already for D's own consumption, so the relay rides
                # for free); regular skips that filter and picks uniformly
                # from F so every relay bills its full A->D byte.
                if exp_dispatch_mode == "piggyback":
                    F_in_S = F & dest_set
                    candidates = sorted(F_in_S) if F_in_S else sorted(F)
                else:  # regular
                    candidates = sorted(F)
                if mid_policy == "uniform":
                    D = py_rng.choice(candidates)
                else:
                    weights = np.array([gpu_mass[d] for d in candidates])
                    if weights.sum() <= 0:
                        D = py_rng.choice(candidates)
                    else:
                        D = candidates[int(rng.choice(len(candidates), p=weights / weights.sum()))]
                forward_count[A][D][C] += 1
                # Bill A->D residual. Piggyback only bills when D is not
                # already in the token's dest_set (so the A->D push exists
                # for D's own consumption and the relay rides for free)
                # and dedupes per (token, D). Regular routes each (token, C)
                # independently — the relay's A->D byte is always billed,
                # even if D is also a direct destination of t (no implicit
                # buffer sharing with D's own A->D push).
                if exp_dispatch_mode == "piggyback":
                    if D not in dest_set and D not in residual_D_seen:
                        residual_count[A][D] += 1
                        residual_D_seen.add(D)
                else:  # regular
                    residual_count[A][D] += 1

        # Per-pair stats for meta.json. Aggregate empirical f_pig is reported at
        # the per-source level (sum over all C), since residual_count is tracked
        # per-D (not per-(D,C)) so per-pair f_pig would require re-walking tokens.
        for C in range(ep_size):
            if C == A or C in nA:
                continue
            multi = multi_count[A].get(C, 0)
            if multi <= 0:
                continue
            piggyback_via = sum(forward_count[A][D].get(C, 0) for D in adjacency.get(C, set()) & nA)
            pair_stats[(A, C)] = {
                "multi_hop_tokens": multi,
                "forwarded_tokens": piggyback_via,
            }

    return RoutingResult(
        ep_size=ep_size,
        bytes_per_token=bytes_per_token,
        direct_count={a: dict(d) for a, d in direct_count.items()},
        residual_count={a: dict(d) for a, d in residual_count.items()},
        forward_count={a: {d: dict(cv) for d, cv in dv.items()} for a, dv in forward_count.items()},
        multi_count={a: dict(d) for a, d in multi_count.items()},
        total_count={a: dict(d) for a, d in total_count.items()},
        expert_apps_per_rank=expert_apps_per_rank,
        pair_stats=pair_stats,
    )


# ---------------------------------------------------------------------------
# Trace emission (per variant, per rank)
#
# Four emission primitives, each returning (sends, recvs) using the supplied
# IdGen. compose_rank chains them under a starter / combine_starter compute
# according to --phase.
#
#   emit_dispatch_flat        flat A -> C dispatch (every destination, 1 hop)
#   emit_dispatch_decomposed  expander dispatch: aggregated A -> D direct
#                             (incl. residual) + D -> C forwards on direct
#                             expander edges. Used for both --exp-dispatch-
#                             mode piggyback and regular; the byte split
#                             between direct and residual is what the mode
#                             actually changes.
#   emit_combine_flat         flat C -> A combine (inverse of dispatch_flat)
#   emit_combine_pbfr         expander combine: leaf C -> D + fused D -> A.
#                             Used for both --exp-combine-mode pbfr and
#                             regular; the routing decisions baked into
#                             RoutingResult are what change between modes.
#
# Switch is hard-wired to the two flat primitives. Both expander modes share
# the same emitter pair; what differs across modes is the per-token routing
# decisions in compute_per_token_routing (greedy free-ride + dedup vs.
# uniform F + no dedup), which feed the emitters via RoutingResult.
# ---------------------------------------------------------------------------


def emit_dispatch_flat(idgen: IdGen, rank: int, ep_size: int, R: RoutingResult,
                       starter: ChakraNode, name_prefix: str
                       ) -> Tuple[List[ChakraNode], List[ChakraNode]]:
    """Flat A->C dispatch sends; one entry per (rank, peer) with total_size > 0."""
    sends: List[ChakraNode] = []
    recvs: List[ChakraNode] = []
    for dst in range(ep_size):
        if dst == rank:
            continue
        size = R.total_size(rank, dst)
        if size > 0:
            sends.append(make_send(idgen, rank, dst, size,
                                   f"{name_prefix}_dispatch_send_to_{dst}",
                                   parents=[starter]))
    for src in range(ep_size):
        if src == rank:
            continue
        size = R.total_size(src, rank)
        if size > 0:
            recvs.append(make_recv(idgen, src, rank, size,
                                   f"{name_prefix}_dispatch_recv_from_{src}",
                                   parents=[starter]))
    return sends, recvs


def emit_dispatch_decomposed(idgen: IdGen, rank: int, ep_size: int,
                             R: RoutingResult, starter: ChakraNode,
                             name_prefix: str
                             ) -> Tuple[List[ChakraNode], List[ChakraNode]]:
    """Piggyback-decomposed dispatch.

    Step A: direct A->D (incl A->D residual) sends/recvs.
    Step B: forward D->C sends. Each forward depends ONLY on its corresponding
            direct A->D recv at D (matches MLSynth's _generate_ep_p2p_direct_piggyback
            non-invert path). Earlier versions of this script had the forward
            also depend on D's own direct sends, which over-serialised D's outbound
            traffic and inflated dispatch wall time on the simulator.
    """
    sends: List[ChakraNode] = []
    recvs: List[ChakraNode] = []
    direct_recv_cache: Dict[Tuple[int, int], ChakraNode] = {}

    for src in range(ep_size):
        for dst in range(ep_size):
            if src == dst:
                continue
            size = R.direct_size(src, dst)
            if size <= 0:
                continue
            if src == rank:
                sends.append(make_send(idgen, rank, dst, size,
                                       f"{name_prefix}_dispatch_send_to_{dst}",
                                       parents=[starter], ep_direct_route=True))
            if dst == rank:
                rcv = make_recv(idgen, src, rank, size,
                                f"{name_prefix}_dispatch_recv_from_{src}",
                                parents=[starter], ep_direct_route=True)
                recvs.append(rcv)
                direct_recv_cache[(src, rank)] = rcv

    for A, per_mid in R.forward_count.items():
        for D, per_leaf in per_mid.items():
            for C, count in per_leaf.items():
                size = count * R.bytes_per_token
                if size <= 0:
                    continue
                if D == rank:
                    dep_recv = direct_recv_cache.get((A, rank))
                    parents = [dep_recv] if dep_recv is not None else [starter]
                    sends.append(make_send(idgen, rank, C, size,
                                           f"{name_prefix}_dispatch_pig_fwd_{A}_to_{C}",
                                           parents=parents, ep_direct_route=True))
                if C == rank:
                    fwd_rcv = make_recv(idgen, D, rank, size,
                                        f"{name_prefix}_dispatch_pig_recv_{A}_via_{D}",
                                        parents=[starter], ep_direct_route=True)
                    recvs.append(fwd_rcv)

    return sends, recvs


def emit_combine_flat(idgen: IdGen, rank: int, ep_size: int, R: RoutingResult,
                      starter: ChakraNode, name_prefix: str
                      ) -> Tuple[List[ChakraNode], List[ChakraNode]]:
    """Flat C->A combine sends (inverse of dispatch byte volumes)."""
    sends: List[ChakraNode] = []
    recvs: List[ChakraNode] = []
    for dst in range(ep_size):
        if dst == rank:
            continue
        # rank == C (was dispatch receiver), dst == A (original dispatch source).
        # Combine bytes back to A == bytes A originally dispatched to rank.
        size = R.total_size(dst, rank)
        if size > 0:
            sends.append(make_send(idgen, rank, dst, size,
                                   f"{name_prefix}_combine_send_to_{dst}",
                                   parents=[starter]))
    for src in range(ep_size):
        if src == rank:
            continue
        # rank == A (original dispatcher), src == C (was dispatch receiver).
        # Combine recv from src == bytes rank originally sent to src.
        size = R.total_size(rank, src)
        if size > 0:
            recvs.append(make_recv(idgen, src, rank, size,
                                   f"{name_prefix}_combine_recv_from_{src}",
                                   parents=[starter]))
    return sends, recvs


def emit_combine_pbfr(idgen: IdGen, rank: int, ep_size: int, R: RoutingResult,
                      starter: ChakraNode, name_prefix: str
                      ) -> Tuple[List[ChakraNode], List[ChakraNode]]:
    """All-reduce-style FWD combine: leaf C->D then fused D->A.

    Step A: leaf->mid sends/recvs (per (A=root, D=mid, C=leaf) flow that
            decomposed in dispatch). Wire bytes on C->D == count * bytes_per_token.
    Step B: fused mid->root sends/recvs. Wire bytes on D->A == direct_size(A, D)
            == direct_count[A][D] + residual_count[A][D]. The fused send
            depends on all leaf recvs at this mid for this root, so the in-
            network reduce is expressed purely as a data dependency (no compute).
    """
    sends: List[ChakraNode] = []
    recvs: List[ChakraNode] = []

    fused_leaf_recvs_at_mid: Dict[int, List[ChakraNode]] = defaultdict(list)
    for A, per_mid in R.forward_count.items():
        for D, per_leaf in per_mid.items():
            for C, count in per_leaf.items():
                size = count * R.bytes_per_token
                if size <= 0:
                    continue
                if C == rank:
                    sends.append(make_send(idgen, rank, D, size,
                                           f"{name_prefix}_combine_pig_send_{C}_to_{A}_via_{D}",
                                           parents=[starter], ep_direct_route=True))
                if D == rank:
                    fwd_rcv = make_recv(idgen, C, rank, size,
                                        f"{name_prefix}_combine_pig_fwd_recv_{C}_to_{A}",
                                        parents=[starter], ep_direct_route=True)
                    recvs.append(fwd_rcv)
                    fused_leaf_recvs_at_mid[A].append(fwd_rcv)

    for A in range(ep_size):
        for D in range(ep_size):
            if A == D:
                continue
            size = R.direct_size(A, D)
            if size <= 0:
                continue
            if D == rank:
                deps = [starter] + fused_leaf_recvs_at_mid.get(A, [])
                sends.append(make_send(idgen, rank, A, size,
                                       f"{name_prefix}_combine_send_to_{A}",
                                       parents=deps, ep_direct_route=True))
            if A == rank:
                recvs.append(make_recv(idgen, D, rank, size,
                                       f"{name_prefix}_combine_recv_from_{D}",
                                       parents=[starter], ep_direct_route=True))

    return sends, recvs


# ---------------------------------------------------------------------------
# Per-variant rank emission (phase-aware composer)
# ---------------------------------------------------------------------------


VALID_PHASES = ("dispatch", "combine", "both")

# Signature shared by all four emit_* primitives.
EmitFn = Callable[[IdGen, int, int, RoutingResult, ChakraNode, str],
                  Tuple[List[ChakraNode], List[ChakraNode]]]


def compose_rank(rank: int, ep_size: int, R: RoutingResult, phase: str,
                 dispatch_emitter: EmitFn, combine_emitter: EmitFn,
                 name_prefix: str,
                 experts_flops_per_rank: Optional[Dict[int, int]] = None,
                 experts_tensor_per_rank: Optional[Dict[int, int]] = None,
                 ) -> List[ChakraNode]:
    """Compose dispatch / combine sub-traces under one phase contract.

    phase='dispatch':  starter -> dispatch sends/recvs.
    phase='combine':   starter -> combine sends/recvs (no dispatch in trace).
    phase='both':      starter -> dispatch -> experts_compute (deps=dispatch_recvs)
                       -> combine sends/recvs.

    For phase='both', `experts_compute` is sized to this rank's FFN work
    (flops = sum of expert applications × per-app flops, tensor_size =
    activation footprint) when `experts_flops_per_rank` is provided. It
    depends on every dispatch recv at this rank, and every combine send /
    recv depends on it — so the simulator pays the full FFN time after all
    incoming tokens have arrived but before any combine traffic starts.
    Falls back to a 1 MFLOP barrier if no flops are supplied (back-compat
    with --experts-compute=none).
    """
    if phase not in VALID_PHASES:
        raise ValueError(f"phase must be one of {VALID_PHASES}, got {phase!r}")

    idgen: IdGen = itertools.count()
    nodes: List[ChakraNode] = []
    starter = make_compute(idgen, f"{name_prefix}_starter")
    nodes.append(starter)

    if phase in ("dispatch", "both"):
        d_sends, d_recvs = dispatch_emitter(idgen, rank, ep_size, R, starter, name_prefix)
        nodes.extend(d_sends)
        nodes.extend(d_recvs)
    else:
        d_recvs = []  # no dispatch in trace

    if phase == "both":
        # Experts FFN compute: depends on every dispatch recv arriving, and
        # is the sole parent of every combine send/recv at this rank.
        flops = (experts_flops_per_rank or {}).get(rank, 0) or 1_000_000
        tensor = (experts_tensor_per_rank or {}).get(rank, 0) or 1_000_000
        experts_node = make_compute(idgen, f"{name_prefix}_experts",
                                    flops=flops, tensor_size=tensor,
                                    parents=d_recvs or [starter])
        nodes.append(experts_node)
        c_sends, c_recvs = combine_emitter(idgen, rank, ep_size, R, experts_node, name_prefix)
        nodes.extend(c_sends)
        nodes.extend(c_recvs)
    elif phase == "combine":
        c_sends, c_recvs = combine_emitter(idgen, rank, ep_size, R, starter, name_prefix)
        nodes.extend(c_sends)
        nodes.extend(c_recvs)

    return nodes


# ---------------------------------------------------------------------------
# Per-link byte accounting (per-(src,dst) matrix + total, for meta.json).
#
# Byte matrix M[i][j] = bytes that rank i puts on the wire towards rank j
# during a single collective. Diagonal is always 0. Total = M.sum().
#
# These mirror the four emit_* primitives, so what we record in meta exactly
# matches what shows up on the wire in the corresponding trace.
# ---------------------------------------------------------------------------


def bytes_matrix_dispatch_flat(R: RoutingResult) -> np.ndarray:
    """Flat A->C dispatch: M[A][C] = total bytes A sends directly to C."""
    M = np.zeros((R.ep_size, R.ep_size), dtype=np.int64)
    for A in range(R.ep_size):
        for C in range(R.ep_size):
            if A == C:
                continue
            M[A, C] = R.total_size(A, C)
    return M


def bytes_matrix_dispatch_decomposed(R: RoutingResult) -> np.ndarray:
    """Piggyback dispatch:
       M[A][D] += direct_size(A, D)            (A->D direct, incl. residual)
       M[D][C] += forward_count[A][D][C] * bpt (D forwards A's tokens to C).
    """
    M = np.zeros((R.ep_size, R.ep_size), dtype=np.int64)
    for A in range(R.ep_size):
        for D in range(R.ep_size):
            if A == D:
                continue
            M[A, D] += R.direct_size(A, D)
    for A, per_mid in R.forward_count.items():
        for D, per_leaf in per_mid.items():
            for C, count in per_leaf.items():
                if count <= 0:
                    continue
                M[D, C] += count * R.bytes_per_token
    return M


def bytes_matrix_combine_flat(R: RoutingResult) -> np.ndarray:
    """Flat C->A combine: M[C][A] = bytes C sends back to A == bytes A originally
    dispatched to C (byte-symmetric to dispatch_flat)."""
    M = np.zeros((R.ep_size, R.ep_size), dtype=np.int64)
    for A in range(R.ep_size):
        for C in range(R.ep_size):
            if A == C:
                continue
            M[C, A] = R.total_size(A, C)
    return M


def bytes_matrix_combine_pbfr(R: RoutingResult) -> np.ndarray:
    """In-network-reduce combine:
       M[C][D] += forward_count[A][D][C] * bpt (leaf C forwards to mid D)
       M[D][A] += direct_size(A, D)            (fused mid -> root, mirrors A->D dispatch).
    """
    M = np.zeros((R.ep_size, R.ep_size), dtype=np.int64)
    # Leaf C -> mid D bytes are the same regardless of which root A the flow
    # belongs to (one C->D wire send per (A, D, C) triple), so the outer A
    # loop just summates contributions; we don't need A on the RHS.
    for _A, per_mid in R.forward_count.items():
        for D, per_leaf in per_mid.items():
            for C, count in per_leaf.items():
                if count <= 0:
                    continue
                M[C, D] += count * R.bytes_per_token
    for A in range(R.ep_size):
        for D in range(R.ep_size):
            if A == D:
                continue
            M[D, A] += R.direct_size(A, D)
    return M


# Mode -> (emitter, byte-matrix builder) lookup, scoped per variant.
#
#   * SWITCH always uses (flat, flat). The switch is a single-stage shared
#     bus / fat-tree where every (A, C) pair is exactly one hop, so a flat
#     A->C send is the right thing on the wire.
#
#   * EXPANDER reuses the same decomposed dispatch + pbfr combine emitters
#     for both --exp-*-mode values; what differs is the RoutingResult fed
#     into them, which compute_per_token_routing builds according to
#     `exp_dispatch_mode`. The trace structure (one A->D direct send per
#     direct neighbour with aggregated bytes; one D->C forward per (A, D, C)
#     with a non-zero relay) is identical, so the trace-overhead component
#     of wall time is the same; only the per-link byte volumes differ.
SWITCH_DISPATCH = (emit_dispatch_flat, bytes_matrix_dispatch_flat)
SWITCH_COMBINE  = (emit_combine_flat,  bytes_matrix_combine_flat)
EXP_DISPATCH_MODES = {
    "regular":   (emit_dispatch_decomposed, bytes_matrix_dispatch_decomposed),
    "piggyback": (emit_dispatch_decomposed, bytes_matrix_dispatch_decomposed),
}
EXP_COMBINE_MODES = {
    "regular": (emit_combine_pbfr, bytes_matrix_combine_pbfr),
    "pbfr":    (emit_combine_pbfr, bytes_matrix_combine_pbfr),
}


def variant_emitters(variant: str, exp_dispatch_mode: str, exp_combine_mode: str):
    """Return ((dispatch_emit, dispatch_bytes), (combine_emit, combine_bytes))
    for `variant`. Switch is fixed-flat; expander reads the user-chosen modes."""
    if variant == "switch":
        return SWITCH_DISPATCH, SWITCH_COMBINE
    if variant == "expander":
        return (EXP_DISPATCH_MODES[exp_dispatch_mode],
                EXP_COMBINE_MODES[exp_combine_mode])
    raise ValueError(f"unknown variant: {variant}")


def compute_variant_bytes(R: RoutingResult, variant: str,
                          exp_dispatch_mode: str, exp_combine_mode: str,
                          phase: str) -> Dict[str, dict]:
    """Per-collective {total, matrix} for one variant under one phase.

    Returns a dict like
        {"dispatch": {"mode": "piggyback", "total": 7494000000, "matrix": [[..]] },
         "combine":  {"mode": "pbfr",      "total": 7494000000, "matrix": [[..]] }}
    Keys are present only for the collectives the phase actually emits.
    """
    (dispatch_pair, combine_pair) = variant_emitters(
        variant, exp_dispatch_mode, exp_combine_mode)
    # Mode label for meta.json: switch is always flat; expander reflects flag.
    if variant == "switch":
        d_label, c_label = "flat", "flat"
    else:
        d_label, c_label = exp_dispatch_mode, exp_combine_mode
    out: Dict[str, dict] = {}
    if phase in ("dispatch", "both"):
        M = dispatch_pair[1](R)
        out["dispatch"] = {"mode": d_label,
                           "total": int(M.sum()),
                           "matrix": M.tolist()}
    if phase in ("combine", "both"):
        M = combine_pair[1](R)
        out["combine"] = {"mode": c_label,
                          "total": int(M.sum()),
                          "matrix": M.tolist()}
    return out


# ---------------------------------------------------------------------------
# Trace writing
# ---------------------------------------------------------------------------


# The microbench always emits two variants per run: a switch baseline (always
# flat dispatch + flat combine) and an expander variant whose dispatch and
# combine modes are chosen independently via --exp-dispatch-mode and
# --exp-combine-mode (see CLI).
VARIANT_NAMES: List[str] = ["switch", "expander"]


def write_variant(out_dir: str, name: str, ep_size: int,
                  emit_fn) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for rank in range(ep_size):
        nodes = emit_fn(rank)
        path = os.path.join(out_dir, f"{name}.{rank}.et")
        with open(path, "wb") as f:
            gm = GlobalMetadata()
            # Non-empty version so encoded size > 0 (length-prefixed varint
            # treats size==0 as EOF on decode).  The exact value is irrelevant
            # to the simulator; we copy the convention used by the slicer.
            gm.version = "ep-microbench-0.1"
            encode_message(f, gm)
            for n in nodes:
                encode_message(f, n)


def write_comm_groups(out_dir: str, ep_size: int) -> None:
    os.makedirs(out_dir, exist_ok=True)
    cg = {"1": list(range(ep_size))}
    with open(os.path.join(out_dir, "comm_groups.json"), "w") as f:
        json.dump(cg, f, indent=2, sort_keys=True)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="oric/microbench/output")
    ap.add_argument("--name", default=None,
                    help="Trace name prefix. Default auto-name encodes phase "
                         "and (relevant) expander modes, e.g. "
                         "epmb_dispatch_disppb_ep16_T5120_K8_h7168_file_uniform_seedDEADBEEF.")
    # ---- DSv3-defaulted MoE parameters ----
    # Defaults match one DeepSeek-V3 microbatch dispatch:
    #   global batch=256, dp=16, num_microbatches=16, sequence_len=4096,
    #   capacity_factor=1.25 -> tokens_per_rank = seq_len * capacity = 5120
    #   K=8, num_experts=256, hidden_size=7168, bytes_per_val=2 (bf16)
    # Per-rank dispatch byte budget: 5120 * 8 * 2 * 7168 ~= 587 MB (matches
    # MLSynth's DSv3 ep_comm_size formula).
    ap.add_argument("--ep-size", type=int, default=16,
                    help="Number of ranks in the EP group (default DSv3: 16).")
    ap.add_argument("--num-experts", type=int, default=256,
                    help="Total MoE experts in the layer (default DSv3: 256).")
    ap.add_argument("--top-k", type=int, default=8,
                    help="Top-K experts per token (default DSv3: 8).")
    ap.add_argument("--tokens-per-rank", type=int, default=5120,
                    help="Unique tokens dispatched per rank in one dispatch."
                         " Default 5120 = DSv3 seq_len 4096 * capacity_factor 1.25.")
    ap.add_argument("--hidden-size", type=int, default=7168,
                    help="Token hidden size in elements (default DSv3: 7168).")
    ap.add_argument("--bytes-per-val", type=int, default=2,
                    help="Bytes per element (2 for bf16 / DSv3 default).")
    ap.add_argument("--token-distribution", choices=["file", "uniform"], default="file",
                    help="Per-rank-per-expert sampling distribution. "
                         "'file' loads --distribution-file (matches DSv3); "
                         "'uniform' uses a high-alpha Dirichlet.")
    ap.add_argument("--distribution-file",
                    default=os.path.join(_REPO_ROOT,
                                         "extern/MLSynth/distribution_files/"
                                         "traffic_matrix_256experts_per_iteration.json"),
                    help="Path to the rank-x-expert traffic matrix JSON. "
                         "Default: DSv3 256-expert matrix. "
                         "If num_experts mismatches the file, falls back to uniform.")
    ap.add_argument("--dirichlet-alpha", type=float, default=1e6,
                    help="Dirichlet alpha for the 'uniform' mode (high alpha = near-uniform).")
    ap.add_argument("--routes-file",
                    default=os.path.join(_REPO_ROOT,
                                         "oric/expander_switch_graph/expander_32n_8d_seed315/"
                                         "routes_16n_8d_min_hops_seed315_b.json"))
    ap.add_argument("--mid-policy", choices=["uniform", "mass_weighted"], default="uniform",
                    help="Per-token forwarder selection policy.")
    ap.add_argument("--seed", type=lambda s: int(s, 0), default=0xdeadbeef,
                    help="RNG seed for token-router sampling AND mid-forwarder choice. "
                         "Vary this to measure run-to-run variance under the same "
                         "distribution / parallelism (decimal or 0x... hex).")
    ap.add_argument("--phase", choices=("dispatch", "combine", "both"),
                    default="both",
                    help="Which collective(s) to emit per trace, applied to "
                         "BOTH switch and expander runs. 'dispatch' = FWD "
                         "dispatch only (no combine, no barrier). 'combine' = "
                         "FWD combine only. 'both' = dispatch then combine "
                         "serialised by a barrier compute.")
    ap.add_argument("--exp-dispatch-mode",
                    choices=("regular", "piggyback"),
                    default="piggyback",
                    help="Expander dispatch mode (default: piggyback = "
                         "optimised). Both modes emit aggregated A->D direct "
                         "+ D->C forwards on direct expander edges; the mode "
                         "controls the per-token mid selection and residual "
                         "billing. 'piggyback' applies greedy free-ride "
                         "(prefer D in F(A,C) ∩ dest_set(t), so the relay "
                         "rides for free), only bills A->D residual when D "
                         "is not already a direct destination, and dedupes "
                         "those residuals per (token, D). 'regular' picks D "
                         "uniformly from F(A, C) and bills every (token, C) "
                         "relay's A->D byte independently — no greedy, no "
                         "dedup, and no buffer sharing with D's own direct "
                         "push. Switch always uses flat dispatch.")
    ap.add_argument("--exp-combine-mode",
                    choices=("regular", "pbfr"),
                    default="pbfr",
                    help="Expander combine mode (default: pbfr = optimised). "
                         "Both modes emit leaf C->D forwards + fused D->A "
                         "returns. 'pbfr' bills D->A bytes mirroring the "
                         "dispatch piggyback push (in-network reduced); "
                         "'regular' inherits the regular dispatch routing "
                         "decisions, so D->A bytes inflate by the un-dedupped "
                         "residual count. Pair the same setting on both "
                         "flags (piggyback+pbfr or regular+regular) for a "
                         "well-defined ablation. Switch always uses flat "
                         "combine.")
    ap.add_argument("--experts-compute",
                    choices=("sized", "none"),
                    default="sized",
                    help="phase=both only: shape of the COMP_NODE between "
                         "dispatch and combine. 'sized' (default) bills each "
                         "rank N_apps * 6 * hidden * intermediate FLOPs of "
                         "FFN work, gated on every dispatch recv at that "
                         "rank. 'none' falls back to a 1 MFLOP barrier "
                         "(matches pre-experts-compute behaviour).")
    ap.add_argument("--intermediate-size", type=int, default=2048,
                    help="Expert FFN intermediate size in elements "
                         "(default DSv3 V3: 2048). FFN flops per (token, "
                         "expert) application are 6 * hidden_size * "
                         "intermediate_size, matching SwiGLU's three "
                         "matmuls (gate + up + down) at 2x flops per MAC.")
    return ap.parse_args()


def load_external_matrix(path: str, num_experts: int) -> Optional[np.ndarray]:
    """Load a traffic matrix file. Uses 'all_iterations' if available, otherwise
    averages across per-iteration matrices in 'traffic_matrices'.

    File format (see traffic_matrix_64experts_per_iteration.json):
        {"num_ranks": N, "num_experts": E, "traffic_matrices": {
            "iteration_1": [[count]*E]*N, "iteration_2": ..., "all_iterations": ...}}

    Returns a (N, E) row-stochastic probability matrix.
    """
    with open(path, "r") as f:
        data = json.load(f)
    num_ranks = data.get("num_ranks")
    nexp = data.get("num_experts")
    if nexp != num_experts:
        print(f"[warn] distribution file has {nexp} experts, microbench wants {num_experts}; "
              f"ignoring (using uniform fallback)", file=sys.stderr)
        return None
    tm = data.get("traffic_matrices", {})
    if "all_iterations" in tm:
        matrix = np.array(tm["all_iterations"], dtype=np.float64)
    else:
        # Average across per-iteration matrices.
        per_iter = [np.array(m, dtype=np.float64) for k, m in tm.items() if k.startswith("iteration_")]
        if not per_iter:
            return None
        matrix = np.mean(per_iter, axis=0)
    if matrix.shape != (num_ranks, num_experts):
        print(f"[warn] expected matrix shape ({num_ranks}, {num_experts}), got {matrix.shape}",
              file=sys.stderr)
        return None
    row_sum = matrix.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return matrix / row_sum


def main() -> int:
    args = parse_args()

    # Mode shorthand for naming + display: piggyback->pb, regular->reg, pbfr->pbfr.
    DISP_SHORT = {"regular": "reg", "piggyback": "pb"}
    COMB_SHORT = {"regular": "reg", "pbfr": "pbfr"}

    if args.name is None:
        parts = [f"epmb_{args.phase}"]
        if args.phase in ("dispatch", "both"):
            parts.append(f"disp{DISP_SHORT[args.exp_dispatch_mode]}")
        if args.phase in ("combine", "both"):
            parts.append(f"comb{COMB_SHORT[args.exp_combine_mode]}")
        if args.phase == "both":
            # Distinguish FFN-sized from barrier-only outputs so they don't
            # share an output dir under the default name.
            parts.append(f"exp{args.experts_compute}")
            if args.experts_compute == "sized":
                parts.append(f"i{args.intermediate_size}")
        parts += [
            f"ep{args.ep_size}",
            f"T{args.tokens_per_rank}",
            f"K{args.top_k}",
            f"h{args.hidden_size}",
            args.token_distribution,
            args.mid_policy,
            f"seed{args.seed:x}",
        ]
        args.name = "_".join(parts)

    # Resolve adjacency from routes file.
    adjacency = load_adjacency(args.routes_file, args.ep_size)

    # Sanity-check the expander adjacency: every non-diagonal pair should have a
    # forwarder in the seed graph, otherwise piggyback decomposition will leave
    # multi-hop pairs in place.
    no_fwd = []
    for A in range(args.ep_size):
        for C in range(args.ep_size):
            if A == C or C in adjacency.get(A, set()):
                continue
            if not (adjacency.get(A, set()) & adjacency.get(C, set())):
                no_fwd.append((A, C))
    if no_fwd:
        print(f"[warn] {len(no_fwd)} multi-hop pairs have no forwarder in N(A) ∩ N(C); "
              f"those bytes stay undecomposed on the expander variant when "
              f"--exp-dispatch-mode=piggyback.", file=sys.stderr)

    # Distribution: external matrix or pure Dirichlet/uniform.
    external_matrix = None
    if args.token_distribution == "file":
        external_matrix = load_external_matrix(args.distribution_file, args.num_experts)
        if external_matrix is None:
            print(f"[info] falling back to uniform Dirichlet because matrix didn't load", file=sys.stderr)
            args.token_distribution = "uniform"

    bytes_per_token = args.hidden_size * args.bytes_per_val

    print(f"== Microbench config ==")
    print(f"  out:        {args.out_dir}")
    print(f"  name:       {args.name}")
    print(f"  phase:      {args.phase}")
    if args.phase in ("dispatch", "both"):
        print(f"  exp disp:   {args.exp_dispatch_mode}")
    if args.phase in ("combine", "both"):
        print(f"  exp comb:   {args.exp_combine_mode}")
    print(f"  ep_size:    {args.ep_size}")
    print(f"  experts:    {args.num_experts} (top-k={args.top_k})")
    print(f"  tokens/rk:  {args.tokens_per_rank}  ({bytes_per_token} bytes/token)")
    print(f"  dist:       {args.token_distribution}")
    print(f"  mid:        {args.mid_policy}")
    print(f"  seed:       0x{args.seed:x}")
    print(f"  routes:     {os.path.relpath(args.routes_file, _REPO_ROOT)}")
    if args.phase == "both":
        print(f"  experts:    {args.experts_compute} (intermediate={args.intermediate_size})")
    print()

    # `--exp-dispatch-mode` drives the per-token mid-selection rule (greedy
    # free-ride + dedup vs uniform F + no dedup). `--exp-combine-mode` is
    # documented separately for clarity but the per-token decisions feed
    # both halves of the trace, so a half-optimised mix (e.g. dispatch
    # piggyback + combine regular) isn't a real configuration; we just
    # surface the mismatch as a warning rather than fail.
    if (args.exp_dispatch_mode, args.exp_combine_mode) not in {
            ("piggyback", "pbfr"), ("regular", "regular")}:
        print(f"[warn] --exp-dispatch-mode={args.exp_dispatch_mode} paired with "
              f"--exp-combine-mode={args.exp_combine_mode} mixes optimisation "
              f"levels; the routing decisions baked into the trace follow "
              f"--exp-dispatch-mode.", file=sys.stderr)

    R = compute_per_token_routing(
        ep_size=args.ep_size,
        num_experts=args.num_experts,
        top_k=args.top_k,
        tokens_per_rank=args.tokens_per_rank,
        bytes_per_token=bytes_per_token,
        adjacency=adjacency,
        distribution=args.token_distribution,
        external_matrix=external_matrix,
        dirichlet_alpha=args.dirichlet_alpha,
        mid_policy=args.mid_policy,
        seed=args.seed,
        exp_dispatch_mode=args.exp_dispatch_mode,
    )

    # Per-(variant, collective) byte breakdown: total + 16x16 src->dst matrix.
    # Switch is always flat; expander reads --exp-{dispatch,combine}-mode.
    # The same variant_emitters() lookup feeds both the trace generator
    # (compose_rank emitters) and the analytical byte matrix builder, so
    # meta.json exactly matches the wire bytes.
    bytes_per_variant: Dict[str, Dict[str, dict]] = {
        v: compute_variant_bytes(R, v, args.exp_dispatch_mode,
                                  args.exp_combine_mode, args.phase)
        for v in VARIANT_NAMES
    }

    print(f"== Bytes on the wire (analytical, phase={args.phase}) ==")
    for v in VARIANT_NAMES:
        for coll in ("dispatch", "combine"):
            entry = bytes_per_variant[v].get(coll)
            if entry is None:
                continue
            mode_tag = f"  (mode={entry['mode']})" if v == "expander" else ""
            print(f"  {v:9s} / {coll:8s}  {entry['total']/1e9:7.2f} GB{mode_tag}")

    # Experts FFN sizing (only used in phase=both). FLOPs per (token, expert)
    # FFN application = 6 * hidden * intermediate (SwiGLU, three matmuls,
    # 2 flops per MAC). tensor_size proxy = activation footprint (input +
    # output of the FFN per app); at DSv3 sizes this lands well above the
    # roofline crossover (peak/bw = 800 TFLOPS / 1.6 TB/s = 500 FLOPs/byte
    # vs OI ≈ 6*intermediate / bytes_per_val ~6144), so the FFN is firmly
    # compute-bound and the wall ≈ flops / peak_perf.
    flops_per_app = 6 * args.hidden_size * args.intermediate_size
    if args.experts_compute == "sized" and args.phase == "both":
        experts_flops_per_rank = {
            r: R.expert_apps_per_rank.get(r, 0) * flops_per_app
            for r in range(args.ep_size)
        }
        experts_tensor_per_rank = {
            r: R.expert_apps_per_rank.get(r, 0) * args.hidden_size * args.bytes_per_val
            for r in range(args.ep_size)
        }
        max_apps = max(experts_flops_per_rank.values()) // flops_per_app if flops_per_app else 0
        total_flops = sum(experts_flops_per_rank.values())
        print(f"  experts FFN: per-app {flops_per_app/1e9:.3f} GFLOPS  "
              f"max {max_apps} apps/rank  "
              f"total {total_flops/1e12:.2f} TFLOPS across {args.ep_size} ranks")
    else:
        experts_flops_per_rank = None
        experts_tensor_per_rank = None
        if args.phase == "both":
            print(f"  experts FFN: disabled (--experts-compute=none) -> 1 MFLOP barrier")
    print()

    # Build per-rank emitter callables for each variant via compose_rank.
    def make_emit(variant: str):
        (disp_pair, comb_pair) = variant_emitters(
            variant, args.exp_dispatch_mode, args.exp_combine_mode)
        disp, comb = disp_pair[0], comb_pair[0]
        return lambda r: compose_rank(r, args.ep_size, R, args.phase,
                                      disp, comb, "mb",
                                      experts_flops_per_rank,
                                      experts_tensor_per_rank)

    out_root = os.path.join(args.out_dir, args.name)
    for v in VARIANT_NAMES:
        out_dir = os.path.join(out_root, v)
        write_variant(out_dir, args.name, args.ep_size, make_emit(v))
        write_comm_groups(out_dir, args.ep_size)
        print(f"  wrote {v:9s} -> {os.path.relpath(out_dir, _REPO_ROOT)}/")

    # Meta dump.
    # Aggregate per-source f_pig: of all multi-hop tokens that A produced,
    # what fraction of them rode "for free" because their picked mid D was
    # also one of the token's natural destinations (not a residual relay).
    #   f_pig_aggregate[A] = (forwarded_total - residual_total) / multi_total
    # which mirrors the closed-form f_pig MLSynth computes per-(A,C) pair.
    f_pig_per_source = {}
    for A in range(args.ep_size):
        multi = sum(R.multi_count[A].values())
        forwarded = sum(
            R.forward_count.get(A, {}).get(D, {}).get(C, 0)
            for D in range(args.ep_size)
            for C in range(args.ep_size)
        )
        residual = sum(R.residual_count[A].values())
        f_pig_per_source[str(A)] = ((forwarded - residual) / multi) if multi > 0 else 0.0

    meta = {
        "name": args.name,
        "phase": args.phase,
        "variants": list(VARIANT_NAMES),
        "expander_modes": {
            "dispatch": args.exp_dispatch_mode,
            "combine":  args.exp_combine_mode,
        },
        "ep_size": args.ep_size,
        "num_experts": args.num_experts,
        "top_k": args.top_k,
        "tokens_per_rank": args.tokens_per_rank,
        "hidden_size": args.hidden_size,
        "intermediate_size": args.intermediate_size,
        "bytes_per_val": args.bytes_per_val,
        "bytes_per_token": bytes_per_token,
        "token_distribution": args.token_distribution,
        "mid_policy": args.mid_policy,
        "routes_file": os.path.relpath(args.routes_file, _REPO_ROOT),
        "seed": args.seed,
        # Per-(variant, collective) bytes. Each entry is
        # {"mode": str, "total": int, "matrix": [[int]*ep_size]*ep_size}
        # where matrix[i][j] is bytes rank i sends to rank j during that
        # collective. Only collectives that the chosen --phase actually emits
        # are present.
        "bytes": bytes_per_variant,
        "f_pig_aggregate_per_source": f_pig_per_source,
        "pair_stats": {f"{a}->{c}": s for (a, c), s in R.pair_stats.items()},
        # Experts FFN sizing (phase=both only). expert_apps_per_rank is
        # always recorded; flops_per_rank/tensor_per_rank only when sized.
        "experts": {
            "mode": args.experts_compute,
            "intermediate_size": args.intermediate_size,
            "flops_per_app": flops_per_app,
            "expert_apps_per_rank": {str(r): int(R.expert_apps_per_rank.get(r, 0))
                                     for r in range(args.ep_size)},
            "flops_per_rank": ({str(r): int(v) for r, v in experts_flops_per_rank.items()}
                               if experts_flops_per_rank is not None else None),
        },
    }
    with open(os.path.join(out_root, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)

    print(f"  wrote meta -> {os.path.relpath(os.path.join(out_root, 'meta.json'), _REPO_ROOT)}")
    print()
    print("Next: ./oric/microbench/run_microbench.sh "
          f"{os.path.relpath(out_root, _REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
