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
                                                 dest_set, and deduplicate per
                                                 (token, D).
                                     piggyback_staged = first handle direct
                                                 token destinations, then
                                                 repeatedly route any indirect
                                                 destination that has an
                                                 already reached token
                                                 destination as relay. Every
                                                 handled destination becomes
                                                 reached immediately and can
                                                 relay later destinations for
                                                 the same token. If no
                                                 remaining destination has a
                                                 reached relay, fall back to
                                                 a normal direct-neighbor
                                                 relay and bill residual.
                                     piggyback_staged_mid = same staged
                                                 policy, but when residual
                                                 fallback uses A->D->C, both
                                                 the middle relay D and
                                                 endpoint C become reached
                                                 for later destinations in
                                                 the same token.
                                     regular   = each (token, C) routed
                                                 independently. Pick D
                                                 uniformly from F(A, C); always
                                                 bill its A->D byte (no greedy,
                                                 no deduplication, no buffer sharing
                                                 with D's own direct push).
                --exp-combine-mode   pbfr      = reverse the dispatch tree and
                                                 fuse each subtree toward A.
                                                 For legacy one-relay routing
                                                 this is leaf C -> D + D -> A;
                                                 generalized routing supports
                                                 arbitrary staged tree depth.
                                     regular   = same trace structure, but the
                                                 inflated residuals from the
                                                 regular routing decisions
                                                 carry through to D -> A bytes.

--mid-policy controls how the forwarder D is picked INSIDE whichever
candidate set --exp-dispatch-mode chose (F ∩ dest_set or F). 'uniform'
(default) and 'mass_weighted' are stateless random rules; 'least_loaded'
maintains a per-(A, C, D) route counter and picks argmin (random
tie-break, incremented on every multi-hop assignment) — a local opt-in
load balancer that flattens within-source choices. 'subset_lp' splits
on the case decomposition: case 1 (F ∩ dest_set empty, every D bills
A->D residual) round-robins via the same per-(A, C, D) counter as
least_loaded; case 2/3 (free-ride available, only forward bytes are at
stake) uses weighted least-loaded against a precomputed subset-aware
LP table (see --lp-weights-file) so the realised free-ride split
converges to the LP's global min-max forward optimum.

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

This file is intentionally isolated from `oric/microbench/gen_microbench.py`.
It is the playground for generalized diameter-3 expander routing and should
not be used for the previous 16/32 expander runs.

Topology / network YAMLs (under `oric/microbench/configs/`) consumed by
the legacy runners if you explicitly generate traces from this file:

  switch     -> configs/system/1D_16npus.json
                configs/network/1D_16npus_shared_switch{,_200gbps,_400gbps}.yml
  expander   -> same system JSON
                configs/network/1D_16npus_fc{,_200gbps,_400gbps}.yml
                (no --ep-routes-file / --ep-bandwidth: the trace already
                 encodes the expander topology in its sends.)

Run via the MLSynth venv (it has chakra protobufs):

    extern/MLSynth/mlsynth_venv/bin/python \\
        oric/microbench/generalized_expander/gen_microbench_generalized.py --help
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
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np

# Resolve chakra protobuf path (try MLSynth venv layout first, fall back to repo).
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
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
              ep_direct_route: bool = False, tag: int = 0) -> ChakraNode:
    """Create a COMM_SEND_NODE or COMM_RECV_NODE (chosen by node_type).

    `tag` becomes the Chakra `comm_tag` attribute, which the ns-3 frontend uses
    (together with src, dst) as the flow-matching key. Distinct logical flows
    that share the same (src, dst) pair — e.g. a relay D's own direct dispatch
    to C and a token it forwards from origin A to C — MUST carry different tags
    or the ns-3 backend collapses them onto one queue-pair and loses callbacks
    (deadlock). We tag every flow with its logical origin/root rank; see the
    emit_* helpers. The analytical backend ignores the tag, so this is inert
    there.
    """
    is_send = node_type == COMM_SEND_NODE
    n = ChakraNode()
    n.id = next(idgen)
    n.name = f"{'COMM_SEND_NODE' if is_send else 'COMM_RECV_NODE'}_{name}"
    n.type = node_type
    n.attr.append(ChakraAttr(name="is_cpu_op", bool_val=False))
    n.attr.append(ChakraAttr(name="comm_size", int64_val=size))
    n.attr.append(ChakraAttr(name="comm_src", int32_val=src))
    n.attr.append(ChakraAttr(name="comm_dst", int32_val=dst))
    n.attr.append(ChakraAttr(name="comm_tag", int32_val=tag))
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


def forward_tag(ep_size: int, origin: int, group_idx: int) -> int:
    """Return a tag for a split forwarded flow from logical source `origin`."""
    assert group_idx < ep_size, "forward split group id exceeds tag encoding"
    return ep_size + origin * ep_size + group_idx


def make_send(idgen: IdGen, src: int, dst: int, size: int, name: str,
              parents: Optional[List[ChakraNode]] = None,
              ep_direct_route: bool = False, tag: int = 0) -> ChakraNode:
    return make_comm(idgen, COMM_SEND_NODE, src, dst, size, name,
                     parents=parents, ep_direct_route=ep_direct_route, tag=tag)


def make_recv(idgen: IdGen, src: int, dst: int, size: int, name: str,
              parents: Optional[List[ChakraNode]] = None,
              ep_direct_route: bool = False, tag: int = 0) -> ChakraNode:
    return make_comm(idgen, COMM_RECV_NODE, src, dst, size, name,
                     parents=parents, ep_direct_route=ep_direct_route, tag=tag)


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


# Subset-aware LP weight table used by --mid-policy=subset_lp.
# Key:   (source A, multi-hop dest C, sorted candidate-subset tuple).
# Value: {relay D: probability}, with probabilities summing to 1 over the
#        subset (zeros allowed; the LP can decide a relay is never used for
#        that subset).
LpWeights = Dict[Tuple[int, int, Tuple[int, ...]], Dict[int, float]]
LinkWeights = Dict[Tuple[int, int], float]
LinkCosts = Dict[Tuple[int, int], float]
LinkLoadOffsets = Dict[Tuple[int, int], float]


def load_lp_weights(path: str) -> LpWeights:
    """Load a subset-aware LP weight table written by `solve_subset_aware_lp.py`.

    The LP variable is `x[source, dest, candidate_subset, relay]`: for each
    runtime candidate set the relay probabilities sum to 1 and minimise the
    expected max physical-link load. At runtime the candidate set is exactly
    `tuple(sorted(candidates))` from the per-token mid-selection (F ∩ dest_set
    if non-empty for piggyback, else F; F for regular), so this lookup keys
    the table identically.
    """
    with open(path, "r") as f:
        data = json.load(f)
    table: LpWeights = {}
    if "sources" not in data:
        return table
    for source_entry in data["sources"]:
        source = int(source_entry["source"])
        for dest_entry in source_entry["destinations"]:
            dest = int(dest_entry["destination"])
            for subset_entry in dest_entry["subsets"]:
                subset_key = tuple(int(x) for x in subset_entry["candidate_subset"])
                relay_probs = {
                    int(relay): float(prob)
                    for relay, prob in subset_entry["relay_probabilities"].items()
                }
                table[(source, dest, subset_key)] = relay_probs
    return table


def load_link_weights(path: str) -> LinkWeights:
    """Load optional per-directed-link weights from a link-policy artifact.

    The newer scalable optimizers emit compact `link_weights` entries keyed as
    `"relay->dest"`. Generalized staged routing can use those directly for
    final-hop choices. Older subset-only tables simply return an empty dict.
    """
    with open(path, "r") as f:
        data = json.load(f)
    out: LinkWeights = {}
    for key, value in data.get("link_weights", {}).items():
        left, right = key.split("->", 1)
        out[(int(left), int(right))] = float(value)
    return out


def load_link_costs(path: str) -> LinkCosts:
    """Load per-directed-link congestion costs for weighted local balancing.

    Unlike ``link_weights`` (where a larger value means "select more often"),
    a larger ``link_costs`` value means that the edge is globally expensive.
    Runtime path tie-breaks minimize projected source-local load multiplied by
    this cost.
    """
    with open(path, "r") as f:
        data = json.load(f)
    out: LinkCosts = {}
    for key, value in data.get("link_costs", {}).items():
        left, right = key.split("->", 1)
        cost = float(value)
        if cost <= 0:
            raise ValueError(f"link cost must be positive: {key}={value}")
        out[(int(left), int(right))] = cost
    return out


def load_link_load_offsets(path: str, tokens_per_rank: int) -> LinkLoadOffsets:
    """Load uniform expected physical-edge background and scale it to runtime.

    Artifacts store a global edge-load rate per token/rank so one uniform-only
    table can be reused at a different runtime token count.  The value is a
    static expected physical load across all sources, not a live global counter.
    """
    with open(path, "r") as f:
        data = json.load(f)
    out: LinkLoadOffsets = {}
    for key, value in data.get("link_load_offset_rates", {}).items():
        left, right = key.split("->", 1)
        rate = float(value)
        if rate < 0:
            raise ValueError(f"link load offset rate must be non-negative: {key}={value}")
        out[(int(left), int(right))] = rate * tokens_per_rank
    return out


def shortest_paths_up_to(
    adjacency: Dict[int, Set[int]],
    src: int,
    dst: int,
    max_hops: int,
) -> List[List[int]]:
    """Return all shortest simple paths from src to dst with hop count <= max_hops."""
    if src == dst:
        return [[src]]
    frontier: List[List[int]] = [[src]]
    shortest: List[List[int]] = []
    for _depth in range(max_hops):
        next_frontier: List[List[int]] = []
        for path in frontier:
            node = path[-1]
            for nbr in sorted(adjacency.get(node, set())):
                if nbr in path:
                    continue
                new_path = path + [nbr]
                if nbr == dst:
                    shortest.append(new_path)
                else:
                    next_frontier.append(new_path)
        if shortest:
            return shortest
        frontier = next_frontier
    return []


def interleave_by_first_hop(paths: List[List[int]]) -> List[List[int]]:
    """Round-robin paths across their first hop.

    Example: A-b1-d13-C, A-b1-d14-C, A-b2-d25-C, A-b2-d26-C becomes
    b1/d13, b2/d25, b1/d14, b2/d26.
    """
    groups: Dict[int, List[List[int]]] = defaultdict(list)
    for path in sorted(paths):
        if len(path) < 2:
            continue
        groups[path[1]].append(path)
    ordered: List[List[int]] = []
    keys = sorted(groups)
    offset = 0
    while True:
        progressed = False
        for key in keys:
            if offset < len(groups[key]):
                ordered.append(groups[key][offset])
                progressed = True
        if not progressed:
            return ordered
        offset += 1


def interleave_by_start(paths: List[List[int]]) -> List[List[int]]:
    """Round-robin continuation paths across their already-reached start node."""
    groups: Dict[int, List[List[int]]] = defaultdict(list)
    for path in sorted(paths):
        groups[path[0]].append(path)
    ordered: List[List[int]] = []
    keys = sorted(groups)
    offset = 0
    while True:
        progressed = False
        for key in keys:
            if offset < len(groups[key]):
                ordered.append(groups[key][offset])
                progressed = True
        if not progressed:
            return ordered
        offset += 1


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
    # forward_dep_count[A][D][C][(P, stage)]: subset of forward_count[A][D][C]
    # where relay D first receives origin-A's token from prior relay P at
    # staged-forward depth `stage`.
    # Remaining forwards depend on direct A->D receipt, or starter if absent.
    forward_dep_count: Dict[int, Dict[int, Dict[int, Dict[Tuple[int, int], int]]]]
    # forward_stage_count[A][D][C][stage]: forwarded tokens on D->C grouped
    # by their depth in the token dissemination tree. Source->first-holder is
    # stage 1; the first forwarded edge is stage 2. Combine reverses these
    # groups from deepest to shallowest so arbitrary staged trees can fuse.
    forward_stage_count: Dict[int, Dict[int, Dict[int, Dict[int, int]]]]
    # Exact staged dissemination tree for each source token.
    token_tree_edges: Dict[int, Dict[int, Tuple[Tuple[int, int], ...]]]
    # Independent shortest paths for the no-reuse/full-tax baseline. One
    # token can have several paths, one per unique destination rank.
    token_noopt_paths: Dict[int, Dict[int, Tuple[Tuple[int, ...], ...]]]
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
    # Count how many token-destination routes used each staged branch.
    route_case_counts: Dict[str, int]
    # Histogram-style detail for generalized staged route choices.
    route_case_option_counts: Dict[str, Dict[str, int]]
    # Actual physical-edge token counts attributed to the staged branch and
    # hop position that emitted them. Residual source hops are recorded only
    # when a new A->D push is billed, so these counts preserve deduplication.
    route_case_edge_counts: Dict[str, Dict[Tuple[int, int], int]]
    # Maximum payload of one dependency-preserving aggregate packet.
    dependency_packet_size_bytes: int = 1024000

    def direct_size(self, A: int, D: int) -> int:
        return (self.direct_count[A].get(D, 0) + self.residual_count[A].get(D, 0)) * self.bytes_per_token

    def forward_size(self, A: int, D: int, C: int) -> int:
        return self.forward_count.get(A, {}).get(D, {}).get(C, 0) * self.bytes_per_token

    def total_size(self, A: int, C: int) -> int:
        return self.total_count[A].get(C, 0) * self.bytes_per_token


def physicalize_forwarding_overlay(
    routing: RoutingResult,
    physical_adjacency: Dict[int, Set[int]],
    active_ranks: Sequence[int],
) -> None:
    """Expand missing logical tree edges through forwarding-only ranks.

    This is used by the resilience experiment to preserve the exact routing
    decisions of its proven 16-node logical expander after a perfect matching
    is replaced by two forwarding-only physical nodes.  An unchanged logical
    edge remains one physical hop.  A removed matching edge becomes
    ``parent -> idle -> child`` through their common idle neighbour.  If the
    same token has already reached that idle on another replaced edge, the
    existing token copy is reused instead of introducing a second parent.
    """
    active = set(active_ranks)
    forwarding_only = set(range(routing.ep_size)) - active
    if not forwarding_only:
        return
    if not routing.token_tree_edges:
        raise ValueError("forwarding overlay requires retained token trees")

    rewritten: Dict[int, Dict[int, Tuple[Tuple[int, int], ...]]] = {}
    overlay_hops = 0
    for source, per_token in routing.token_tree_edges.items():
        rewritten[source] = {}
        for token, logical_edges in per_token.items():
            reached = {source}
            physical_edges: List[Tuple[int, int]] = []
            for parent, child in logical_edges:
                if parent not in reached:
                    raise ValueError("logical token-tree edges are not topological")
                if child in reached:
                    continue
                if child in physical_adjacency.get(parent, set()):
                    physical_edges.append((parent, child))
                    reached.add(child)
                    continue
                common_idle = sorted(
                    physical_adjacency.get(parent, set())
                    & physical_adjacency.get(child, set())
                    & forwarding_only
                )
                if not common_idle:
                    raise ValueError(
                        f"logical edge {parent}->{child} has no physical edge "
                        "or common forwarding-only replacement"
                    )
                idle = common_idle[0]
                if idle not in reached:
                    physical_edges.append((parent, idle))
                    reached.add(idle)
                physical_edges.append((idle, child))
                reached.add(child)
                overlay_hops += 1
            rewritten[source][token] = tuple(physical_edges)
    routing.token_tree_edges = rewritten

    # Rebuild the aggregate accounting used by generalized-tree validation so
    # it describes the physicalized trees byte-for-byte.
    direct_count: Dict[int, Dict[int, int]] = defaultdict(lambda: defaultdict(int))
    forward_count: Dict[int, Dict[int, Dict[int, int]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(int))
    )
    forward_stage_count: Dict[
        int, Dict[int, Dict[int, Dict[int, int]]]
    ] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    )
    for source, per_token in rewritten.items():
        for edges in per_token.values():
            depth = {source: 0}
            for parent, child in edges:
                child_depth = depth[parent] + 1
                depth[child] = child_depth
                if parent == source:
                    direct_count[source][child] += 1
                else:
                    forward_count[source][parent][child] += 1
                    forward_stage_count[source][parent][child][child_depth] += 1
    routing.direct_count = direct_count
    routing.residual_count = defaultdict(lambda: defaultdict(int))
    routing.forward_count = forward_count
    routing.forward_dep_count = defaultdict(
        lambda: defaultdict(
            lambda: defaultdict(lambda: defaultdict(int))
        )
    )
    routing.forward_stage_count = forward_stage_count
    routing.route_case_counts["forwarding_overlay_hops"] = (
        routing.route_case_counts.get("forwarding_overlay_hops", 0)
        + overlay_hops
    )


def _per_source_distribution(
    src_idx: int,
    num_gpus: int,
    num_experts: int,
    distribution: str,
    rng: np.random.Generator,
    external_matrix: Optional[np.ndarray],
    dist_permutation: Optional[np.ndarray],
    dirichlet_alpha: float,
    extrapolate_external_experts: bool = False,
) -> np.ndarray:
    """Return a (num_experts,) probability vector for this source rank."""
    if distribution == "file" and external_matrix is not None:
        matrix_src_idx = src_idx % external_matrix.shape[0]
        original = external_matrix[matrix_src_idx].astype(np.float64)
        if original.size != num_experts:
            if (not extrapolate_external_experts
                    or num_experts % original.size != 0):
                raise ValueError(
                    f"cannot map {original.size} file experts to {num_experts}"
                )
            # Repeat the measured expert profile across the larger expert
            # namespace, matching MLSynth's established tile/truncate
            # extrapolation. The seeded permutation below prevents each
            # repeated 64-expert block from mapping to one contiguous server.
            original = np.tile(original, num_experts // original.size)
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
    lp_weights: Optional[LpWeights] = None,
    link_weights: Optional[LinkWeights] = None,
    staged_path_policy: str = "interleaved_rr",
    max_hops: int = 3,
    source_2hop_before_relay_2hop: bool = False,
    extrapolate_external_experts: bool = False,
    link_costs: Optional[LinkCosts] = None,
    link_load_offsets: Optional[LinkLoadOffsets] = None,
    retain_token_routes: bool = True,
    expert_placement_seed: Optional[int] = None,
    expert_picks_by_source: Optional[np.ndarray] = None,
    active_ranks: Optional[Sequence[int]] = None,
) -> RoutingResult:
    """Run the per-token routing simulation and aggregate counts.

    For each token at source A:
      * sample K distinct experts from the per-source distribution
      * map experts -> destination GPUs (static experts_per_gpu chunking)
      * for each unique destination GPU C in dest_set(t):
          - if C ∈ N(A): direct_count[A][C] += 1
          - else:
              F = N(A) ∩ N(C)
              if F empty: skip (will fall back to plain multi-hop on the wire)
              candidates = candidate_set(F, dest_set, exp_dispatch_mode):
                piggyback   prefer F ∩ dest_set (free ride; A->D push exists
                            for D's own consumption); fall back to F.
                regular     F (no greedy filter).
              D = pick(candidates, mid_policy):
                uniform       random uniform pick.
                mass_weighted random pick weighted by per-rank expert mass.
                least_loaded  argmin over per-(A, C, D) route counter
                              (random tie-break); counter is incremented on
                              every multi-hop assignment, so case-1 picks
                              spread relays across F(A, C) and case-3 picks
                              spread free-ride forwards across F ∩ dest_set.
                              Reduces per-edge imbalance / link straggler at
                              the cost of one O(|F|) min per multi-hop.
                subset_lp     hybrid round-robin + subset-aware LP:
                              * case 1 (F ∩ dest_set empty, or regular
                                mode) — every D bills the same A->D
                                residual, so round-robin via the same
                                per-(A, C, D) counter as least_loaded.
                              * case 2/3 (F ∩ dest_set non-empty) —
                                weighted least-loaded against the offline
                                LP weights for the runtime
                                (A, C, sorted(F ∩ dest_set)) subset:
                                argmin of count[D] / lp_prob[D] (D's
                                with prob == 0 skipped, random
                                tie-break), increment count[D].
                              The split keeps residual-paying picks
                              evenly spread (case 1) and lets the LP
                              optimise free-ride forward placement
                              (case 2/3) without it concentrating
                              residual on its case-1 favourites.
              forward_count[A][D][C] += 1
              bill A->D residual:
                piggyback   only when D ∉ dest_set, and deduplicated per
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
    active = tuple(range(ep_size)) if active_ranks is None else tuple(active_ranks)
    if not active:
        raise ValueError("active_ranks must contain at least one physical rank")
    if len(set(active)) != len(active):
        raise ValueError("active_ranks must not contain duplicates")
    if any(rank < 0 or rank >= ep_size for rank in active):
        raise ValueError("active_ranks contains a rank outside [0, ep_size)")
    if num_experts % len(active) != 0:
        raise ValueError("num_experts must be divisible by the number of active ranks")
    experts_per_gpu = num_experts // len(active)
    expert_to_gpu = np.repeat(np.asarray(active, dtype=np.int64), experts_per_gpu)
    forwarding_only = set(range(ep_size)) - set(active)

    if expert_picks_by_source is not None:
        expected_shape = (len(active), tokens_per_rank, top_k)
        if expert_picks_by_source.shape != expected_shape:
            raise ValueError(
                f"fixed expert picks have shape {expert_picks_by_source.shape}; "
                f"expected {expected_shape}"
            )
        if np.any(expert_picks_by_source < 0) or np.any(
            expert_picks_by_source >= num_experts
        ):
            raise ValueError("fixed expert picks contain an out-of-range expert")
        if np.any(
            np.diff(np.sort(expert_picks_by_source, axis=2), axis=2) == 0
        ):
            raise ValueError("fixed expert picks contain a duplicate expert in one token")

    rng = np.random.default_rng(seed)
    route_rng = np.random.default_rng(seed ^ 0x5EED1234)
    py_rng = random.Random(seed ^ 0xA5A5A5A5)

    # Shortest-path sets depend only on the fixed topology and hop cap, not on
    # tokens or routing state. Generalized lookahead consults the same pairs
    # many times, so memoizing them removes a large amount of repeated BFS
    # work without changing path ordering or any tie-break decision.
    shortest_path_cache: Dict[Tuple[int, int, int], List[List[int]]] = {}

    def cached_shortest_paths(src: int, dst: int, hop_cap: int) -> List[List[int]]:
        key = (src, dst, hop_cap)
        paths = shortest_path_cache.get(key)
        if paths is None:
            paths = shortest_paths_up_to(adjacency, src, dst, hop_cap)
            shortest_path_cache[key] = paths
        return paths

    # File-mode: shuffle which distribution column maps to which expert (per layer).
    dist_permutation = None
    if distribution == "file" and external_matrix is not None:
        # The default deliberately retains the historical shared RNG stream.
        # An explicit placement seed makes the static expert-to-GPU placement
        # independent from token sampling and routing tie breaks.
        dist_permutation = (
            rng.permutation(num_experts)
            if expert_placement_seed is None
            else np.random.default_rng(expert_placement_seed).permutation(num_experts)
        )

    direct_count: Dict[int, Dict[int, int]] = {a: defaultdict(int) for a in range(ep_size)}
    residual_count: Dict[int, Dict[int, int]] = {a: defaultdict(int) for a in range(ep_size)}
    forward_count: Dict[int, Dict[int, Dict[int, int]]] = {a: defaultdict(lambda: defaultdict(int)) for a in range(ep_size)}
    forward_dep_count: Dict[int, Dict[int, Dict[int, Dict[Tuple[int, int], int]]]] = {
        a: defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        for a in range(ep_size)
    }
    forward_stage_count: Dict[int, Dict[int, Dict[int, Dict[int, int]]]] = {
        a: defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        for a in range(ep_size)
    }
    token_tree_edges: Dict[int, Dict[int, Tuple[Tuple[int, int], ...]]] = {
        a: {} for a in range(ep_size)
    }
    token_noopt_paths: Dict[int, Dict[int, Tuple[Tuple[int, ...], ...]]] = {
        a: {} for a in range(ep_size)
    }
    total_count: Dict[int, Dict[int, int]] = {a: defaultdict(int) for a in range(ep_size)}
    multi_count: Dict[int, Dict[int, int]] = {a: defaultdict(int) for a in range(ep_size)}
    # Per-(A, C, D) round-robin counter shared by `least_loaded` and the
    # case-1 branch of `subset_lp`. For both, picking the argmin D and
    # incrementing afterwards is the locally optimal spread when every D
    # carries the same A->D cost.
    route_load: Optional[Dict[int, Dict[int, Dict[int, int]]]] = (
        {a: defaultdict(lambda: defaultdict(int)) for a in range(ep_size)}
        if mid_policy in ("least_loaded", "subset_lp", "subset_lp_rr", "subset_lp_nosplit") else None
    )
    route_rr_next: Optional[Dict[Tuple[int, int], int]] = (
        defaultdict(int) if mid_policy in ("round_robin", "subset_lp_rr") else None
    )
    # subset_lp mid policy state: subset_load[(A, C, subset)][D] = number of
    # times D has been picked under that exact runtime candidate subset. The
    # selection rule is loads[D] / lp_prob[D] (relays with prob 0 skipped),
    # which converges to the LP's expected fractional schedule. Used only
    # for case 2/3 (F ∩ dest_set non-empty); case 1 round-robins via
    # `route_load` instead of consulting the LP weights for the full-F
    # subset (those weights concentrate residual on whichever D the LP
    # chose to balance forward against the case-2/3 free-ride slack).
    subset_load: Optional[Dict[Tuple[int, int, Tuple[int, ...]], Dict[int, int]]] = (
        {} if mid_policy in ("subset_lp", "subset_lp_rr", "subset_lp_nosplit") else None
    )
    if (mid_policy in ("subset_lp", "subset_lp_rr", "subset_lp_nosplit")
            and not (lp_weights or link_weights)):
        raise ValueError(f"--mid-policy={mid_policy} requires --lp-weights-file")
    # Per-rank expert-application count. Includes local picks (A == r) — a
    # rank's FFN compute time covers tokens it received over the wire AND
    # tokens whose source already happened to be itself. Dispatch traffic
    # only carries the remote subset, but the FFN compute block sized by
    # this counter spans both.
    expert_apps_per_rank: Dict[int, int] = {r: 0 for r in range(ep_size)}
    # Per-pair stats: hits=tokens routed to C from A; piggybackable=hit-and-mid-also-in-dest.
    pair_stats: Dict[Tuple[int, int], Dict[str, float]] = {}
    route_case_counts: Dict[str, int] = defaultdict(int)
    route_case_option_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    route_case_edge_counts: Dict[str, Dict[Tuple[int, int], int]] = defaultdict(
        lambda: defaultdict(int)
    )
    path_rr_next: Dict[Tuple[object, ...], int] = defaultdict(int)
    suffix_load: Dict[Tuple[int, int, Tuple[int, ...]], Dict[int, int]] = {}
    lookahead_policies = {"lookahead_new_onehop", "lookahead_distance_reduction"}
    local_load_policies = {
        "source_local_edge_balance",
        "source_local_edge_balance_lookahead",
        "source_local_weighted_edge_balance_lookahead",
        "source_local_weighted_edge_balance_direct_aware",
        "source_local_weighted_edge_balance_direct_first",
        "source_local_weighted_edge_balance_direct_first_fixed_background",
        "source_local_weighted_edge_balance_forwarding_aware",
        "source_local_weighted_edge_balance_optional_forwarding",
    }
    stateless_weighted_policy = (
        staged_path_policy == "stateless_weighted_sampling_lookahead"
    )
    lookahead_policies.add("source_local_edge_balance_lookahead")
    lookahead_policies.add("source_local_weighted_edge_balance_lookahead")
    lookahead_policies.add("source_local_weighted_edge_balance_direct_aware")
    lookahead_policies.add("source_local_weighted_edge_balance_direct_first")
    lookahead_policies.add(
        "source_local_weighted_edge_balance_direct_first_fixed_background"
    )
    lookahead_policies.add("source_local_weighted_edge_balance_forwarding_aware")
    lookahead_policies.add("source_local_weighted_edge_balance_optional_forwarding")
    lookahead_policies.add("stateless_weighted_sampling_lookahead")
    weighted_local_policy = (
        staged_path_policy in (
            "source_local_weighted_edge_balance_lookahead",
            "source_local_weighted_edge_balance_direct_aware",
            "source_local_weighted_edge_balance_direct_first",
            "source_local_weighted_edge_balance_direct_first_fixed_background",
            "source_local_weighted_edge_balance_forwarding_aware",
            "source_local_weighted_edge_balance_optional_forwarding",
        )
    )
    if (weighted_local_policy or stateless_weighted_policy) and not link_costs:
        raise ValueError(
            f"{staged_path_policy} requires link_costs"
        )
    fixed_background_policy = (
        staged_path_policy in {
            "source_local_weighted_edge_balance_direct_first_fixed_background",
            "source_local_weighted_edge_balance_forwarding_aware",
            "source_local_weighted_edge_balance_optional_forwarding",
        }
    )
    forwarding_aware_policy = (
        staged_path_policy in {
            "source_local_weighted_edge_balance_forwarding_aware",
            "source_local_weighted_edge_balance_optional_forwarding",
        }
    )
    optional_forwarding_policy = (
        staged_path_policy
        == "source_local_weighted_edge_balance_optional_forwarding"
    )
    if fixed_background_policy and not link_load_offsets:
        raise ValueError(f"{staged_path_policy} requires link_load_offsets")
    direct_first_policies = {
        "source_local_weighted_edge_balance_direct_first",
        "source_local_weighted_edge_balance_direct_first_fixed_background",
    }
    joint_onehop_policies = {
        "interleaved_rr_joint_onehop_weighted",
        "interleaved_rr_joint_onehop_least_loaded",
        "source_local_weighted_edge_balance_direct_aware",
        "source_local_weighted_edge_balance_direct_first",
        "source_local_weighted_edge_balance_direct_first_fixed_background",
    }
    online_edge_load: Dict[Tuple[int, int], int] = defaultdict(int)

    # Runtime-friendly topology representation. For 64 nodes these are single
    # machine-word masks; Python integers naturally extend the same logic to
    # larger expanders. The two-hop masks are topology-only and precomputed.
    node_bits = [1 << node for node in range(ep_size)]
    neighbor_masks = [
        sum(node_bits[neighbor] for neighbor in adjacency.get(node, set()))
        for node in range(ep_size)
    ]
    within_two_masks: List[int] = []
    for node in range(ep_size):
        mask = node_bits[node] | neighbor_masks[node]
        for neighbor in adjacency.get(node, set()):
            mask |= neighbor_masks[neighbor]
        within_two_masks.append(mask)

    for logical_source, A in enumerate(active):
        # Runtime-deployable shadow state: GPU A owns this table and updates it
        # only for dissemination trees rooted at A.  It deliberately cannot
        # observe traffic originated by any other GPU.  This lets us test a
        # load-aware policy without accidentally giving the router a shared
        # global link-load oracle (``online_edge_load`` below is retained only
        # for the explicitly named centralized-oracle experiment).
        source_local_edge_load: Optional[Dict[Tuple[int, int], int]] = (
            defaultdict(int) if staged_path_policy in local_load_policies else None
        )

        def projected_edge_cost(edge: Tuple[int, int]) -> float:
            """Source-private projected load, biased by a static global cost."""
            assert source_local_edge_load is not None
            return (
                ((link_load_offsets or {}).get(edge, 0.0)
                 + source_local_edge_load[edge] + 1)
                * (link_costs or {}).get(edge, 1.0)
            )

        def static_path_cost(path: List[int]) -> float:
            """Stateless additive cost for a candidate physical path."""
            return sum(
                (link_costs or {}).get((src, dst), 1.0)
                for src, dst in zip(path, path[1:])
            )

        def sample_inverse_cost(costs: List[float]) -> int:
            """Sample an index with probability proportional to 1 / cost."""
            if not costs:
                raise ValueError("cannot sample an empty cost list")
            weights = [1.0 / max(cost, 1e-12) for cost in costs]
            threshold = py_rng.random() * sum(weights)
            cumulative = 0.0
            for index, weight in enumerate(weights):
                cumulative += weight
                if threshold <= cumulative:
                    return index
            return len(weights) - 1

        def projected_path_score(
            path: List[int],
        ) -> Tuple[float, float, Tuple[int, ...]]:
            if weighted_local_policy:
                projected = [
                    projected_edge_cost((src, dst))
                    for src, dst in zip(path, path[1:])
                ]
            else:
                assert source_local_edge_load is not None
                projected = [
                    float(source_local_edge_load[(src, dst)] + 1)
                    for src, dst in zip(path, path[1:])
                ]
            return max(projected), sum(projected), tuple(path)

        if expert_picks_by_source is None:
            probs = _per_source_distribution(
                logical_source, len(active), num_experts, distribution, rng,
                external_matrix, dist_permutation, dirichlet_alpha,
                extrapolate_external_experts,
            )
        else:
            fixed_picks = np.asarray(
                expert_picks_by_source[logical_source], dtype=np.int64
            )
            probs = np.bincount(
                fixed_picks.ravel(), minlength=num_experts
            ).astype(np.float64)
            probs /= probs.sum()
        # GPU-level mass for mass-weighted mid policy.
        gpu_mass = np.bincount(expert_to_gpu, weights=probs, minlength=ep_size)
        gpu_mass = gpu_mass / gpu_mass.sum()

        # Sample destinations for all T tokens at once: each token's K
        # picks are K *distinct* experts drawn without replacement, weighted
        # by `probs`. Real top-K routers (DSv3, Mixtral, Qwen, …) take the K
        # highest-scoring experts per token, which by definition has no
        # repeats; sampling with replacement would shrink the effective
        # dest_set and skew case-1 statistics. We use the Gumbel-Max trick
        # (`top-K of log p + Gumbel(0)`) — provably the K-of-N
        # weighted-without-replacement marginal distribution and one
        # vectorised numpy call instead of a per-token Python loop.
        if expert_picks_by_source is not None:
            expert_picks = fixed_picks
        elif (distribution == "file" and extrapolate_external_experts
                and external_matrix is not None
                and external_matrix.shape[1] < num_experts):
            # A dense Gumbel matrix is prohibitive for 32K experts. Draw from
            # the tiled distribution and reject duplicate experts within each
            # token. Sequential rejection is the same weighted-without-
            # replacement distribution as Gumbel top-k, while using O(T*K)
            # samples rather than O(T*E) samples.
            expert_picks = rng.choice(
                num_experts,
                size=(tokens_per_rank, top_k),
                replace=True,
                p=probs,
            )
            duplicate_rows = np.flatnonzero(
                np.array([
                    len(set(int(value) for value in row)) != top_k
                    for row in expert_picks
                ])
            )
            for token in duplicate_rows:
                seen: Set[int] = set()
                for position in range(top_k):
                    expert = int(expert_picks[token, position])
                    while expert in seen:
                        expert = int(rng.choice(num_experts, p=probs))
                    expert_picks[token, position] = expert
                    seen.add(expert)
        else:
            gumbel = -np.log(-np.log(rng.uniform(
                low=1e-30, high=1.0,
                size=(tokens_per_rank, num_experts),
            )))
            scores = np.log(probs + 1e-30)[None, :] + gumbel
            expert_picks = np.argpartition(-scores, top_k - 1, axis=1)[:, :top_k]
        # Per-token destination-GPU sets.
        gpu_picks = expert_to_gpu[expert_picks]  # (T, K)

        # Total (token, expert-pick) applications landing on each rank, for
        # FFN compute sizing. `np.bincount` over the flattened (T*K) array
        # avoids a Python loop and matches "every expert pick = one FFN".
        rank_app_counts = np.bincount(gpu_picks.ravel(), minlength=ep_size)
        for r in range(ep_size):
            expert_apps_per_rank[r] += int(rank_app_counts[r])

        nA = adjacency.get(A, set())
        # Exact no-opt traces revisit the same (source, destination) pair for
        # many tokens. Cache its ordered shortest paths for this source; this
        # preserves the round-robin sequence while avoiding repeated graph
        # searches during large HGX trace generation.
        noopt_ordered_paths: Dict[int, List[List[int]]] = {}

        def set_mask(nodes: Set[int]) -> int:
            mask = 0
            for node in nodes:
                mask |= node_bits[node]
            return mask

        def holder_distance_masks(holders: Set[int]) -> Tuple[int, int]:
            one_hop = 0
            within_two = 0
            for holder in holders:
                one_hop |= neighbor_masks[holder]
                within_two |= within_two_masks[holder]
            return one_hop, within_two

        def lookahead_scores(
            added_nodes: Tuple[int, ...],
            remaining_mask: int,
            current_one_hop: int,
            current_within_two: int,
        ) -> Tuple[int, int]:
            """Return newly-one-hop count and total remaining-hop reduction."""
            added_one_hop = current_one_hop
            added_within_two = current_within_two
            for node in added_nodes:
                added_one_hop |= neighbor_masks[node]
                added_within_two |= within_two_masks[node]

            old_distance_two = remaining_mask & current_within_two & ~current_one_hop
            old_distance_three = remaining_mask & ~current_within_two & ~current_one_hop
            new_distance_one = remaining_mask & added_one_hop
            new_distance_two = remaining_mask & added_within_two & ~new_distance_one
            newly_one_hop = new_distance_one & ~current_one_hop
            distance_reduction = (
                2 * (old_distance_three & new_distance_one).bit_count()
                + (old_distance_two & new_distance_one).bit_count()
                + (old_distance_three & new_distance_two).bit_count()
            )
            return newly_one_hop.bit_count(), distance_reduction

        def choose_relay(C: int, candidates: List[int], is_case1: bool) -> int:
            """Pick a relay according to the configured mid policy."""
            if mid_policy == "uniform":
                return py_rng.choice(candidates)
            if mid_policy == "round_robin":
                key = (A, C)
                idx = route_rr_next[key] % len(candidates)
                route_rr_next[key] += 1
                return candidates[idx]
            if mid_policy == "mass_weighted":
                weights = np.array([gpu_mass[d] for d in candidates])
                if weights.sum() <= 0:
                    return py_rng.choice(candidates)
                return candidates[int(rng.choice(len(candidates), p=weights / weights.sum()))]
            if mid_policy == "least_loaded":
                loads = route_load[A][C]
                min_load = min(loads[d] for d in candidates)
                tied = [d for d in candidates if loads[d] == min_load]
                relay = py_rng.choice(tied)
                loads[relay] += 1
                return relay

            # subset_lp / subset_lp_rr / subset_lp_nosplit
            use_lp = (mid_policy == "subset_lp_nosplit") or (not is_case1)
            if not use_lp:
                if mid_policy == "subset_lp_rr":
                    key = (A, C)
                    idx = route_rr_next[key] % len(candidates)
                    route_rr_next[key] += 1
                    return candidates[idx]
                loads = route_load[A][C]
                min_load = min(loads[d] for d in candidates)
                tied = [d for d in candidates if loads[d] == min_load]
                relay = py_rng.choice(tied)
                loads[relay] += 1
                return relay

            subset_key = tuple(candidates)
            relay_probs = lp_weights.get((A, C, subset_key))
            if relay_probs is None:
                # Degree-8 artifacts historically serialized every candidate
                # subset. That representation is exponential and impossible
                # for degree-64 HGX graphs. The serialized probabilities were
                # simply per-link weights normalized within the runtime
                # subset, so derive the exact same distribution on demand
                # when only the compact link-weight table is present.
                raw = {
                    d: max((link_weights or {}).get((d, C), 0.0), 0.0)
                    for d in candidates
                }
                total = sum(raw.values())
                if total <= 0:
                    return py_rng.choice(candidates)
                relay_probs = {
                    d: weight / total
                    for d, weight in raw.items()
                    if weight > 1e-12
                }
            positive = [d for d in candidates if relay_probs.get(d, 0.0) > 1e-12]
            if len(positive) == 1:
                return positive[0]
            full_key = (A, C, subset_key)
            loads = subset_load.get(full_key)
            if loads is None:
                loads = {d: 0 for d in positive}
                subset_load[full_key] = loads
            best_score = min(loads[d] / relay_probs[d] for d in positive)
            tied = [
                d for d in positive
                if loads[d] / relay_probs[d] - best_score <= 1e-12
            ]
            relay = py_rng.choice(tied)
            loads[relay] += 1
            return relay

        def weighted_choice_for_final_link(C: int, candidates: List[int]) -> int:
            """Choose a final-hop relay into C using subset or link weights."""
            if len(candidates) == 1:
                return candidates[0]
            subset_key = tuple(sorted(candidates))
            relay_probs = (lp_weights or {}).get((A, C, subset_key))
            if relay_probs:
                positive = [d for d in candidates if relay_probs.get(d, 0.0) > 1e-12]
                if positive:
                    full_key = (A, C, subset_key)
                    loads = suffix_load.get(full_key)
                    if loads is None:
                        loads = {d: 0 for d in positive}
                        suffix_load[full_key] = loads
                    best_score = min(loads[d] / relay_probs[d] for d in positive)
                    tied = [
                        d for d in positive
                        if loads[d] / relay_probs[d] - best_score <= 1e-12
                    ]
                    relay = py_rng.choice(tied)
                    loads[relay] += 1
                    return relay
            link_probs = [max((link_weights or {}).get((d, C), 0.0), 0.0) for d in candidates]
            total = sum(link_probs)
            if total > 0:
                relay_probs = {
                    d: link_probs[idx] / total
                    for idx, d in enumerate(candidates)
                    if link_probs[idx] > 1e-12
                }
                full_key = (A, C, subset_key)
                loads = suffix_load.get(full_key)
                if loads is None:
                    loads = {d: 0 for d in relay_probs}
                    suffix_load[full_key] = loads
                best_score = min(loads[d] / relay_probs[d] for d in relay_probs)
                tied = [
                    d for d in relay_probs
                    if loads[d] / relay_probs[d] - best_score <= 1e-12
                ]
                relay = py_rng.choice(tied)
                loads[relay] += 1
                return relay
            key = ("weighted_fallback_rr", A, C, subset_key)
            idx = path_rr_next[key] % len(candidates)
            path_rr_next[key] += 1
            return candidates[idx]

        def choose_path_interleaved(
            key: Tuple[object, ...],
            paths: List[List[int]],
            by_start: bool,
        ) -> List[int]:
            ordered = interleave_by_start(paths) if by_start else interleave_by_first_hop(paths)
            idx = path_rr_next[key] % len(ordered)
            path_rr_next[key] += 1
            return ordered[idx]

        def choose_path_firsthop_weighted(
            key: Tuple[object, ...],
            paths: List[List[int]],
            by_start: bool,
        ) -> List[int]:
            by_first: Dict[int, List[List[int]]] = defaultdict(list)
            for path in sorted(paths):
                # Round-robin the first physical hop of the continuation.
                # For free 2-hop paths [reached, mid, dest], this selects
                # `mid`, so there is no remaining weighted second-hop choice.
                by_first[path[1]].append(path)
            first_hops = sorted(by_first)
            idx = path_rr_next[key] % len(first_hops)
            path_rr_next[key] += 1
            first = first_hops[idx]
            local = by_first[first]
            if len(local[0]) >= 3:
                final_relays = sorted({path[-2] for path in local})
                chosen_final = weighted_choice_for_final_link(local[0][-1], final_relays)
                weighted = [path for path in local if path[-2] == chosen_final]
                if weighted:
                    return weighted[0]
            local_idx = path_rr_next[key + ("local", first)] % len(local)
            path_rr_next[key + ("local", first)] += 1
            return local[local_idx]

        def choose_generalized_path(
            key: Tuple[object, ...],
            paths: List[List[int]],
            by_start: bool = False,
        ) -> List[int]:
            if staged_path_policy == "firsthop_rr_weighted":
                return choose_path_firsthop_weighted(key, paths, by_start)
            if stateless_weighted_policy:
                ordered = sorted(paths)
                return ordered[
                    sample_inverse_cost([static_path_cost(path) for path in ordered])
                ]
            if staged_path_policy in local_load_policies:
                return min(paths, key=projected_path_score)
            # The one-hop-only weighted policy deliberately shares this full
            # path round-robin with the unweighted policy. Its weights are
            # consulted only by the free one-hop branch.
            return choose_path_interleaved(key, paths, by_start)

        active_tree_edges: List[Tuple[int, int]] = []

        def emit_path_for_token(
            path: List[int],
            route_case: str,
            reached: Set[int],
            reached_from: Dict[int, Optional[int]],
            reached_stage: Dict[int, int],
            residual_D_seen: Set[int],
        ) -> None:
            """Emit counts for one physical path carrying origin A's token."""
            if len(path) < 2:
                return
            start = path[0]
            if start == A:
                first = path[1]
                if first not in residual_D_seen:
                    residual_count[A][first] += 1
                    route_case_edge_counts[f"{route_case}_hop1"][(A, first)] += 1
                    residual_D_seen.add(first)
                    active_tree_edges.append((A, first))
                    online_edge_load[(A, first)] += 1
                    if source_local_edge_load is not None:
                        source_local_edge_load[(A, first)] += 1
                reached.add(first)
                reached_from[first] = None
                reached_stage[first] = 0
                edge_start = 1
            else:
                edge_start = 0

            for idx in range(edge_start, len(path) - 1):
                src = path[idx]
                dst = path[idx + 1]
                forward_count[A][src][dst] += 1
                active_tree_edges.append((src, dst))
                online_edge_load[(src, dst)] += 1
                if source_local_edge_load is not None:
                    source_local_edge_load[(src, dst)] += 1
                edge_stage = reached_stage.get(src, 0) + 2
                forward_stage_count[A][src][dst][edge_stage] += 1
                route_case_edge_counts[f"{route_case}_hop{idx + 1}"][(src, dst)] += 1
                parent_relay = reached_from.get(src)
                if parent_relay is not None:
                    forward_dep_count[A][src][dst][
                        (parent_relay, reached_stage[src])
                    ] += 1
                reached.add(dst)
                reached_from[dst] = src
                reached_stage[dst] = reached_stage.get(src, 0) + 1

        for t in range(tokens_per_rank):
            active_tree_edges = []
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

            if exp_dispatch_mode == "regular_generalized":
                noopt_paths: List[Tuple[int, ...]] = []
                for C in sorted(dest_set):
                    total_count[A][C] += 1
                    if C in nA:
                        direct_count[A][C] += 1
                    else:
                        multi_count[A][C] += 1
                    ordered = noopt_ordered_paths.get(C)
                    if ordered is None:
                        paths = cached_shortest_paths(A, C, max_hops)
                        ordered = interleave_by_first_hop(paths) if paths else []
                        noopt_ordered_paths[C] = ordered
                    if not ordered:
                        route_case_counts["unresolved"] += 1
                        continue
                    key = ("noopt", A, C)
                    path = ordered[path_rr_next[key] % len(ordered)]
                    path_rr_next[key] += 1
                    noopt_paths.append(tuple(path))
                    route_case_counts[f"noopt_{len(path) - 1}hop"] += 1
                    for hop, (src, dst) in enumerate(zip(path, path[1:]), 1):
                        route_case_edge_counts[f"noopt_hop{hop}"][(src, dst)] += 1
                if retain_token_routes:
                    token_noopt_paths[A][t] = tuple(noopt_paths)
                continue

            if exp_dispatch_mode == "piggyback_generalized":
                reached: Set[int] = set()
                reached_from: Dict[int, Optional[int]] = {}
                reached_stage: Dict[int, int] = {}
                remaining: Set[int] = set()
                # The direct-aware policy must preserve generalized BATON's
                # direct-first construction invariant.  Direct destinations
                # may choose a weighted source or depth-one relay parent, but
                # every direct destination must be reached before an indirect
                # destination is considered.  Otherwise an early indirect
                # decision sees only a prefix of the direct relay set and the
                # apparent extra parent freedom removes choices downstream.
                deferred_indirect: Set[int] = set()
                for C in sorted(dest_set):
                    total_count[A][C] += 1
                    if staged_path_policy in direct_first_policies:
                        if C in nA:
                            remaining.add(C)
                        else:
                            multi_count[A][C] += 1
                            deferred_indirect.add(C)
                    elif staged_path_policy in joint_onehop_policies:
                        # Keep source-neighbor destinations pending. They may
                        # later choose either A or an already reached holder as
                        # their parent without changing the number of physical
                        # tree edges.
                        if C not in nA:
                            multi_count[A][C] += 1
                        remaining.add(C)
                    elif C in nA:
                        direct_count[A][C] += 1
                        active_tree_edges.append((A, C))
                        online_edge_load[(A, C)] += 1
                        if source_local_edge_load is not None:
                            source_local_edge_load[(A, C)] += 1
                        route_case_edge_counts["direct_hop1"][(A, C)] += 1
                        reached.add(C)
                        reached_from[C] = None
                        reached_stage[C] = 0
                        route_case_counts["direct"] += 1
                    else:
                        multi_count[A][C] += 1
                        remaining.add(C)

                while remaining or deferred_indirect:
                    if not remaining:
                        # All direct destinations are now present in `reached`.
                        # Begin the unchanged indirect lookahead phase with the
                        # complete direct-relay candidate set.
                        remaining, deferred_indirect = deferred_indirect, set()
                    # Stage 1: a reached node is already adjacent to the
                    # destination. This is the single-link free-relay case.
                    best_C: Optional[int] = None
                    best_candidates: List[int] = []
                    selected_new_one_hop = 0
                    selected_distance_reduction = 0
                    lookahead_one_hop_options: List[Tuple[int, int, int, List[int]]] = []
                    sampled_relay: Optional[int] = None
                    if staged_path_policy in lookahead_policies:
                        holders = reached | {A}
                        current_one_hop, current_within_two = holder_distance_masks(holders)
                        remaining_mask = set_mask(remaining)
                    for C in sorted(remaining):
                        candidates = sorted(reached & adjacency.get(C, set()))
                        if staged_path_policy in joint_onehop_policies and C in nA:
                            # Only depth-one holders may replace the source,
                            # which caps a reparented direct destination at
                            # dispatch-tree depth two. A is always available.
                            candidates = [
                                relay for relay in candidates
                                if reached_stage.get(relay, 0) == 0
                            ]
                            candidates = sorted(set(candidates) | {A})
                        if not candidates:
                            continue
                        if staged_path_policy in lookahead_policies:
                            future_mask = remaining_mask & ~node_bits[C]
                            new_one_hop, distance_reduction = lookahead_scores(
                                (C,), future_mask, current_one_hop, current_within_two
                            )
                            lookahead_one_hop_options.append(
                                (new_one_hop, distance_reduction, C, candidates)
                            )
                        elif best_C is None or len(candidates) > len(best_candidates):
                            best_C = C
                            best_candidates = candidates
                    if lookahead_one_hop_options:
                        score_index = (
                            0 if staged_path_policy == "lookahead_new_onehop" else 1
                        )
                        best_score = max(option[score_index]
                                         for option in lookahead_one_hop_options)
                        tied = sorted(
                            option for option in lookahead_one_hop_options
                            if option[score_index] == best_score
                        )
                        key = ("lookahead1", staged_path_policy, A)
                        if stateless_weighted_policy:
                            joint_choices = [
                                (option, relay)
                                for option in tied
                                for relay in sorted(option[3])
                            ]
                            joint_costs = [
                                (link_costs or {}).get((relay, option[2]), 1.0)
                                for option, relay in joint_choices
                            ]
                            selected, sampled_relay = joint_choices[
                                sample_inverse_cost(joint_costs)
                            ]
                            route_case_option_counts[
                                "stateless_weighted_sampling"
                            ]["one_hop_joint_choices"] += len(joint_choices)
                        elif weighted_local_policy:
                            # Preserve lookahead's coverage objective. Among
                            # equally useful destinations, prefer the one whose
                            # best available final link has the lowest weighted
                            # projected source-local load.
                            selected = min(
                                tied,
                                key=lambda option: (
                                    min(
                                        projected_edge_cost((relay, option[2]))
                                        for relay in option[3]
                                    ),
                                    option[2],
                                ),
                            )
                        else:
                            selected = tied[path_rr_next[key] % len(tied)]
                            path_rr_next[key] += 1
                        selected_new_one_hop, selected_distance_reduction, best_C, best_candidates = selected
                        route_case_option_counts["lookahead_runtime"][
                            "one_hop_destinations_scored"
                        ] += len(lookahead_one_hop_options)

                    # Forwarding-only ranks begin a token tree without a copy
                    # of the token, so the ordinary one-hop-first traversal
                    # almost never reaches them. Static link costs can balance
                    # only among actions exposed by the traversal; they cannot
                    # select an idle relay that is not yet a holder. When an
                    # idle neighbour of the source can reach an outstanding
                    # destination, expose source->idle->destination as a
                    # competing action. It is selected only when its maximum
                    # weighted projected edge load is strictly lower than the
                    # best currently available one-hop action. Once seeded,
                    # the idle rank participates in the unchanged reached-set
                    # traversal and may serve more destinations for that token.
                    idle_seed_action: Optional[Tuple[int, int]] = None
                    if forwarding_only and forwarding_aware_policy and remaining:
                        idle_actions = [
                            (projected_path_score([A, idle, C]), idle, C)
                            for idle in sorted(nA & forwarding_only)
                            if idle not in reached
                            for C in sorted(remaining & adjacency.get(idle, set()))
                            if not optional_forwarding_policy or C not in nA
                        ]
                        if idle_actions:
                            if optional_forwarding_policy:
                                competitive_idle_actions = []
                                for idle_score, idle, idle_C in idle_actions:
                                    active_alternatives = []
                                    for relay in sorted(
                                        (nA & adjacency.get(idle_C, set()))
                                        - forwarding_only
                                    ):
                                        path = (
                                            [relay, idle_C]
                                            if relay in reached
                                            else [A, relay, idle_C]
                                        )
                                        active_alternatives.append(
                                            projected_path_score(path)
                                        )
                                    if (
                                        not active_alternatives
                                        or idle_score <= min(active_alternatives)
                                    ):
                                        competitive_idle_actions.append(
                                            (idle_score, idle, idle_C)
                                        )
                                if competitive_idle_actions:
                                    _score, idle, idle_C = min(
                                        competitive_idle_actions
                                    )
                                    idle_seed_action = (idle, idle_C)
                            else:
                                idle_score, idle, idle_C = min(idle_actions)
                                if best_C is None:
                                    idle_seed_action = (idle, idle_C)
                                else:
                                    best_one_hop_score = min(
                                        projected_edge_cost((relay, best_C))
                                        for relay in best_candidates
                                    )
                                    if idle_score[0] < best_one_hop_score:
                                        idle_seed_action = (idle, idle_C)
                    if idle_seed_action is not None:
                        idle, idle_C = idle_seed_action
                        emit_path_for_token(
                            [A, idle, idle_C], "forwarding_only_seed", reached,
                            reached_from, reached_stage, residual_D_seen,
                        )
                        remaining.remove(idle_C)
                        route_case_counts["forwarding_only_seed"] += 1
                        route_case_option_counts["forwarding_only_seed"][
                            f"idle_rank={idle}"
                        ] += 1
                        continue
                    if best_C is not None:
                        reached_size_before = len(reached)
                        if sampled_relay is not None:
                            relay = sampled_relay
                        elif len(best_candidates) == 1:
                            relay = best_candidates[0]
                        elif staged_path_policy == "interleaved_rr_joint_onehop_least_loaded":
                            minimum = min(
                                online_edge_load[(candidate, best_C)]
                                for candidate in best_candidates
                            )
                            tied = [
                                candidate for candidate in best_candidates
                                if online_edge_load[(candidate, best_C)] == minimum
                            ]
                            key = ("joint_onehop_least_loaded", A, best_C,
                                   tuple(best_candidates))
                            relay = tied[path_rr_next[key] % len(tied)]
                            path_rr_next[key] += 1
                        elif stateless_weighted_policy:
                            ordered_candidates = sorted(best_candidates)
                            relay = ordered_candidates[sample_inverse_cost([
                                (link_costs or {}).get((candidate, best_C), 1.0)
                                for candidate in ordered_candidates
                            ])]
                            route_case_option_counts[
                                "stateless_weighted_sampling"
                            ]["one_hop_relay_choices"] += len(ordered_candidates)
                        elif staged_path_policy in local_load_policies:
                            relay_score = (
                                (lambda candidate: projected_edge_cost(
                                    (candidate, best_C)
                                ))
                                if weighted_local_policy
                                else (lambda candidate: float(
                                    source_local_edge_load[(candidate, best_C)]
                                ))
                            )
                            minimum = min(relay_score(candidate)
                                          for candidate in best_candidates)
                            tied = [
                                candidate for candidate in best_candidates
                                if relay_score(candidate) == minimum
                            ]
                            key = ("source_local_free1", A, best_C,
                                   tuple(best_candidates))
                            relay = tied[path_rr_next[key] % len(tied)]
                            path_rr_next[key] += 1
                        elif (
                            staged_path_policy in (
                                "firsthop_rr_weighted",
                                "interleaved_rr_onehop_weighted",
                                "interleaved_rr_joint_onehop_weighted",
                            )
                            and (lp_weights or link_weights)
                        ):
                            relay = weighted_choice_for_final_link(best_C, best_candidates)
                        elif staged_path_policy in (
                            "interleaved_rr",
                            "interleaved_rr_onehop_weighted",
                            "interleaved_rr_joint_onehop_weighted",
                            "lookahead_new_onehop",
                            "lookahead_distance_reduction",
                        ):
                            key = ("free1", A, best_C, tuple(best_candidates))
                            idx = path_rr_next[key] % len(best_candidates)
                            path_rr_next[key] += 1
                            relay = best_candidates[idx]
                        else:
                            relay = choose_relay(best_C, best_candidates, is_case1=False)
                        if staged_path_policy in joint_onehop_policies and best_C in nA:
                            if relay == A:
                                direct_count[A][best_C] += 1
                                active_tree_edges.append((A, best_C))
                                online_edge_load[(A, best_C)] += 1
                                if source_local_edge_load is not None:
                                    source_local_edge_load[(A, best_C)] += 1
                                route_case_edge_counts["direct_hop1"][(A, best_C)] += 1
                                reached.add(best_C)
                                reached_from[best_C] = None
                                reached_stage[best_C] = 0
                                route_case_option_counts["direct_parent"]["source"] += 1
                            else:
                                parent_stage = reached_stage.get(relay, 0)
                                emit_path_for_token(
                                    [relay, best_C], "direct_relay", reached,
                                    reached_from, reached_stage, residual_D_seen,
                                )
                                route_case_option_counts["direct_parent"][
                                    "reached_relay"
                                ] += 1
                                route_case_option_counts["direct_parent"][
                                    f"parent_stage={parent_stage}"
                                ] += 1
                            route_case_option_counts["direct_parent"][
                                f"candidates={len(best_candidates)}"
                            ] += 1
                            remaining.remove(best_C)
                            route_case_counts["direct"] += 1
                            continue
                        attribution_case = (
                            "free_1hop_multiple_relays"
                            if len(best_candidates) > 1
                            else "free_1hop_single_relay"
                        )
                        emit_path_for_token(
                            [relay, best_C], attribution_case, reached, reached_from,
                            reached_stage, residual_D_seen,
                        )
                        remaining.remove(best_C)
                        route_case_counts["free_1hop"] += 1
                        route_case_option_counts["free_1hop"][f"relays={len(best_candidates)}"] += 1
                        route_case_option_counts["free_1hop"][
                            f"reached_nodes={reached_size_before}"
                        ] += 1
                        route_case_option_counts["free_1hop"][
                            f"reached_nodes={reached_size_before},relays={len(best_candidates)}"
                        ] += 1
                        route_case_option_counts["free_1hop"]["chosen_relay_hops_to_dest=1"] += 1
                        if staged_path_policy in lookahead_policies:
                            route_case_option_counts["lookahead_one_hop"][
                                f"newly_enabled_one_hop={selected_new_one_hop}"
                            ] += 1
                            route_case_option_counts["lookahead_one_hop"][
                                f"distance_reduction={selected_distance_reduction}"
                            ] += 1
                        continue

                    # Look ahead across both source and reached-relay two-hop
                    # routes. Every candidate costs two physical links; only
                    # the intermediate and destination affect future reach.
                    if staged_path_policy in lookahead_policies:
                        holders = reached | {A}
                        current_one_hop, current_within_two = holder_distance_masks(holders)
                        remaining_mask = set_mask(remaining)
                        actions: List[Tuple[int, int, int, int, Tuple[int, ...]]] = []
                        for C in sorted(remaining):
                            future_mask = remaining_mask & ~node_bits[C]
                            for mid in sorted(adjacency.get(C, set())):
                                starts = tuple(sorted(holders & adjacency.get(mid, set())))
                                if not starts:
                                    continue
                                new_one_hop, distance_reduction = lookahead_scores(
                                    (mid, C), future_mask,
                                    current_one_hop, current_within_two,
                                )
                                actions.append(
                                    (new_one_hop, distance_reduction, C, mid, starts)
                                )
                        route_case_option_counts["lookahead_runtime"][
                            "two_hop_candidates_evaluated"
                        ] += len(actions)
                        if actions:
                            score_index = (
                                0 if staged_path_policy == "lookahead_new_onehop" else 1
                            )
                            best_score = max(action[score_index] for action in actions)
                            tied = sorted(
                                action for action in actions
                                if action[score_index] == best_score
                            )
                            action_key = ("lookahead2", staged_path_policy, A)
                            selected = tied[path_rr_next[action_key] % len(tied)]
                            sampled_start: Optional[int] = None
                            if stateless_weighted_policy:
                                joint_choices = [
                                    (action, start)
                                    for action in tied
                                    for start in action[4]
                                ]
                                joint_costs = [
                                    static_path_cost([
                                        start, action[3], action[2]
                                    ])
                                    for action, start in joint_choices
                                ]
                                selected, sampled_start = joint_choices[
                                    sample_inverse_cost(joint_costs)
                                ]
                                route_case_option_counts[
                                    "stateless_weighted_sampling"
                                ]["two_hop_joint_choices"] += len(joint_choices)
                            elif staged_path_policy in local_load_policies:
                                def action_load_score(
                                    action: Tuple[int, int, int, int, Tuple[int, ...]]
                                ) -> Tuple[float, float, Tuple[int, ...]]:
                                    _new, _reduction, destination, middle, starts = action
                                    best_start = min(
                                        starts,
                                        key=lambda holder: projected_path_score(
                                            [holder, middle, destination]
                                        ),
                                    )
                                    score = projected_path_score(
                                        [best_start, middle, destination]
                                    )
                                    return score[0], score[1], (
                                        destination, middle, best_start
                                    )

                                selected = min(tied, key=action_load_score)
                            else:
                                path_rr_next[action_key] += 1
                            new_one_hop, distance_reduction, best_C, mid, starts = selected
                            start_key = (
                                "lookahead2_start", staged_path_policy, A,
                                best_C, mid, starts,
                            )
                            if sampled_start is not None:
                                start = sampled_start
                            elif staged_path_policy in local_load_policies:
                                start = min(
                                    starts,
                                    key=lambda holder: projected_path_score(
                                        [holder, mid, best_C]
                                    ),
                                )
                            else:
                                start = starts[path_rr_next[start_key] % len(starts)]
                                path_rr_next[start_key] += 1
                            route_case = "residual_2hop" if start == A else "free_2hop"
                            emit_path_for_token(
                                [start, mid, best_C], route_case, reached,
                                reached_from, reached_stage, residual_D_seen,
                            )
                            remaining.remove(best_C)
                            route_case_counts[route_case] += 1
                            route_case_option_counts[route_case]["paths=lookahead_selected"] += 1
                            route_case_option_counts[route_case][
                                "chosen_relay_hops_to_dest=1"
                            ] += 1
                            route_case_option_counts["lookahead_two_hop"][
                                f"newly_enabled_one_hop={new_one_hop}"
                            ] += 1
                            route_case_option_counts["lookahead_two_hop"][
                                f"distance_reduction={distance_reduction}"
                            ] += 1
                            route_case_option_counts["lookahead_two_hop"][
                                f"starting_holders={len(starts)}"
                            ] += 1
                            continue

                    # Optional ordering experiment: pay an unreached 2-hop
                    # residual from A before using a 2-hop continuation from a
                    # reached relay. This tests whether expanding from source
                    # earlier reduces later byte tax.
                    if source_2hop_before_relay_2hop:
                        best_C = None
                        best_paths = []
                        for C in sorted(remaining):
                            paths = [
                                path for path in cached_shortest_paths(A, C, 2)
                                if len(path) == 3
                            ]
                            if paths and (
                                best_C is None or len(paths) > len(best_paths)
                            ):
                                best_C = C
                                best_paths = paths
                        if best_C is not None:
                            path = choose_generalized_path(
                                ("residual", A, best_C, 2), best_paths, by_start=False)
                            emit_path_for_token(path, "residual_2hop", reached, reached_from,
                                                reached_stage, residual_D_seen)
                            remaining.remove(best_C)
                            route_case_counts["residual_2hop"] += 1
                            route_case_option_counts["residual_2hop"][f"paths={len(best_paths)}"] += 1
                            route_case_option_counts["residual_2hop"][f"first_hops={len({p[1] for p in best_paths})}"] += 1
                            route_case_option_counts["residual_2hop"]["chosen_relay_hops_to_dest=1"] += 1
                            continue

                    # Stage 2: a reached node is two hops away from the
                    # destination. The continuation path is free from A's
                    # perspective but consumes two physical links.
                    best_paths: List[List[int]] = []
                    best_C = None
                    for C in sorted(remaining):
                        paths: List[List[int]] = []
                        for relay in sorted(reached):
                            for path in cached_shortest_paths(relay, C, 2):
                                if len(path) == 3:
                                    paths.append(path)
                        if paths and (
                            best_C is None or len(paths) > len(best_paths)
                        ):
                            best_C = C
                            best_paths = paths
                    if best_C is not None:
                        path = choose_generalized_path(
                            ("free2", A, best_C), best_paths, by_start=True)
                        emit_path_for_token(path, "free_2hop", reached, reached_from,
                                            reached_stage, residual_D_seen)
                        remaining.remove(best_C)
                        route_case_counts["free_2hop"] += 1
                        route_case_option_counts["free_2hop"][f"paths={len(best_paths)}"] += 1
                        route_case_option_counts["free_2hop"][f"start_relays={len({p[0] for p in best_paths})}"] += 1
                        route_case_option_counts["free_2hop"][f"mid_relays={len({p[1] for p in best_paths})}"] += 1
                        route_case_option_counts["free_2hop"]["chosen_relay_hops_to_dest=2"] += 1
                        continue

                    # Stage 3: no currently reached relay can help. Pay a
                    # residual shortest path from A, capped at max_hops.
                    residual_options: List[Tuple[int, int, int, List[List[int]]]] = []
                    for C in sorted(remaining):
                        paths = cached_shortest_paths(A, C, max_hops)
                        if not paths:
                            continue
                        hops = len(paths[0]) - 1
                        residual_options.append((hops, -len(paths), C, paths))
                    if not residual_options:
                        for C in sorted(remaining):
                            route_case_counts["unresolved"] += 1
                            remaining.remove(C)
                        break
                    hops, _neg_count, best_C, best_paths = min(residual_options)
                    path = choose_generalized_path(
                        ("residual", A, best_C, hops), best_paths, by_start=False)
                    emit_path_for_token(path, f"residual_{hops}hop", reached, reached_from,
                                        reached_stage, residual_D_seen)
                    remaining.remove(best_C)
                    route_case_counts[f"residual_{hops}hop"] += 1
                    route_case_option_counts[f"residual_{hops}hop"][f"paths={len(best_paths)}"] += 1
                    if hops >= 2:
                        route_case_option_counts[f"residual_{hops}hop"][f"first_hops={len({p[1] for p in best_paths})}"] += 1
                    if hops >= 3:
                        route_case_option_counts[f"residual_{hops}hop"][f"final_relays={len({p[-2] for p in best_paths})}"] += 1
                        route_case_option_counts[f"residual_{hops}hop"]["chosen_relay_hops_to_dest=1"] += 1
                    elif hops == 2:
                        route_case_option_counts[f"residual_{hops}hop"]["chosen_relay_hops_to_dest=1"] += 1
                if retain_token_routes:
                    token_tree_edges[A][t] = tuple(active_tree_edges)
                continue

            if exp_dispatch_mode in ("piggyback_staged", "piggyback_staged_mid"):
                reached: Set[int] = set()
                reached_from: Dict[int, Optional[int]] = {}
                reached_stage: Dict[int, int] = {}
                remaining: Set[int] = set()
                for C in sorted(dest_set):
                    total_count[A][C] += 1
                    if C in nA:
                        direct_count[A][C] += 1
                        route_case_counts["direct"] += 1
                        route_case_edge_counts["direct_hop1"][(A, C)] += 1
                        reached.add(C)
                        reached_from[C] = None
                        reached_stage[C] = 0
                    else:
                        multi_count[A][C] += 1
                        remaining.add(C)

                while remaining:
                    best_C: Optional[int] = None
                    best_candidates: List[int] = []
                    is_case1 = False
                    for C in sorted(remaining):
                        candidates = sorted(reached & adjacency.get(C, set()))
                        if candidates and (
                            best_C is None or len(candidates) > len(best_candidates)
                        ):
                            best_C = C
                            best_candidates = candidates

                    if best_C is None:
                        # No reached relay exists yet. Pay one residual hop
                        # for the remaining destination with the largest direct
                        # common-relay set, then let it unlock later routes.
                        scored = [
                            (len(nA & adjacency.get(C, set())), -C, C)
                            for C in remaining
                        ]
                        _, _, best_C = max(scored)
                        best_candidates = sorted(nA & adjacency.get(best_C, set()))
                        is_case1 = True

                    if not best_candidates:
                        remaining.remove(best_C)
                        reached.add(best_C)
                        continue

                    D = choose_relay(best_C, best_candidates, is_case1)
                    forward_count[A][D][best_C] += 1
                    if is_case1:
                        route_case = "residual_2hop"
                        route_case_option_counts[route_case][
                            f"relays={len(best_candidates)}"
                        ] += 1
                        route_case_edge_counts[f"{route_case}_hop2"][
                            (D, best_C)
                        ] += 1
                    else:
                        route_case = "free_1hop"
                        route_case_option_counts[route_case][
                            f"relays={len(best_candidates)}"
                        ] += 1
                        route_case_option_counts[route_case][
                            f"reached_nodes={len(reached)}"
                        ] += 1
                        route_case_edge_counts[f"{route_case}_hop1"][
                            (D, best_C)
                        ] += 1
                    route_case_counts[route_case] += 1
                    forward_stage_count[A][D][best_C][
                        reached_stage.get(D, 0) + 2
                    ] += 1
                    parent_relay = reached_from.get(D)
                    if parent_relay is not None:
                        forward_dep_count[A][D][best_C][
                            (parent_relay, reached_stage[D])
                        ] += 1
                    if D not in reached and D not in residual_D_seen:
                        residual_count[A][D] += 1
                        if is_case1:
                            route_case_edge_counts[
                                "residual_2hop_hop1"
                            ][(A, D)] += 1
                        residual_D_seen.add(D)
                    if is_case1 and exp_dispatch_mode == "piggyback_staged_mid":
                        reached.add(D)
                        reached_from[D] = None
                        reached_stage[D] = 0
                    remaining.remove(best_C)
                    reached.add(best_C)
                    reached_from[best_C] = D
                    reached_stage[best_C] = reached_stage.get(D, 0) + 1
                continue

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
                # for free); regular always uses F so every relay bills its
                # full A->D byte. is_case1 tags the "no free-ride available"
                # path so policies that distinguish residual-paying picks
                # from free-ride picks (subset_lp) can branch on it.
                if exp_dispatch_mode in ("piggyback", "piggyback_staged", "piggyback_staged_mid"):
                    F_in_S = F & dest_set
                    is_case1 = not F_in_S
                    candidates = sorted(F) if is_case1 else sorted(F_in_S)
                else:  # regular
                    is_case1 = True
                    candidates = sorted(F)
                D = choose_relay(C, candidates, is_case1)
                forward_count[A][D][C] += 1
                forward_stage_count[A][D][C][2] += 1
                # Bill A->D residual. Piggyback only bills when D is not
                # already in the token's dest_set (so the A->D push exists
                # for D's own consumption and the relay rides for free)
                # and deduplicates per (token, D). Regular routes each (token, C)
                # independently — the relay's A->D byte is always billed,
                # even if D is also a direct destination of t (no implicit
                # buffer sharing with D's own A->D push).
                if exp_dispatch_mode in ("piggyback", "piggyback_staged"):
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
        forward_dep_count={
            a: {
                d: {c: dict(pv) for c, pv in cv.items()}
                for d, cv in dv.items()
            }
            for a, dv in forward_dep_count.items()
        },
        forward_stage_count={
            a: {
                d: {c: dict(sv) for c, sv in cv.items()}
                for d, cv in dv.items()
            }
            for a, dv in forward_stage_count.items()
        },
        token_tree_edges=token_tree_edges,
        token_noopt_paths=token_noopt_paths,
        multi_count={a: dict(d) for a, d in multi_count.items()},
        total_count={a: dict(d) for a, d in total_count.items()},
        expert_apps_per_rank=expert_apps_per_rank,
        pair_stats=pair_stats,
        route_case_counts=dict(route_case_counts),
        route_case_option_counts={
            case: dict(counts)
            for case, counts in route_case_option_counts.items()
        },
        route_case_edge_counts={
            case: dict(counts)
            for case, counts in route_case_edge_counts.items()
        },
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
#   emit_combine_pbfr         legacy expander combine: leaf C -> D + fused D -> A.
#                             Used for both --exp-combine-mode pbfr and
#                             regular; the routing decisions baked into
#                             RoutingResult are what change between modes.
#   emit_combine_generalized  reverse arbitrary staged dispatch trees and
#                             fuse from deepest stage toward the source.
#
# Switch is hard-wired to the two flat primitives. Both expander modes share
# the same emitter pair; what differs across modes is the per-token routing
# decisions in compute_per_token_routing (greedy free-ride + deduplication vs.
# uniform F + no deduplication), which feed the emitters via RoutingResult.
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
            # origin of this flow is the sender (rank); tag = origin.
            sends.append(make_send(idgen, rank, dst, size,
                                   f"{name_prefix}_dispatch_send_to_{dst}",
                                   parents=[starter], tag=rank))
    for src in range(ep_size):
        if src == rank:
            continue
        size = R.total_size(src, rank)
        if size > 0:
            recvs.append(make_recv(idgen, src, rank, size,
                                   f"{name_prefix}_dispatch_recv_from_{src}",
                                   parents=[starter], tag=src))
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
    forward_recv_cache: Dict[Tuple[int, int, int, int], List[ChakraNode]] = {}

    for src in range(ep_size):
        for dst in range(ep_size):
            if src == dst:
                continue
            size = R.direct_size(src, dst)
            if size <= 0:
                continue
            if src == rank:
                # direct A->D flow; origin is the sender A (== rank), tag = A.
                sends.append(make_send(idgen, rank, dst, size,
                                       f"{name_prefix}_dispatch_send_to_{dst}",
                                       parents=[starter], ep_direct_route=True,
                                       tag=rank))
            if dst == rank:
                rcv = make_recv(idgen, src, rank, size,
                                f"{name_prefix}_dispatch_recv_from_{src}",
                                parents=[starter], ep_direct_route=True,
                                tag=src)
                recvs.append(rcv)
                direct_recv_cache[(src, rank)] = rcv

    for A, per_mid in R.forward_count.items():
        for D, per_leaf in per_mid.items():
            for C, count in per_leaf.items():
                if count <= 0:
                    continue
                if C == rank:
                    dep_counts = R.forward_dep_count.get(A, {}).get(D, {}).get(C, {})
                    direct_count = count - sum(dep_counts.values())
                    recv_groups: List[Tuple[int, str]] = []
                    if direct_count > 0:
                        recv_groups.append((direct_count, "direct"))
                    for (parent_relay, parent_stage), dep_count in sorted(dep_counts.items()):
                        if dep_count > 0:
                            recv_groups.append((dep_count, f"via_{parent_relay}_s{parent_stage}"))
                    for group_idx, (group_count, group_name) in enumerate(recv_groups):
                        size = group_count * R.bytes_per_token
                        fwd_rcv = make_recv(
                            idgen, D, rank, size,
                            f"{name_prefix}_dispatch_pig_recv_{A}_via_{D}_{group_name}_dep{group_idx}",
                            parents=[starter], ep_direct_route=True,
                            tag=forward_tag(ep_size, A, group_idx),
                        )
                        recvs.append(fwd_rcv)
                        stage = 1 if group_name == "direct" else int(group_name.rsplit("s", 1)[1]) + 1
                        forward_recv_cache.setdefault((A, D, rank, stage), []).append(fwd_rcv)

    for A, per_mid in R.forward_count.items():
        for D, per_leaf in per_mid.items():
            for C, count in per_leaf.items():
                if count <= 0:
                    continue
                if D == rank:
                    dep_counts = R.forward_dep_count.get(A, {}).get(D, {}).get(C, {})
                    direct_count = count - sum(dep_counts.values())
                    send_groups: List[Tuple[int, List[ChakraNode]]] = []
                    if direct_count > 0:
                        dep_recv = direct_recv_cache.get((A, rank))
                        send_groups.append(
                            (direct_count, [dep_recv] if dep_recv is not None else [starter])
                        )
                    for (parent_relay, parent_stage), dep_count in sorted(dep_counts.items()):
                        if dep_count <= 0:
                            continue
                        dep_recv = forward_recv_cache.get((A, parent_relay, rank, parent_stage))
                        send_groups.append(
                            (dep_count, dep_recv if dep_recv else [starter])
                        )
                    for group_idx, (group_count, parents) in enumerate(send_groups):
                        size = group_count * R.bytes_per_token
                        # forwarded flow D->C; origin is A (!= relay D), tag
                        # also includes the dependency split to keep send/recv
                        # matching unambiguous in ASTRA.
                        # This separates it from D's own direct dispatch to C
                        # (tag = D) on the shared (D, C) ns-3 queue pair.
                        sends.append(make_send(idgen, rank, C, size,
                                               f"{name_prefix}_dispatch_pig_fwd_{A}_to_{C}_dep{group_idx}",
                                               parents=parents, ep_direct_route=True,
                                               tag=forward_tag(ep_size, A, group_idx)))

    return sends, recvs


def token_tree_tag(source: int, token: int, path: int = 0) -> int:
    """Stable int32 tag for exact token-tree/path traffic."""
    tag = source * 1_000_000 + token * 16 + path
    if tag >= (1 << 31) or path >= 16:
        raise ValueError("token-tree tag encoding exceeded")
    return tag


def token_tree_rank_index(
    R: RoutingResult,
) -> Tuple[
    Dict[int, List[Tuple[int, int, int, int]]],
    Dict[int, List[Tuple[int, int, int, int]]],
]:
    """Index exact tree edges once instead of rescanning all tokens per rank."""
    cached = getattr(R, "_token_tree_rank_index", None)
    if cached is not None:
        return cached
    incoming: Dict[int, List[Tuple[int, int, int, int]]] = defaultdict(list)
    outgoing: Dict[int, List[Tuple[int, int, int, int]]] = defaultdict(list)
    for source, per_token in R.token_tree_edges.items():
        for token, edges in per_token.items():
            for parent, child in edges:
                record = (source, token, parent, child)
                incoming[child].append(record)
                outgoing[parent].append(record)
    cached = (incoming, outgoing)
    setattr(R, "_token_tree_rank_index", cached)
    return cached


def emit_dispatch_generalized_tree(
    idgen: IdGen, rank: int, ep_size: int, R: RoutingResult,
    starter: ChakraNode, name_prefix: str,
) -> Tuple[List[ChakraNode], List[ChakraNode]]:
    """Exact staged dispatch: each token waits only for its parent token."""
    sends: List[ChakraNode] = []
    recvs: List[ChakraNode] = []
    incoming: Dict[Tuple[int, int, int], ChakraNode] = {}
    incoming_by_rank, outgoing_by_rank = token_tree_rank_index(R)
    for source, token, parent, child in incoming_by_rank.get(rank, []):
        tag = token_tree_tag(source, token)
        key = (source, token, child)
        if key in incoming:
            raise ValueError(f"generalized token tree has two parents for {key}")
        recv = make_recv(
            idgen, parent, child, R.bytes_per_token,
            f"{name_prefix}_dispatch_tree_recv_A{source}_t{token}_from_{parent}",
            parents=[starter], ep_direct_route=True, tag=tag,
        )
        incoming[key] = recv
        recvs.append(recv)
    for source, token, parent, child in outgoing_by_rank.get(rank, []):
        tag = token_tree_tag(source, token)
        if parent == source:
            dependencies = [starter]
        else:
            parent_recv = incoming.get((source, token, parent))
            if parent_recv is None:
                raise ValueError(
                    "generalized forward has no parent receive: "
                    f"A={source} t={token} {parent}->{child}"
                )
            dependencies = [parent_recv]
        sends.append(make_send(
            idgen, parent, child, R.bytes_per_token,
            f"{name_prefix}_dispatch_tree_send_A{source}_t{token}_to_{child}",
            parents=dependencies, ep_direct_route=True, tag=tag,
        ))
    return sends, recvs


def generalized_stage_groups(
    R: RoutingResult,
) -> Dict[int, Dict[int, Dict[int, Dict[int, int]]]]:
    """Return source->stage->parent->child token counts for a BATON tree.

    Stage 1 contains source edges (direct destinations plus paid residual
    first hops); later stages come from the generalized router's recorded
    forward-stage counts.  This is a compact, byte-exact representation used
    by large fault sweeps where retaining one Chakra node per routed token is
    impractical.
    """
    groups: Dict[int, Dict[int, Dict[int, Dict[int, int]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    )
    for source in range(R.ep_size):
        for child in range(R.ep_size):
            if source == child:
                continue
            count = R.direct_count.get(source, {}).get(child, 0)
            count += R.residual_count.get(source, {}).get(child, 0)
            if count:
                groups[source][1][source][child] += count
    for source, per_parent in R.forward_stage_count.items():
        for parent, per_child in per_parent.items():
            for child, per_stage in per_child.items():
                for stage, count in per_stage.items():
                    if count:
                        groups[source][stage][parent][child] += count
    return groups


def generalized_stage_tag(
    ep_size: int, source: int, stage: int, parent: int, child: int
) -> int:
    tag = (((source * 8 + stage) * ep_size + parent) * ep_size + child)
    if tag >= (1 << 31):
        raise ValueError("stage-aggregate tag encoding exceeded int32")
    return tag


def emit_dispatch_generalized_stages(
    idgen: IdGen, rank: int, ep_size: int, R: RoutingResult,
    starter: ChakraNode, name_prefix: str,
) -> Tuple[List[ChakraNode], List[ChakraNode]]:
    """Emit byte-exact BATON traffic aggregated by source, edge, and stage."""
    sends: List[ChakraNode] = []
    recvs: List[ChakraNode] = []
    groups = generalized_stage_groups(R)
    receives: Dict[Tuple[int, int], List[ChakraNode]] = defaultdict(list)
    for source, per_stage in groups.items():
        for stage in sorted(per_stage):
            for parent, per_child in per_stage[stage].items():
                for child, count in per_child.items():
                    size = count * R.bytes_per_token
                    tag = generalized_stage_tag(ep_size, source, stage, parent, child)
                    if child == rank:
                        recv = make_recv(
                            idgen, parent, child, size,
                            f"{name_prefix}_dispatch_stage{stage}_A{source}_from_{parent}",
                            parents=[starter], ep_direct_route=True, tag=tag,
                        )
                        receives[(source, stage)].append(recv)
                        recvs.append(recv)
                    if parent == rank:
                        dependencies = [starter]
                        if stage > 1:
                            dependencies += receives.get((source, stage - 1), [])
                        sends.append(make_send(
                            idgen, parent, child, size,
                            f"{name_prefix}_dispatch_stage{stage}_A{source}_to_{child}",
                            parents=dependencies, ep_direct_route=True, tag=tag,
                        ))
    return sends, recvs


def generalized_dispatch_dependency_groups(
    R: RoutingResult,
) -> Dict[Tuple[int, Tuple[int, ...]], int]:
    """Group token-tree edges that have the same exact root-to-edge prefix."""
    groups: Dict[Tuple[int, Tuple[int, ...]], int] = defaultdict(int)
    for source, per_token in R.token_tree_edges.items():
        for edges in per_token.values():
            parent_of = {child: parent for parent, child in edges}
            for parent, child in edges:
                reverse_path = [child, parent]
                while reverse_path[-1] != source:
                    reverse_path.append(parent_of[reverse_path[-1]])
                path = tuple(reversed(reverse_path))
                groups[(source, path)] += 1
    return groups


def emit_dispatch_generalized_dependencies(
    idgen: IdGen, rank: int, ep_size: int, R: RoutingResult,
    starter: ChakraNode, name_prefix: str,
) -> Tuple[List[ChakraNode], List[ChakraNode]]:
    """Batch only tree edges with identical dispatch dependencies."""
    sends: List[ChakraNode] = []
    recvs: List[ChakraNode] = []
    groups = generalized_dispatch_dependency_groups(R)
    ordered = sorted(groups)
    tags = {key: index for index, key in enumerate(ordered)}
    incoming: Dict[Tuple[int, Tuple[int, ...]], ChakraNode] = {}
    for key in ordered:
        source, path = key
        parent, child = path[-2:]
        if child != rank:
            continue
        recv = make_recv(
            idgen, parent, child, groups[key] * R.bytes_per_token,
            f"{name_prefix}_dispatch_dep_A{source}_{parent}_to_{child}",
            parents=[starter], ep_direct_route=True, tag=tags[key],
        )
        incoming[key] = recv
        recvs.append(recv)
    for key in ordered:
        source, path = key
        parent, child = path[-2:]
        if parent != rank:
            continue
        dependencies = [starter]
        if len(path) > 2:
            dependencies = [incoming[(source, path[:-1])]]
        sends.append(make_send(
            idgen, parent, child, groups[key] * R.bytes_per_token,
            f"{name_prefix}_dispatch_dep_A{source}_{parent}_to_{child}",
            parents=dependencies, ep_direct_route=True, tag=tags[key],
        ))
    return sends, recvs


def generalized_dispatch_dependency_token_groups(
    R: RoutingResult,
) -> Dict[Tuple[int, Tuple[int, ...]], List[int]]:
    """Group source-local token ids by their exact root-to-edge prefix."""
    groups: Dict[Tuple[int, Tuple[int, ...]], List[int]] = defaultdict(list)
    for source, per_token in R.token_tree_edges.items():
        for token, edges in per_token.items():
            parent_of = {child: parent for parent, child in edges}
            for parent, child in edges:
                reverse_path = [child, parent]
                while reverse_path[-1] != source:
                    reverse_path.append(parent_of[reverse_path[-1]])
                path = tuple(reversed(reverse_path))
                groups[(source, path)].append(token)
    return groups


def dependency_packets(
    token_groups: Dict[object, List[int]], R: RoutingResult,
) -> Tuple[
    Dict[object, List[Tuple[int, ...]]],
    Dict[Tuple[object, int], int],
]:
    """Split dependency groups into packet-sized, token-aligned batches."""
    capacity = max(1, R.dependency_packet_size_bytes // R.bytes_per_token)
    packets: Dict[object, List[Tuple[int, ...]]] = {}
    token_packet: Dict[Tuple[object, int], int] = {}
    for key, tokens in token_groups.items():
        ordered = sorted(tokens)
        chunks = [
            tuple(ordered[start:start + capacity])
            for start in range(0, len(ordered), capacity)
        ]
        packets[key] = chunks
        for packet_index, chunk in enumerate(chunks):
            for token in chunk:
                token_packet[(key, token)] = packet_index
    return packets, token_packet


def emit_dispatch_generalized_packet_dependencies(
    idgen: IdGen, rank: int, ep_size: int, R: RoutingResult,
    starter: ChakraNode, name_prefix: str,
) -> Tuple[List[ChakraNode], List[ChakraNode]]:
    """Packetize exact-prefix batches so multi-hop relays can stream."""
    sends: List[ChakraNode] = []
    recvs: List[ChakraNode] = []
    groups = generalized_dispatch_dependency_token_groups(R)
    packets, token_packet = dependency_packets(groups, R)
    packet_keys = [
        (key, packet_index)
        for key in sorted(packets)
        for packet_index in range(len(packets[key]))
    ]
    tags = {packet_key: index for index, packet_key in enumerate(packet_keys)}
    incoming: Dict[Tuple[object, int], ChakraNode] = {}
    for key, packet_index in packet_keys:
        source, path = key
        parent, child = path[-2:]
        if child != rank:
            continue
        size = len(packets[key][packet_index]) * R.bytes_per_token
        recv = make_recv(
            idgen, parent, child, size,
            f"{name_prefix}_dispatch_pkt_A{source}_{parent}_to_{child}_p{packet_index}",
            parents=[starter], ep_direct_route=True,
            tag=tags[(key, packet_index)],
        )
        incoming[(key, packet_index)] = recv
        recvs.append(recv)
    for key, packet_index in packet_keys:
        source, path = key
        parent, child = path[-2:]
        if parent != rank:
            continue
        dependencies = [starter]
        if len(path) > 2:
            parent_key = (source, path[:-1])
            parent_packet_indices = sorted({
                token_packet[(parent_key, token)]
                for token in packets[key][packet_index]
            })
            dependencies = [
                incoming[(parent_key, index)]
                for index in parent_packet_indices
            ]
        size = len(packets[key][packet_index]) * R.bytes_per_token
        sends.append(make_send(
            idgen, parent, child, size,
            f"{name_prefix}_dispatch_pkt_A{source}_{parent}_to_{child}_p{packet_index}",
            parents=dependencies, ep_direct_route=True,
            tag=tags[(key, packet_index)],
        ))
    return sends, recvs


def emit_dispatch_generalized_noopt(
    idgen: IdGen, rank: int, ep_size: int, R: RoutingResult,
    starter: ChakraNode, name_prefix: str,
) -> Tuple[List[ChakraNode], List[ChakraNode]]:
    """Independent exact shortest paths with no cross-destination reuse."""
    sends: List[ChakraNode] = []
    recvs: List[ChakraNode] = []
    incoming: Dict[Tuple[int, int, int, int], ChakraNode] = {}
    for source, per_token in R.token_noopt_paths.items():
        for token, paths in per_token.items():
            for path_idx, path in enumerate(paths):
                tag = token_tree_tag(source, token, path_idx)
                for edge_idx, (parent, child) in enumerate(zip(path, path[1:])):
                    if child != rank:
                        continue
                    recv = make_recv(
                        idgen, parent, child, R.bytes_per_token,
                        f"{name_prefix}_dispatch_noopt_recv_A{source}_t{token}_p{path_idx}_e{edge_idx}",
                        parents=[starter], ep_direct_route=True, tag=tag,
                    )
                    incoming[(source, token, path_idx, edge_idx)] = recv
                    recvs.append(recv)
    for source, per_token in R.token_noopt_paths.items():
        for token, paths in per_token.items():
            for path_idx, path in enumerate(paths):
                tag = token_tree_tag(source, token, path_idx)
                for edge_idx, (parent, child) in enumerate(zip(path, path[1:])):
                    if parent != rank:
                        continue
                    dependencies = [starter]
                    if edge_idx:
                        dependencies = [incoming[(source, token, path_idx, edge_idx - 1)]]
                    sends.append(make_send(
                        idgen, parent, child, R.bytes_per_token,
                        f"{name_prefix}_dispatch_noopt_send_A{source}_t{token}_p{path_idx}_e{edge_idx}",
                        parents=dependencies, ep_direct_route=True, tag=tag,
                    ))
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
            # combine returns tokens to their original dispatcher A == dst;
            # root of this flow is A == dst, tag = dst.
            sends.append(make_send(idgen, rank, dst, size,
                                   f"{name_prefix}_combine_send_to_{dst}",
                                   parents=[starter], tag=dst))
    for src in range(ep_size):
        if src == rank:
            continue
        # rank == A (original dispatcher), src == C (was dispatch receiver).
        # Combine recv from src == bytes rank originally sent to src.
        size = R.total_size(rank, src)
        if size > 0:
            recvs.append(make_recv(idgen, src, rank, size,
                                   f"{name_prefix}_combine_recv_from_{src}",
                                   parents=[starter], tag=rank))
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
                    # leaf C -> mid D for root A; tag = root A separates
                    # different roots relayed by the same leaf onto the same D.
                    sends.append(make_send(idgen, rank, D, size,
                                           f"{name_prefix}_combine_pig_send_{C}_to_{A}_via_{D}",
                                           parents=[starter], ep_direct_route=True,
                                           tag=A))
                if D == rank:
                    fwd_rcv = make_recv(idgen, C, rank, size,
                                        f"{name_prefix}_combine_pig_fwd_recv_{C}_to_{A}",
                                        parents=[starter], ep_direct_route=True,
                                        tag=A)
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
                # fused mid D -> root A; tag = root A.
                sends.append(make_send(idgen, rank, A, size,
                                       f"{name_prefix}_combine_send_to_{A}",
                                       parents=deps, ep_direct_route=True,
                                       tag=A))
            if A == rank:
                recvs.append(make_recv(idgen, D, rank, size,
                                       f"{name_prefix}_combine_recv_from_{D}",
                                       parents=[starter], ep_direct_route=True,
                                       tag=rank))

    return sends, recvs


def emit_combine_generalized(
    idgen: IdGen,
    rank: int,
    ep_size: int,
    R: RoutingResult,
    starter: ChakraNode,
    name_prefix: str,
) -> Tuple[List[ChakraNode], List[ChakraNode]]:
    """Reverse the exact generalized staged tree with token-local joins."""
    sends: List[ChakraNode] = []
    recvs: List[ChakraNode] = []
    child_recvs: Dict[Tuple[int, int, int], List[ChakraNode]] = defaultdict(list)
    incoming_by_rank, outgoing_by_rank = token_tree_rank_index(R)
    for source, token, parent, child in outgoing_by_rank.get(rank, []):
        tag = token_tree_tag(source, token)
        recv = make_recv(
            idgen, child, parent, R.bytes_per_token,
            f"{name_prefix}_combine_tree_recv_A{source}_t{token}_from_{child}",
            parents=[starter], ep_direct_route=True, tag=tag,
        )
        child_recvs[(source, token, parent)].append(recv)
        recvs.append(recv)
    for source, token, parent, child in incoming_by_rank.get(rank, []):
        tag = token_tree_tag(source, token)
        sends.append(make_send(
            idgen, child, parent, R.bytes_per_token,
            f"{name_prefix}_combine_tree_send_A{source}_t{token}_to_{parent}",
            parents=[starter] + child_recvs.get((source, token, child), []),
            ep_direct_route=True, tag=tag,
        ))

    return sends, recvs


def emit_combine_generalized_stages(
    idgen: IdGen, rank: int, ep_size: int, R: RoutingResult,
    starter: ChakraNode, name_prefix: str,
) -> Tuple[List[ChakraNode], List[ChakraNode]]:
    """Reverse stage-aggregated BATON traffic, deepest stage first."""
    sends: List[ChakraNode] = []
    recvs: List[ChakraNode] = []
    groups = generalized_stage_groups(R)
    receives: Dict[Tuple[int, int], List[ChakraNode]] = defaultdict(list)
    for source, per_stage in groups.items():
        for stage in sorted(per_stage, reverse=True):
            for parent, per_child in per_stage[stage].items():
                for child, count in per_child.items():
                    size = count * R.bytes_per_token
                    tag = generalized_stage_tag(ep_size, source, stage, parent, child)
                    if parent == rank:
                        recv = make_recv(
                            idgen, child, parent, size,
                            f"{name_prefix}_combine_stage{stage}_A{source}_from_{child}",
                            parents=[starter], ep_direct_route=True, tag=tag,
                        )
                        receives[(source, stage)].append(recv)
                        recvs.append(recv)
                    if child == rank:
                        dependencies = [starter]
                        dependencies += receives.get((source, stage + 1), [])
                        sends.append(make_send(
                            idgen, child, parent, size,
                            f"{name_prefix}_combine_stage{stage}_A{source}_to_{parent}",
                            parents=dependencies, ep_direct_route=True, tag=tag,
                        ))
    return sends, recvs


CombineDependencyKey = Tuple[
    int, Tuple[int, ...], Tuple[Tuple[int, tuple], ...]
]


def generalized_combine_dependency_groups(
    R: RoutingResult,
) -> Tuple[
    Dict[CombineDependencyKey, int],
    Dict[CombineDependencyKey, Tuple[CombineDependencyKey, ...]],
]:
    """Group reverse edges with identical root path and child subtree."""
    groups: Dict[CombineDependencyKey, int] = defaultdict(int)
    dependencies: Dict[CombineDependencyKey, Tuple[CombineDependencyKey, ...]] = {}
    for source, per_token in R.token_tree_edges.items():
        for edges in per_token.values():
            children: Dict[int, List[int]] = defaultdict(list)
            parent_of: Dict[int, int] = {}
            for parent, child in edges:
                children[parent].append(child)
                parent_of[child] = parent

            signature_cache: Dict[int, Tuple[Tuple[int, tuple], ...]] = {}

            def signature(node: int) -> Tuple[Tuple[int, tuple], ...]:
                cached = signature_cache.get(node)
                if cached is None:
                    cached = tuple(
                        (child, signature(child))
                        for child in sorted(children.get(node, []))
                    )
                    signature_cache[node] = cached
                return cached

            def path_to(node: int) -> Tuple[int, ...]:
                reverse_path = [node]
                while reverse_path[-1] != source:
                    reverse_path.append(parent_of[reverse_path[-1]])
                return tuple(reversed(reverse_path))

            for parent, child in edges:
                path = path_to(child)
                key: CombineDependencyKey = (source, path, signature(child))
                groups[key] += 1
                child_keys = tuple(
                    (source, path + (grandchild,), signature(grandchild))
                    for grandchild in sorted(children.get(child, []))
                )
                old = dependencies.setdefault(key, child_keys)
                if old != child_keys:
                    raise ValueError("combine dependency grouping is inconsistent")
    return groups, dependencies


def emit_combine_generalized_dependencies(
    idgen: IdGen, rank: int, ep_size: int, R: RoutingResult,
    starter: ChakraNode, name_prefix: str,
) -> Tuple[List[ChakraNode], List[ChakraNode]]:
    """Batch only reverse-tree edges with identical reduction dependencies."""
    sends: List[ChakraNode] = []
    recvs: List[ChakraNode] = []
    groups, dependencies = generalized_combine_dependency_groups(R)
    ordered = sorted(groups)
    tags = {key: index for index, key in enumerate(ordered)}
    incoming: Dict[CombineDependencyKey, ChakraNode] = {}
    for key in ordered:
        source, path, _signature = key
        parent, child = path[-2:]
        if parent != rank:
            continue
        recv = make_recv(
            idgen, child, parent, groups[key] * R.bytes_per_token,
            f"{name_prefix}_combine_dep_A{source}_{child}_to_{parent}",
            parents=[starter], ep_direct_route=True, tag=tags[key],
        )
        incoming[key] = recv
        recvs.append(recv)
    for key in ordered:
        source, path, _signature = key
        parent, child = path[-2:]
        if child != rank:
            continue
        parents = [starter] + [incoming[child_key] for child_key in dependencies[key]]
        sends.append(make_send(
            idgen, child, parent, groups[key] * R.bytes_per_token,
            f"{name_prefix}_combine_dep_A{source}_{child}_to_{parent}",
            parents=parents, ep_direct_route=True, tag=tags[key],
        ))
    return sends, recvs


def generalized_combine_dependency_token_groups(
    R: RoutingResult,
) -> Tuple[
    Dict[CombineDependencyKey, List[int]],
    Dict[CombineDependencyKey, Tuple[CombineDependencyKey, ...]],
]:
    """Group token ids by exact reverse-tree edge dependencies."""
    groups: Dict[CombineDependencyKey, List[int]] = defaultdict(list)
    dependencies: Dict[
        CombineDependencyKey, Tuple[CombineDependencyKey, ...]
    ] = {}
    for source, per_token in R.token_tree_edges.items():
        for token, edges in per_token.items():
            children: Dict[int, List[int]] = defaultdict(list)
            parent_of: Dict[int, int] = {}
            for parent, child in edges:
                children[parent].append(child)
                parent_of[child] = parent

            signature_cache: Dict[int, Tuple[Tuple[int, tuple], ...]] = {}

            def signature(node: int) -> Tuple[Tuple[int, tuple], ...]:
                cached = signature_cache.get(node)
                if cached is None:
                    cached = tuple(
                        (child, signature(child))
                        for child in sorted(children.get(node, []))
                    )
                    signature_cache[node] = cached
                return cached

            def path_to(node: int) -> Tuple[int, ...]:
                reverse_path = [node]
                while reverse_path[-1] != source:
                    reverse_path.append(parent_of[reverse_path[-1]])
                return tuple(reversed(reverse_path))

            for parent, child in edges:
                path = path_to(child)
                key: CombineDependencyKey = (source, path, signature(child))
                groups[key].append(token)
                child_keys = tuple(
                    (source, path + (grandchild,), signature(grandchild))
                    for grandchild in sorted(children.get(child, []))
                )
                old = dependencies.setdefault(key, child_keys)
                if old != child_keys:
                    raise ValueError("combine packet grouping is inconsistent")
    return groups, dependencies


def emit_combine_generalized_packet_dependencies(
    idgen: IdGen, rank: int, ep_size: int, R: RoutingResult,
    starter: ChakraNode, name_prefix: str,
) -> Tuple[List[ChakraNode], List[ChakraNode]]:
    """Packetize reverse-tree batches while retaining exact join dependencies."""
    sends: List[ChakraNode] = []
    recvs: List[ChakraNode] = []
    groups, dependencies = generalized_combine_dependency_token_groups(R)
    packets, token_packet = dependency_packets(groups, R)
    packet_keys = [
        (key, packet_index)
        for key in sorted(packets)
        for packet_index in range(len(packets[key]))
    ]
    tags = {packet_key: index for index, packet_key in enumerate(packet_keys)}
    incoming: Dict[Tuple[object, int], ChakraNode] = {}
    for key, packet_index in packet_keys:
        source, path, _signature = key
        parent, child = path[-2:]
        if parent != rank:
            continue
        size = len(packets[key][packet_index]) * R.bytes_per_token
        recv = make_recv(
            idgen, child, parent, size,
            f"{name_prefix}_combine_pkt_A{source}_{child}_to_{parent}_p{packet_index}",
            parents=[starter], ep_direct_route=True,
            tag=tags[(key, packet_index)],
        )
        incoming[(key, packet_index)] = recv
        recvs.append(recv)
    for key, packet_index in packet_keys:
        source, path, _signature = key
        parent, child = path[-2:]
        if child != rank:
            continue
        required_recvs: List[ChakraNode] = []
        for child_key in dependencies[key]:
            child_packet_indices = sorted({
                token_packet[(child_key, token)]
                for token in packets[key][packet_index]
            })
            required_recvs.extend(
                incoming[(child_key, index)]
                for index in child_packet_indices
            )
        size = len(packets[key][packet_index]) * R.bytes_per_token
        sends.append(make_send(
            idgen, child, parent, size,
            f"{name_prefix}_combine_pkt_A{source}_{child}_to_{parent}_p{packet_index}",
            parents=[starter] + required_recvs, ep_direct_route=True,
            tag=tags[(key, packet_index)],
        ))
    return sends, recvs


def emit_combine_generalized_noopt(
    idgen: IdGen, rank: int, ep_size: int, R: RoutingResult,
    starter: ChakraNode, name_prefix: str,
) -> Tuple[List[ChakraNode], List[ChakraNode]]:
    """Reverse each independent shortest path without cross-path fusion."""
    sends: List[ChakraNode] = []
    recvs: List[ChakraNode] = []
    downstream: Dict[Tuple[int, int, int, int], ChakraNode] = {}
    for source, per_token in R.token_noopt_paths.items():
        for token, paths in per_token.items():
            for path_idx, path in enumerate(paths):
                tag = token_tree_tag(source, token, path_idx)
                edges = list(zip(path, path[1:]))
                for edge_idx, (parent, child) in enumerate(edges):
                    if parent != rank:
                        continue
                    recv = make_recv(
                        idgen, child, parent, R.bytes_per_token,
                        f"{name_prefix}_combine_noopt_recv_A{source}_t{token}_p{path_idx}_e{edge_idx}",
                        parents=[starter], ep_direct_route=True, tag=tag,
                    )
                    downstream[(source, token, path_idx, edge_idx)] = recv
                    recvs.append(recv)
    for source, per_token in R.token_noopt_paths.items():
        for token, paths in per_token.items():
            for path_idx, path in enumerate(paths):
                tag = token_tree_tag(source, token, path_idx)
                edges = list(zip(path, path[1:]))
                for edge_idx, (parent, child) in enumerate(edges):
                    if child != rank:
                        continue
                    dependencies = [starter]
                    if edge_idx + 1 < len(edges):
                        dependencies = [
                            downstream[(source, token, path_idx, edge_idx + 1)]
                        ]
                    sends.append(make_send(
                        idgen, child, parent, R.bytes_per_token,
                        f"{name_prefix}_combine_noopt_send_A{source}_t{token}_p{path_idx}_e{edge_idx}",
                        parents=dependencies, ep_direct_route=True, tag=tag,
                    ))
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
                 active_compute_ranks: Optional[Sequence[int]] = None,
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
    Forwarding-only ranks have no expert barrier: they post combine receives
    from the starter, while the reverse-tree dependencies still prevent each
    relay send until the corresponding downstream expert result arrives.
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
        active = (active_compute_ranks is None
                  or rank in set(active_compute_ranks))
        if active:
            # Experts FFN compute: depends on every dispatch recv arriving,
            # and gates this compute rank's combine operations.
            flops = (experts_flops_per_rank or {}).get(rank, 0) or 1_000_000
            tensor = (experts_tensor_per_rank or {}).get(rank, 0) or 1_000_000
            combine_starter = make_compute(
                idgen, f"{name_prefix}_experts", flops=flops,
                tensor_size=tensor, parents=d_recvs or [starter],
            )
            nodes.append(combine_starter)
        else:
            # This rank only relays traffic.  A synthetic rank-wide barrier
            # would incorrectly serialize dispatch and combine across all
            # unrelated token trees; the combine emitter already encodes the
            # required downstream receive -> upstream send dependencies.
            combine_starter = starter
        c_sends, c_recvs = combine_emitter(
            idgen, rank, ep_size, R, combine_starter, name_prefix,
        )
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


def bytes_matrix_dispatch_generalized_tree(R: RoutingResult) -> np.ndarray:
    M = np.zeros((R.ep_size, R.ep_size), dtype=np.int64)
    for per_token in R.token_tree_edges.values():
        for edges in per_token.values():
            for parent, child in edges:
                M[parent, child] += R.bytes_per_token
    aggregate = bytes_matrix_dispatch_decomposed(R)
    if not np.array_equal(M, aggregate):
        src, dst = map(int, np.argwhere(M != aggregate)[0])
        raise ValueError(
            "exact generalized-tree bytes disagree with aggregate accounting "
            f"at {src}->{dst}: exact={M[src, dst]} aggregate={aggregate[src, dst]}"
        )
    return M


def bytes_matrix_dispatch_generalized_noopt(R: RoutingResult) -> np.ndarray:
    M = np.zeros((R.ep_size, R.ep_size), dtype=np.int64)
    for per_token in R.token_noopt_paths.values():
        for paths in per_token.values():
            for path in paths:
                for src, dst in zip(path, path[1:]):
                    M[src, dst] += R.bytes_per_token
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


def bytes_matrix_combine_generalized(R: RoutingResult) -> np.ndarray:
    """A fused tree combine reverses every physical dispatch edge once."""
    return bytes_matrix_dispatch_generalized_tree(R).T.copy()


def bytes_matrix_combine_generalized_noopt(R: RoutingResult) -> np.ndarray:
    return bytes_matrix_dispatch_generalized_noopt(R).T.copy()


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
    "piggyback_staged": (emit_dispatch_decomposed, bytes_matrix_dispatch_decomposed),
    "piggyback_staged_mid": (emit_dispatch_decomposed, bytes_matrix_dispatch_decomposed),
    "piggyback_generalized": (emit_dispatch_decomposed, bytes_matrix_dispatch_decomposed),
}
EXP_COMBINE_MODES = {
    "regular": (emit_combine_pbfr, bytes_matrix_combine_pbfr),
    "pbfr":    (emit_combine_pbfr, bytes_matrix_combine_pbfr),
}
EXP_COMBINE_GENERALIZED = (
    emit_combine_generalized,
    bytes_matrix_combine_generalized,
)
EXP_DISPATCH_GENERALIZED = (
    emit_dispatch_generalized_tree,
    bytes_matrix_dispatch_generalized_tree,
)
EXP_DISPATCH_GENERALIZED_STAGES = (
    emit_dispatch_generalized_stages,
    bytes_matrix_dispatch_decomposed,
)
EXP_COMBINE_GENERALIZED_STAGES = (
    emit_combine_generalized_stages,
    bytes_matrix_combine_pbfr,
)
EXP_DISPATCH_GENERALIZED_DEPENDENCIES = (
    emit_dispatch_generalized_dependencies,
    bytes_matrix_dispatch_decomposed,
)
EXP_COMBINE_GENERALIZED_DEPENDENCIES = (
    emit_combine_generalized_dependencies,
    bytes_matrix_combine_pbfr,
)
EXP_DISPATCH_GENERALIZED_PACKET_DEPENDENCIES = (
    emit_dispatch_generalized_packet_dependencies,
    bytes_matrix_dispatch_generalized_tree,
)
EXP_COMBINE_GENERALIZED_PACKET_DEPENDENCIES = (
    emit_combine_generalized_packet_dependencies,
    bytes_matrix_combine_generalized,
)
EXP_DISPATCH_GENERALIZED_NOOPT = (
    emit_dispatch_generalized_noopt,
    bytes_matrix_dispatch_generalized_noopt,
)
EXP_COMBINE_GENERALIZED_NOOPT = (
    emit_combine_generalized_noopt,
    bytes_matrix_combine_generalized_noopt,
)


def variant_emitters(
    variant: str,
    exp_dispatch_mode: str,
    exp_combine_mode: str,
    generalized_trace_granularity: str = "exact_token",
):
    """Return ((dispatch_emit, dispatch_bytes), (combine_emit, combine_bytes))
    for `variant`. Switch is fixed-flat; expander reads the user-chosen modes."""
    if variant == "switch":
        return SWITCH_DISPATCH, SWITCH_COMBINE
    if variant == "expander":
        if exp_dispatch_mode == "piggyback_generalized":
            if generalized_trace_granularity == "stage_aggregate":
                return (
                    EXP_DISPATCH_GENERALIZED_STAGES,
                    EXP_COMBINE_GENERALIZED_STAGES,
                )
            if generalized_trace_granularity == "dependency_aggregate":
                return (
                    EXP_DISPATCH_GENERALIZED_DEPENDENCIES,
                    EXP_COMBINE_GENERALIZED_DEPENDENCIES,
                )
            if generalized_trace_granularity == "packet_dependency_aggregate":
                return (
                    EXP_DISPATCH_GENERALIZED_PACKET_DEPENDENCIES,
                    EXP_COMBINE_GENERALIZED_PACKET_DEPENDENCIES,
                )
            return (EXP_DISPATCH_GENERALIZED,
                    EXP_COMBINE_GENERALIZED)
        if exp_dispatch_mode == "regular_generalized":
            return (EXP_DISPATCH_GENERALIZED_NOOPT,
                    EXP_COMBINE_GENERALIZED_NOOPT)
        return (EXP_DISPATCH_MODES[exp_dispatch_mode],
                EXP_COMBINE_MODES[exp_combine_mode])
    raise ValueError(f"unknown variant: {variant}")


def compute_variant_bytes(R: RoutingResult, variant: str,
                          exp_dispatch_mode: str, exp_combine_mode: str,
                          phase: str,
                          generalized_trace_granularity: str = "exact_token",
                          ) -> Dict[str, dict]:
    """Per-collective {total, matrix} for one variant under one phase.

    Returns a dict like
        {"dispatch": {"mode": "piggyback", "total": 7494000000, "matrix": [[..]] },
         "combine":  {"mode": "pbfr",      "total": 7494000000, "matrix": [[..]] }}
    Keys are present only for the collectives the phase actually emits.
    """
    (dispatch_pair, combine_pair) = variant_emitters(
        variant, exp_dispatch_mode, exp_combine_mode,
        generalized_trace_granularity)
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


def validate_reverse_combine(
    R: RoutingResult,
    exp_dispatch_mode: str,
    exp_combine_mode: str,
    generalized_trace_granularity: str = "exact_token",
) -> None:
    """Require every combine implementation to reverse its dispatch bytes.

    This invariant covers flat switch traffic, legacy decomposed routing,
    exact generalized token trees, and independent no-reuse paths.  Keeping it
    in the shared generator prevents a driver from silently selecting the old
    non-mirrored combine behavior.
    """
    for variant in VARIANT_NAMES:
        dispatch_pair, combine_pair = variant_emitters(
            variant, exp_dispatch_mode, exp_combine_mode,
            generalized_trace_granularity,
        )
        dispatch = dispatch_pair[1](R)
        combine = combine_pair[1](R)
        if not np.array_equal(combine, dispatch.T):
            src, dst = map(int, np.argwhere(combine != dispatch.T)[0])
            raise ValueError(
                f"{variant} combine does not reverse dispatch at {src}->{dst}: "
                f"combine={combine[src, dst]} "
                f"reverse_dispatch={dispatch[dst, src]}"
            )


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
    ap.add_argument(
        "--emit-variants", nargs="+", choices=tuple(VARIANT_NAMES),
        default=list(VARIANT_NAMES),
        help="Trace variants to write (default: switch expander).",
    )
    ap.add_argument(
        "--compact-meta", action="store_true",
        help=(
            "Omit dense byte matrices and per-pair statistics from meta.json. "
            "Intended for thousand-node sweeps; byte totals are retained."
        ),
    )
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
    ap.add_argument(
        "--active-ranks",
        nargs="+",
        type=int,
        default=None,
        help=(
            "Physical ranks that source tokens and host experts. Omitted means "
            "all --ep-size ranks. Other healthy ranks remain forwarding-only."
        ),
    )
    ap.add_argument("--num-experts", type=int, default=256,
                    help="Total MoE experts in the layer (default DSv3: 256).")
    ap.add_argument("--top-k", type=int, default=8,
                    help="Top-K experts per token (default DSv3: 8).")
    ap.add_argument("--tokens-per-rank", type=int, default=5120,
                    help="Unique tokens dispatched per rank in one dispatch."
                         " Default 5120 = DSv3 seq_len 4096 * capacity_factor 1.25.")
    ap.add_argument(
        "--token-coalescing-factor", type=int, default=1,
        help=(
            "Represent this many logical tokens with each sampled routing token. "
            "Message bytes and expert FLOPs are multiplied by the factor. This "
            "keeps large ASTRA traces tractable; default 1 is exact per-token."
        ),
    )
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
    ap.add_argument(
        "--expert-picks-file",
        help=(
            "Optional NumPy .npz containing expert_picks with shape "
            "[ep_size, tokens_per_rank, top_k]. When present, these exact "
            "per-token picks replace stochastic expert sampling; routing "
            "and relay tie-breaks still use --seed."
        ),
    )
    ap.add_argument(
        "--extrapolate-file-distribution",
        action="store_true",
        help=(
            "Explicitly tile a smaller file's expert columns to num_experts "
            "and repeat its source rows modulo the file rank count. The "
            "expert columns are then permuted once per seed. This avoids a "
            "silent uniform fallback in large HGX experiments."
        ),
    )
    ap.add_argument("--dirichlet-alpha", type=float, default=1e6,
                    help="Dirichlet alpha for the 'uniform' mode (high alpha = near-uniform).")
    ap.add_argument("--routes-file",
                    default=os.path.join(_REPO_ROOT,
                                         "oric/expander_switch_graph/expander_32n_8d_seed315/"
                                         "routes_16n_8d_min_hops_seed315_b.json"))
    ap.add_argument(
        "--logical-routes-file",
        default=None,
        help=(
            "Optional logical topology used for BATON route decisions. The "
            "ordinary --routes-file remains the physical topology; logical "
            "tree edges missing physically are expanded through a common "
            "forwarding-only neighbour."
        ),
    )
    ap.add_argument("--mid-policy",
                    choices=["uniform", "round_robin", "mass_weighted", "least_loaded",
                             "subset_lp", "subset_lp_rr", "subset_lp_nosplit"],
                    default="uniform",
                    help="Forwarder selection rule applied INSIDE the "
                         "candidate set chosen by --exp-dispatch-mode "
                         "(F ∩ dest_set if non-empty for piggyback, else F; "
                         "F for regular). 'uniform' picks any candidate with "
                         "equal probability. 'round_robin' cycles through the "
                         "sorted candidates per (source, destination). "
                         "'mass_weighted' picks "
                         "proportional to per-rank expert mass (matches "
                         "MLSynth's deterministic split). 'least_loaded' "
                         "applies online load balancing: per-(A, C, D) route "
                         "counter, pick D in candidates with the smallest "
                         "counter (random tie-break), increment after every "
                         "multi-hop assignment. 'subset_lp' splits by case: "
                         "case 1 (no free-ride, candidates == F) uses a "
                         "per-(A, C, D) least-loaded counter; 'subset_lp_rr' "
                         "uses a strict cyclic pointer for that case. case 2/3 "
                         "(F ∩ dest_set non-empty) consults a subset-aware "
                         "LP table (see --lp-weights-file) and picks D with "
                         "weighted least-loaded score = count[D] / lp_prob[D] "
                         "to converge on the LP's global min-max forward "
                         "placement.")
    ap.add_argument("--lp-weights-file",
                    default=None,
                    help="JSON weight table for --mid-policy=subset_lp, "
                         "--mid-policy=subset_lp_rr, or "
                         "--mid-policy=subset_lp_nosplit. Must be generated "
                         "for the selected topology, top-k, and dispatch mode.")
    ap.add_argument(
        "--link-costs-file",
        default=None,
        help=(
            "JSON directed-link congestion costs for "
            "--staged-path-policy=source_local_weighted_edge_balance_lookahead "
            "or stateless_weighted_sampling_lookahead. "
            "Higher costs make a link less attractive when lookahead choices "
            "are otherwise equivalent."
        ),
    )
    ap.add_argument("--seed", type=lambda s: int(s, 0), default=0xdeadbeef,
                    help="RNG seed for token-router sampling AND mid-forwarder choice. "
                         "Vary this to measure run-to-run variance under the same "
                         "distribution / parallelism (decimal or 0x... hex).")
    ap.add_argument("--expert-placement-seed", type=lambda s: int(s, 0), default=None,
                    help="optional independent seed for the static file-expert to GPU mapping")
    ap.add_argument("--phase", choices=("dispatch", "combine", "both"),
                    default="both",
                    help="Which collective(s) to emit per trace, applied to "
                         "BOTH switch and expander runs. 'dispatch' = FWD "
                         "dispatch only (no combine, no barrier). 'combine' = "
                         "FWD combine only. 'both' = dispatch then combine "
                         "serialised by a barrier compute.")
    ap.add_argument("--exp-dispatch-mode",
                    choices=("regular", "piggyback", "piggyback_staged",
                             "piggyback_staged_mid", "piggyback_generalized",
                             "regular_generalized"),
                    default="piggyback",
                    help="Expander dispatch mode (default: piggyback = "
                         "optimised). Both modes emit aggregated A->D direct "
                         "+ D->C forwards on direct expander edges; the mode "
                         "controls the per-token mid selection and residual "
                         "billing. 'piggyback' applies greedy free-ride "
                         "(prefer D in F(A,C) ∩ dest_set(t), so the relay "
                         "rides for free), only bills A->D residual when D "
                         "is not already a direct destination, and deduplicates "
                         "those residuals per (token, D). 'regular' picks D "
                         "uniformly from F(A, C) and bills every (token, C) "
                         "relay's A->D byte independently — no greedy, no "
                         "deduplication, and no buffer sharing with D's own direct "
                         "push. 'piggyback_generalized' is an opt-in staged "
                         "router for diameter<=3 graphs: direct destinations "
                         "first, then free 1-hop relays, free 2-hop relays, "
                         "and finally residual shortest paths from A. Switch "
                         "always uses flat dispatch. 'regular_generalized' "
                         "routes every destination independently over a "
                         "shortest path with no cross-destination reuse.")
    ap.add_argument("--staged-path-policy",
                    choices=("interleaved_rr", "firsthop_rr_weighted",
                             "interleaved_rr_onehop_weighted",
                             "interleaved_rr_joint_onehop_weighted",
                             "interleaved_rr_joint_onehop_least_loaded",
                             "lookahead_new_onehop",
                             "lookahead_distance_reduction",
                             "source_local_edge_balance",
                             "source_local_edge_balance_lookahead",
                             "source_local_weighted_edge_balance_lookahead",
                             "source_local_weighted_edge_balance_direct_aware",
                             "source_local_weighted_edge_balance_direct_first",
                             "source_local_weighted_edge_balance_direct_first_fixed_background",
                             "source_local_weighted_edge_balance_forwarding_aware",
                             "source_local_weighted_edge_balance_optional_forwarding",
                             "stateless_weighted_sampling_lookahead"),
                    default="interleaved_rr",
                    help="Only used by --exp-dispatch-mode=piggyback_generalized. "
                         "'interleaved_rr' round-robins full shortest paths "
                         "while interleaving first hops. "
                         "'firsthop_rr_weighted' round-robins the first hop "
                         "and uses --lp-weights-file/link_weights for the "
                         "final hop when possible. "
                         "'interleaved_rr_onehop_weighted' keeps full-path "
                         "round-robin for all multi-hop routes and uses "
                         "weights only among multiple one-hop relays. "
                         "'interleaved_rr_joint_onehop_weighted' also lets "
                         "a source-neighbor destination choose between the "
                         "source and an already reached depth-one holder. "
                         "The corresponding '...least_loaded' policy uses "
                         "online directed-edge load instead of saved weights. "
                         "'stateless_weighted_sampling_lookahead' preserves "
                         "the distance-reduction lookahead objective but uses "
                         "no runtime counters: tied relay/path actions are "
                         "sampled with probability proportional to the inverse "
                         "of their saved directed-link cost. "
                         "The lookahead policies choose destinations and "
                         "two-hop intermediates by future one-hop coverage "
                         "or total remaining-hop reduction. "
                         "'source_local_edge_balance' chooses otherwise "
                         "equivalent relays and paths using counters owned "
                         "only by the originating GPU. The '_lookahead' "
                         "variant combines those local counters with "
                         "token-local remaining-hop lookahead; neither sees "
                         "traffic originated by another GPU. The weighted "
                         "variant additionally multiplies projected local "
                         "load by static trained directed-link costs when "
                         "lookahead choices are tied.")
    ap.add_argument("--max-hop-depth", type=int, default=3,
                    help="Maximum residual path length for generalized staged "
                         "routing. Default 3; values above 3 are not intended "
                         "for the current microbench model.")
    ap.add_argument(
        "--generalized-trace-granularity",
        choices=(
            "exact_token", "dependency_aggregate",
            "packet_dependency_aggregate", "stage_aggregate",
        ),
        default="exact_token",
        help=(
            "Trace representation for generalized BATON routing. exact_token "
            "retains every token tree; stage_aggregate preserves routed bytes "
            "and hop order while batching by source/edge/stage. "
            "dependency_aggregate batches only messages with identical data "
            "dependencies. packet_dependency_aggregate additionally splits "
            "those batches into dependency-preserving network packets."
        ),
    )
    ap.add_argument(
        "--dependency-packet-size-kib",
        type=int,
        default=1000,
        help="Packet size for packet_dependency_aggregate (default: 1000 KiB).",
    )
    ap.add_argument("--source-2hop-before-relay-2hop", action="store_true",
                    help="Only used by --exp-dispatch-mode=piggyback_generalized. "
                         "After direct and one-hop reached-relay delivery, try "
                         "unreached 2-hop residual paths from the source before "
                         "2-hop continuations from already reached relays.")
    ap.add_argument("--exp-combine-mode",
                    choices=("regular", "pbfr"),
                    default="pbfr",
                    help="Expander combine mode (default: pbfr = optimised). "
                         "For generalized routing, PBFR reverses the complete "
                         "staged dispatch tree and fuses each subtree toward "
                         "the source. For legacy routing, both modes emit "
                         "leaf C->D forwards + fused D->A returns. 'pbfr' "
                         "bills D->A bytes mirroring the "
                         "dispatch piggyback push (in-network reduced); "
                         "'regular' inherits the regular dispatch routing "
                         "decisions, so D->A bytes inflate by bytes that were not deduplicated "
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


def load_external_matrix(
    path: str,
    num_experts: int,
    allow_expert_extrapolation: bool = False,
) -> Optional[np.ndarray]:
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
    if nexp != num_experts and not (
        allow_expert_extrapolation
        and isinstance(nexp, int)
        and nexp > 0
        and num_experts % nexp == 0
    ):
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
    expected_experts = nexp if allow_expert_extrapolation else num_experts
    if matrix.shape != (num_ranks, expected_experts):
        print(f"[warn] expected matrix shape ({num_ranks}, {expected_experts}), got {matrix.shape}",
              file=sys.stderr)
        return None
    row_sum = matrix.sum(axis=1, keepdims=True)
    row_sum[row_sum == 0] = 1.0
    return matrix / row_sum


def load_expert_picks(
    path: str, ep_size: int, tokens_per_rank: int, top_k: int,
) -> np.ndarray:
    """Load a fixed token-to-expert assignment tensor from a compressed NPZ."""
    with np.load(path, allow_pickle=False) as archive:
        if "expert_picks" not in archive:
            raise ValueError(f"{path} does not contain an expert_picks array")
        picks = np.asarray(archive["expert_picks"], dtype=np.int64)
    expected = (ep_size, tokens_per_rank, top_k)
    if picks.shape != expected:
        raise ValueError(f"{path} has expert_picks shape {picks.shape}; expected {expected}")
    return picks


def main() -> int:
    args = parse_args()

    if args.token_coalescing_factor <= 0:
        raise SystemExit("--token-coalescing-factor must be positive")
    args.active_ranks = tuple(
        range(args.ep_size) if args.active_ranks is None else args.active_ranks
    )
    if not args.active_ranks:
        raise SystemExit("--active-ranks must contain at least one physical rank")
    if len(set(args.active_ranks)) != len(args.active_ranks):
        raise SystemExit("--active-ranks must not contain duplicates")
    if any(rank < 0 or rank >= args.ep_size for rank in args.active_ranks):
        raise SystemExit("--active-ranks contains a rank outside [0, ep_size)")
    if args.num_experts % len(args.active_ranks) != 0:
        raise SystemExit(
            "--num-experts must be divisible by the number of active ranks"
        )

    # Mode shorthand for naming + display: piggyback->pb, regular->reg, pbfr->pbfr.
    DISP_SHORT = {
        "regular": "reg",
        "piggyback": "pb",
        "piggyback_staged": "pbstage",
        "piggyback_staged_mid": "pbstagemid",
        "piggyback_generalized": "pbgen",
        "regular_generalized": "reggen",
    }
    COMB_SHORT = {"regular": "reg", "pbfr": "pbfr"}

    if args.name is None:
        parts = [f"epmb_{args.phase}"]
        if args.phase in ("dispatch", "both"):
            parts.append(f"disp{DISP_SHORT[args.exp_dispatch_mode]}")
            if args.exp_dispatch_mode in ("piggyback_generalized", "regular_generalized"):
                parts.append(args.staged_path_policy)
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

    # Resolve physical adjacency and, when requested, the baseline-compatible
    # logical overlay used for routing decisions.
    physical_adjacency = load_adjacency(args.routes_file, args.ep_size)
    adjacency = (
        load_adjacency(args.logical_routes_file, args.ep_size)
        if args.logical_routes_file else physical_adjacency
    )

    # Sanity-check the expander adjacency. Legacy modes require a common
    # neighbor for every non-direct pair; generalized staged routing accepts
    # diameter-3 pairs up to --max-hop-depth.
    no_fwd = []
    for A in args.active_ranks:
        for C in args.active_ranks:
            if A == C or C in adjacency.get(A, set()):
                continue
            if args.exp_dispatch_mode in ("piggyback_generalized", "regular_generalized"):
                if not shortest_paths_up_to(adjacency, A, C, args.max_hop_depth):
                    no_fwd.append((A, C))
            elif not (adjacency.get(A, set()) & adjacency.get(C, set())):
                no_fwd.append((A, C))
    if no_fwd:
        if args.exp_dispatch_mode in ("piggyback_generalized", "regular_generalized"):
            print(f"[warn] {len(no_fwd)} pairs have no path within "
                  f"--max-hop-depth={args.max_hop_depth}; those token "
                  f"destinations are counted as unresolved.", file=sys.stderr)
        else:
            print(f"[warn] {len(no_fwd)} multi-hop pairs have no forwarder in N(A) ∩ N(C); "
                  f"those bytes stay undecomposed on the expander variant when "
                  f"--exp-dispatch-mode=piggyback.", file=sys.stderr)

    # Distribution: exact recorded picks, external matrix, or Dirichlet/uniform.
    expert_picks_by_source = None
    if args.expert_picks_file:
        expert_picks_by_source = load_expert_picks(
            args.expert_picks_file, len(args.active_ranks),
            args.tokens_per_rank, args.top_k,
        )
    external_matrix = None
    if args.token_distribution == "file" and expert_picks_by_source is None:
        external_matrix = load_external_matrix(
            args.distribution_file,
            args.num_experts,
            allow_expert_extrapolation=args.extrapolate_file_distribution,
        )
        if external_matrix is None:
            print(f"[info] falling back to uniform Dirichlet because matrix didn't load", file=sys.stderr)
            args.token_distribution = "uniform"

    logical_bytes_per_token = args.hidden_size * args.bytes_per_val
    bytes_per_routing_sample = (
        logical_bytes_per_token * args.token_coalescing_factor
    )

    if args.exp_dispatch_mode in ("piggyback_generalized", "regular_generalized"):
        if args.max_hop_depth > 3:
            raise SystemExit("--max-hop-depth above 3 is outside the current generalized model")

    print(f"== Microbench config ==")
    print(f"  out:        {args.out_dir}")
    print(f"  name:       {args.name}")
    print(f"  phase:      {args.phase}")
    if args.phase in ("dispatch", "both"):
        print(f"  exp disp:   {args.exp_dispatch_mode}")
    if args.phase in ("combine", "both"):
        print(f"  exp comb:   {args.exp_combine_mode}")
    print(f"  ep_size:    {args.ep_size}")
    print(f"  active:     {list(args.active_ranks)}")
    print(f"  experts:    {args.num_experts} (top-k={args.top_k})")
    print(
        f"  tokens/rk:  {args.tokens_per_rank * args.token_coalescing_factor} "
        f"logical via {args.tokens_per_rank} routing samples "
        f"(coalesce={args.token_coalescing_factor}, "
        f"{logical_bytes_per_token} bytes/logical token)"
    )
    print(f"  dist:       {args.token_distribution}")
    if args.token_distribution == "file" and args.extrapolate_file_distribution:
        print(
            f"  dist map:   {external_matrix.shape[0]} source profiles x "
            f"{external_matrix.shape[1]} expert profiles tiled to "
            f"{args.ep_size} x {args.num_experts}"
        )
    print(f"  mid:        {args.mid_policy}")
    if args.exp_dispatch_mode == "piggyback_generalized":
        print(f"  path pol:   {args.staged_path_policy} (max_hops={args.max_hop_depth})")
    print(f"  seed:       0x{args.seed:x}")
    print(f"  routes:     {os.path.relpath(args.routes_file, _REPO_ROOT)}")
    if args.logical_routes_file:
        print(
            f"  logical:    "
            f"{os.path.relpath(args.logical_routes_file, _REPO_ROOT)}"
        )
    if args.phase == "both":
        print(f"  experts:    {args.experts_compute} (intermediate={args.intermediate_size})")
    print()

    # `--exp-dispatch-mode` drives the per-token mid-selection rule (greedy
    # free-ride + deduplication vs uniform F + no deduplication). `--exp-combine-mode` is
    # documented separately for clarity but the per-token decisions feed
    # both halves of the trace, so a half-optimised mix (e.g. dispatch
    # piggyback + combine regular) isn't a real configuration; we just
    # surface the mismatch as a warning rather than fail.
    if (args.exp_dispatch_mode, args.exp_combine_mode) not in {
            ("piggyback", "pbfr"),
            ("piggyback_staged", "pbfr"),
            ("piggyback_staged_mid", "pbfr"),
            ("piggyback_generalized", "pbfr"),
            ("regular_generalized", "regular"),
            ("regular", "regular")}:
        print(f"[warn] --exp-dispatch-mode={args.exp_dispatch_mode} paired with "
              f"--exp-combine-mode={args.exp_combine_mode} mixes optimisation "
              f"levels; the routing decisions baked into the trace follow "
              f"--exp-dispatch-mode.", file=sys.stderr)

    lp_weights: Optional[LpWeights] = None
    link_weights: Optional[LinkWeights] = None
    link_costs: Optional[LinkCosts] = None
    link_load_offsets: Optional[LinkLoadOffsets] = None
    if args.lp_weights_file:
        lp_weights = load_lp_weights(args.lp_weights_file)
        link_weights = load_link_weights(args.lp_weights_file)
        print(f"  lp table:   "
              f"{os.path.relpath(args.lp_weights_file, _REPO_ROOT)} "
              f"({len(lp_weights)} subset entries, "
              f"{len(link_weights)} link weights)")
    if args.link_costs_file:
        link_costs = load_link_costs(args.link_costs_file)
        link_load_offsets = load_link_load_offsets(
            args.link_costs_file, args.tokens_per_rank
        )
        print(
            f"  link costs: "
            f"{os.path.relpath(args.link_costs_file, _REPO_ROOT)} "
            f"({len(link_costs)} directed edges)"
        )
    if args.mid_policy in ("subset_lp", "subset_lp_rr", "subset_lp_nosplit"):
        if not args.lp_weights_file:
            raise SystemExit(
                f"--mid-policy={args.mid_policy} requires --lp-weights-file "
                "generated for the selected topology/top-k/dispatch mode"
            )
    if (args.exp_dispatch_mode == "piggyback_generalized"
            and args.staged_path_policy in (
                "firsthop_rr_weighted", "interleaved_rr_onehop_weighted",
                "interleaved_rr_joint_onehop_weighted"
            )
            and not args.lp_weights_file):
        print(f"[warn] {args.staged_path_policy} has no --lp-weights-file; "
              "weighted choices fall back to round-robin.", file=sys.stderr)
    if (args.staged_path_policy in (
            "source_local_weighted_edge_balance_lookahead",
            "source_local_weighted_edge_balance_direct_aware",
            "source_local_weighted_edge_balance_direct_first",
            "source_local_weighted_edge_balance_direct_first_fixed_background",
            "source_local_weighted_edge_balance_forwarding_aware",
            "source_local_weighted_edge_balance_optional_forwarding",
        )
            and not args.link_costs_file):
        raise SystemExit(
            "the selected weighted source-local staged path policy "
            "requires --link-costs-file"
        )

    R = compute_per_token_routing(
        ep_size=args.ep_size,
        num_experts=args.num_experts,
        top_k=args.top_k,
        tokens_per_rank=args.tokens_per_rank,
        bytes_per_token=bytes_per_routing_sample,
        adjacency=adjacency,
        distribution=args.token_distribution,
        external_matrix=external_matrix,
        dirichlet_alpha=args.dirichlet_alpha,
        mid_policy=args.mid_policy,
        seed=args.seed,
        exp_dispatch_mode=args.exp_dispatch_mode,
        lp_weights=lp_weights,
        link_weights=link_weights,
        staged_path_policy=args.staged_path_policy,
        max_hops=args.max_hop_depth,
        source_2hop_before_relay_2hop=args.source_2hop_before_relay_2hop,
        extrapolate_external_experts=args.extrapolate_file_distribution,
        expert_placement_seed=args.expert_placement_seed,
        link_costs=link_costs,
        link_load_offsets=link_load_offsets,
        expert_picks_by_source=expert_picks_by_source,
        active_ranks=args.active_ranks,
        retain_token_routes=args.generalized_trace_granularity != "stage_aggregate",
    )
    if args.dependency_packet_size_kib <= 0:
        raise SystemExit("--dependency-packet-size-kib must be positive")
    R.dependency_packet_size_bytes = args.dependency_packet_size_kib * 1024

    if args.logical_routes_file:
        if args.exp_dispatch_mode != "piggyback_generalized":
            raise SystemExit(
                "--logical-routes-file currently requires "
                "--exp-dispatch-mode=piggyback_generalized"
            )
        if args.generalized_trace_granularity == "stage_aggregate":
            raise SystemExit(
                "--logical-routes-file requires retained token trees"
            )
        physicalize_forwarding_overlay(
            R, physical_adjacency, args.active_ranks
        )

    validate_reverse_combine(
        R, args.exp_dispatch_mode, args.exp_combine_mode,
        args.generalized_trace_granularity,
    )

    # Per-(variant, collective) byte breakdown: total + 16x16 src->dst matrix.
    # Switch is always flat; expander reads --exp-{dispatch,combine}-mode.
    # The same variant_emitters() lookup feeds both the trace generator
    # (compose_rank emitters) and the analytical byte matrix builder, so
    # meta.json exactly matches the wire bytes.
    bytes_per_variant: Dict[str, Dict[str, dict]] = {
        v: compute_variant_bytes(R, v, args.exp_dispatch_mode,
                                  args.exp_combine_mode, args.phase,
                                  args.generalized_trace_granularity)
        for v in args.emit_variants
    }

    if args.compact_meta:
        for collectives in bytes_per_variant.values():
            for entry in collectives.values():
                entry.pop("matrix", None)

    print(f"== Bytes on the wire (analytical, phase={args.phase}) ==")
    for v in args.emit_variants:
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
    flops_per_app = (
        6 * args.hidden_size * args.intermediate_size
        * args.token_coalescing_factor
    )
    if args.experts_compute == "sized" and args.phase == "both":
        experts_flops_per_rank = {
            r: R.expert_apps_per_rank.get(r, 0) * flops_per_app
            for r in range(args.ep_size)
        }
        experts_tensor_per_rank = {
            r: R.expert_apps_per_rank.get(r, 0) * bytes_per_routing_sample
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
            variant, args.exp_dispatch_mode, args.exp_combine_mode,
            args.generalized_trace_granularity)
        disp, comb = disp_pair[0], comb_pair[0]
        return lambda r: compose_rank(r, args.ep_size, R, args.phase,
                                      disp, comb, "mb",
                                      experts_flops_per_rank,
                                      experts_tensor_per_rank,
                                      args.active_ranks)

    out_root = os.path.join(args.out_dir, args.name)
    for v in args.emit_variants:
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
    for A in args.active_ranks:
        multi = sum(R.multi_count[A].values())
        forwarded = sum(
            count
            for per_leaf in R.forward_count.get(A, {}).values()
            for count in per_leaf.values()
        )
        residual = sum(R.residual_count[A].values())
        f_pig_per_source[str(A)] = ((forwarded - residual) / multi) if multi > 0 else 0.0

    meta = {
        "name": args.name,
        "trace_dependency_model": (
            "packet_dependency_aggregate"
            if args.exp_dispatch_mode == "piggyback_generalized"
            and args.generalized_trace_granularity
            == "packet_dependency_aggregate"
            else
            "dependency_aggregate"
            if args.exp_dispatch_mode == "piggyback_generalized"
            and args.generalized_trace_granularity == "dependency_aggregate"
            else
            "stage_aggregate"
            if args.exp_dispatch_mode == "piggyback_generalized"
            and args.generalized_trace_granularity == "stage_aggregate"
            else
            "exact_token_tree"
            if args.exp_dispatch_mode == "piggyback_generalized"
            else "exact_independent_paths"
            if args.exp_dispatch_mode == "regular_generalized"
            else "aggregate_flow"
        ),
        "phase": args.phase,
        "variants": list(args.emit_variants),
        "expander_modes": {
            "dispatch": args.exp_dispatch_mode,
            "combine":  args.exp_combine_mode,
        },
        "ep_size": args.ep_size,
        "active_ranks": list(args.active_ranks),
        "active_rank_count": len(args.active_ranks),
        "forwarding_only_ranks": sorted(
            set(range(args.ep_size)) - set(args.active_ranks)
        ),
        "num_experts": args.num_experts,
        "top_k": args.top_k,
        "tokens_per_rank": args.tokens_per_rank * args.token_coalescing_factor,
        "routing_samples_per_rank": args.tokens_per_rank,
        "token_coalescing_factor": args.token_coalescing_factor,
        "hidden_size": args.hidden_size,
        "intermediate_size": args.intermediate_size,
        "bytes_per_val": args.bytes_per_val,
        "bytes_per_token": logical_bytes_per_token,
        "bytes_per_routing_sample": bytes_per_routing_sample,
        "token_distribution": args.token_distribution,
        "distribution_file": os.path.relpath(args.distribution_file, _REPO_ROOT),
        "expert_picks_file": (
            os.path.relpath(args.expert_picks_file, _REPO_ROOT)
            if args.expert_picks_file else None
        ),
        "file_distribution_extrapolation": (
            {
                "enabled": True,
                "source_profiles": int(external_matrix.shape[0]),
                "source_expert_profiles": int(external_matrix.shape[1]),
                "target_ranks": len(args.active_ranks),
                "target_experts": args.num_experts,
                "source_row_mapping": "rank modulo source_profiles",
                "expert_mapping": "tile then seeded permutation",
            }
            if args.token_distribution == "file"
            and args.extrapolate_file_distribution
            and external_matrix is not None
            else {"enabled": False}
        ),
        "mid_policy": args.mid_policy,
        "staged_path_policy": args.staged_path_policy,
        "link_costs_file": (
            os.path.relpath(args.link_costs_file, _REPO_ROOT)
            if args.link_costs_file else None
        ),
        "max_hop_depth": args.max_hop_depth,
        "generalized_trace_granularity": args.generalized_trace_granularity,
        "dependency_packet_size_KiB": args.dependency_packet_size_kib,
        "routes_file": os.path.relpath(args.routes_file, _REPO_ROOT),
        "logical_routes_file": (
            os.path.relpath(args.logical_routes_file, _REPO_ROOT)
            if args.logical_routes_file else None
        ),
        "seed": args.seed,
        "expert_placement_seed": args.expert_placement_seed,
        # Per-(variant, collective) bytes. Each entry is
        # {"mode": str, "total": int, "matrix": [[int]*ep_size]*ep_size}
        # where matrix[i][j] is bytes rank i sends to rank j during that
        # collective. Only collectives that the chosen --phase actually emits
        # are present.
        "bytes": bytes_per_variant,
        "f_pig_aggregate_per_source": f_pig_per_source,
        "pair_stats": (
            {} if args.compact_meta
            else {f"{a}->{c}": s for (a, c), s in R.pair_stats.items()}
        ),
        "route_case_counts": {k: int(v) for k, v in sorted(R.route_case_counts.items())},
        "route_case_option_counts": {
            case: {k: int(v) for k, v in sorted(counts.items())}
            for case, counts in sorted(R.route_case_option_counts.items())
        },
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
    print("Generated generalized traces under "
          f"{os.path.relpath(out_root, _REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
