#!/usr/bin/env python3
"""Chakra trace emission for the round-allreduce study and the ASTRA-sim runner.

The MoE block (dispatch -> expert compute -> combine) is emitted with the
unchanged generator functions (``compose_rank`` and the exact token-tree
emitters). The all-reduce rounds that precede it are emitted here as
point-to-point messages on the physical expander links of a BFS
shortest-path tree rooted at rank 0. One all-reduce has four phases:

  1. reduce   -- transpose tree: a rank sends its (partially reduced) link-load
                 vector to its parent once all of its children have reported;
  2. broadcast-- tree: rank 0 sends the reduced vector down; every rank
                 forwards it to its children on receipt;
  3. ack      -- transpose tree: a rank acknowledges to its parent once it has
                 the result and all of its children have acknowledged;
  4. release  -- tree: once rank 0 holds every ack it releases the ranks, which
                 forward the release down the tree.

Round r+1 (and, after the last round, the dispatch) starts at a rank when it
has received (rank 0: sent) the release of round r, so consecutive rounds and
the dispatch are separated by a global barrier. Planning work between rounds is
charged zero time, as the evaluation of V5.5 charges zero planning time.
"""

from __future__ import annotations

import itertools
import os
import re
import subprocess
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from ra_core import REPO, gen

BIN = REPO / "build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware"
SYSTEM_CONFIG = {
    16: REPO / "oric/microbench/configs/system/1D_16npus.json",
    32: REPO / "oric/microbench/configs/system/1D_32npus.json",
}
NETWORK_CONFIG = {
    ("switch", 16): REPO / "oric/microbench/configs/network/1D_16npus_shared_switch.yml",
    ("switch", 32): REPO / "oric/microbench/configs/network/1D_32npus_shared_switch.yml",
    ("expander", 16): REPO / "oric/microbench/configs/network/1D_16npus_fc.yml",
    ("expander", 32): REPO / "oric/microbench/configs/network/1D_32npus_fc.yml",
}
REMOTE_MEMORY = REPO / "examples/remote_memory/analytical/no_memory_expansion.json"
SUPPRESS = ("--suppress-schedule-log=true --suppress-reconfig-log=true "
            "--suppress-issue-queue-log=true --suppress-ep-network-log=true").split()

# Tags of all-reduce messages: disjoint from token-tree tags (< 2e9 for
# every evaluated size) and unique per (round, phase) on every directed edge.
AR_TAG_BASE = 2_000_000_000
AR_ID_BASE = 1_000_000_000          # node-id offset, disjoint from MoE node ids
ACK_BYTES = 8


def allreduce_payload_bytes(num_links: int) -> int:
    """One int32 load per directed link plus one 8-byte scalar."""
    return 4 * num_links + 8


# ---------------------------------------------------------------------------
# BFS tree
# ---------------------------------------------------------------------------


def bfs_tree(adjacency: Dict[int, Set[int]], root: int = 0
             ) -> Tuple[Dict[int, Optional[int]], Dict[int, List[int]], int]:
    """Shortest-path tree from ``root``; parent = smallest-id previous-level neighbour."""
    level = {root: 0}
    queue = deque([root])
    while queue:
        u = queue.popleft()
        for v in sorted(adjacency[u]):
            if v not in level:
                level[v] = level[u] + 1
                queue.append(v)
    if len(level) != len(adjacency):
        raise ValueError("topology is disconnected")
    parent: Dict[int, Optional[int]] = {root: None}
    children: Dict[int, List[int]] = {v: [] for v in adjacency}
    for v in sorted(level, key=lambda x: (level[x], x)):
        if v == root:
            continue
        p = min(u for u in adjacency[v] if level[u] == level[v] - 1)
        parent[v] = p
        children[p].append(v)
    return parent, children, max(level.values())


# ---------------------------------------------------------------------------
# All-reduce emission
# ---------------------------------------------------------------------------


def _tag(round_index: int, phase: int) -> int:
    return AR_TAG_BASE + round_index * 10 + phase


def emit_allreduce_rounds(rank: int, rounds: int, parent: Dict[int, Optional[int]],
                          children: Dict[int, List[int]], payload: int,
                          ) -> Tuple[List[gen.ChakraNode], List[gen.ChakraNode]]:
    """Return (nodes, gate) for ``rounds`` four-phase all-reduces at ``rank``.

    ``gate`` lists the nodes after which this rank may start the dispatch.
    """
    idgen = itertools.count(AR_ID_BASE)
    nodes: List[gen.ChakraNode] = []
    # A 10 ns compute-bound start node: a zero-duration node at tick 0 trips
    # the analytical event-queue assertion (see gen.make_compute).
    start = gen.make_compute(idgen, f"ra_rank{rank}_ar_start", flops=8_000_000,
                             tensor_size=1000)
    nodes.append(start)
    gate: List[gen.ChakraNode] = [start]
    if rounds == 0:
        return nodes, gate
    up = parent[rank]
    kids = children[rank]
    for r in range(1, rounds + 1):
        pre = gate
        # Phase 1: reduce up the tree.
        red_in = [gen.make_recv(idgen, c, rank, payload, f"ar_r{r}_reduce_recv_from_{c}",
                                parents=pre, ep_direct_route=True, tag=_tag(r, 1))
                  for c in kids]
        nodes.extend(red_in)
        if up is not None:
            red_out = gen.make_send(idgen, rank, up, payload, f"ar_r{r}_reduce_send_to_{up}",
                                    parents=red_in or pre, ep_direct_route=True, tag=_tag(r, 1))
            nodes.append(red_out)
            # Phase 2: receive the broadcast from the parent.
            have_result = [gen.make_recv(idgen, up, rank, payload, f"ar_r{r}_bcast_recv_from_{up}",
                                         parents=pre, ep_direct_route=True, tag=_tag(r, 2))]
            nodes.extend(have_result)
        else:
            have_result = red_in or pre
        bc_out = [gen.make_send(idgen, rank, c, payload, f"ar_r{r}_bcast_send_to_{c}",
                                parents=have_result, ep_direct_route=True, tag=_tag(r, 2))
                  for c in kids]
        nodes.extend(bc_out)
        # Phase 3: acknowledgements up the tree.
        ack_in = [gen.make_recv(idgen, c, rank, ACK_BYTES, f"ar_r{r}_ack_recv_from_{c}",
                                parents=pre, ep_direct_route=True, tag=_tag(r, 3))
                  for c in kids]
        nodes.extend(ack_in)
        if up is not None:
            ack_out = gen.make_send(idgen, rank, up, ACK_BYTES, f"ar_r{r}_ack_send_to_{up}",
                                    parents=have_result + ack_in, ep_direct_route=True,
                                    tag=_tag(r, 3))
            nodes.append(ack_out)
            # Phase 4: release from the parent, forwarded to the children.
            released = [gen.make_recv(idgen, up, rank, ACK_BYTES, f"ar_r{r}_release_recv_from_{up}",
                                      parents=pre, ep_direct_route=True, tag=_tag(r, 4))]
            nodes.extend(released)
        else:
            released = ack_in or have_result
        rel_out = [gen.make_send(idgen, rank, c, ACK_BYTES, f"ar_r{r}_release_send_to_{c}",
                                 parents=released, ep_direct_route=True, tag=_tag(r, 4))
                   for c in kids]
        nodes.extend(rel_out)
        # The rank may start the next round once it is released (rank 0: has
        # issued its releases; a non-root rank: has received its release).
        gate = released if up is not None else (rel_out or released)
    return nodes, gate


# ---------------------------------------------------------------------------
# Trace writing
# ---------------------------------------------------------------------------


def experts_sizing(case, apps: Dict[int, int]):
    flops_per_app = 6 * case.hidden_size * case.intermediate_size
    flops = {r: apps.get(r, 0) * flops_per_app for r in range(case.ep_size)}
    tensor = {r: apps.get(r, 0) * case.bytes_per_token for r in range(case.ep_size)}
    return flops, tensor


def write_traces(out_dir: Path, name: str, case, solution, variant: str, phase: str,
                 allreduce_rounds: int = 0, adjacency: Optional[Dict[int, Set[int]]] = None,
                 num_links: int = 0, moe: bool = True) -> Path:
    """Write one ASTRA-sim workload (one .et per rank) and comm_groups.json.

    variant: "switch" (flat dispatch on the shared switch) or "expander"
             (exact token trees on expander links).
    phase:   "both" (dispatch, experts, combine) or "dispatch".
    allreduce_rounds: number of four-phase all-reduces before the dispatch.
    moe: False emits only the all-reduce rounds (timing of the rounds alone).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    flops, tensor = experts_sizing(case, solution.expert_apps_per_rank)
    if variant == "switch":
        disp, comb = gen.SWITCH_DISPATCH[0], gen.SWITCH_COMBINE[0]
    else:
        disp, comb = gen.EXP_DISPATCH_GENERALIZED[0], gen.EXP_COMBINE_GENERALIZED[0]
    if allreduce_rounds:
        parent, children, _ = bfs_tree(adjacency)
        payload = allreduce_payload_bytes(num_links)
    for rank in range(case.ep_size):
        prelude: List[gen.ChakraNode] = []
        gate: List[gen.ChakraNode] = []
        if allreduce_rounds or not moe:
            if allreduce_rounds:
                prelude, gate = emit_allreduce_rounds(rank, allreduce_rounds, parent,
                                                      children, payload)
        body: List[gen.ChakraNode] = []
        if moe:
            body = gen.compose_rank(rank, case.ep_size, solution, phase, disp, comb, "mb",
                                    flops, tensor, None)
            if gate:
                body[0].data_deps.extend(node.id for node in gate)  # starter waits
        path = out_dir / f"{name}.{rank}.et"
        with open(path, "wb") as handle:
            meta = gen.GlobalMetadata()
            meta.version = "ep-microbench-0.1"
            gen.encode_message(handle, meta)
            for node in prelude + body:
                gen.encode_message(handle, node)
    gen.write_comm_groups(str(out_dir), case.ep_size)
    if hasattr(solution, "_token_tree_rank_index"):
        delattr(solution, "_token_tree_rank_index")
    return out_dir / name


# ---------------------------------------------------------------------------
# ASTRA-sim runner
# ---------------------------------------------------------------------------


def run_astra(workload_prefix: Path, ep_size: int, network: str, packet_kib: int,
              log_path: Path) -> Dict[str, float]:
    """Run ASTRA-sim exactly as run_astra_sim_case.sh does (without Docker)."""
    command = [
        str(BIN),
        f"--workload-configuration={workload_prefix}",
        f"--system-configuration={SYSTEM_CONFIG[ep_size]}",
        f"--network-configuration={NETWORK_CONFIG[(network, ep_size)]}",
        f"--remote-memory-configuration={REMOTE_MEMORY}",
        f"--comm-group-configuration={workload_prefix.parent / 'comm_groups.json'}",
        "--no-bw-recording=true", "--enable-reconfiguration=false",
        f"--ep-packet-size={packet_kib}",
        *SUPPRESS,
    ]
    if network == "switch":
        command[1:1] = ["--ep-main-topo-split=true", "--link-random-queue=true"]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    with open(log_path, "w") as handle:
        rc = subprocess.run(command, cwd=REPO, stdout=handle, stderr=subprocess.STDOUT).returncode
    elapsed = time.monotonic() - started
    walls = [int(m.group(1)) for m in re.finditer(r"Wall time: ([0-9]+)",
                                                   log_path.read_text(errors="replace"))]
    if rc != 0 or len(walls) != ep_size:
        raise RuntimeError(f"ASTRA-sim failed (rc={rc}, walls={len(walls)}): {log_path}")
    return {"wall_ms": max(walls) / 1e6, "min_rank_wall_ms": min(walls) / 1e6,
            "sim_seconds": elapsed}
