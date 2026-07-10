#!/usr/bin/env python3
"""Generate the 256-board capacitated Boardfly abstraction.

Parallel physical cables are retained in ``cables`` and collapsed into
capacity-weighted board pairs in ``edges`` and ``adjacency``.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx


def board_id(group: int, local_board: int, boards_per_group: int) -> int:
    return group * boards_per_group + local_board


def split_peer_stubs(
    peers: list[int], extra_peers: set[int], boards: int, links_per_board: int,
    rng: random.Random,
) -> dict[int, list[int]]:
    """Assign group-to-group cable stubs evenly to boards.

    A peer occurs once normally and twice when it is in ``extra_peers``.
    Duplicate stubs for one peer are required to land on different boards.
    """
    stubs = peers + sorted(extra_peers)
    assert len(stubs) == boards * links_per_board

    for _attempt in range(10000):
        rng.shuffle(stubs)
        chunks = [
            stubs[i * links_per_board : (i + 1) * links_per_board]
            for i in range(boards)
        ]
        if all(len(chunk) == len(set(chunk)) for chunk in chunks):
            assigned: dict[int, list[int]] = defaultdict(list)
            for local_board, chunk in enumerate(chunks):
                for peer in chunk:
                    assigned[peer].append(local_board)
            return dict(assigned)
    raise RuntimeError("failed to distribute inter-group stubs across boards")


def add_cable(
    cables: list[dict], u: int, v: int, scope: str, bandwidth_tbps: float,
) -> None:
    cables.append({
        "id": len(cables),
        "u": min(u, v),
        "v": max(u, v),
        "scope": scope,
        "bandwidth_tbps": bandwidth_tbps,
    })


def generate(args: argparse.Namespace) -> dict:
    if args.boards_per_group != 8:
        raise ValueError("this construction currently requires 8 boards per group")
    if args.internal_extra_degree != 4:
        raise ValueError("11 internal links require a degree-4 extra graph over K8")
    expected_external_extra = (
        args.boards_per_group * args.external_links_per_board
        - (args.groups - 1)
    )
    if args.external_extra_degree != expected_external_extra:
        raise ValueError(
            "external extra degree must be "
            f"{expected_external_extra} for the requested dimensions"
        )

    rng = random.Random(args.seed)
    cables: list[dict] = []

    # Each group starts as K8 (one cable to every peer board), then a random
    # 4-regular simple graph selects the four peers receiving a second cable.
    internal_extra_edges: dict[int, list[list[int]]] = {}
    for group in range(args.groups):
        for left in range(args.boards_per_group):
            for right in range(left + 1, args.boards_per_group):
                add_cable(
                    cables,
                    board_id(group, left, args.boards_per_group),
                    board_id(group, right, args.boards_per_group),
                    "intra_group",
                    args.link_bandwidth_tbps,
                )
        extra_seed = rng.randrange(1 << 63)
        extra = nx.random_regular_graph(
            args.internal_extra_degree, args.boards_per_group, seed=extra_seed
        )
        internal_extra_edges[group] = [
            [int(u), int(v)] for u, v in sorted(extra.edges())
        ]
        for left, right in extra.edges():
            add_cable(
                cables,
                board_id(group, int(left), args.boards_per_group),
                board_id(group, int(right), args.boards_per_group),
                "intra_group",
                args.link_bandwidth_tbps,
            )

    # K32 guarantees one cable between every pair of groups. A random
    # 9-regular simple graph selects nine distinct peers per group that get a
    # second cable, reaching 40 group-external cables exactly.
    external_extra_seed = rng.randrange(1 << 63)
    external_extra = nx.random_regular_graph(
        args.external_extra_degree, args.groups, seed=external_extra_seed
    )
    extra_peers = {
        group: set(int(peer) for peer in external_extra.neighbors(group))
        for group in range(args.groups)
    }

    endpoint_assignment: dict[int, dict[int, list[int]]] = {}
    for group in range(args.groups):
        peers = [peer for peer in range(args.groups) if peer != group]
        endpoint_assignment[group] = split_peer_stubs(
            peers,
            extra_peers[group],
            args.boards_per_group,
            args.external_links_per_board,
            rng,
        )

    for left_group in range(args.groups):
        for right_group in range(left_group + 1, args.groups):
            left_boards = endpoint_assignment[left_group][right_group]
            right_boards = endpoint_assignment[right_group][left_group]
            assert len(left_boards) == len(right_boards)
            rng.shuffle(right_boards)
            for left, right in zip(left_boards, right_boards):
                add_cable(
                    cables,
                    board_id(left_group, left, args.boards_per_group),
                    board_id(right_group, right, args.boards_per_group),
                    "inter_group",
                    args.link_bandwidth_tbps,
                )

    pair_cables: dict[tuple[int, int], list[int]] = defaultdict(list)
    pair_scopes: dict[tuple[int, int], set[str]] = defaultdict(set)
    for cable in cables:
        pair = (cable["u"], cable["v"])
        pair_cables[pair].append(cable["id"])
        pair_scopes[pair].add(cable["scope"])

    edges = []
    adjacency: dict[str, dict[str, dict]] = {
        str(node): {} for node in range(args.groups * args.boards_per_group)
    }
    for (u, v), cable_ids in sorted(pair_cables.items()):
        multiplicity = len(cable_ids)
        scope_set = pair_scopes[(u, v)]
        assert len(scope_set) == 1
        scope = next(iter(scope_set))
        edge = {
            "u": u,
            "v": v,
            "scope": scope,
            "multiplicity": multiplicity,
            "capacity_tbps": multiplicity * args.link_bandwidth_tbps,
            "cable_ids": cable_ids,
        }
        edges.append(edge)
        value = {
            "scope": scope,
            "multiplicity": multiplicity,
            "capacity_tbps": edge["capacity_tbps"],
        }
        adjacency[str(u)][str(v)] = value
        adjacency[str(v)][str(u)] = value

    payload = {
        "metadata": {
            "name": args.name,
            "seed": args.seed,
            "groups": args.groups,
            "boards_per_group": args.boards_per_group,
            "board_count": args.groups * args.boards_per_group,
            "link_bandwidth_tbps": args.link_bandwidth_tbps,
            "internal_links_per_board": 7 + args.internal_extra_degree,
            "external_links_per_board": args.external_links_per_board,
            "total_links_per_board": (
                7 + args.internal_extra_degree + args.external_links_per_board
            ),
            "internal_construction": "K8 plus random 4-regular extra graph",
            "external_construction": "K32 plus random 9-regular extra graph",
            "external_extra_seed": external_extra_seed,
        },
        "boards": [
            {
                "id": board_id(group, local, args.boards_per_group),
                "group": group,
                "local_board": local,
            }
            for group in range(args.groups)
            for local in range(args.boards_per_group)
        ],
        "internal_extra_edges": internal_extra_edges,
        "external_extra_group_edges": [
            [int(u), int(v)] for u, v in sorted(external_extra.edges())
        ],
        "cables": cables,
        "edges": edges,
        "adjacency": adjacency,
    }
    validate(payload)
    return payload


def validate(payload: dict) -> None:
    meta = payload["metadata"]
    groups = meta["groups"]
    boards_per_group = meta["boards_per_group"]
    board_count = meta["board_count"]
    cables = payload["cables"]

    internal_degree = Counter()
    external_degree = Counter()
    group_pair_count = Counter()
    internal_pair_count = Counter()
    board_remote_groups: dict[int, list[int]] = defaultdict(list)

    for cable in cables:
        u, v = cable["u"], cable["v"]
        ug, vg = u // boards_per_group, v // boards_per_group
        if cable["scope"] == "intra_group":
            assert ug == vg
            internal_degree[u] += 1
            internal_degree[v] += 1
            internal_pair_count[(u, v)] += 1
        else:
            assert ug != vg
            external_degree[u] += 1
            external_degree[v] += 1
            group_pair_count[tuple(sorted((ug, vg)))] += 1
            board_remote_groups[u].append(vg)
            board_remote_groups[v].append(ug)

    assert set(internal_degree.values()) == {meta["internal_links_per_board"]}
    assert set(external_degree.values()) == {meta["external_links_per_board"]}
    assert set(internal_pair_count.values()) <= {1, 2}
    assert len(group_pair_count) == groups * (groups - 1) // 2
    assert set(group_pair_count.values()) <= {1, 2}
    for group in range(groups):
        counts = [
            count for pair, count in group_pair_count.items() if group in pair
        ]
        assert counts.count(2) == meta["external_links_per_board"] * boards_per_group - (groups - 1)
        assert sum(counts) == meta["external_links_per_board"] * boards_per_group
    for board in range(board_count):
        assert len(board_remote_groups[board]) == len(set(board_remote_groups[board]))

    graph = nx.Graph()
    graph.add_nodes_from(range(board_count))
    graph.add_edges_from((edge["u"], edge["v"]) for edge in payload["edges"])
    assert nx.is_connected(graph)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--groups", type=int, default=32)
    parser.add_argument("--boards-per-group", type=int, default=8)
    parser.add_argument("--internal-extra-degree", type=int, default=4)
    parser.add_argument("--external-links-per-board", type=int, default=5)
    parser.add_argument("--external-extra-degree", type=int, default=9)
    parser.add_argument("--link-bandwidth-tbps", type=float, default=3.2)
    parser.add_argument("--seed", type=lambda value: int(value, 0), default=0xB04DF17)
    parser.add_argument("--name", default="boardfly_256b_32g_seedb04df17")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent
        / "generated/boardfly_256b_32g_seedb04df17.json",
    )
    args = parser.parse_args()

    payload = generate(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {args.output}")
    print(
        f"boards={payload['metadata']['board_count']} "
        f"cables={len(payload['cables'])} "
        f"capacitated_edges={len(payload['edges'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
