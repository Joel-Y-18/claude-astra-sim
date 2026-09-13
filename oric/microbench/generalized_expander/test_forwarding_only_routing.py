#!/usr/bin/env python3
"""Focused regressions for forwarding-only-aware BATON routing."""

from __future__ import annotations

import unittest

import numpy as np

from gen_microbench_generalized import (
    bytes_matrix_dispatch_generalized_tree,
    compute_per_token_routing,
    physicalize_forwarding_overlay,
)


class ForwardingOnlyRoutingTest(unittest.TestCase):
    def setUp(self) -> None:
        # Active ranks 0,1,2 form the endpoints. Rank 3 can only forward.
        self.adjacency = {
            0: {1, 3},
            1: {0, 2},
            2: {1, 3},
            3: {0, 2},
        }
        self.picks = np.asarray([
            [[1, 2]],
            [[0, 2]],
            [[0, 1]],
        ], dtype=np.int64)
        self.costs = {
            (source, destination): 1.0
            for source, destinations in self.adjacency.items()
            for destination in destinations
        }
        self.offsets = {edge: 0.0 for edge in self.costs}
        self.offsets[(1, 2)] = 100.0
        self.offsets[(1, 0)] = 100.0

    def route(self, policy: str, offsets=None):
        return compute_per_token_routing(
            ep_size=4,
            num_experts=3,
            top_k=2,
            tokens_per_rank=1,
            bytes_per_token=1,
            adjacency=self.adjacency,
            distribution="uniform",
            external_matrix=None,
            dirichlet_alpha=1e6,
            mid_policy="round_robin",
            seed=7,
            exp_dispatch_mode="piggyback_generalized",
            staged_path_policy=policy,
            max_hops=3,
            link_costs=self.costs,
            link_load_offsets=offsets,
            expert_picks_by_source=self.picks,
            active_ranks=(0, 1, 2),
        )

    def test_canonical_policy_does_not_seed_idle_relay(self) -> None:
        routing = self.route("source_local_weighted_edge_balance_lookahead")
        self.assertEqual(routing.route_case_counts.get("forwarding_only_seed", 0), 0)
        self.assertNotIn((0, 3), routing.token_tree_edges[0][0])

    def test_forwarding_aware_policy_seeds_idle_relay(self) -> None:
        routing = self.route(
            "source_local_weighted_edge_balance_forwarding_aware",
            self.offsets,
        )
        self.assertGreater(routing.route_case_counts["forwarding_only_seed"], 0)
        self.assertIn((0, 3), routing.token_tree_edges[0][0])
        self.assertIn((3, 2), routing.token_tree_edges[0][0])

    def test_overlay_only_expands_a_removed_logical_edge(self) -> None:
        logical = {
            0: {1, 2},
            1: {0, 2},
            2: {0, 1},
            3: set(),
        }
        physical = {
            0: {2, 3},
            1: {2, 3},
            2: {0, 1},
            3: {0, 1},
        }
        picks = np.asarray([[[1]], [[0]], [[0]]], dtype=np.int64)
        routing = compute_per_token_routing(
            ep_size=4,
            num_experts=3,
            top_k=1,
            tokens_per_rank=1,
            bytes_per_token=7,
            adjacency=logical,
            distribution="uniform",
            external_matrix=None,
            dirichlet_alpha=1e6,
            mid_policy="round_robin",
            seed=11,
            exp_dispatch_mode="piggyback_generalized",
            staged_path_policy="interleaved_rr",
            max_hops=3,
            expert_picks_by_source=picks,
            active_ranks=(0, 1, 2),
        )
        physicalize_forwarding_overlay(routing, physical, (0, 1, 2))
        self.assertEqual(routing.token_tree_edges[0][0], ((0, 3), (3, 1)))
        matrix = bytes_matrix_dispatch_generalized_tree(routing)
        self.assertEqual(matrix[0, 3], 7)
        self.assertEqual(matrix[3, 1], 7)
        self.assertEqual(matrix[0, 1], 0)


if __name__ == "__main__":
    unittest.main()
