#!/usr/bin/env python3
"""Smoke test: make sure _compute_ep_routing_direct_piggyback in
TransformerMoeLayer produces aggregate link-byte reductions that agree with
the Monte Carlo in simulate_piggyback_savings.py within ~2pp.

Run with the MLSynth venv:
    extern/MLSynth/mlsynth_venv/bin/python oric/expander_switch_graph/smoke_test_piggyback_impl.py
"""

import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
mlsynth_root = os.path.abspath(os.path.join(here, "..", "..", "extern", "MLSynth"))
sys.path.insert(0, mlsynth_root)

from Layer.TransformerMoeLayer import TransformerMoeLayer  # noqa: E402


def aggregate_link_bytes_baseline(routing_baseline, neighbors):
    """For plain direct mode: direct pair uses 1 link, multi-hop uses 2 links.

    This mirrors what the analytical backend would do: resolve a send(A, C)
    to a 2-hop chunk and charge both links.
    """
    total = 0
    for src, dsts in routing_baseline.items():
        for dst, bytes_ in dsts.items():
            if src == dst or bytes_ <= 0:
                continue
            if dst in neighbors.get(src, set()):
                total += bytes_         # direct, 1 link
            else:
                total += 2 * bytes_     # backend-resolved multi-hop, 2 links
    return total


def aggregate_link_bytes_piggyback(source_sends, piggyback_forwards, neighbors):
    """Direct contributions + explicit D->C piggyback forwards (1 link each)."""
    total = 0
    for src, dsts in source_sends.items():
        for dst, bytes_ in dsts.items():
            if src == dst or bytes_ <= 0:
                continue
            if dst in neighbors.get(src, set()):
                total += bytes_
            else:
                total += 2 * bytes_     # fallback multi-hop still 2 links
    for mid, flows in piggyback_forwards.items():
        for _, bytes_ in flows.items():
            total += bytes_             # D -> C, 1 link (A -> D already counted above)
    return total


def main():
    # qwen2-57B numbers
    num_experts = 64
    K = 8
    ep_size = 16
    hidden = 3584
    bytes_per_val = 2
    num_batches = 1
    seq_len = 256  # small to keep test fast and deterministic
    capacity = 1.25

    routes_file = os.path.join(
        mlsynth_root, "..", "..",
        "oric/expander_switch_graph/expander_32n_8d_seed315/"
        "routes_16n_8d_min_hops_seed315_b.json",
    )
    routes_file = os.path.abspath(routes_file)

    layer = TransformerMoeLayer(
        num_layers=1,
        hidden_size=hidden,
        sequence_len=seq_len,
        vocab_size=1,
        ep_size=ep_size,
        tp_size=1,
        num_experts=num_experts,
        num_experts_per_tok=K,
        num_shared_experts=0,
        moe_intermediate_size=hidden * 4,
        capacity_factor=capacity,
        ep_comm_type="p2p",
        token_distribution="uniform",
        token_distribution_alpha=1e6,  # essentially uniform
        ep_routing="direct_piggyback",
        ep_routes_file=routes_file,
        num_attention_heads=28,
        num_kv_heads=4,
        bytes_per_val=bytes_per_val,
    )

    assert layer.ep_routing == "direct_piggyback", "piggyback mode did not load"
    assert layer.ep_adjacency is not None, "adjacency was not built"

    ep_group = list(range(ep_size))
    tokens_per_rank = num_batches * seq_len * capacity * K
    ep_comm_size = int(bytes_per_val * tokens_per_rank * hidden)

    # Baseline "plain direct mode" routing: just the current _compute_ep_routing
    # (piggyback mode wraps it, so we can call it directly for a clean baseline).
    layer_seed = 0xdeadbeef
    baseline, _ = layer._compute_ep_routing(ep_group, ep_comm_size, layer_seed)
    source_sends, _source_sends_original, piggyback_forwards = \
        layer._compute_ep_routing_direct_piggyback(
            ep_group, ep_comm_size, layer_seed)

    neighbors = layer.ep_adjacency

    # Sanity: aggregate routing[A][*] should be ~ ep_comm_size for each A
    # (modulo rounding). Check both baseline and source_sends.
    for A in ep_group:
        a_total_baseline = sum(baseline[A].values())
        assert abs(a_total_baseline - ep_comm_size) <= ep_size, \
            f"baseline total for A={A} is {a_total_baseline}, expected ~{ep_comm_size}"

    baseline_links = aggregate_link_bytes_baseline(baseline, neighbors)
    piggyback_links = aggregate_link_bytes_piggyback(
        source_sends, piggyback_forwards, neighbors)
    saved = baseline_links - piggyback_links
    pct = 100.0 * saved / baseline_links

    print(f"baseline link-bytes:  {baseline_links:,}")
    print(f"piggyback link-bytes: {piggyback_links:,}")
    print(f"saved:                {saved:,}  ({pct:.2f}% reduction)")

    # Monte-Carlo reference (from earlier runs on same expander + settings):
    # ~28% aggregate link-byte reduction. Formula is within ~1pp.
    assert 25.0 <= pct <= 31.0, \
        f"piggyback reduction {pct:.2f}% outside expected 25-31% window"

    # Count forwarded flows (sanity: should be non-empty)
    pig_flow_count = sum(len(flows) for flows in piggyback_forwards.values())
    print(f"piggyback flow count (D,(A,C)) triples: {pig_flow_count}")
    assert pig_flow_count > 0, "no piggyback forwards generated"

    print()
    print("OK: direct_piggyback routing matches Monte Carlo within tolerance.")


if __name__ == "__main__":
    main()
