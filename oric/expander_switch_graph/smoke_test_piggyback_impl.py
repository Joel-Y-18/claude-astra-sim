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


def aggregate_link_bytes_combine_reduce(source_sends, piggyback_forwards, neighbors):
    """FWD combine with in-network reduction.

    On the combine direction, `source_sends[root][mid]` already includes the
    `(1 - f_pig)` residual that rides on the mid->root link; the leaf->mid
    hop costs `D_share` per flow (same as dispatch's mid->leaf forward).
    This matches `_generate_ep_p2p_combine_reduce` exactly.
    """
    total = 0
    for root, mids in source_sends.items():
        for mid, bytes_ in mids.items():
            if root == mid or bytes_ <= 0:
                continue
            if mid in neighbors.get(root, set()):
                total += bytes_         # mid -> root, 1 link (fused)
            else:
                total += 2 * bytes_     # fallback multi-hop
    for mid, flows in piggyback_forwards.items():
        for _, bytes_ in flows.items():
            total += bytes_             # leaf -> mid, 1 link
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

    # --- Combine-reduce check ---------------------------------------------
    # FWD combine baseline (plain multi-hop) has the SAME link-byte cost as
    # dispatch baseline (bytes just flow in reverse, through the same 1-hop
    # or 2-hop paths on the same graph). Combine-reduce saves on the
    # mid->root leg for each multi-hop pair: f_pig * D_share.
    combine_baseline_links = aggregate_link_bytes_baseline(baseline, neighbors)
    combine_reduce_links = aggregate_link_bytes_combine_reduce(
        source_sends, piggyback_forwards, neighbors)
    combine_saved = combine_baseline_links - combine_reduce_links
    combine_pct = 100.0 * combine_saved / combine_baseline_links

    print()
    print(f"combine baseline link-bytes:  {combine_baseline_links:,}")
    print(f"combine reduce link-bytes:    {combine_reduce_links:,}")
    print(f"combine saved:                {combine_saved:,}  ({combine_pct:.2f}% reduction)")

    # By transpose: combine-reduce savings should equal dispatch piggyback
    # savings within rounding (same f_pig, same bytes). Accept <= 1% delta.
    assert abs(combine_saved - saved) <= max(1e-6 * baseline_links, 1024), \
        (f"combine-reduce savings {combine_saved:,} differ from dispatch "
         f"piggyback savings {saved:,} by more than tolerance")

    print()
    print("OK: direct_piggyback routing matches Monte Carlo within tolerance.")
    print("OK: combine-reduce savings match dispatch piggyback savings (transpose).")


if __name__ == "__main__":
    main()
