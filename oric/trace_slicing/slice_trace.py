#!/usr/bin/env python3
"""Slice MLSynth chakra traces to isolate specific phases of a single layer.

Produces small traces for the 6 variants:
  fwd_dispatch_only, fwd_combine_only, fwd_full_layer,
  bwd_grad_dispatch_only, bwd_grad_combine_only, bwd_full_layer.

PP comms are stripped so every rank starts at tick 0 independently.
For the comm-only variants a minimal "starter" compute is retained with its
inbound deps dropped, so the wire phase is measured with a realistic trigger.
"""
import argparse
import os
import re
import sys

from chakra.schema.protobuf.et_def_pb2 import (
    Node as ChakraNode,
    GlobalMetadata,
    COMP_NODE,
    COMM_SEND_NODE,
    COMM_RECV_NODE,
    COMM_COLL_NODE,
)
from chakra.src.third_party.utils.protolib import (
    decodeMessage as dm,
    encodeMessage as em,
)


PEER_SUFFIX_RE = re.compile(r"_(to|from|via)_\d+$")

def base_phase(name: str) -> str:
    """Strip '_to_X'/'_from_X'/'_via_X' suffix and leading COMP_/COMM_ prefix leaving the phase tag."""
    m = re.match(r"(?:COMP_NODE_|COMM_SEND_NODE_|COMM_RECV_NODE_|COMM_COLL_NODE_)?(.*)$", name)
    tag = m.group(1) if m else name
    return PEER_SUFFIX_RE.sub("", tag)


# ---------- Variant definitions ----------

# Map variant -> (layer_direction, keep rules)
# Layer-direction:  'FWD_b0' for FWD layer 0 of mb 0, or 'BCKWD_b0' for BWD layer 0 of mb 0.
#
# Keep rules are a dict with optional sub-keys:
#   exact   : set of exact tag names (after peer-suffix strip)
#   prefix  : iterable of tag-name prefixes (matches anything starting with it)
#   all     : bool — if True, keep everything except drop_names
#   drop_names : exact tag names to always drop
#
# The piggyback trace uses extra phase names like
#   ep_dispatch_piggyback_send_<D>, ep_dispatch_piggyback_recv_from_<S>,
#   ep_combine_piggyback_fwd_send_<D>, etc.
# Prefix matching ensures these are captured alongside the plain `ep_dispatch_send`.
VARIANTS = {
    "fwd_dispatch_only": {
        "dir_tag": "FWD_b0",
        "keep": {
            "exact": {"FWD_b0_attention_compute", "FWD_b0_gating_compute"},
            "prefix": ["FWD_b0_ep_dispatch"],
        },
    },
    "fwd_combine_only": {
        "dir_tag": "FWD_b0",
        "keep": {
            "exact": {"FWD_b0_routed_expert_compute", "FWD_b0_shared_expert_compute"},
            "prefix": ["FWD_b0_ep_combine"],
        },
    },
    "fwd_full_layer": {
        "dir_tag": "FWD_b0",
        "keep": {"all": True},
    },
    "bwd_grad_combine_only": {
        "dir_tag": "BCKWD_b0",
        # backward_start is a zero-duration marker that crashes the sim when it
        # is the only preceding compute (all 64 ranks fire it at tick 0).
        # Drop it and start the phase directly; there is no natural upstream
        # compute for grad_combine in an isolated slice.
        "keep": {
            "prefix": ["BCKWD_b0_ep_grad_combine"],
        },
    },
    "bwd_grad_dispatch_only": {
        "dir_tag": "BCKWD_b0",
        "keep": {
            "exact": {"BCKWD_b0_routed_expert_compute", "BCKWD_b0_shared_expert_compute"},
            "prefix": ["BCKWD_b0_ep_grad_dispatch"],
        },
    },
    "bwd_full_layer": {
        "dir_tag": "BCKWD_b0",
        "keep": {"all": True},
        # Same zero-duration issue as above — strip the placeholder start marker.
        "drop_names": {"BCKWD_b0_backward_start"},
    },
}


def load_nodes(path):
    with open(path, "rb") as f:
        gm = GlobalMetadata()
        if not dm(f, gm):
            raise RuntimeError(f"empty trace: {path}")
        nodes = []
        while True:
            n = ChakraNode()
            if not dm(f, n):
                break
            nodes.append(n)
    return gm, nodes


def find_layer0_range(nodes, dir_tag):
    """Return (start_idx, end_idx_exclusive) for 'first layer' of the given direction.

    FWD: first `FWD_b0_attention_compute` to second `FWD_b0_attention_compute` (exclusive).
    BWD: first `BCKWD_b0_backward_start` up to and including first
         `BCKWD_b0_attention_compute` that follows it (inclusive). We return
         end_idx exclusive pointing to the node after that attention_compute.
    """
    if dir_tag == "FWD_b0":
        target = "COMP_NODE_FWD_b0_attention_compute"
        idxs = [i for i, n in enumerate(nodes) if n.name == target]
        if len(idxs) < 2:
            raise RuntimeError(f"need >=2 {target} nodes, got {len(idxs)}")
        return idxs[0], idxs[1]
    elif dir_tag == "BCKWD_b0":
        start_name = "COMP_NODE_BCKWD_b0_backward_start"
        end_name = "COMP_NODE_BCKWD_b0_attention_compute"
        start_idxs = [i for i, n in enumerate(nodes) if n.name == start_name]
        if not start_idxs:
            raise RuntimeError(f"no {start_name} found")
        start = start_idxs[0]
        # find the closing attention_compute AFTER start, BEFORE any second
        # backward_start (else we'd span two layers).
        second_start = start_idxs[1] if len(start_idxs) > 1 else len(nodes)
        end = None
        for i in range(start + 1, second_start):
            if nodes[i].name == end_name:
                end = i + 1  # inclusive of attention_compute
                break
        if end is None:
            raise RuntimeError("no BCKWD_b0_attention_compute after backward_start")
        return start, end
    else:
        raise ValueError(dir_tag)


def slice_rank(nodes, variant_name):
    """Filter + renumber nodes for a single rank's trace. Returns list of new Node messages."""
    v = VARIANTS[variant_name]
    dir_tag = v["dir_tag"]
    keep_rules = v["keep"]
    drop_names = v.get("drop_names", set())

    exact_set = keep_rules.get("exact", set())
    prefix_tuple = tuple(keep_rules.get("prefix", []))
    keep_all = keep_rules.get("all", False)

    start, end = find_layer0_range(nodes, dir_tag)
    layer_nodes = nodes[start:end]

    # Apply name-based filter.
    def is_kept(n):
        # drop PP comm nodes (they have no EP peer suffix and live in this range on non-PP0 ranks)
        if n.name.startswith("COMM_SEND_NODE_") or n.name.startswith("COMM_RECV_NODE_"):
            return False
        tag = base_phase(n.name)
        if tag in drop_names:
            return False
        if keep_all:
            return True
        if tag in exact_set:
            return True
        if prefix_tuple and tag.startswith(prefix_tuple):
            return True
        return False

    kept_orig_ids = set(n.id for n in layer_nodes if is_kept(n))
    kept_nodes = [n for n in layer_nodes if is_kept(n)]

    # Build old_id -> new_id map (sequential from 0)
    id_map = {}
    new_nodes = []
    for new_id, n in enumerate(kept_nodes):
        id_map[n.id] = new_id

    for n in kept_nodes:
        nn = ChakraNode()
        nn.CopyFrom(n)
        nn.id = id_map[n.id]
        # filter deps: keep only those referencing kept nodes, remap to new ids
        new_data = [id_map[d] for d in n.data_deps if d in id_map]
        new_ctrl = [id_map[d] for d in n.ctrl_deps if d in id_map]
        # Clear and re-assign
        del nn.data_deps[:]
        del nn.ctrl_deps[:]
        nn.data_deps.extend(new_data)
        nn.ctrl_deps.extend(new_ctrl)
        new_nodes.append(nn)

    return new_nodes


def write_trace(out_path, gm, nodes):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        em(f, gm)
        for n in nodes:
            em(f, n)


def run_slice(in_dir, in_prefix, out_dir, out_prefix, variant, num_ranks):
    total_nodes = 0
    for r in range(num_ranks):
        in_file = os.path.join(in_dir, f"{in_prefix}.{r}.et")
        out_file = os.path.join(out_dir, f"{out_prefix}.{r}.et")
        gm, nodes = load_nodes(in_file)
        sliced = slice_rank(nodes, variant)
        write_trace(out_file, gm, sliced)
        total_nodes += len(sliced)
        if r == 0:
            print(f"  rank 0: {len(nodes)} -> {len(sliced)} nodes")
    print(f"  wrote {num_ranks} files to {out_dir}  (total sliced nodes: {total_nodes})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True, help="input chakra trace et/ dir")
    ap.add_argument("--in-prefix", required=True, help="filename prefix (without .R.et)")
    ap.add_argument("--out-dir", required=True, help="output dir")
    ap.add_argument("--out-prefix", required=True, help="output filename prefix")
    ap.add_argument("--variant", required=True, choices=sorted(VARIANTS.keys()))
    ap.add_argument("--num-ranks", type=int, default=64)
    args = ap.parse_args()

    run_slice(args.in_dir, args.in_prefix, args.out_dir, args.out_prefix, args.variant, args.num_ranks)


if __name__ == "__main__":
    main()
