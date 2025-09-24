#!/usr/bin/env python3
import argparse
import os
import sys


def add_paths(repo_root: str) -> None:
    chakra_dir = os.path.join(repo_root, "extern", "graph_frontend", "chakra")
    proto_dir = os.path.join(chakra_dir, "schema", "protobuf")
    utils_dir = os.path.join(chakra_dir, "src", "third_party", "utils")
    sys.path.insert(0, proto_dir)
    sys.path.insert(0, utils_dir)


def get_repo_root() -> str:
    this_dir = os.path.dirname(os.path.realpath(__file__))
    return os.path.abspath(os.path.join(this_dir, ".."))


def coord_to_rank(dp_idx: int, pp_idx: int, tp_idx: int, dp: int, pp: int, tp: int) -> int:
    return dp_idx * (pp * tp) + pp_idx * tp + tp_idx


def build_comm_attr(name: str, value) -> "pb.AttributeProto":
    attr = pb.AttributeProto()
    attr.name = name
    if isinstance(value, bool):
        attr.bool_val = value
    elif isinstance(value, int):
        # Choose int64 for generality
        attr.int64_val = int(value)
    elif isinstance(value, str):
        attr.string_val = value
    else:
        raise ValueError(f"Unsupported attr type for {name}: {type(value)}")
    return attr


def build_bool_list_attr(name: str, values) -> "pb.AttributeProto":
    attr = pb.AttributeProto()
    attr.name = name
    bl = pb.BoolList()
    bl.values.extend([bool(v) for v in values])
    attr.bool_list.CopyFrom(bl)
    return attr


def new_node(node_id: int, name: str, node_type: int) -> "pb.Node":
    node = pb.Node()
    node.id = node_id
    node.name = name
    node.type = node_type
    return node


def write_rank_trace(out_prefix: str, rank: int, nodes: list) -> None:
    os.makedirs(os.path.dirname(out_prefix), exist_ok=True)
    filename = f"{out_prefix}.{rank}.et"
    with open(filename, "wb") as f:
        encode_message(f, pb.GlobalMetadata(version="0.0.4"))
        for n in nodes:
            encode_message(f, n)


def generate_traces(dp: int, pp: int, tp: int, out_prefix: str,
                    comp_us: int, tp_bytes: int, dp_bytes: int, pp_bytes: int) -> None:
    total = dp * pp * tp
    # Minimal schedule demonstrating TP, PP (p2p), DP
    # Dimension mapping: [DP, PP, TP] -> involved_dim indices [0,1,2]
    # For PP, we do point-to-point activations and gradients between adjacent pipeline stages.

    node_type = pb.NodeType
    coll_type = pb.CollectiveCommType

    for r in range(total):
        dp_idx = r // (pp * tp)
        pp_idx = (r // tp) % pp
        tp_idx = r % tp

        nodes = []
        nid = 0

        # Forward compute
        comp_fwd = new_node(nid, "COMP_FWD", node_type.COMP_NODE)
        comp_fwd.attr.append(build_comm_attr("is_cpu_op", False))
        comp_fwd.duration_micros = comp_us
        nodes.append(comp_fwd)
        nid += 1

        # Tensor-parallel all-reduce (TP dim only)
        tp_ar = new_node(nid, "ALL_REDUCE_TP", node_type.COMM_COLL_NODE)
        tp_ar.attr.append(build_comm_attr("is_cpu_op", False))
        tp_ar.attr.append(build_comm_attr("comm_type", int(coll_type.ALL_REDUCE)))
        tp_ar.attr.append(build_comm_attr("comm_size", tp_bytes))
        tp_ar.attr.append(build_bool_list_attr("involved_dim", [False, False, True]))
        # Scope to a pg if desired later via pg_name
        nodes.append(tp_ar)
        nid += 1

        # Pipeline p2p: send to next stage, recv from prev stage (forward activations)
        if pp > 1:
            # Send to next stage if not last stage
            if pp_idx < pp - 1:
                dst_rank = coord_to_rank(dp_idx, pp_idx + 1, tp_idx, dp, pp, tp)
                send = new_node(nid, "COMM_SEND_ACT", node_type.COMM_SEND_NODE)
                send.attr.append(build_comm_attr("is_cpu_op", False))
                send.attr.append(build_comm_attr("comm_src", r))
                send.attr.append(build_comm_attr("comm_dst", dst_rank))
                send.attr.append(build_comm_attr("comm_size", pp_bytes))
                send.attr.append(build_comm_attr("comm_tag", 0))
                nodes.append(send)
                nid += 1
            # Receive from prev stage if not first stage
            if pp_idx > 0:
                src_rank = coord_to_rank(dp_idx, pp_idx - 1, tp_idx, dp, pp, tp)
                recv = new_node(nid, "COMM_RECV_ACT", node_type.COMM_RECV_NODE)
                recv.attr.append(build_comm_attr("is_cpu_op", False))
                recv.attr.append(build_comm_attr("comm_src", src_rank))
                recv.attr.append(build_comm_attr("comm_dst", r))
                recv.attr.append(build_comm_attr("comm_size", pp_bytes))
                recv.attr.append(build_comm_attr("comm_tag", 0))
                nodes.append(recv)
                nid += 1

        # Backward compute
        comp_bwd = new_node(nid, "COMP_BWD", node_type.COMP_NODE)
        comp_bwd.attr.append(build_comm_attr("is_cpu_op", False))
        comp_bwd.duration_micros = comp_us
        nodes.append(comp_bwd)
        nid += 1

        # Pipeline p2p: gradients backward
        if pp > 1:
            if pp_idx > 0:
                dst_rank = coord_to_rank(dp_idx, pp_idx - 1, tp_idx, dp, pp, tp)
                sendg = new_node(nid, "COMM_SEND_GRAD", node_type.COMM_SEND_NODE)
                sendg.attr.append(build_comm_attr("is_cpu_op", False))
                sendg.attr.append(build_comm_attr("comm_src", r))
                sendg.attr.append(build_comm_attr("comm_dst", dst_rank))
                sendg.attr.append(build_comm_attr("comm_size", pp_bytes))
                sendg.attr.append(build_comm_attr("comm_tag", 1))
                nodes.append(sendg)
                nid += 1
            if pp_idx < pp - 1:
                src_rank = coord_to_rank(dp_idx, pp_idx + 1, tp_idx, dp, pp, tp)
                recvg = new_node(nid, "COMM_RECV_GRAD", node_type.COMM_RECV_NODE)
                recvg.attr.append(build_comm_attr("is_cpu_op", False))
                recvg.attr.append(build_comm_attr("comm_src", src_rank))
                recvg.attr.append(build_comm_attr("comm_dst", r))
                recvg.attr.append(build_comm_attr("comm_size", pp_bytes))
                recvg.attr.append(build_comm_attr("comm_tag", 1))
                nodes.append(recvg)
                nid += 1

        # Data-parallel all-reduce (DP dim only)
        dp_ar = new_node(nid, "ALL_REDUCE_DP", node_type.COMM_COLL_NODE)
        dp_ar.attr.append(build_comm_attr("is_cpu_op", False))
        dp_ar.attr.append(build_comm_attr("comm_type", int(coll_type.ALL_REDUCE)))
        dp_ar.attr.append(build_comm_attr("comm_size", dp_bytes))
        dp_ar.attr.append(build_bool_list_attr("involved_dim", [True, False, False]))
        nodes.append(dp_ar)
        nid += 1

        # Simple control dependencies to serialize: each node depends on previous
        for i in range(1, len(nodes)):
            nodes[i].ctrl_deps.append(nodes[i - 1].id)

        write_rank_trace(out_prefix, r, nodes)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dp", type=int, default=2)
    p.add_argument("--pp", type=int, default=2)
    p.add_argument("--tp", type=int, default=2)
    p.add_argument("--comp_us", type=int, default=1000)
    p.add_argument("--tp_bytes", type=int, default=1 << 20)  # 1 MiB
    p.add_argument("--dp_bytes", type=int, default=1 << 20)  # 1 MiB
    p.add_argument("--pp_bytes", type=int, default=1 << 20)  # 1 MiB
    p.add_argument("--out", type=str, required=True, help="Output ET basename (without .rank.et)")
    return p.parse_args()


if __name__ == "__main__":
    repo_root = get_repo_root()
    add_paths(repo_root)
    try:
        import et_def_pb2 as pb  # type: ignore
        from protolib import encodeMessage as encode_message  # type: ignore
    except Exception as e:
        print("Failed to import Chakra protobuf/protolib modules:", e)
        print("Ensure you're running from the astra-sim repo and dependencies exist.")
        sys.exit(1)

    args = parse_args()
    generate_traces(args.dp, args.pp, args.tp, args.out, args.comp_us, args.tp_bytes, args.dp_bytes, args.pp_bytes)
    print(f"Generated ET traces at prefix: {args.out} for {args.dp}x{args.pp}x{args.tp} = {args.dp*args.pp*args.tp} ranks")


