#!/usr/bin/env python3
import os
import sys

sys.path.insert(0, 'extern/graph_frontend/chakra/schema/protobuf')
sys.path.insert(0, 'extern/graph_frontend/chakra/src/third_party/utils')

from et_def_pb2 import GlobalMetadata, Node
from protolib import decodeMessage as decode_msg


def get_attr(node, name):
    for a in node.attr:
        if a.name == name:
            return a
    return None


def dump_et(et_path):
    rank = None
    base = os.path.basename(et_path)
    try:
        rank = int(base.split('.')[-2])
    except Exception:
        pass
    print(f"===== {et_path} (rank={rank if rank is not None else 'N/A'}) =====")
    with open(et_path, 'rb') as f:
        meta = GlobalMetadata()
        decode_msg(f, meta)

        count = 0
        while True:
            node = Node()
            if not decode_msg(f, node):
                break

            name = node.name
            if ('SendRecv' in name) or (node.type in (8, 9)):  # COMM_SEND/COMM_RECV
                count += 1
                # type: 5=SEND, 6=RECV, 7=COLL
                type_name = {5: 'SEND', 6: 'RECV', 7: 'COLL', 8: 'SEND', 9: 'RECV'}.get(node.type, 'UNK')
                size = get_attr(node, 'comm_size')
                src = get_attr(node, 'comm_src')
                dst = get_attr(node, 'comm_dst')
                tag = get_attr(node, 'comm_tag')
                inv = get_attr(node, 'involved_dim')
                size_v = size.uint64_val if (size and size.HasField('uint64_val')) else None
                src_v = src.uint32_val if (src and src.HasField('uint32_val')) else None
                dst_v = dst.uint32_val if (dst and dst.HasField('uint32_val')) else None
                tag_v = tag.uint32_val if (tag and tag.HasField('uint32_val')) else None
                inv_v = list(inv.bool_list.values) if (inv and inv.HasField('bool_list')) else None
                deps = list(node.data_deps) if node.data_deps else []
                print(f"Node {node.id:6d} {type_name:4s} name='{name[:50]:50s}' size={size_v} src={src_v} dst={dst_v} tag={tag_v} deps={deps} inv={inv_v}")

        print(f"Total SendRecv nodes: {count}\n")


def main():
    if len(sys.argv) < 2:
        print('Usage: print_sendrecv.py <et_or_dir> [<et_or_dir> ...]')
        sys.exit(1)
    inputs = sys.argv[1:]
    et_files = []
    for p in inputs:
        if os.path.isdir(p):
            for fn in sorted(os.listdir(p)):
                if fn.endswith('.et'):
                    et_files.append(os.path.join(p, fn))
        elif os.path.isfile(p) and p.endswith('.et'):
            et_files.append(p)
    if not et_files:
        print('No ET files found.')
        sys.exit(1)
    for et in et_files:
        dump_et(et)


if __name__ == '__main__':
    main()


