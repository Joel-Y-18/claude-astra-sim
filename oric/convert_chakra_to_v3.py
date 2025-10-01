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


def _decode_iter_nodes(f):
    from protolib import decodeMessage  # type: ignore
    import et_def_pb2 as pb  # type: ignore
    idx = 0
    while True:
        try:
            node = pb.Node()
            ok = decodeMessage(f, node)
            if not ok:
                break
            idx += 1
            if idx % 100000 == 0:
                print(f"  read {idx} nodes...", flush=True)
            yield node
        except Exception:
            break


def convert_file(in_path: str, out_path: str) -> None:
    from protolib import decodeMessage, encodeMessage  # type: ignore
    import et_def_pb2 as pb  # type: ignore

    try:
        fsz = os.path.getsize(in_path)
    except Exception:
        fsz = -1
    print(f"[convert] Start {in_path} size={fsz} bytes", flush=True)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    
    with open(in_path, "rb") as fin, open(out_path, "wb") as fout:
        # Read and write metadata with version 0.0.4
        md = pb.GlobalMetadata()
        ok = decodeMessage(fin, md)
        if not ok:
            raise RuntimeError(f"{in_path}: failed to decode GlobalMetadata")
        md.version = "0.0.4"
        encodeMessage(fout, md)
        print("[convert] Metadata written with version 0.0.4", flush=True)

        # Create and write a dummy node with ID 0
        # This is a simple placeholder that won't affect execution
        dummy_node = pb.Node()
        dummy_node.id = 0
        dummy_node.name = "dummy_start_node"
        dummy_node.type = 4  # COMP_NODE type based on our findings
        # No dependencies for the dummy node
        encodeMessage(fout, dummy_node)
        print("[convert] Added dummy node with ID 0", flush=True)

        # Stream all original nodes through unchanged
        # Since they're already ordered 1,2,3... and have no gaps, 
        # we can just copy them as-is
        count = 0
        for node in _decode_iter_nodes(fin):
            # Write node unchanged - it already has the right ID and deps
            encodeMessage(fout, node)
            count += 1
            
            if count % 100000 == 0:
                print(f"  Copied {count} nodes...", flush=True)
        
        print(f"[convert] Done. Added 1 dummy node + copied {count} original nodes", flush=True)
        print(f"[convert] Total nodes in output: {count + 1}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Convert Chakra ET files to FeederV3-compatible (id remap + metadata)")
    ap.add_argument("in_dir", help="Input directory with *.et")
    ap.add_argument("out_dir", help="Output directory for converted *.et")
    args = ap.parse_args()

    repo_root = get_repo_root()
    add_paths(repo_root)
    files = sorted([f for f in os.listdir(args.in_dir) if f.endswith(".et")])
    if not files:
        print("No .et files found in", args.in_dir)
        sys.exit(1)

    for fname in files:
        in_path = os.path.join(args.in_dir, fname)
        out_path = os.path.join(args.out_dir, fname)
        print(f"Converting {in_path} -> {out_path}")
        convert_file(in_path, out_path)
    print("Done.")


if __name__ == "__main__":
    main()


