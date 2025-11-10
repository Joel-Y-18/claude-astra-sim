#!/usr/bin/env python3
"""
Analyze Send/Recv nodes in Chakra ET traces to verify matching tags.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../../extern/graph_frontend/chakra/schema/protobuf'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../../extern/graph_frontend/chakra/src/third_party/utils'))

from et_def_pb2 import GlobalMetadata, Node, NodeType
from protolib import decodeMessage as decode_msg


def analyze_sendrecv_in_trace(et_file, rank):
    """Analyze Send/Recv nodes in a trace file."""
    sends = []
    recvs = []
    
    with open(et_file, 'rb') as f:
        # Read global metadata
        metadata = GlobalMetadata()
        decode_msg(f, metadata)
        
        # Read all nodes
        while True:
            node = Node()
            if not decode_msg(f, node):
                break
            
            # Check for Send/Recv nodes
            if node.type == NodeType.COMM_SEND_NODE:
                info = {'id': node.id, 'name': node.name, 'rank': rank}
                for attr in node.attr:
                    val = None
                    if attr.HasField('int64_val'):
                        val = attr.int64_val
                    elif attr.HasField('uint32_val'):
                        val = attr.uint32_val
                    elif attr.HasField('uint64_val'):
                        val = attr.uint64_val
                    
                    if attr.name == 'comm_src':
                        info['src'] = val
                    elif attr.name == 'comm_dst':
                        info['dst'] = val
                    elif attr.name == 'comm_tag':
                        info['tag'] = val
                    elif attr.name == 'comm_size':
                        info['size'] = val
                sends.append(info)
            
            elif node.type == NodeType.COMM_RECV_NODE:
                info = {'id': node.id, 'name': node.name, 'rank': rank}
                for attr in node.attr:
                    val = None
                    if attr.HasField('int64_val'):
                        val = attr.int64_val
                    elif attr.HasField('uint32_val'):
                        val = attr.uint32_val
                    elif attr.HasField('uint64_val'):
                        val = attr.uint64_val
                    
                    if attr.name == 'comm_src':
                        info['src'] = val
                    elif attr.name == 'comm_dst':
                        info['dst'] = val
                    elif attr.name == 'comm_tag':
                        info['tag'] = val
                    elif attr.name == 'comm_size':
                        info['size'] = val
                recvs.append(info)
    
    return sends, recvs


def main():
    if len(sys.argv) < 2:
        print("Usage: analyze_sendrecv_tags.py <trace_dir>")
        print("  Expects files: <trace_dir>/<config>.{0,1,2,3}.et")
        sys.exit(1)
    
    trace_dir = sys.argv[1]
    
    # Find all .et files
    et_files = sorted([f for f in os.listdir(trace_dir) if f.endswith('.et') and not os.path.islink(os.path.join(trace_dir, f))])
    
    if not et_files:
        print(f"No .et files found in {trace_dir}")
        sys.exit(1)
    
    print("="*80)
    print("Analyzing Send/Recv nodes in traces")
    print("="*80)
    print(f"\nTrace directory: {trace_dir}")
    print(f"Files: {et_files}")
    print()
    
    all_sends = []
    all_recvs = []
    
    # Analyze each rank
    for et_file in et_files:
        # Extract rank from filename
        rank = None
        for part in et_file.split('.'):
            if part.isdigit():
                rank = int(part)
                break
        
        if rank is None:
            print(f"Warning: Could not determine rank from {et_file}")
            continue
        
        full_path = os.path.join(trace_dir, et_file)
        sends, recvs = analyze_sendrecv_in_trace(full_path, rank)
        all_sends.extend(sends)
        all_recvs.extend(recvs)
        
        print(f"Rank {rank}: {len(sends)} sends, {len(recvs)} recvs")
    
    print()
    print("="*80)
    print("Send/Recv Summary")
    print("="*80)
    print(f"Total sends: {len(all_sends)}")
    print(f"Total recvs: {len(all_recvs)}")
    print()
    
    # Check for matching
    print("="*80)
    print("Checking for matching Send/Recv pairs")
    print("="*80)
    print()
    
    unmatched_sends = []
    unmatched_recvs = []
    matched_pairs = []
    
    for send in all_sends:
        src = send.get('src', send['rank'])
        dst = send.get('dst', -1)
        tag = send.get('tag', -1)
        size = send.get('size', 0)
        
        # Find matching recv
        found = False
        for recv in all_recvs:
            recv_src = recv.get('src', -1)
            recv_dst = recv.get('dst', recv['rank'])
            recv_tag = recv.get('tag', -1)
            recv_size = recv.get('size', 0)
            
            # Match: send.src->send.dst matches recv.src<-recv.dst with same tag
            if src == recv_src and dst == recv_dst and tag == recv_tag:
                matched_pairs.append({
                    'send': send,
                    'recv': recv,
                    'src': src,
                    'dst': dst,
                    'tag': tag,
                    'size': size
                })
                found = True
                break
        
        if not found:
            unmatched_sends.append(send)
    
    # Find unmatched recvs
    for recv in all_recvs:
        found = False
        for pair in matched_pairs:
            if pair['recv'] == recv:
                found = True
                break
        if not found:
            unmatched_recvs.append(recv)
    
    print(f"✓ Matched pairs: {len(matched_pairs)}")
    print(f"✗ Unmatched sends: {len(unmatched_sends)}")
    print(f"✗ Unmatched recvs: {len(unmatched_recvs)}")
    print()
    
    if matched_pairs:
        print("Sample matched pairs (first 10):")
        for i, pair in enumerate(matched_pairs[:10]):
            print(f"  {i+1}. Rank {pair['src']} -> Rank {pair['dst']}, tag={pair['tag']}, size={pair['size']}")
            print(f"     Send: node {pair['send']['id']} (rank {pair['send']['rank']})")
            print(f"     Recv: node {pair['recv']['id']} (rank {pair['recv']['rank']})")
    
    if unmatched_sends:
        print()
        print("⚠ Unmatched sends:")
        for send in unmatched_sends[:10]:
            src = send.get('src', send['rank'])
            dst = send.get('dst', -1)
            tag = send.get('tag', -1)
            print(f"  Node {send['id']} (rank {send['rank']}): src={src}, dst={dst}, tag={tag}")
    
    if unmatched_recvs:
        print()
        print("⚠ Unmatched recvs:")
        for recv in unmatched_recvs[:10]:
            src = recv.get('src', -1)
            dst = recv.get('dst', recv['rank'])
            tag = recv.get('tag', -1)
            print(f"  Node {recv['id']} (rank {recv['rank']}): src={src}, dst={dst}, tag={tag}")
    
    print()
    print("="*80)
    
    if unmatched_sends or unmatched_recvs:
        print("❌ Issue found: Not all Send/Recv nodes are matched!")
        print("   This can cause ASTRA-sim to hang.")
        sys.exit(1)
    else:
        print("✓ All Send/Recv nodes are properly matched!")
        sys.exit(0)


if __name__ == '__main__':
    main()

