#!/usr/bin/env python3
"""
Analyze Chakra ET traces to understand communication patterns.
"""

import argparse
import sys
import os

# Add paths for Chakra protobuf
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'extern/graph_frontend/chakra/schema/protobuf'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'extern/graph_frontend/chakra/src/third_party/utils'))

from et_def_pb2 import *
import protolib


def analyze_trace(trace_file):
    """Analyze a single Chakra ET trace file."""
    
    print(f"\n{'='*80}")
    print(f"Analyzing: {trace_file}")
    print(f"{'='*80}")
    
    # Read trace
    with open(trace_file, 'rb') as f:
        trace_data = f.read()
    
    # Parse messages
    offset = 0
    node_count = 0
    comm_nodes = []
    
    while offset < len(trace_data):
        msg, new_offset = protolib.decodeMessage(trace_data[offset:], ChakraProtoMsg)
        if msg is None:
            break
        offset += new_offset
        
        if msg.HasField('node'):
            node = msg.node
            node_count += 1
            
            if node.type in [COMM_COLL_NODE, COMM_SEND_NODE, COMM_RECV_NODE]:
                # Extract communication info
                comm_info = {
                    'id': node.id,
                    'name': node.name,
                    'type': node.type,
                    'comm_size': 0,
                    'comm_type': None,
                    'involved_dim': None,
                    'comm_group': None,
                }
                
                for attr in node.attr:
                    if attr.name == 'comm_size':
                        comm_info['comm_size'] = attr.int64_val
                    elif attr.name == 'comm_type':
                        comm_info['comm_type'] = attr.int64_val
                    elif attr.name == 'involved_dim':
                        if attr.bool_list and attr.bool_list.values:
                            comm_info['involved_dim'] = list(attr.bool_list.values)
                    elif attr.name == 'comm_group':
                        comm_info['comm_group'] = attr.int64_val
                
                comm_nodes.append(comm_info)
    
    print(f"\nTotal nodes: {node_count}")
    print(f"Communication nodes: {len(comm_nodes)}")
    
    # Categorize communications
    tp_comms = []
    dp_comms = []
    pp_comms = []
    unknown_comms = []
    
    for comm in comm_nodes:
        if comm['involved_dim']:
            dp, pp, tp = comm['involved_dim']
            if tp and not dp and not pp:
                tp_comms.append(comm)
            elif dp and not tp and not pp:
                dp_comms.append(comm)
            elif pp and not dp and not tp:
                pp_comms.append(comm)
            else:
                unknown_comms.append(comm)
        else:
            unknown_comms.append(comm)
    
    print(f"\nCommunication breakdown:")
    print(f"  TP (Tensor Parallel):     {len(tp_comms)} collectives")
    print(f"  DP (Data Parallel):       {len(dp_comms)} collectives")
    print(f"  PP (Pipeline Parallel):   {len(pp_comms)} collectives")
    print(f"  Unknown:                  {len(unknown_comms)} collectives")
    
    # Show first few of each type
    print(f"\n{'First TP collectives:':-^80}")
    for i, comm in enumerate(tp_comms[:10]):
        print(f"  Node {comm['id']:4d}: {comm['name'][:60]:60s} size={comm['comm_size']:8d} bytes, group={comm['comm_group']}")
    if len(tp_comms) > 10:
        print(f"  ... and {len(tp_comms)-10} more TP collectives")
    
    print(f"\n{'First DP collectives:':-^80}")
    for i, comm in enumerate(dp_comms[:10]):
        print(f"  Node {comm['id']:4d}: {comm['name'][:60]:60s} size={comm['comm_size']:8d} bytes, group={comm['comm_group']}")
    if len(dp_comms) > 10:
        print(f"  ... and {len(dp_comms)-10} more DP collectives")
    
    print(f"\n{'First PP communications:':-^80}")
    for i, comm in enumerate(pp_comms[:10]):
        print(f"  Node {comm['id']:4d}: {comm['name'][:60]:60s} size={comm['comm_size']:8d} bytes")
    if len(pp_comms) > 10:
        print(f"  ... and {len(pp_comms)-10} more PP communications")
    
    if unknown_comms:
        print(f"\n{'Unknown communications:':-^80}")
        for i, comm in enumerate(unknown_comms[:5]):
            print(f"  Node {comm['id']:4d}: {comm['name'][:60]:60s} involved_dim={comm['involved_dim']}")
    
    return {
        'total_nodes': node_count,
        'tp_count': len(tp_comms),
        'dp_count': len(dp_comms),
        'pp_count': len(pp_comms),
        'unknown_count': len(unknown_comms),
    }


def main():
    parser = argparse.ArgumentParser(description="Analyze Chakra ET traces")
    parser.add_argument('traces', nargs='+', help="Chakra ET trace files to analyze")
    args = parser.parse_args()
    
    all_stats = []
    for trace_file in args.traces:
        if not os.path.exists(trace_file):
            print(f"Error: {trace_file} not found")
            continue
        
        stats = analyze_trace(trace_file)
        all_stats.append((trace_file, stats))
    
    # Summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"{'Trace':<50} {'Total':>8} {'TP':>6} {'DP':>6} {'PP':>6}")
    print(f"{'-'*80}")
    for trace_file, stats in all_stats:
        basename = os.path.basename(trace_file)
        print(f"{basename:<50} {stats['total_nodes']:>8} {stats['tp_count']:>6} {stats['dp_count']:>6} {stats['pp_count']:>6}")
    
    # Total across all ranks
    total_tp = sum(s['tp_count'] for _, s in all_stats)
    total_dp = sum(s['dp_count'] for _, s in all_stats)
    total_pp = sum(s['pp_count'] for _, s in all_stats)
    
    print(f"{'-'*80}")
    print(f"{'TOTAL':<50} {'':<8} {total_tp:>6} {total_dp:>6} {total_pp:>6}")
    print()


if __name__ == '__main__':
    main()


