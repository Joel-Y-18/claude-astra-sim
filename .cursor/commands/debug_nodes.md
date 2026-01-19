# Debug Nodes (Topo Order)

Print filtered nodes for a given system in **full-graph dependency order** with **full deps**.

## Run Command

```bash
cd /home/ori.cohen/astra-sim-pytorch && \
TRACE_DIR="/home/ori.cohen/astra-sim-pytorch/extern/MLSynth/output/transformer_4dp_4pp_4tp_256B_4096S_128000V_14336d_2b_100scale/stage8a_reconfig_after" \
SYS_ID=0 \
python3 - <<'PY'
from pathlib import Path
from collections import defaultdict, deque
from oric.trace_generation.pytorch_trace_generation.chakra_utils import read_chakra_trace
import os
import sys

sys.setrecursionlimit(1000000)

trace_dir = Path(os.environ["TRACE_DIR"])
sys_id = int(os.environ["SYS_ID"])

et_file = trace_dir / f"transformer_4dp_4pp_4tp_256B_4096S_128000V_14336d_2b_100scale.{sys_id}.et"
nodes = read_chakra_trace(str(et_file))
node_map = {n.id: n for n in nodes}
all_ids = [n.id for n in nodes]

def short_name(name):
    parts = name.split("_")
    direction = "UNK"
    if "FWD" in parts:
        direction = "FWD"
    elif "BCKWD" in parts:
        direction = "BWD"
    b = None
    for p in parts:
        if p.startswith("b") and p[1:].isdigit():
            b = p
            break
    if "COMM" in parts and "SEND" in parts:
        kind = "send"
    elif "COMM" in parts and "RECV" in parts:
        kind = "recv"
    elif "attention" in parts and "allreduce" in parts:
        kind = "attn_ar"
    elif "attention" in parts and "compute" in parts:
        kind = "attn_comp"
    elif "ffwd" in parts and "compute" in parts:
        kind = "ffwd_comp"
    elif "mlp" in parts and "allreduce" in parts:
        kind = "mlp_ar"
    else:
        kind = parts[-1]
    return f"{direction}_{b}_{kind}" if b else f"{direction}_{kind}"

def deps_for(n):
    return list(n.data_deps) + list(n.ctrl_deps)

first_comp_fwd = {}
first_tp_fwd = {}
first_comp_bwd = {}
first_tp_bwd = {}

for n in nodes:
    if n.name.startswith("COMP_NODE_FWD_b"):
        try:
            b = int(n.name.split("_b")[1].split("_")[0])
        except Exception:
            continue
        if b not in first_comp_fwd:
            first_comp_fwd[b] = n
        if b not in first_tp_fwd and "attention_allreduce" in n.name:
            first_tp_fwd[b] = n
    if n.name.startswith("COMP_NODE_BCKWD_b"):
        try:
            b = int(n.name.split("_b")[1].split("_")[0])
        except Exception:
            continue
        if b not in first_comp_bwd:
            first_comp_bwd[b] = n
        if b not in first_tp_bwd and "attention_allreduce" in n.name:
            first_tp_bwd[b] = n

selected_ids = set()
for d in (first_comp_fwd, first_tp_fwd, first_comp_bwd, first_tp_bwd):
    for n in d.values():
        selected_ids.add(n.id)
for n in nodes:
    if "COMM_SEND_NODE" in n.name or "COMM_RECV_NODE_BCKWD" in n.name or "COMM_RECV_NODE_FWD" in n.name:
        selected_ids.add(n.id)

# Build full graph for topo order (SCC-aware to handle cycles)
adj = defaultdict(list)
radj = defaultdict(list)

for n in nodes:
    nid = n.id
    for dep in deps_for(n):
        adj[dep].append(nid)
        radj[nid].append(dep)

visited = set()
order_stack = []

def dfs1(u):
    visited.add(u)
    for v in adj.get(u, []):
        if v not in visited:
            dfs1(v)
    order_stack.append(u)

for nid in all_ids:
    if nid not in visited:
        dfs1(nid)

comp_id = {}
comps = []

def dfs2(u, cid):
    comp_id[u] = cid
    comps[cid].append(u)
    for v in radj.get(u, []):
        if v not in comp_id:
            dfs2(v, cid)

for nid in reversed(order_stack):
    if nid not in comp_id:
        comps.append([])
        dfs2(nid, len(comps) - 1)

c_indeg = defaultdict(int)
c_adj = defaultdict(set)

for u in all_ids:
    for v in adj.get(u, []):
        cu = comp_id[u]
        cv = comp_id[v]
        if cu != cv and cv not in c_adj[cu]:
            c_adj[cu].add(cv)
            c_indeg[cv] += 1

c_queue = deque(sorted([cid for cid in range(len(comps)) if c_indeg[cid] == 0]))
order = []
while c_queue:
    cid = c_queue.popleft()
    order.extend(sorted(comps[cid]))
    for nxt in c_adj.get(cid, []):
        c_indeg[nxt] -= 1
        if c_indeg[nxt] == 0:
            c_queue.append(nxt)
print(f"ET: {et_file}")
print(f"sys={sys_id} order=dependency topo (full graph)")
print()
print(f"{'ord':>4}  {'id':>6}  {'node':<22}  {'deps'}")
print(f"{'-'*4}  {'-'*6}  {'-'*22}  {'-'*80}")

for i, nid in enumerate(order):
    if nid not in selected_ids:
        continue
    n = node_map[nid]
    deps = [node_map[d].name for d in deps_for(n) if d in node_map]
    dep_names = ",".join(short_name(d) for d in deps) or "-"
    print(f"{i:>4}  {nid:>6}  {short_name(n.name):<22}  {dep_names}")
PY
```

## Notes

- `SYS_ID` is the exact rank index of the ET file to print.
- For 4dp/4pp/4tp, a convenient mapping is:
  `sys_id = (dp_group * pp_size * tp_size) + (pp_stage * tp_size) + tp_shard`.
