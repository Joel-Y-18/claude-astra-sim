# ASTRA-sim analytical build on this laptop (runbook)

Recorded 2026-12-27 on branch `mox-next`. Ubuntu 22.04, 12 threads, 14 GB RAM.
Result: the congestion-aware binary builds and reproduces the tracked
`round_allreduce` reference numbers exactly. No tracked file was modified.

## Versions

| Component | Version |
|---|---|
| g++ / cmake | 11.4.0 / 4.4.3 |
| protoc, libprotobuf-dev (apt) | 3.12.4 (`libprotobuf.so.23`) |
| Python | 3.10.12, `.venv-mox` (system site packages enabled) |
| Python `protobuf` | 3.20.3 inside `.venv-mox`; 7.34.1 in `~/.local` (untouched) |
| chakra (`oric`) | `a81b258` |
| network backend analytical | `ecd7a13` |
| remote memory backend analytical | `641cce8` |
| fmt / spdlog | `7e73566` / `63f0875` |
| yaml-cpp | `a83cd31`, fetched by CMake `FetchContent` into the build directory |

## 1. Submodules (shallow, only what the analytical backend needs)

```bash
cd /home/joel/Main/Repos/claude-astra-sim
git submodule update --init --depth 1 \
  extern/helper/fmt extern/helper/spdlog extern/remote_memory_backend/analytical \
  extern/graph_frontend/chakra extern/network_backend/analytical
```

- chakra (gitlab) and the network backend (github) use SSH URLs; SSH works here.
- Not initialised, and not needed: `extern/MLSynth`, `extern/network_backend/ns-3`,
  `extern/network_backend/csg-htsim`. The nested submodules of the network backend
  (`yaml-cpp`, `googletest`) are not needed either.
- The clones are shallow. To deepen one: `git -C <path> fetch --unshallow`.
- About 30 s, 20 MB in total (15 MB work trees, 5 MB under `.git/modules`).

## 2. Build

```bash
cd /home/joel/Main/Repos/claude-astra-sim
setsid nohup nice -n 10 taskset -c 0,1 \
  build/astra_analytical/build.sh -t congestion_aware > /path/to/build.log 2>&1 &
```

- `build.sh` uses `nproc` threads (12 here). `taskset -c 0,1` makes `nproc` report 2, so
  the script runs `cmake --build . -j 2` without being edited.
- `build.sh` first runs `protoc` on
  `extern/graph_frontend/chakra/schema/protobuf/et_def.proto`. It writes `et_def.pb.h`,
  `et_def.pb.cc` and `et_def_pb2.py` next to it, only when they are missing.
- CMake downloads yaml-cpp from github at configure time (network needed once).
- Output: `build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware` (3 MB),
  plus the symlink `build/astra_analytical/build/AstraCongestion/bin/AstraCongestion`.
- Cost: 45 MB build directory, peak 600 MB per compiler process. Measured 3 min 14 s for the
  first pass (which failed, see below) and 2 min 55 s for the second; a clean build at `-j2`
  was not timed in one piece and should take about 5 minutes.

### Gotcha: protobuf 3.12.4 has no `has_int64_val()`

The first build fails in `astra-sim/workload/Workload.cc` (lines 525, 1118, 1129, 1233, 1243):

```
error: 'const class ChakraProtoMsg::AttributeProto' has no member named 'has_int64_val'
```

protoc emits public `has_*()` accessors for scalar `oneof` members only from 3.15 on. The
earlier container had protoc 3.21.12. Workaround used here, which touches only the
generated, git-ignored header (run once after `build.sh` has generated it, then rerun
`build.sh`):

```bash
H=extern/graph_frontend/chakra/schema/protobuf/et_def.pb.h
grep -q 'bool has_int64_val() const' $H || sed -i \
  '\|@@protoc_insertion_point(class_scope:ChakraProtoMsg.AttributeProto)|a\  bool has_int64_val() const { return value_case() == kInt64Val; }  // local shim for protobuf < 3.15' $H
```

- It adds the accessor that newer protoc generates, with the same meaning.
- `build.sh -l` deletes the generated files, so the shim must be reapplied after a clean.
- Do not apply it with protoc 3.15 or newer (the `grep` guard prevents that).
- Alternative that needs no shim but changes a tracked file: replace the five
  `x.has_int64_val()` calls in `Workload.cc` by
  `x.value_case() == ChakraProtoMsg::AttributeProto::kInt64Val`. Not done.

## 3. Python bindings (`et_def_pb2`)

`gen_microbench_generalized.py` puts
`extern/graph_frontend/chakra/schema/protobuf` on `sys.path`, which is where `build.sh`
writes `et_def_pb2.py`. To generate it without building:

```bash
P=extern/graph_frontend/chakra/schema/protobuf
protoc et_def.proto --proto_path=$P --python_out=$P
```

### Gotcha: protoc 3.12.4 output does not load in Python protobuf 7.34.1

The import fails with `TypeError: Descriptors cannot be created directly` (code generated
by protoc older than 3.19 is rejected by protobuf 4 and newer). Fix used, inside the
venv only:

```bash
.venv-mox/bin/python -m pip install 'protobuf==3.20.3'
```

- It shadows 7.34.1 only inside `.venv-mox` (4 MB). `~/.local` still has 7.34.1.
- The system `python3` therefore still cannot import `et_def_pb2`. Use the venv, or set
  `PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python` (tested: works, pure Python, slower).
- To undo: `.venv-mox/bin/python -m pip uninstall protobuf`.

Check:

```bash
cd oric/microbench/round_allreduce
/home/joel/Main/Repos/claude-astra-sim/.venv-mox/bin/python -c "import analytic_eval, ra_core; print('ok')"
```

## 4. Run one small simulation

### a. Through the round-allreduce driver (16 ranks, T=64, top-8, one seed)

Send `--output` to a scratch directory: the default is the tracked
`oric/microbench/round_allreduce/results/`.

```bash
cd /home/joel/Main/Repos/claude-astra-sim/oric/microbench/round_allreduce
OUT=/path/to/scratch/ra_smoke
/home/joel/Main/Repos/claude-astra-sim/.venv-mox/bin/python run_ra_eval.py \
  --eta 1.0 --eps 1.0 --sigma 0.25 --jobs 1 \
  --sizes 16 --tokens 64 --top-k 8 --seeds 0xdeadbeef \
  --v55-rounds 1 2 --steiner-rounds 0 1 --total-rounds 1 --dispatch-rounds 0 \
  --workdir $OUT/work --output $OUT/results
```

- 12 ASTRA-sim runs in 15.7 s wall, 64 MB peak. Result:
  `$OUT/results/cases/ep16_file_K8_T64_seeddeadbeef.json`.
- Simulated times (ms), all identical to the tracked
  `results/main/cases/ep16_file_K8_T64_seeddeadbeef.json`:

| Run | Simulated ms |
|---|---|
| `switch_moe` | 0.196074 |
| `v55round1_moe` (V5.5) | 0.209769 |
| `v55round2_moe` | 0.202893 |
| `rav55_total1` | 0.213943 |
| `steiner0_moe` | 0.256433 |
| `steiner1_moe` | 0.252010 |
| `steiner_total1` | 0.256684 |
| `switch_dispatch` / `v55round1_dispatch` / `steiner0_dispatch` | 0.066976 / 0.074969 / 0.100181 |
| all-reduce only, R=1 / R=2 | 0.004174 / 0.008338 |

### b. The binary alone

The driver deletes its traces. To keep one, write it with `ra_traces.write_traces`:

```python
import sys
from pathlib import Path
sys.path.insert(0, "/home/joel/Main/Repos/claude-astra-sim/oric/microbench/round_allreduce")
import ra_core as rc, ra_traces as rt
case = rc.Case(ep_size=16, top_k=8, tokens_per_rank=64, seed=0xDEADBEEF)
adj = rc.load_topology(16); links = rc.LinkIndex.build(adj)
sol = rc.route_v55(case, adj, rc.sample_expert_picks(case), rc.load_costs(16, 8))
print(rt.write_traces(Path(sys.argv[1]), "w", case, sol, "expander", "both",
                      allreduce_rounds=0, adjacency=adj, num_links=len(links)))
```

This writes `w.0.et` ... `w.15.et` and `comm_groups.json` (5 MB) into the directory `T`.
Then, from the repository root:

```bash
build/astra_analytical/build/bin/AstraSim_Analytical_Congestion_Aware \
  --workload-configuration=$T/w \
  --system-configuration=oric/microbench/configs/system/1D_16npus.json \
  --network-configuration=oric/microbench/configs/network/1D_16npus_fc.yml \
  --remote-memory-configuration=examples/remote_memory/analytical/no_memory_expansion.json \
  --comm-group-configuration=$T/comm_groups.json \
  --no-bw-recording=true --enable-reconfiguration=false --ep-packet-size=14 \
  --suppress-schedule-log=true --suppress-reconfig-log=true \
  --suppress-issue-queue-log=true --suppress-ep-network-log=true > run.log 2>&1
grep -o "Wall time: [0-9]*" run.log | sort -t: -k2 -n | tail -1    # ns
```

- 0.93 s wall, 64 MB. Prints 16 `sys[i], Wall time: <ns>` lines; the MoE time is the
  maximum, here 209769 ns = 0.209769 ms (the `v55round1_moe` value above).
- For the ideal switch use `1D_16npus_shared_switch.yml` and add
  `--ep-main-topo-split=true --link-random-queue=true` (see `ra_traces.run_astra`).
- `--ep-packet-size` is in KiB: 14 for T <= 256, 1000 above (`run_ra_eval.packet_kib`).
- The binary has no `--help`, and writes `log/log.log` and `log/err.log` under the current
  directory (git-ignored at the repository root).

## 5. Time and memory to plan for

- Build: about 5 minutes at `-j2`, under 1.3 GB.
- 16 ranks, T=64: about 1 s and 64 MB per simulation.
- Larger cases grow quickly: `round_allreduce/docs/HANDOFF.md` reports about 7 GB for one
  run at 32 ranks with T=5120. Keep `--jobs 1` there, or avoid that size on this laptop.

## 6. What this left on disk (none of it tracked, all of it git-ignored)

- `extern/{graph_frontend/chakra,network_backend/analytical,remote_memory_backend/analytical,helper/fmt,helper/spdlog}`
  work trees and `.git/modules/`; `submodule.*` entries in `.git/config`.
- `extern/graph_frontend/chakra/schema/protobuf/{et_def.pb.h,et_def.pb.cc,et_def_pb2.py}`
  (ignored by chakra's own `.gitignore`; the header carries the shim).
- `build/astra_analytical/build/`, `log/`.
- `protobuf 3.20.3` in `.venv-mox`.
- This file is the only new file that git reports as untracked.
