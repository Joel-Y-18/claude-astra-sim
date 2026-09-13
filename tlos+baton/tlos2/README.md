# TLOS2 reproduction

## Environment

Clone all submodules and create the Python environment from the repository
root. The version pins match the environment used for the published CSVs:

```bash
git submodule update --init --recursive
python3 -m venv extern/MLSynth/mlsynth_venv
extern/MLSynth/mlsynth_venv/bin/pip install \
  -r tlos+baton/tlos2/requirements.txt
extern/MLSynth/mlsynth_venv/bin/pip install -e extern/graph_frontend/chakra
docker build -t astra-sim:latest .
bash tlos+baton/tlos2/reproduce.sh build
```

Python 3.11.14 and Docker were used for the recorded runs. The build action
compiles the congestion-aware analytical backend inside the container and
writes the mounted binary under `build/astra_analytical/`.

`RESULTS.md` is the canonical human-readable experiment record.
`results.csv` records the B1024 topology comparison and
`llama4_results.csv` records the supplied Llama4 maxima.
`full_packet_validation.csv` records the 800-Gb/s validation and deliberately
leaves the corrected full-packet value blank.
The validator parses every committed simulator log, requires the complete
rank count for each run, and checks the recorded maximum exactly.

Experiment-specific reproduction is documented in `experiment2/README.md`
and `experiment3/README.md`. The complete Experiment 3 healthy comparison is
recreated and validated with:

```bash
bash tlos+baton/tlos2/reproduce.sh experiment3 healthy
bash tlos+baton/tlos2/reproduce.sh validate
```

The six compact raw logs underlying `experiment3/healthy_results.csv` are
versioned so validation succeeds from a clean clone.

The main manifest likewise commits its 36 end-to-end logs and the 270
microbenchmark logs referenced by the 27 empirical wait profiles. Experiment
2 commits the six new torus/Splittable-BATON logs. `validate` requires all of
these files, reparses every rank wall time, and recomputes each wait-profile
sample and median; a missing source artifact is an error.

## Check and validate

```bash
bash tlos+baton/tlos2/reproduce.sh check
bash tlos+baton/tlos2/reproduce.sh validate
bash tlos+baton/tlos2/reproduce.sh figures
```

## Recreate the main comparison

```bash
bash tlos+baton/tlos2/reproduce.sh main all all
```

A model or bandwidth may be selected for a partial recreation:

```bash
bash tlos+baton/tlos2/reproduce.sh main qwen2 100
bash tlos+baton/tlos2/reproduce.sh main qwen36 all
bash tlos+baton/tlos2/reproduce.sh main deepseek 400
```

Each point uses global batch 1024, S=4096, DP16/PP4/TP1/EP16, five routing
seeds, and 1,000-KiB EP packets. The workflow creates Switch, BATON, and
legacy Min-Hop microbenchmarks; generates their empirical wait profiles;
runs the 64-GPU wait E2E simulations; and runs the packet-level 4x4x4 torus
baseline. Switch and torus have no reconfiguration. BATON and Min-Hop use
uniform 8-ms reconfiguration in E2E.

Existing complete outputs are reused. On a fresh checkout, build the overlay
binary first if necessary:

```bash
bash tlos+baton/tlos2/reproduce.sh build
```

The `figures` action regenerates the title-free Figure-1 PDF/SVG pairs and
their combined manifest from the audited TLOS legacy ledger plus the current
TLOS2 values. It uses `python3` for Matplotlib; set `TLOS2_PLOT_PYTHON` when
the plotting environment uses another Python executable.

## DeepSeek full-packet validation

The earlier exact-BATON result used the wrong global batch and is excluded.
Only the corrected 800-Gb/s B1024/S4080/C48 point is required. Its value stays
blank until a valid 64-rank run is supplied. Recreating it requires about
450 GiB RAM:

```bash
bash tlos+baton/tlos2/reproduce.sh dsv3-exact-800
```

For a remote agent, use the audited checklist in
`DEEPSEEK_EXACT_AGENT_PROMPT.md`.
