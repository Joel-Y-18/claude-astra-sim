# Result-directory classification

This directory is not the TLOS2 source of truth. Use
[`../RESULTS_INDEX.md`](../RESULTS_INDEX.md) first.

- `figure1_iteration_time_manifest.csv` is generated from the authoritative
  TLOS2 CSVs and audited TLOS1 baseline ledger.
- `tlos_legacy_iteration_times.csv` contains explicitly historical TLOS1
  baselines only; it is not a TLOS2 master table.
- `hardware_emulation_results.{csv,md}` is the separately supplied TLOS2
  physical-emulation input.
- Qwen JSON and driver logs are raw/intermediate artifacts. They are not
  publication tables and may include superseded sequence lengths or methods.

Current TLOS2 numbers live in `../tlos2/RESULTS.md` and its adjacent CSVs.
