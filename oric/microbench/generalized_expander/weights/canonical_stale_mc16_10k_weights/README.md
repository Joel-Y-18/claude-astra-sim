# Canonical Stale MC16 x 10,000 Weights

This directory preserves the final static BATON weight tables from the former
uniform MC16 x 10,000-token training workflow. They are retained for historical
reproduction only and are not used by the current inference evaluation.

All tables were trained with:

- synthetic uniform traffic;
- 10,000 unique training tokens per GPU;
- 16 Monte Carlo samples;
- base seed `0x0badf00d`;
- one table per topology and top-k;
- no knowledge of the held-out evaluation distribution.

The archive contains only the canonical selections, organized as follows:

- `16n_degree8/`: top-k 8, 10, and 12;
- `32n_degree8/`: top-k 8, 10, and 12;
- `64n_degree8/`: top-k 8, 10, 12, and 16;
- `64n_degree16/`: top-k 8, 10, 12, and 16.

The current inference workflow instead uses the V5.5 uniform MC1 x 1,000
tables under `../v5_5_mc1_t1000/selected/`.
