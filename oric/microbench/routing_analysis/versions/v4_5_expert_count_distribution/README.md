# V4.5: Expert Count And Traffic Distribution

This version extends the optimized 32-GPU expander evaluation to uniform
64-expert traffic and to both uniform and file-based 128-expert traffic.

The 128-expert file is not measured traffic. The existing source file states
that it was extrapolated from 64x64 to 128x128. For the 32-GPU experiment,
every four consecutive source rows are summed into one GPU source while all
128 destination-expert columns are retained.

With trained weights, dispatch slowdown versus the shared switch is:

| Experts | Distribution | Top-k 8 | Top-k 10 | Top-k 12 |
|---:|---|---:|---:|---:|
| 64 | Uniform | 10.79% | 9.55% | 7.42% |
| 128 | Extrapolated file | 9.96% | 5.79% | 4.13% |
| 128 | Uniform | 10.17% | 8.28% | 6.78% |

For dispatch, expert computation, and combine, the corresponding slowdowns
are 9.45%, 7.81%, and 5.94% for 64-expert uniform traffic; 7.14%, 4.32%, and
2.87% for extrapolated 128-expert file traffic; and 9.88%, 7.69%, and 5.80%
for 128-expert uniform traffic.

Full tables, provenance, scripts, weights, traces, logs, and CSVs are in
[`../../../generalized_expander/uniform_distribution_expander_matrix/`](../../../generalized_expander/uniform_distribution_expander_matrix/).
