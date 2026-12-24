// Exact C port of MoX's V5.5 tree builder, as used by this repo's analytical studies:
//   gen_microbench_generalized.compute_per_token_routing(
//       exp_dispatch_mode="piggyback_generalized",
//       staged_path_policy="source_local_weighted_edge_balance_lookahead",
//       max_hops=3, link_costs=..., link_load_offsets=None, all ranks active)
// It reproduces the Python branch decision for decision (tie-breaks, the per-source
// round-robin counter, edge order), so per-token trees are identical (see validate.py).
// Sources are independent (their load counters are source-local), so they run in parallel.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef unsigned __int128 mask_t;
#define ONE ((mask_t)1)
#define BIT(x) (ONE << (x))
#define MAXN 128
#define MAXE 64

static inline int popc(mask_t m) {
    return __builtin_popcountll((uint64_t)m) + __builtin_popcountll((uint64_t)(m >> 64));
}
static inline int lowbit(mask_t m) {
    uint64_t lo = (uint64_t)m;
    return lo ? __builtin_ctzll(lo) : 64 + __builtin_ctzll((uint64_t)(m >> 64));
}
#define FOR_BITS(m, v) for (mask_t _m = (m); _m; _m &= _m - 1) for (int v = lowbit(_m), _once = 1; _once; _once = 0)

typedef struct {
    int n;
    const int *off, *nbr;          /* CSR adjacency, neighbours ascending */
    mask_t nb[MAXN], w2[MAXN];
    int dist[MAXN * MAXN];
} Topo;

static void topo_init(Topo *t, int n, const int *off, const int *nbr) {
    t->n = n; t->off = off; t->nbr = nbr;
    for (int v = 0; v < n; v++) {
        mask_t m = 0;
        for (int i = off[v]; i < off[v + 1]; i++) m |= BIT(nbr[i]);
        t->nb[v] = m;
    }
    for (int v = 0; v < n; v++) {
        mask_t m = BIT(v) | t->nb[v];
        for (int i = off[v]; i < off[v + 1]; i++) m |= t->nb[nbr[i]];
        t->w2[v] = m;
    }
    int q[MAXN];
    for (int s = 0; s < n; s++) {
        int *d = t->dist + s * n;
        for (int v = 0; v < n; v++) d[v] = -1;
        int h = 0, tl = 0;
        q[tl++] = s; d[s] = 0;
        while (h < tl) {
            int u = q[h++];
            for (int i = off[u]; i < off[u + 1]; i++) {
                int w = nbr[i];
                if (d[w] < 0) { d[w] = d[u] + 1; q[tl++] = w; }
            }
        }
    }
}

/* lookahead_scores(...)[1]: total remaining-hop reduction */
static inline int lookahead_dr(const Topo *t, const int *added, int na,
                               mask_t rem, mask_t c1, mask_t c2) {
    mask_t a1 = c1, a2 = c2;
    for (int i = 0; i < na; i++) { a1 |= t->nb[added[i]]; a2 |= t->w2[added[i]]; }
    mask_t od2 = rem & c2 & ~c1, od3 = rem & ~c2 & ~c1;
    mask_t nd1 = rem & a1, nd2 = rem & a2 & ~nd1;
    return 2 * popc(od3 & nd1) + popc(od2 & nd1) + popc(od3 & nd2);
}

/* per-source round-robin counter keyed by (destination, candidate set) */
typedef struct { mask_t m; int c; int val; int used; } RREntry;
static int rr_get_inc(RREntry *tab, size_t cap, int c, mask_t m) {
    uint64_t h = ((uint64_t)m * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)(m >> 64) * 0xC2B2AE3D27D4EB4Full)
               ^ ((uint64_t)(c + 1) * 0x165667B19E3779F9ull);
    size_t i = (size_t)(h ^ (h >> 29)) & (cap - 1);
    for (;;) {
        RREntry *e = &tab[i];
        if (!e->used) { e->used = 1; e->m = m; e->c = c; e->val = 1; return 0; }
        if (e->c == c && e->m == m) return e->val++;
        i = (i + 1) & (cap - 1);
    }
}

#define PC(u, v) (((double)load[(u) * n + (v)] + 1.0) * cost[(u) * n + (v)])

/* best (max, sum, lexicographic) shortest path A->C and number of shortest paths */
typedef struct { const Topo *t; const int *load; const double *cost; int n, C, d;
                 int cur[8], best[8]; double bmax, bsum; int count; } PathSearch;
static void dfs_paths(PathSearch *ps, int depth) {
    const Topo *t = ps->t;
    int u = ps->cur[depth];
    if (depth == ps->d) {
        const int *load = ps->load; const double *cost = ps->cost; int n = ps->n;
        double mx = -INFINITY, sm = 0.0;
        for (int i = 0; i < ps->d; i++) {
            double p = PC(ps->cur[i], ps->cur[i + 1]);
            if (p > mx) mx = p;
            sm += p;
        }
        ps->count++;
        if (ps->count == 1 || mx < ps->bmax || (mx == ps->bmax && sm < ps->bsum)) {
            ps->bmax = mx; ps->bsum = sm;
            memcpy(ps->best, ps->cur, sizeof(int) * (ps->d + 1));
        }
        return;
    }
    int left = ps->d - depth - 1;
    for (int i = t->off[u]; i < t->off[u + 1]; i++) {
        int w = t->nbr[i];
        if (t->dist[w * t->n + ps->C] != left) continue;
        ps->cur[depth + 1] = w;
        dfs_paths(ps, depth + 1);
    }
}

int v55_plan(int n, const int *off, const int *nbr, const double *cost,
             const int32_t *picks, int T, int k, int experts_per_gpu, int max_hops,
             int16_t *edges, int32_t *nedges, int threads) {
    if (n > MAXN || n < 1) return -1;
    Topo *t = (Topo *)malloc(sizeof(Topo));
    topo_init(t, n, off, nbr);
    size_t cap = 1;
    while (cap < (size_t)T * (size_t)k * 4) cap <<= 1;
    int status = 0;
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads > 0 ? threads : 1)
    for (int A = 0; A < n; A++) {
        int *load = (int *)calloc((size_t)n * n, sizeof(int));
        RREntry *rr = (RREntry *)calloc(cap, sizeof(RREntry));
        for (int tk = 0; tk < T; tk++) {
            const int32_t *pk = picks + ((size_t)A * T + tk) * k;
            int16_t *E = edges + ((size_t)A * T + tk) * MAXE * 2;
            int ne = 0;
#define EMIT(u, v) do { if (ne >= MAXE) { status = -2; break; } E[2 * ne] = (int16_t)(u); E[2 * ne + 1] = (int16_t)(v); ne++; load[(u) * n + (v)]++; } while (0)
            mask_t dest = 0;
            for (int i = 0; i < k; i++) dest |= BIT(pk[i] / experts_per_gpu);
            dest &= ~BIT(A);
            if (!dest) { nedges[(size_t)A * T + tk] = 0; continue; }
            mask_t reached = 0, remaining = 0, rdseen = 0;
            FOR_BITS(dest, C) {
                if (t->nb[A] & BIT(C)) { EMIT(A, C); reached |= BIT(C); }
                else remaining |= BIT(C);
            }
            while (remaining) {
                mask_t holders = reached | BIT(A), c1 = 0, c2 = 0;
                FOR_BITS(holders, h) { c1 |= t->nb[h]; c2 |= t->w2[h]; }
                /* Stage 1: a reached node is adjacent to a remaining destination. */
                int bestC = -1, bestdr = -1; double bestkey = 0.0; mask_t bestcand = 0;
                FOR_BITS(remaining, C) {
                    mask_t cand = reached & t->nb[C];
                    if (!cand) continue;
                    int added[1] = {C};
                    int dr = lookahead_dr(t, added, 1, remaining & ~BIT(C), c1, c2);
                    double key = INFINITY;
                    FOR_BITS(cand, r) { double p = PC(r, C); if (p < key) key = p; }
                    if (dr > bestdr || (dr == bestdr && key < bestkey)) {
                        bestdr = dr; bestkey = key; bestC = C; bestcand = cand;
                    }
                }
                if (bestC >= 0) {
                    int relay;
                    if (popc(bestcand) == 1) relay = lowbit(bestcand);
                    else {
                        double mn = INFINITY;
                        FOR_BITS(bestcand, r) { double p = PC(r, bestC); if (p < mn) mn = p; }
                        int tied[MAXN], nt = 0;
                        FOR_BITS(bestcand, r) { if (PC(r, bestC) == mn) tied[nt++] = r; }
                        int idx = rr_get_inc(rr, cap, bestC, bestcand) % nt;
                        relay = tied[idx];
                    }
                    EMIT(relay, bestC);
                    reached |= BIT(bestC);
                    remaining &= ~BIT(bestC);
                    continue;
                }
                /* Two-hop lookahead from any holder (source included). */
                int bC = -1, bmid = -1, bstart = -1, bdr = -1; double bmax = 0.0, bsum = 0.0;
                FOR_BITS(remaining, C) {
                    mask_t fut = remaining & ~BIT(C);
                    for (int i = t->off[C]; i < t->off[C + 1]; i++) {
                        int mid = t->nbr[i];
                        mask_t st = holders & t->nb[mid];
                        if (!st) continue;
                        int added[2] = {mid, C};
                        int dr = lookahead_dr(t, added, 2, fut, c1, c2);
                        double smax = INFINITY, ssum = INFINITY; int sbest = -1;
                        FOR_BITS(st, h) {
                            double p1 = PC(h, mid), p2 = PC(mid, C);
                            double mx = p1 > p2 ? p1 : p2, sm = p1 + p2;
                            if (mx < smax || (mx == smax && sm < ssum)) { smax = mx; ssum = sm; sbest = h; }
                        }
                        if (dr > bdr || (dr == bdr && (smax < bmax || (smax == bmax && ssum < bsum)))) {
                            bdr = dr; bmax = smax; bsum = ssum; bC = C; bmid = mid; bstart = sbest;
                        }
                    }
                }
                if (bC >= 0) {
                    if (bstart == A) {
                        if (!(rdseen & BIT(bmid))) { EMIT(A, bmid); rdseen |= BIT(bmid); }
                    } else {
                        EMIT(bstart, bmid);
                    }
                    reached |= BIT(bmid);
                    EMIT(bmid, bC);
                    reached |= BIT(bC);
                    remaining &= ~BIT(bC);
                    continue;
                }
                /* Stage 3: residual shortest path from the source. */
                int rC = -1, rh = 1 << 30, rcnt = -1;
                PathSearch ps;
                FOR_BITS(remaining, C) {
                    int d = t->dist[A * n + C];
                    if (d < 1 || d > max_hops || d > 7) continue;
                    ps.t = t; ps.load = load; ps.cost = cost; ps.n = n; ps.C = C; ps.d = d;
                    ps.cur[0] = A; ps.count = 0;
                    dfs_paths(&ps, 0);
                    if (d < rh || (d == rh && ps.count > rcnt)) { rh = d; rcnt = ps.count; rC = C; }
                }
                if (rC < 0) { remaining = 0; break; }
                ps.t = t; ps.load = load; ps.cost = cost; ps.n = n; ps.C = rC; ps.d = rh;
                ps.cur[0] = A; ps.count = 0;
                dfs_paths(&ps, 0);
                int first = ps.best[1];
                if (!(rdseen & BIT(first))) { EMIT(A, first); rdseen |= BIT(first); }
                reached |= BIT(first);
                for (int i = 1; i < rh; i++) {
                    EMIT(ps.best[i], ps.best[i + 1]);
                    reached |= BIT(ps.best[i + 1]);
                }
                remaining &= ~BIT(rC);
            }
            nedges[(size_t)A * T + tk] = ne;
#undef EMIT
        }
        free(rr);
        free(load);
    }
    free(t);
    return status;
}
