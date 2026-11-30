/*
 * Exact minimum-price Steiner arborescences (directed Dreyfus-Wagner DP).
 *
 * For every request (root r, terminal set D, |D| <= KMAX) the DP computes
 *   S[X][v] = min price of an out-arborescence rooted at v reaching X (X subset of D)
 *   M[X][v] = min_{0 != Y < X, Y contains low(X)} S[Y][v] + S[X\Y][v]
 *   S[X][v] = min_u dist(v,u) + M[X][u]       (|X| >= 2; S[{t}][v] = dist(v,t))
 * and reconstructs an optimal arborescence for S[D][r]. The forward pass only
 * takes minima (vectorisable); argmins are recomputed during the reconstruction
 * for the O(|D|) states on the optimal solution.  Requests are independent and
 * solved in parallel with OpenMP.
 *
 * Build: cc -O3 -march=native -fopenmp -shared -fPIC -o libsteiner_exact.so steiner_exact.c
 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define KMAX 14
#define BIG 1e300

static void apsp(int n, int m, const int *tail, const int *head, const double *w,
                 double *dist, int *nxt)
{
    for (long i = 0; i < (long)n * n; ++i) { dist[i] = BIG; nxt[i] = -1; }
    for (int v = 0; v < n; ++v) { dist[(long)v * n + v] = 0.0; nxt[(long)v * n + v] = v; }
    for (int a = 0; a < m; ++a) {
        long idx = (long)tail[a] * n + head[a];
        if (w[a] < dist[idx]) { dist[idx] = w[a]; nxt[idx] = head[a]; }
    }
    for (int k = 0; k < n; ++k) {
        const double *dk = dist + (long)k * n;
        for (int i = 0; i < n; ++i) {
            double dik = dist[(long)i * n + k];
            if (dik >= BIG) continue;
            double *di = dist + (long)i * n;
            int *ni = nxt + (long)i * n;
            int nik = ni[k];
            for (int j = 0; j < n; ++j) {
                double c = dik + dk[j];
                if (c < di[j]) { di[j] = c; ni[j] = nik; }
            }
        }
    }
}

typedef struct {
    double *S;      /* (1<<K) * n */
    double *M;      /* (1<<K) * n */
    int *stack;     /* reconstruction stack: pairs (mask, v) */
    int *arcs;      /* collected arcs (with duplicates) */
    int *stamp;     /* per-arc stamp for de-duplication, size m */
    int *pnode;     /* per-node parent arc, size n */
    int *seen;      /* per-node stamp, size n */
    int *order;     /* BFS order, size n */
    int *keep;      /* per-arc keep stamp, size m */
    int cap_arcs;
    int tag;
} work_t;

static int add_path(int n, const int *nxt, const int *arcid, int from, int to,
                    work_t *wk, int *na)
{
    int x = from;
    while (x != to) {
        int y = nxt[(long)x * n + to];
        if (y < 0) return -1;
        if (*na >= wk->cap_arcs) return -2;
        wk->arcs[(*na)++] = arcid[(long)x * n + y];
        x = y;
    }
    return 0;
}

/* Solve one request; writes the pruned arborescence (BFS order) to out. */
static int solve_one(int n, int m, const int *tail, const int *head, const double *w,
                     const double *dist, const int *nxt, const int *arcid,
                     int root, int K, const int *term, work_t *wk,
                     int *out, int *nout, double *cost)
{
    *nout = 0; *cost = 0.0;
    if (K == 0) return 0;
    int na = 0;
    if (K == 1) {
        if (add_path(n, nxt, arcid, root, term[0], wk, &na)) return -1;
    } else {
        const int full = (1 << K) - 1;
        double *S = wk->S, *M = wk->M;
        for (int j = 0; j < K; ++j) {
            double *Sj = S + (long)(1 << j) * n;
            for (int v = 0; v < n; ++v) Sj[v] = dist[(long)v * n + term[j]];
        }
        for (int mask = 3; mask <= full; ++mask) {
            if ((mask & (mask - 1)) == 0) continue;           /* singletons done */
            const int low = mask & -mask;
            double *Mm = M + (long)mask * n;
            for (int v = 0; v < n; ++v) Mm[v] = BIG;
            for (int sub = (mask - 1) & mask; sub > 0; sub = (sub - 1) & mask) {
                if (!(sub & low)) continue;
                const double *A = S + (long)sub * n;
                const double *B = S + (long)(mask ^ sub) * n;
                for (int v = 0; v < n; ++v) {
                    double c = A[v] + B[v];
                    Mm[v] = c < Mm[v] ? c : Mm[v];
                }
            }
            double *Sm = S + (long)mask * n;
            if (mask == full) {
                const double *dr = dist + (long)root * n;
                double best = BIG;
#pragma omp simd reduction(min:best)
                for (int u = 0; u < n; ++u) { double c = dr[u] + Mm[u]; best = c < best ? c : best; }
                Sm[root] = best;
            } else {
                for (int v = 0; v < n; ++v) {
                    const double *dv = dist + (long)v * n;
                    double best = BIG;
#pragma omp simd reduction(min:best)
                    for (int u = 0; u < n; ++u) { double c = dv[u] + Mm[u]; best = c < best ? c : best; }
                    Sm[v] = best;
                }
            }
        }
        /* Reconstruction. */
        int sp = 0;
        wk->stack[sp++] = full; wk->stack[sp++] = root;
        while (sp > 0) {
            int v = wk->stack[--sp];
            int mask = wk->stack[--sp];
            if ((mask & (mask - 1)) == 0) {
                int j = __builtin_ctz(mask);
                if (add_path(n, nxt, arcid, v, term[j], wk, &na)) return -1;
                continue;
            }
            const double *Mm = M + (long)mask * n;
            const double *dv = dist + (long)v * n;
            int ubest = -1; double best = BIG;
            for (int u = 0; u < n; ++u) { double c = dv[u] + Mm[u]; if (c < best) { best = c; ubest = u; } }
            if (ubest < 0) return -1;
            if (add_path(n, nxt, arcid, v, ubest, wk, &na)) return -1;
            const int low = mask & -mask;
            int sbest = -1; double bs = BIG;
            for (int sub = (mask - 1) & mask; sub > 0; sub = (sub - 1) & mask) {
                if (!(sub & low)) continue;
                double c = S[(long)sub * n + ubest] + S[(long)(mask ^ sub) * n + ubest];
                if (c < bs) { bs = c; sbest = sub; }
            }
            if (sbest < 0) return -1;
            wk->stack[sp++] = sbest; wk->stack[sp++] = ubest;
            wk->stack[sp++] = mask ^ sbest; wk->stack[sp++] = ubest;
        }
    }
    /* De-duplicate, take a BFS arborescence from the root, prune to terminals. */
    const int tag = ++wk->tag;
    int nu = 0;
    for (int i = 0; i < na; ++i) {
        int a = wk->arcs[i];
        if (wk->stamp[a] != tag) { wk->stamp[a] = tag; wk->arcs[nu++] = a; }
    }
    int no = 0;
    wk->order[no++] = root; wk->seen[root] = tag; wk->pnode[root] = -1;
    for (int h = 0; h < no; ++h) {
        int u = wk->order[h];
        for (int i = 0; i < nu; ++i) {
            int a = wk->arcs[i];
            if (tail[a] == u && wk->seen[head[a]] != tag) {
                wk->seen[head[a]] = tag; wk->pnode[head[a]] = a; wk->order[no++] = head[a];
            }
        }
    }
    for (int j = 0; j < K; ++j) {
        int v = term[j];
        if (wk->seen[v] != tag) return -3;
        while (v != root) {
            int a = wk->pnode[v];
            if (wk->keep[a] == tag) break;
            wk->keep[a] = tag;
            v = tail[a];
        }
    }
    int cnt = 0; double c = 0.0;
    for (int h = 1; h < no; ++h) {
        int a = wk->pnode[wk->order[h]];
        if (wk->keep[a] == tag) { out[cnt++] = a; c += w[a]; }
    }
    *nout = cnt; *cost = c;
    return 0;
}

/*
 * Solve R requests under arc prices w.  terms is R x kstride (first kcount[i]
 * entries used).  out_arcs is R x out_stride; out_narcs[i], out_cost[i] are set.
 * Returns 0 on success, or -(1 + index of the first failing request).
 */
int steiner_batch(int n, int m, const int *tail, const int *head, const double *w,
                  int R, const int *roots, const int *kcount, const int *terms, int kstride,
                  int *out_arcs, int out_stride, int *out_narcs, double *out_cost,
                  int nthreads)
{
    int kmax = 0;
    for (int i = 0; i < R; ++i) {
        if (kcount[i] > KMAX) return -(1 + i);
        if (kcount[i] > kmax) kmax = kcount[i];
    }
    double *dist = malloc(sizeof(double) * (size_t)n * n);
    int *nxt = malloc(sizeof(int) * (size_t)n * n);
    int *arcid = malloc(sizeof(int) * (size_t)n * n);
    if (!dist || !nxt || !arcid) return -1000000;
    for (long i = 0; i < (long)n * n; ++i) arcid[i] = -1;
    for (int a = 0; a < m; ++a) {
        long idx = (long)tail[a] * n + head[a];
        if (arcid[idx] < 0 || w[a] < w[arcid[idx]]) arcid[idx] = a;
    }
    apsp(n, m, tail, head, w, dist, nxt);
    int status = 0;
#ifdef _OPENMP
    if (nthreads > 0) omp_set_num_threads(nthreads);
#endif
#pragma omp parallel
    {
        work_t wk;
        size_t states = (size_t)1 << (kmax > 1 ? kmax : 1);
        wk.S = malloc(sizeof(double) * states * n);
        wk.M = malloc(sizeof(double) * states * n);
        wk.stack = malloc(sizeof(int) * 4 * (KMAX + 2) * 4);
        wk.cap_arcs = (2 * kmax + 2) * n + 16;
        wk.arcs = malloc(sizeof(int) * wk.cap_arcs);
        wk.stamp = calloc(m, sizeof(int));
        wk.keep = calloc(m, sizeof(int));
        wk.pnode = malloc(sizeof(int) * n);
        wk.seen = calloc(n, sizeof(int));
        wk.order = malloc(sizeof(int) * n);
        wk.tag = 0;
#pragma omp for schedule(dynamic, 64)
        for (int i = 0; i < R; ++i) {
            int rc = solve_one(n, m, tail, head, w, dist, nxt, arcid, roots[i], kcount[i],
                               terms + (long)i * kstride, &wk,
                               out_arcs + (long)i * out_stride, &out_narcs[i], &out_cost[i]);
            if (rc != 0 || out_narcs[i] > out_stride) {
#pragma omp critical
                { if (status == 0) status = -(1 + i); }
            }
        }
        free(wk.S); free(wk.M); free(wk.stack); free(wk.arcs); free(wk.stamp);
        free(wk.keep); free(wk.pnode); free(wk.seen); free(wk.order);
    }
    free(dist); free(nxt); free(arcid);
    return status;
}
