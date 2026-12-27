// pg.c: priced-greedy multicast trees, fully parallel over tokens.
//
// Every token builds its tree on its own, from shared read-only tables only:
//   - V cost tables (one per price vector); table v gives, for every ordered pair (x, y),
//     the cheapest-path cost dist[v][x][y] and the last arc par[v][x][y] of that path;
//   - the token's own table index (chosen by the caller, e.g. a hash of the token id).
// Tree rule (Takahashi-Matsuyama / "nearest destination first"): start from the source;
// repeatedly attach the remaining destination that is cheapest to reach from any node
// already in the tree, along its cheapest path; nodes on that path join the tree.
// No per-source counters, no token sees another token: any number of threads.
//
// Build: cc -O3 -march=native -fopenmp -shared -fPIC -o build/libpg.so pg.c -lm

#include <math.h>
#include <omp.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

// ---------------------------------------------------------------------------
// All-pairs cheapest paths for V cost vectors (Dijkstra with a binary heap).
// w: [V][m] arc costs (> 0). dist: [V][n][n] float. par: [V][n][n] arc index of the
// last arc on the cheapest x -> y path (-1 for y == x or unreachable).

typedef struct { double key; int32_t node; } HeapItem;

static void heap_push(HeapItem* h, int* sz, double key, int32_t node) {
  int i = (*sz)++;
  while (i > 0) {
    int p = (i - 1) >> 1;
    if (h[p].key <= key) break;
    h[i] = h[p];
    i = p;
  }
  h[i].key = key;
  h[i].node = node;
}

static HeapItem heap_pop(HeapItem* h, int* sz) {
  HeapItem top = h[0], last = h[--(*sz)];
  int i = 0, n = *sz;
  for (;;) {
    int c = 2 * i + 1;
    if (c >= n) break;
    if (c + 1 < n && h[c + 1].key < h[c].key) c++;
    if (h[c].key >= last.key) break;
    h[i] = h[c];
    i = c;
  }
  h[i] = last;
  return top;
}

int pg_apsp(int n, int m, const int32_t* tails, const int32_t* heads, const double* w, int V,
            float* dist, int32_t* par, int threads) {
  // CSR of out-arcs
  int32_t* off = calloc(n + 1, sizeof(int32_t));
  int32_t* out = malloc(sizeof(int32_t) * (m > 0 ? m : 1));
  for (int a = 0; a < m; a++) off[tails[a] + 1]++;
  for (int v = 0; v < n; v++) off[v + 1] += off[v];
  int32_t* fill = malloc(sizeof(int32_t) * n);
  memcpy(fill, off, sizeof(int32_t) * n);
  for (int a = 0; a < m; a++) out[fill[tails[a]]++] = a;
  free(fill);
#pragma omp parallel num_threads(threads)
  {
    HeapItem* heap = malloc(sizeof(HeapItem) * (size_t)(m + n + 1));
    double* d = malloc(sizeof(double) * n);
#pragma omp for schedule(dynamic, 4) collapse(2)
    for (int v = 0; v < V; v++) {
      for (int s = 0; s < n; s++) {
        const double* wv = w + (size_t)v * m;
        float* dv = dist + ((size_t)v * n + s) * n;
        int32_t* pv = par + ((size_t)v * n + s) * n;
        for (int i = 0; i < n; i++) { d[i] = INFINITY; pv[i] = -1; }
        d[s] = 0.0;
        int sz = 0;
        heap_push(heap, &sz, 0.0, s);
        while (sz > 0) {
          HeapItem it = heap_pop(heap, &sz);
          int u = it.node;
          if (it.key > d[u]) continue;
          for (int e = off[u]; e < off[u + 1]; e++) {
            int a = out[e], x = heads[a];
            double nd = it.key + wv[a];
            if (nd < d[x]) {
              d[x] = nd;
              pv[x] = a;
              heap_push(heap, &sz, nd, x);
            }
          }
        }
        for (int i = 0; i < n; i++) dv[i] = (float)d[i];
      }
    }
    free(heap);
    free(d);
  }
  free(off);
  free(out);
  return 0;
}


// ---------------------------------------------------------------------------
// Local improvement of one token's tree ("polish"): re-parent a tree node c to another tree
// node x that has an arc to it, when that is cheaper after counting the relays that become
// childless and are dropped. Best move first, until no move helps. Trees have ~10 nodes, so
// this is a handful of table lookups. arcidx: [n][n] arc index or -1; W: this table's costs.

static int polish_tree(int n, const int32_t* tails, const int32_t* heads, const double* W,
                       const int32_t* arcidx, int s, int32_t* arcs, int na, const int32_t* dst, int k,
                       int32_t* posof) {
  int nt = na + 1;
  if (nt > 64 || na == 0) return na;
  int32_t node[64], pp[64], pa[64], nch[64], chain[64];
  uint8_t isd[64], alive[64];
  double cum[65];
  node[0] = s; posof[s] = 0; pa[0] = -1; pp[0] = -1;
  for (int i = 0; i < na; i++) { node[i + 1] = heads[arcs[i]]; posof[node[i + 1]] = i + 1; }
  for (int i = 0; i < nt; i++) { nch[i] = 0; isd[i] = 0; alive[i] = 1; }
  for (int i = 0; i < na; i++) { pa[i + 1] = arcs[i]; pp[i + 1] = posof[tails[arcs[i]]]; nch[pp[i + 1]]++; }
  for (int j = 0; j < k; j++) isd[posof[dst[j]]] = 1;
  for (int pass = 0; pass < 16; pass++) {
    double bg = 1e-9;
    int bc = -1, bx = -1, ba = -1, bcut = 0;
    for (int c = 1; c < nt; c++) {
      if (!alive[c]) continue;
      int nc = 0, q = pp[c];
      cum[0] = W[pa[c]];
      while (q != 0 && !isd[q] && nch[q] == 1 && nc < 63) { chain[nc] = q; cum[nc + 1] = cum[nc] + W[pa[q]]; nc++; q = pp[q]; }
      for (int x = 0; x < nt; x++) {
        if (!alive[x] || x == c) continue;
        int a = arcidx[(size_t)node[x] * n + node[c]];
        if (a < 0 || a == pa[c]) continue;
        int y = x, sub = 0, guard = 0;
        while (y > 0 && guard++ < nt) { if (y == c) { sub = 1; break; } y = pp[y]; }
        if (guard >= nt) sub = 1;
        if (sub) continue;
        int cut = nc;
        for (int i = 0; i < nc; i++) if (chain[i] == x) { cut = i; break; }
        double gain = cum[cut] - W[a];
        if (gain > bg) { bg = gain; bc = c; bx = x; ba = a; bcut = cut; }
      }
    }
    if (bc < 0) break;
    // recompute the chain of the chosen node and apply
    int nc = 0, q = pp[bc];
    while (q != 0 && !isd[q] && nch[q] == 1 && nc < bcut) { chain[nc++] = q; q = pp[q]; }
    nch[pp[bc]]--;
    for (int i = 0; i < nc; i++) { alive[chain[i]] = 0; nch[pp[chain[i]]]--; }
    pp[bc] = bx; pa[bc] = ba; nch[bx]++;
  }
  int out = 0;
  for (int i = 1; i < nt; i++) if (alive[i]) arcs[out++] = pa[i];
  return out;
}

// ---------------------------------------------------------------------------
// Plan R tokens. Token r: root roots[r], kcount[r] destinations dests[r*kstride ...]
// (distinct, != root), cost table table[r] in [0, V).
// loads: [m] copies per arc (output, summed over tokens).
// loads_tab: [V][m] copies per arc from the tokens of each table (may be NULL).
// out_arcs/out_n: per-token arc lists, [R][stride] / [R] (may be NULL).
// mode 0: nearest-destination-first (TM). mode 1: union of cheapest paths from the
// source (shortest-path tree; the "no relay sharing beyond common prefixes" baseline).
// Returns 0, or -1 if a destination is unreachable, -2 if a tree overflows stride.

int pg_plan(int n, int m, const int32_t* tails, int V, const float* dist, const int32_t* par,
            int64_t R, const int32_t* roots, const int32_t* kcount, const int32_t* dests, int kstride,
            const int32_t* table, int mode, const double* w, const int32_t* arcidx, const int32_t* heads,
            int polish, int64_t* loads, int64_t* loads_tab,
            int32_t* out_arcs, int stride, int32_t* out_n, int threads) {
  int status = 0;
  memset(loads, 0, sizeof(int64_t) * m);
  if (loads_tab) memset(loads_tab, 0, sizeof(int64_t) * (size_t)V * m);
#pragma omp parallel num_threads(threads)
  {
    int64_t* L = calloc(m, sizeof(int64_t));
    int64_t* LT = loads_tab ? calloc((size_t)V * m, sizeof(int64_t)) : NULL;
    uint32_t* stamp = calloc(n, sizeof(uint32_t));  // stamp[x] == cur: x is in the tree
    int32_t* tnodes = malloc(sizeof(int32_t) * n);
    int32_t* arcs = malloc(sizeof(int32_t) * n);
    int32_t* posof = malloc(sizeof(int32_t) * n);
    float mind[64];
    int32_t from[64], rem[64];
    uint32_t cur = 0;
#pragma omp for schedule(static)
    for (int64_t r = 0; r < R; r++) {
      int k = kcount[r], v = table[r], s = roots[r];
      if (k > 64) { status = -2; continue; }
      const float* D = dist + (size_t)v * n * n;
      const int32_t* P = par + (size_t)v * n * n;
      const int32_t* dst = dests + r * (int64_t)kstride;
      cur++;
      if (cur == 0) { memset(stamp, 0, sizeof(uint32_t) * n); cur = 1; }
      int nt = 0, na = 0, nrem = k;
      stamp[s] = cur;
      tnodes[nt++] = s;
      for (int j = 0; j < k; j++) { rem[j] = dst[j]; mind[j] = D[(size_t)s * n + dst[j]]; from[j] = s; }
      while (nrem > 0) {
        int bj = 0;
        if (mode == 0) {
          for (int j = 1; j < nrem; j++) if (mind[j] < mind[bj]) bj = j;
        }
        int target = rem[bj], x = mode == 0 ? from[bj] : s;
        if (!(mind[bj] < INFINITY)) { status = -1; break; }
        // walk the cheapest x -> target path backwards until we hit the tree
        int node = target, first_new = nt;
        while (stamp[node] != cur) {
          int a = P[(size_t)x * n + node];
          if (a < 0) { status = -1; break; }
          if (na >= n - 1) { status = -2; break; }
          arcs[na++] = a;
          stamp[node] = cur;
          tnodes[nt++] = node;
          node = tails[a];
        }
        if (status) break;
        // remove reached destinations; refresh distances from the new tree nodes
        int w = 0;
        for (int j = 0; j < nrem; j++) {
          if (stamp[rem[j]] == cur) continue;
          float best = mind[j];
          int bf = from[j];
          if (mode == 0) {
            for (int q = first_new; q < nt; q++) {
              float dq = D[(size_t)tnodes[q] * n + rem[j]];
              if (dq < best) { best = dq; bf = tnodes[q]; }
            }
          }
          rem[w] = rem[j]; mind[w] = best; from[w] = bf; w++;
        }
        nrem = w;
      }
      if (status) continue;
      if (polish) na = polish_tree(n, tails, heads, w + (size_t)v * m, arcidx, s, arcs, na, dst, k, posof);
      for (int i = 0; i < na; i++) L[arcs[i]]++;
      if (LT) for (int i = 0; i < na; i++) LT[(size_t)v * m + arcs[i]]++;
      if (out_arcs) {
        if (na > stride) { status = -2; continue; }
        memcpy(out_arcs + r * (int64_t)stride, arcs, sizeof(int32_t) * na);
        out_n[r] = na;
      }
    }
#pragma omp critical
    {
      for (int a = 0; a < m; a++) loads[a] += L[a];
      if (LT) for (size_t i = 0; i < (size_t)V * m; i++) loads_tab[i] += LT[i];
    }
    free(L); free(LT); free(stamp); free(tnodes); free(arcs); free(posof);
  }
  return status;
}

// ---------------------------------------------------------------------------
// Lookahead greedy ("LG"): greedy descent on the star-completion potential
//   Phi = cost(tree so far) + sum over remaining destinations w of md[w],
// md[w] = cheapest-path cost from the tree to w. A candidate step attaches a remaining
// destination v through one of its in-neighbours u (cheapest path tree -> u, then arc u -> v).
// Its value is  dPhi = (cost of the step) - md[v] - sum_{w != v} gain_w,  where gain_w is how much
// closer w gets to the tree because of the new nodes u and v. The step with the smallest dPhi is
// taken (ties: cheaper step, then smaller ids). With uniform costs this is MoX's lookahead rule
// (free relays through destinations first, then relays that bring most destinations closer);
// with learned prices it trades an extra copy against congestion on its own.
// w: [V][m] arc costs of each table (the same that built dist/par). gamma scales the gain term.

static inline uint64_t mix64(uint64_t x) {  // splitmix64 finaliser
  x += 0x9E3779B97F4A7C15ull;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
  return x ^ (x >> 31);
}
// Gumbel(0,1) variate from a hash: argmin_i (score_i - g_i / beta) samples i with probability
// proportional to exp(-beta score_i) ("soft-min"; beta = 0 means: take the minimum).
static inline double gumbel(uint64_t h) {
  double u = ((h >> 11) + 0.5) * (1.0 / 9007199254740992.0);
  return -log(-log(u));
}

int pg_plan_lg(int n, int m, const int32_t* tails, const int32_t* heads, int V, const double* w,
               const float* dist, const int32_t* par, int64_t R, const int32_t* roots, const int32_t* kcount,
               const int32_t* dests, int kstride, const int32_t* table, double gamma, const int32_t* arcidx,
               int polish, double safe_first, double beta, uint64_t seed, const int64_t* tokid, int64_t* loads,
               int64_t* loads_tab, int32_t* out_arcs, int stride, int32_t* out_n, int threads) {
  int status = 0;
  memset(loads, 0, sizeof(int64_t) * m);
  if (loads_tab) memset(loads_tab, 0, sizeof(int64_t) * (size_t)V * m);
  // CSR of in-arcs
  int32_t* off = calloc(n + 1, sizeof(int32_t));
  int32_t* in = malloc(sizeof(int32_t) * (m > 0 ? m : 1));
  for (int a = 0; a < m; a++) off[heads[a] + 1]++;
  for (int v = 0; v < n; v++) off[v + 1] += off[v];
  int32_t* fill = malloc(sizeof(int32_t) * n);
  memcpy(fill, off, sizeof(int32_t) * n);
  for (int a = 0; a < m; a++) in[fill[heads[a]]++] = a;
  free(fill);
#pragma omp parallel num_threads(threads)
  {
    int64_t* L = calloc(m, sizeof(int64_t));
    int64_t* LT = loads_tab ? calloc((size_t)V * m, sizeof(int64_t)) : NULL;
    uint32_t* stamp = calloc(n, sizeof(uint32_t));   // == cur: node is in the tree
    float* md = malloc(sizeof(float) * n);           // cheapest cost tree -> node
    int32_t* fr = malloc(sizeof(int32_t) * n);       // tree node realising md
    int32_t* arcs = malloc(sizeof(int32_t) * n);
    int32_t* posof = malloc(sizeof(int32_t) * n);
    int32_t rem[64], newn[64];
    uint32_t cur = 0;
#pragma omp for schedule(static)
    for (int64_t r = 0; r < R; r++) {
      int k = kcount[r], tb = table[r], s = roots[r];
      if (k > 64) { status = -2; continue; }
      const float* D = dist + (size_t)tb * n * n;
      const int32_t* P = par + (size_t)tb * n * n;
      const double* W = w + (size_t)tb * m;
      const int32_t* dst = dests + r * (int64_t)kstride;
      cur++;
      if (cur == 0) { memset(stamp, 0, sizeof(uint32_t) * n); cur = 1; }
      stamp[s] = cur;
      for (int x = 0; x < n; x++) { md[x] = D[(size_t)s * n + x]; fr[x] = s; }
      int na = 0, nrem = k, step = 0;
      const uint64_t tseed = mix64(seed ^ mix64((uint64_t)(tokid ? tokid[r] : r)));
      const double ib = beta > 0 ? 1.0 / beta : 0.0;
      for (int j = 0; j < k; j++) rem[j] = dst[j];
      while (nrem > 0 && !status) {
        double best = INFINITY, bestc = INFINITY;
        uint64_t besth = 0;
        int bu = -1, ba = -1;
        step++;
        if (safe_first >= 1.0) {
          // A destination whose cheapest attachment is a single arc from a tree node is attached
          // at once: no completion of the tree can bring it in more cheaply from the tree, and
          // lookahead gains are then measured only when a relay really has to be paid for.
          // (safe_first = 1 + theta: the arc must also be within (1 + theta) of v's cheapest in-arc.)
          // Among the destinations that qualify, the cheapest tree arc wins; exact ties are broken
          // by a hash of (token, node), never by node order: an order rule would always make
          // low-numbered destinations the parents of high-numbered ones.
          double ka = INFINITY;
          uint64_t ha = 0;
          for (int j = 0; j < nrem; j++) {
            int v = rem[j];
            double cb = INFINITY, lb = INFINITY;
            int ab = -1;
            uint64_t hb = 0;
            for (int e = off[v]; e < off[v + 1]; e++) {
              int a = in[e];
              if (W[a] < lb) lb = W[a];
              if (stamp[tails[a]] != cur) continue;
              uint64_t h = mix64(tseed ^ (uint64_t)a);
              if (W[a] < cb || (W[a] == cb && h < hb)) { cb = W[a]; ab = a; hb = h; }
            }
            if (ab >= 0 && cb <= (double)md[v] * (1.0 + 1e-6) + 1e-12 && cb <= lb * safe_first + 1e-12) {
              if (cb < ka || (cb == ka && hb < ha)) { ka = cb; ha = hb; ba = ab; bu = tails[ab]; }
            }
          }
          if (ba >= 0 && beta > 0) {    // soft-min over every way to bring that destination in
            int v = heads[ba];
            double bk = INFINITY;
            for (int e = off[v]; e < off[v + 1]; e++) {
              int a = in[e], u = tails[a];
              double c = (stamp[u] == cur ? 0.0 : (double)md[u]) + W[a];
              if (!(c < INFINITY)) continue;
              double key = c - ib * gumbel(mix64(tseed ^ ((uint64_t)step << 32) ^ (uint64_t)a));
              if (key < bk) { bk = key; ba = a; bu = u; }
            }
          }
        }
        if (ba < 0)
        for (int j = 0; j < nrem; j++) {
          int v = rem[j];
          for (int e = off[v]; e < off[v + 1]; e++) {
            int a = in[e], u = tails[a];
            double c = (stamp[u] == cur ? 0.0 : (double)md[u]) + W[a];
            if (!(c < INFINITY)) continue;
            double score = c - md[v];
            int u_new = stamp[u] != cur;
            for (int q = 0; q < nrem; q++) {
              int x = rem[q];
              if (x == v) continue;
              double now = md[x], nd = D[(size_t)v * n + x];
              if (u_new) {
                if (x == u) { score -= gamma * now; continue; }   // u is a remaining destination: reached for free
                double du = D[(size_t)u * n + x];
                if (du < nd) nd = du;
              }
              if (nd < now) score -= gamma * (now - nd);
            }
            if (beta > 0) score -= ib * gumbel(mix64(tseed ^ ((uint64_t)step << 32) ^ (uint64_t)a));
            uint64_t h = mix64(tseed ^ (uint64_t)a);
            if (score < best - 1e-12 || (score < best + 1e-12 && (c < bestc - 1e-12 || (c < bestc + 1e-12 && h < besth)))) {
              best = score; bestc = c; besth = h; bu = u; ba = a;
            }
          }
        }
        if (ba < 0) { status = -1; break; }
        // commit: cheapest path tree -> bu (walked backwards from bu), then arc ba. If that path
        // happens to run through v itself, v is already attached and the extra arc is dropped.
        int nn = 0, v = heads[ba];
        int node = bu, x0 = fr[bu];
        while (stamp[node] != cur) {
          int a = P[(size_t)x0 * n + node];
          if (a < 0) { status = -1; break; }
          if (na >= n - 1 || nn >= 63) { status = -2; break; }
          arcs[na++] = a;
          stamp[node] = cur;
          newn[nn++] = node;
          node = tails[a];
        }
        if (!status && stamp[v] != cur) {
          if (na >= n - 1) { status = -2; break; }
          arcs[na++] = ba;
          stamp[v] = cur;
          newn[nn++] = v;
        }
        if (status) break;
        for (int q = 0; q < nn; q++) {
          const float* Dy = D + (size_t)newn[q] * n;
          for (int x = 0; x < n; x++)
            if (Dy[x] < md[x]) { md[x] = Dy[x]; fr[x] = newn[q]; }
        }
        int wv = 0;
        for (int j = 0; j < nrem; j++) if (stamp[rem[j]] != cur) rem[wv++] = rem[j];
        nrem = wv;
      }
      if (status) continue;
      if (polish) na = polish_tree(n, tails, heads, W, arcidx, s, arcs, na, dst, k, posof);
      for (int i = 0; i < na; i++) L[arcs[i]]++;
      if (LT) for (int i = 0; i < na; i++) LT[(size_t)tb * m + arcs[i]]++;
      if (out_arcs) {
        if (na > stride) { status = -2; continue; }
        memcpy(out_arcs + r * (int64_t)stride, arcs, sizeof(int32_t) * na);
        out_n[r] = na;
      }
    }
#pragma omp critical
    {
      for (int a = 0; a < m; a++) loads[a] += L[a];
      if (LT) for (size_t i = 0; i < (size_t)V * m; i++) loads_tab[i] += LT[i];
    }
    free(L); free(LT); free(stamp); free(md); free(fr); free(arcs); free(posof);
  }
  free(off); free(in);
  return status;
}

// ---------------------------------------------------------------------------
// Hop-lookahead planner ("HL"): the GPU-shaped form of the lookahead greedy.
// It needs no all-pairs price tables: only this token's arc costs W (one table of the pool) and
// the static hop distances H of the graph. A step attaches a remaining destination v
//   (1) by one arc from a tree node u, or
//   (2) through a relay u that is one arc away from the tree (a "tax" hop unless u is itself a
//       remaining destination).
// Rules, in order:
//   a. Free first: if some v has a tree arc within (1 + theta) of v's cheapest in-arc, attach it
//      through its cheapest tree arc.
//   b. Otherwise take the step with the smallest
//          (cost of the step - cheapest step cost for the same v) - gamma * cbar * Delta,
//      Delta = total number of hops by which the step brings the other remaining destinations
//      closer to the tree (MoX's lookahead score), cbar = mean arc cost of the table.
//   c. If no destination is within two hops of the tree, extend the tree by one arc towards the
//      nearest remaining destination, along a hop-shortest direction, cheapest arc first.
// With unit costs this is MoX's V5.5 order (direct, free relays, taxed relays by Delta, far
// destinations last) without counters; with a pool of cost tables the costs do the balancing.
// H: [n][n] uint8 hop distances. theta < 0 disables rule a.

int pg_plan_hl(int n, int m, const int32_t* tails, const int32_t* heads, int V, const double* w,
               const uint8_t* H, int64_t R, const int32_t* roots, const int32_t* kcount, const int32_t* dests,
               int kstride, const int32_t* table, double gamma, double theta, uint64_t seed, const int64_t* tokid,
               int64_t* loads, int64_t* loads_tab, int32_t* out_arcs, int stride, int32_t* out_n, int threads) {
  int status = 0;
  memset(loads, 0, sizeof(int64_t) * m);
  if (loads_tab) memset(loads_tab, 0, sizeof(int64_t) * (size_t)V * m);
  int32_t* ioff = calloc(n + 1, sizeof(int32_t));
  int32_t* ooff = calloc(n + 1, sizeof(int32_t));
  int32_t* in = malloc(sizeof(int32_t) * (m > 0 ? m : 1));
  int32_t* out = malloc(sizeof(int32_t) * (m > 0 ? m : 1));
  for (int a = 0; a < m; a++) { ioff[heads[a] + 1]++; ooff[tails[a] + 1]++; }
  for (int v = 0; v < n; v++) { ioff[v + 1] += ioff[v]; ooff[v + 1] += ooff[v]; }
  int32_t* fi = malloc(sizeof(int32_t) * n);
  int32_t* fo = malloc(sizeof(int32_t) * n);
  memcpy(fi, ioff, sizeof(int32_t) * n);
  memcpy(fo, ooff, sizeof(int32_t) * n);
  for (int a = 0; a < m; a++) { in[fi[heads[a]]++] = a; out[fo[tails[a]]++] = a; }
  free(fi); free(fo);
  double* cbar = malloc(sizeof(double) * V);
  for (int v = 0; v < V; v++) {
    double s = 0;
    for (int a = 0; a < m; a++) s += w[(size_t)v * m + a];
    cbar[v] = s / m;
  }
#pragma omp parallel num_threads(threads)
  {
    int64_t* L = calloc(m, sizeof(int64_t));
    int64_t* LT = loads_tab ? calloc((size_t)V * m, sizeof(int64_t)) : NULL;
    uint32_t* stamp = calloc(n, sizeof(uint32_t));   // == cur: in the tree
    uint32_t* hstamp = calloc(n, sizeof(uint32_t));  // == cur: h1/h1a valid (one arc from the tree)
    float* h1 = malloc(sizeof(float) * n);           // cheapest arc cost tree -> node
    int32_t* h1a = malloc(sizeof(int32_t) * n);      // that arc
    int32_t* arcs = malloc(sizeof(int32_t) * n);
    int32_t* tnode = malloc(sizeof(int32_t) * n);
    int32_t rem[64], hd[64];                         // remaining destinations, their hop distance to the tree
    double cmin[64];
    uint32_t cur = 0;
#pragma omp for schedule(static)
    for (int64_t r = 0; r < R; r++) {
      int k = kcount[r], tb = table[r], s = roots[r];
      if (k > 64) { status = -2; continue; }
      const double* W = w + (size_t)tb * m;
      const double cb = cbar[tb];
      const int32_t* dst = dests + r * (int64_t)kstride;
      cur++;
      if (cur == 0) { memset(stamp, 0, sizeof(uint32_t) * n); memset(hstamp, 0, sizeof(uint32_t) * n); cur = 1; }
      int na = 0, nt = 0, nrem = k;
      const uint64_t tseed = mix64(seed ^ mix64((uint64_t)(tokid ? tokid[r] : r)));
      for (int j = 0; j < k; j++) { rem[j] = dst[j]; hd[j] = H[(size_t)s * n + dst[j]]; }
      // add node y to the tree: refresh one-arc costs and hop distances
#define ADD_NODE(y)                                                              \
      do {                                                                       \
        int y_ = (y);                                                            \
        stamp[y_] = cur; tnode[nt++] = y_;                                       \
        for (int e_ = ooff[y_]; e_ < ooff[y_ + 1]; e_++) {                       \
          int a_ = out[e_], z_ = heads[a_];                                      \
          if (hstamp[z_] != cur || (float)W[a_] < h1[z_] ||                                               \
              ((float)W[a_] == h1[z_] && mix64(tseed ^ (uint64_t)a_) < mix64(tseed ^ (uint64_t)h1a[z_]))) {       \
            hstamp[z_] = cur; h1[z_] = (float)W[a_]; h1a[z_] = a_;                                              \
          }                                                                                                    \
        }                                                                        \
        for (int j_ = 0; j_ < nrem; j_++) {                                      \
          int h_ = H[(size_t)y_ * n + rem[j_]];                                  \
          if (h_ < hd[j_]) hd[j_] = h_;                                          \
        }                                                                        \
      } while (0)
      ADD_NODE(s);
      while (nrem > 0 && !status) {
        int ba = -1, bu = -1;
        // rule a: free first
        if (theta >= 0) {
          // cheapest qualifying tree arc; exact ties by a hash of (token, arc), never by node order
          double ka = INFINITY;
          uint64_t ha = 0;
          for (int j = 0; j < nrem; j++) {
            int v = rem[j];
            if (hstamp[v] != cur) continue;                    // not adjacent to the tree
            double lb = INFINITY, cb = INFINITY;
            int ab = -1;
            uint64_t hb = 0;
            for (int e = ioff[v]; e < ioff[v + 1]; e++) {
              int a = in[e];
              if (W[a] < lb) lb = W[a];
              if (stamp[tails[a]] != cur) continue;
              uint64_t h = mix64(tseed ^ (uint64_t)a);
              if (W[a] < cb || (W[a] == cb && h < hb)) { cb = W[a]; ab = a; hb = h; }
            }
            if (ab >= 0 && cb <= lb * (1.0 + theta) + 1e-12 && (cb < ka || (cb == ka && hb < ha))) {
              ka = cb; ha = hb; ba = ab; bu = tails[ab];
            }
          }
        }
        if (ba < 0) {
          // rule b: best step over (v, u); first the cheapest step per v
          int any = 0;
          for (int j = 0; j < nrem; j++) {
            int v = rem[j];
            double c0 = INFINITY;
            for (int e = ioff[v]; e < ioff[v + 1]; e++) {
              int a = in[e], u = tails[a];
              double c = stamp[u] == cur ? W[a] : (hstamp[u] == cur ? (double)h1[u] + W[a] : INFINITY);
              if (c < c0) c0 = c;
            }
            cmin[j] = c0;
            if (c0 < INFINITY) any = 1;
          }
          if (any) {
            double best = INFINITY, bestc = INFINITY;
            uint64_t besth = 0;
            for (int j = 0; j < nrem; j++) {
              if (!(cmin[j] < INFINITY)) continue;
              int v = rem[j];
              const uint8_t* Hv = H + (size_t)v * n;
              for (int e = ioff[v]; e < ioff[v + 1]; e++) {
                int a = in[e], u = tails[a];
                int u_in = stamp[u] == cur;
                if (!u_in && hstamp[u] != cur) continue;
                double c = u_in ? W[a] : (double)h1[u] + W[a];
                const uint8_t* Hu = H + (size_t)u * n;
                int delta = 0;
                for (int q = 0; q < nrem; q++) {
                  int x = rem[q];
                  if (x == v) continue;
                  int nd = Hv[x];
                  if (!u_in) {
                    if (x == u) { delta += hd[q]; continue; }  // relay is itself a destination: free
                    if (Hu[x] < nd) nd = Hu[x];
                  }
                  if (nd < hd[q]) delta += hd[q] - nd;
                }
                double score = (c - cmin[j]) - gamma * cb * delta;
                uint64_t h = mix64(tseed ^ (uint64_t)a ^ ((uint64_t)(u_in ? 0 : h1a[u] + 1) << 32));
                if (score < best - 1e-12 ||
                    (score < best + 1e-12 && (c < bestc - 1e-12 || (c < bestc + 1e-12 && h < besth)))) {
                  best = score; bestc = c; besth = h; ba = a; bu = u;
                }
              }
            }
          } else {
            // rule c: nobody within two hops; one arc towards the nearest remaining destination
            int bj = 0;
            for (int j = 1; j < nrem; j++) if (hd[j] < hd[bj]) bj = j;
            int v = rem[bj];
            double bc = INFINITY;
            uint64_t bh = 0;
            int best_a = -1;
            for (int i = 0; i < nt; i++) {
              int y = tnode[i];
              if (H[(size_t)y * n + v] != hd[bj]) continue;
              for (int e = ooff[y]; e < ooff[y + 1]; e++) {
                int a = out[e], z = heads[a];
                if (stamp[z] == cur || H[(size_t)z * n + v] != hd[bj] - 1) continue;
                uint64_t h = mix64(tseed ^ (uint64_t)a);
                if (W[a] < bc || (W[a] == bc && h < bh)) { bc = W[a]; best_a = a; bh = h; }
              }
            }
            if (best_a < 0) { status = -1; break; }
            if (na >= n - 1) { status = -2; break; }
            arcs[na++] = best_a;
            ADD_NODE(heads[best_a]);
            continue;
          }
        }
        if (ba < 0) { status = -1; break; }
        // commit: relay first (if new), then the destination
        if (stamp[bu] != cur) {
          if (na >= n - 1) { status = -2; break; }
          arcs[na++] = h1a[bu];
          ADD_NODE(bu);
        }
        if (na >= n - 1) { status = -2; break; }
        arcs[na++] = ba;
        ADD_NODE(heads[ba]);
        int wv = 0;
        for (int j = 0; j < nrem; j++) if (stamp[rem[j]] != cur) { rem[wv] = rem[j]; hd[wv] = hd[j]; wv++; }
        nrem = wv;
      }
#undef ADD_NODE
      if (status) continue;
      for (int i = 0; i < na; i++) L[arcs[i]]++;
      if (LT) for (int i = 0; i < na; i++) LT[(size_t)tb * m + arcs[i]]++;
      if (out_arcs) {
        if (na > stride) { status = -2; continue; }
        memcpy(out_arcs + r * (int64_t)stride, arcs, sizeof(int32_t) * na);
        out_n[r] = na;
      }
    }
#pragma omp critical
    {
      for (int a = 0; a < m; a++) loads[a] += L[a];
      if (LT) for (size_t i = 0; i < (size_t)V * m; i++) loads_tab[i] += LT[i];
    }
    free(L); free(LT); free(stamp); free(hstamp); free(h1); free(h1a); free(arcs); free(tnode);
  }
  free(ioff); free(ooff); free(in); free(out); free(cbar);
  return status;
}
