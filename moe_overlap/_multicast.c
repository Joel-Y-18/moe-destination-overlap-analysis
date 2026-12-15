/* Multicast trees and per-link batching for MoE dispatch (called from multicast.py via ctypes).
 *
 * For one group of tokens on one source GPU, for every MoE layer:
 *   1. destination set of each token = GPUs of its experts, without the source; identical
 *      sets are processed once (with their multiplicity);
 *   2. Steiner tree from the source to the set, by the shortest-path heuristic
 *      (Takahashi-Matsuyama): repeatedly attach the destination closest to the tree via a
 *      shortest path; ties go to the smaller destination id, then the smaller tree node id;
 *   3. each child of the source in the tree is an outgoing link; the token's branch set on
 *      that link is the destinations below that child;
 *   4. per outgoing link, tokens are batched. A batch is valid for tolerance T when
 *      |union - intersection| of its members' branch sets is <= T (the batch as a whole).
 *      Greedy batch merging: tokens with identical branch sets start as one batch; batches
 *      are then visited from the largest to the smallest and each is merged into the earlier
 *      batch whose merged union - intersection is smallest, if that is <= T (ties: the larger
 *      batch, then the earlier one); otherwise it stays a batch of its own.
 *   5. the size of every final batch is added to a histogram per tolerance.
 * Up to 128 GPUs (two 64-bit words per set).
 */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint64_t a, b; } bits_t;
typedef struct { bits_t s; int64_t c; } entry_t;

static inline int pc(bits_t x) { return __builtin_popcountll(x.a) + __builtin_popcountll(x.b); }
static inline int bcmp_(bits_t x, bits_t y) {
    if (x.a != y.a) return x.a < y.a ? -1 : 1;
    if (x.b != y.b) return x.b < y.b ? -1 : 1;
    return 0;
}
static inline void bset(bits_t *x, int v) {
    if (v < 64) x->a |= 1ULL << v; else x->b |= 1ULL << (v - 64);
}
static int cmp_bits(const void *p, const void *q) { return bcmp_(((const entry_t *)p)->s, ((const entry_t *)q)->s); }
static int cmp_count_desc(const void *p, const void *q) {
    const entry_t *x = p, *y = q;
    if (x->c != y->c) return x->c > y->c ? -1 : 1;
    return bcmp_(x->s, y->s);
}

/* Shortest-path Steiner heuristic rooted at src. Writes the first hop (child of src) of
 * each terminal; returns the number of tree edges. mark/stamp avoid clearing per call. */
static int steiner(int n, const int16_t *dist, const int16_t *nh, int src, const int *term, int m,
                   int *first_hop, int *parent, int *mark, int stamp, int *tree, int *rem) {
    int nt = 0, edges = 0, nr = m;
    tree[nt++] = src; mark[src] = stamp; parent[src] = -1;
    for (int i = 0; i < m; i++) rem[i] = term[i];
    while (nr > 0) {
        int bt = -1, bu = -1, bd = 1 << 30, bi = -1;
        for (int i = 0; i < nr; i++) {
            int t = rem[i];
            if (mark[t] == stamp) { bi = i; bt = t; bu = t; bd = 0; break; }
            for (int j = 0; j < nt; j++) {
                int u = tree[j], d = dist[u * n + t];
                if (d < bd || (d == bd && (t < bt || (t == bt && u < bu)))) { bd = d; bt = t; bu = u; bi = i; }
            }
        }
        for (int cur = bt; mark[cur] != stamp;) {
            int nxt = nh[cur * n + bu];
            parent[cur] = nxt; mark[cur] = stamp; tree[nt++] = cur; edges++;
            cur = nxt;
        }
        rem[bi] = rem[--nr];
    }
    for (int i = 0; i < m; i++) {
        int v = term[i];
        while (parent[v] != src) v = parent[v];
        first_hop[i] = v;
    }
    return edges;
}

/* gpus: [L, n_tok, k] GPU of each selected expert; entries equal to src are local.
 * hist: [n_T, max_size + 1] batch-size counts (accumulated; sizes above max_size go to max_size).
 * totals (accumulated): [0] tokens with a remote destination, [1] tokens without,
 *   [2] (token, outgoing link) uses, [3] Steiner tree edges, [4] destinations.
 * Returns 0, or -1 on allocation failure. */
int process_group(int n, const int16_t *dist, const int16_t *nh, const int16_t *adj, int degree, int src,
                  int L, int n_tok, int k, const int32_t *gpus, int n_T, const int32_t *Ts, int max_size,
                  int64_t *hist, int64_t *totals) {
    entry_t *tok = malloc(sizeof(entry_t) * (size_t)(n_tok > 0 ? n_tok : 1));
    entry_t *links = malloc(sizeof(entry_t) * (size_t)degree * (size_t)(n_tok > 0 ? n_tok : 1));
    bits_t *U = malloc(sizeof(bits_t) * (size_t)(n_tok > 0 ? n_tok : 1));
    bits_t *I = malloc(sizeof(bits_t) * (size_t)(n_tok > 0 ? n_tok : 1));
    int64_t *bsz = malloc(sizeof(int64_t) * (size_t)(n_tok > 0 ? n_tok : 1));
    int *lcount = calloc((size_t)degree, sizeof(int));
    int *link_of = malloc(sizeof(int) * (size_t)n), *parent = malloc(sizeof(int) * (size_t)n);
    int *mark = calloc((size_t)n, sizeof(int)), *tree = malloc(sizeof(int) * (size_t)n);
    int term[128], fh[128], rem[128];
    bits_t br[64];
    if (!tok || !links || !U || !I || !bsz || !lcount || !link_of || !parent || !mark || !tree || degree > 64) {
        free(tok); free(links); free(U); free(I); free(bsz); free(lcount); free(link_of); free(parent);
        free(mark); free(tree);
        return -1;
    }
    for (int v = 0; v < n; v++) link_of[v] = -1;
    for (int i = 0; i < degree; i++) link_of[adj[src * degree + i]] = i;
    int stamp = 0;

    for (int l = 0; l < L; l++) {
        const int32_t *g = gpus + (size_t)l * n_tok * k;
        int nz = 0;
        for (int t = 0; t < n_tok; t++) {
            bits_t s = {0, 0};
            for (int j = 0; j < k; j++) { int v = g[(size_t)t * k + j]; if (v != src) bset(&s, v); }
            if (!s.a && !s.b) { totals[1]++; continue; }
            tok[nz].s = s; tok[nz].c = 1; nz++;
        }
        totals[0] += nz;
        qsort(tok, (size_t)nz, sizeof(entry_t), cmp_bits);
        int nd = 0;
        for (int i = 0; i < nz; i++) {
            if (nd && bcmp_(tok[nd - 1].s, tok[i].s) == 0) tok[nd - 1].c++;
            else tok[nd++] = tok[i];
        }
        memset(lcount, 0, sizeof(int) * (size_t)degree);
        for (int i = 0; i < nd; i++) {
            int m = 0;
            for (uint64_t w = tok[i].s.a; w; w &= w - 1) term[m++] = __builtin_ctzll(w);
            for (uint64_t w = tok[i].s.b; w; w &= w - 1) term[m++] = 64 + __builtin_ctzll(w);
            int e = steiner(n, dist, nh, src, term, m, fh, parent, mark, ++stamp, tree, rem);
            totals[3] += (int64_t)e * tok[i].c;
            totals[4] += (int64_t)m * tok[i].c;
            for (int li = 0; li < degree; li++) br[li].a = br[li].b = 0;
            for (int j = 0; j < m; j++) bset(&br[link_of[fh[j]]], term[j]);
            for (int li = 0; li < degree; li++) {
                if (!br[li].a && !br[li].b) continue;
                entry_t *E = links + (size_t)li * n_tok + lcount[li]++;
                E->s = br[li]; E->c = tok[i].c;
                totals[2] += tok[i].c;
            }
        }
        for (int li = 0; li < degree; li++) {
            entry_t *E = links + (size_t)li * n_tok;
            int ne = lcount[li], nu = 0;
            if (!ne) continue;
            qsort(E, (size_t)ne, sizeof(entry_t), cmp_bits);
            for (int i = 0; i < ne; i++) {
                if (nu && bcmp_(E[nu - 1].s, E[i].s) == 0) E[nu - 1].c += E[i].c;
                else E[nu++] = E[i];
            }
            qsort(E, (size_t)nu, sizeof(entry_t), cmp_count_desc);
            for (int ti = 0; ti < n_T; ti++) {
                int T = Ts[ti], nb = 0;
                for (int i = 0; i < nu; i++) {
                    int best = -1, bc = 1 << 30;
                    int64_t bs = -1;
                    if (T > 0) {
                        for (int j = 0; j < nb; j++) {
                            bits_t u = {U[j].a | E[i].s.a, U[j].b | E[i].s.b};
                            bits_t x = {I[j].a & E[i].s.a, I[j].b & E[i].s.b};
                            int cost = pc(u) - pc(x);
                            if (cost <= T && (cost < bc || (cost == bc && bsz[j] > bs))) { best = j; bc = cost; bs = bsz[j]; }
                        }
                    }
                    if (best >= 0) {
                        U[best].a |= E[i].s.a; U[best].b |= E[i].s.b;
                        I[best].a &= E[i].s.a; I[best].b &= E[i].s.b;
                        bsz[best] += E[i].c;
                    } else {
                        U[nb] = E[i].s; I[nb] = E[i].s; bsz[nb] = E[i].c; nb++;
                    }
                }
                for (int j = 0; j < nb; j++) {
                    int64_t sz = bsz[j] > max_size ? max_size : bsz[j];
                    hist[(size_t)ti * (size_t)(max_size + 1) + (size_t)sz]++;
                }
            }
        }
    }
    free(tok); free(links); free(U); free(I); free(bsz); free(lcount); free(link_of); free(parent);
    free(mark); free(tree);
    return 0;
}
