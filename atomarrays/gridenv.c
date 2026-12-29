/* Stage 6: excitation rate of an atom given its m-atom environment on a square grid.
   An environment is the set of the m-1 nearest filled sites in a 7x7 window, up to the eight
   symmetries of the square; ties for the last places share the atom equally (as in envdist.py). */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define W 7
#define N (W * W)
typedef uint64_t u64;
static int order_[N - 1], shell_[N - 1], ready;
static u64 turn_[8][W][1 << W];

static void setup(void) {
    if (ready) return;
    int n = 0;
    for (int d = 1; d <= 18; d++)
        for (int k = 0; k < N; k++) {
            int r = k / W - 3, c = k % W - 3;
            if (r * r + c * c == d) { order_[n] = k; shell_[n++] = d; }
        }
    for (int t = 0; t < 8; t++)
        for (int row = 0; row < W; row++)
            for (int bits = 0; bits < 1 << W; bits++) {
                u64 out = 0;
                for (int col = 0; col < W; col++) if (bits >> col & 1) {
                    int r = row - 3, c = col - 3, x;
                    if (t & 1) r = -r;
                    if (t & 2) c = -c;
                    if (t & 4) { x = r; r = c; c = x; }
                    out |= 1ULL << ((r + 3) * W + c + 3);
                }
                turn_[t][row][bits] = out;
            }
    ready = 1;
}

static u64 canonical(u64 k) {
    u64 best = ~0ULL;
    for (int t = 0; t < 8; t++) {
        u64 x = 0;
        for (int r = 0; r < W; r++) x |= turn_[t][r][k >> (r * W) & 127];
        if (x < best) best = x;
    }
    return best;
}

/* All environments of one atom; returns their number (each has weight 1/number). At most C(8,4)=70. */
static int environments(const uint8_t *load, int rows, int cols, int site, int m, u64 *out) {
    int r0 = site / cols, c0 = site % cols, need = m - 1, i = 0;
    u64 sure = 0;
    while (need > 0 && i < N - 1) {
        int j = i, tied[8], n = 0;
        for (; j < N - 1 && shell_[j] == shell_[i]; j++) {
            int r = r0 + order_[j] / W - 3, c = c0 + order_[j] % W - 3;
            if (r >= 0 && r < rows && c >= 0 && c < cols && load[r * cols + c]) tied[n++] = order_[j];
        }
        if (n <= need) {
            for (int a = 0; a < n; a++) sure |= 1ULL << tied[a];
            need -= n;
        } else {
            int count = 0;
            for (int s = 0; s < 1 << n; s++) if (__builtin_popcount(s) == need) {
                u64 k = sure;
                for (int a = 0; a < n; a++) if (s >> a & 1) k |= 1ULL << tied[a];
                out[count++] = canonical(k);
            }
            return count;
        }
        i = j;
    }
    out[0] = canonical(sure);
    return 1;
}

int site_environments(const uint8_t *load, int rows, int cols, int site, int m, u64 *out) {
    setup();
    return environments(load, rows, cols, site, m, out);
}

#define FOLDS 5
/* n is the total weight; the arrays hold it per fold, [0] unused */
typedef struct { u64 key; double n; float in[FOLDS + 1], hit[FOLDS + 1], prior[FOLDS + 1]; } Cell;
typedef struct { Cell *cell; size_t size, used; } Table;

static Cell *find(Table *t, u64 key) {
    size_t h = (key * 0x9E3779B97F4A7C15ULL) >> 20 & (t->size - 1);
    while (t->cell[h].n > 0 && t->cell[h].key != key) h = (h + 1) & (t->size - 1);
    return t->cell + h;
}

static void grow(Table *t) {
    Table new = {calloc(t->size * 2, sizeof(Cell)), t->size * 2, t->used};
    for (size_t i = 0; i < t->size; i++) if (t->cell[i].n > 0) *find(&new, t->cell[i].key) = t->cell[i];
    free(t->cell);
    *t = new;
}

/* rate[] <- rate given the m-atom environment, shrunk towards prev[] (the rate from fewer atoms) with
   weight kappa. train[] is 0 for shots that are only predicted, else the fold (1..FOLDS) of a training shot.
   A training shot is predicted from the other folds, so that its own outcomes never enter.
   Returns the number of environments seen. */
long environment_rate(int shots, int rows, int cols, const uint8_t *load, const uint8_t *hit, const uint8_t *train,
                      int m, double kappa, const float *prev, float *rate) {
    setup();
    int sites = rows * cols;
    u64 env[70];
    Table t = {calloc(1 << 16, sizeof(Cell)), 1 << 16, 0};
    for (int s = 0; s < shots; s++) if (train[s]) for (int i = 0; i < sites; i++) {
        size_t a = (size_t)s * sites + i;
        if (!load[a]) continue;
        int n = environments(load + (size_t)s * sites, rows, cols, i, m, env);
        for (int k = 0; k < n; k++) {
            Cell *c = find(&t, env[k]);
            if (c->n == 0) {
                if (++t.used * 2 > t.size) { grow(&t); c = find(&t, env[k]); }
                c->key = env[k];
            }
            int f = train[s];
            c->n += 1.0 / n; c->in[f] += 1.0f / n; c->hit[f] += (float)hit[a] / n; c->prior[f] += prev[a] / n;
        }
    }
    for (int s = 0; s < shots; s++) for (int i = 0; i < sites; i++) {
        size_t a = (size_t)s * sites + i;
        if (!load[a]) continue;
        int n = environments(load + (size_t)s * sites, rows, cols, i, m, env);
        double sum = 0;
        for (int k = 0; k < n; k++) {
            Cell *c = find(&t, env[k]);
            double in = 0, hits = 0, prior = 0;
            if (c->n > 0) for (int f = 1; f <= FOLDS; f++) if (f != train[s]) {
                in += c->in[f]; hits += c->hit[f]; prior += c->prior[f];
            }
            sum += in > 1e-6 ? (hits + kappa * prior / in) / (in + kappa) : prev[a];
        }
        rate[a] = sum / n;
    }
    free(t.cell);
    return (long)t.used;
}
