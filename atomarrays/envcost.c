/* Cost between two environments (proposal, eq. c): best matching of the neighbours with the
 * centre fixed, found exactly by depth-first search with a lower bound. */
#include <math.h>

typedef struct { int m, mode; const double *a, *b; double best, rest[16]; int used[16], to[16]; } Search;

/* mode 0: w = max(K_0k, K_0l) over both arrays; 1: w = 1; 2: only pairs with the centre */
static void place(Search *s, int k, double cost) {
    const int m = s->m;
    if (k == m) { if (cost < s->best) s->best = cost; return; }
    for (int j = 1; j < m; j++) {
        if (s->used[j]) continue;
        double c = cost + fabs(s->a[k] - s->b[j]);
        if (s->mode != 2)
            for (int l = 1; l < k && c + s->rest[k + 1] < s->best; l++) {
                int h = s->to[l];
                double w = 1;
                if (s->mode == 0) w = fmax(fmax(s->a[k], s->a[l]), fmax(s->b[j], s->b[h]));
                c += w * fabs(s->a[k * m + l] - s->b[j * m + h]);
            }
        if (c + s->rest[k + 1] >= s->best) continue;
        s->used[j] = 1; s->to[k] = j;
        place(s, k + 1, c);
        s->used[j] = 0;
    }
}

void env_costs(int m, int mode, int na, const double *a, int nb, const double *b, double *out) {
    for (int x = 0; x < na; x++)
        for (int y = 0; y < nb; y++) {
            Search s = {.m = m, .mode = mode, .a = a + (long)x * m * m, .b = b + (long)y * m * m, .best = 1e300};
            s.rest[m] = 0;
            for (int k = m - 1; k > 0; k--) {
                double low = 1e300;
                for (int j = 1; j < m; j++) low = fmin(low, fabs(s.a[k] - s.b[j]));
                s.rest[k] = s.rest[k + 1] + low;
            }
            place(&s, 1, 0);
            out[(long)x * nb + y] = s.best;
        }
}
