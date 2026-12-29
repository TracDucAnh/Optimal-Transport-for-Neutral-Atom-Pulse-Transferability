/* Score and exact gradient of a pulse, by Strang splitting and one adjoint sweep.
 * Units: Omega_max = 1, Rb = 1. State stored as separate real and imaginary parts.
 * psi -> D_n X_n ... D_1 X_1 D_0 psi, with D_k the merged diagonal half steps. */
#include <math.h>
#include <string.h>

/* exp(-i a sum_i X_i) on r + i m */
static void rotate(int n, double *restrict r, double *restrict m, double a) {
    const double c = cos(a), s = sin(a);
    const long d = 1L << n;
    for (long h = 1; h < d; h <<= 1)
        for (long b = 0; b < d; b += 2 * h) {
            double *restrict r0 = r + b, *restrict r1 = r + b + h;
            double *restrict m0 = m + b, *restrict m1 = m + b + h;
            for (long j = 0; j < h; j++) {
                double x = r0[j], y = m0[j], u = r1[j], v = m1[j];
                r0[j] = c * x + s * v;  m0[j] = c * y - s * u;
                r1[j] = c * u + s * y;  m1[j] = c * v - s * x;
            }
        }
}

/* Im <l| sum_i X_i |p> */
static double overlap_x(int n, const double *restrict lr, const double *restrict lm,
                        const double *restrict pr, const double *restrict pm) {
    const long d = 1L << n;
    double t = 0;
    for (long h = 1; h < d; h <<= 1)
        for (long b = 0; b < d; b += 2 * h) {
            const long e = b + h;
            for (long j = 0; j < h; j++)
                t += lr[b + j] * pm[e + j] - lm[b + j] * pr[e + j]
                   + lr[e + j] * pm[b + j] - lm[e + j] * pr[b + j];
        }
    return t;
}

/* multiply by exp(i sign (delta pop - w dt V)); (vr, vi) = exp(-i w dt V) */
static void phase(long d, double *restrict r, double *restrict m, const double *restrict vr,
                  const double *restrict vi, const int *restrict pop, int n, double delta, double sign) {
    double cr[32], ci[32];
    for (int k = 0; k <= n; k++) { cr[k] = cos(delta * k); ci[k] = sin(delta * k); }
    for (long z = 0; z < d; z++) {
        double a = cr[pop[z]], b = ci[pop[z]];
        double pr = vr[z] * a - vi[z] * b, pi = sign * (vr[z] * b + vi[z] * a);
        double x = r[z], y = m[z];
        r[z] = x * pr - y * pi;  m[z] = x * pi + y * pr;
    }
}

/* omega, delta: values at the step midpoints. half/full: exp(-i V dt/2), exp(-i V dt).
 * obs: diagonal observable. work: 4 * 2^n doubles. Returns <obs>; fills gradients if asked. */
double evolve(int n, int steps, double dt, const double *omega, const double *delta,
              const double *half_r, const double *half_i, const double *full_r, const double *full_i,
              const int *pop, const double *obs, double *work, double *g_omega, double *g_delta) {
    const long d = 1L << n;
    double *pr = work, *pm = work + d, *lr = work + 2 * d, *lm = work + 3 * d;
    memset(pr, 0, 2 * d * sizeof(double));
    pr[0] = 1;                                 /* the first diagonal acts trivially on |0..0> */
    for (int k = 0; k < steps; k++) {
        rotate(n, pr, pm, 0.5 * omega[k] * dt);
        int last = k == steps - 1;
        double w = 0.5 * dt * (delta[k] + (last ? 0 : delta[k + 1]));
        phase(d, pr, pm, last ? half_r : full_r, last ? half_i : full_i, pop, n, w, 1);
    }
    double f = 0;
    for (long z = 0; z < d; z++) f += obs[z] * (pr[z] * pr[z] + pm[z] * pm[z]);
    if (!g_omega) return f;
    for (long z = 0; z < d; z++) { lr[z] = obs[z] * pr[z]; lm[z] = obs[z] * pm[z]; }
    memset(g_delta, 0, steps * sizeof(double));
    for (int k = steps - 1; k >= 0; k--) {
        int last = k == steps - 1;
        double t = 0;                          /* df/dw = -2 Im <l| pop |p> */
        for (long z = 0; z < d; z++) t += pop[z] * (lr[z] * pm[z] - lm[z] * pr[z]);
        g_delta[k] -= t * dt;
        if (!last) g_delta[k + 1] -= t * dt;
        double w = 0.5 * dt * (delta[k] + (last ? 0 : delta[k + 1]));
        const double *vr = last ? half_r : full_r, *vi = last ? half_i : full_i;
        phase(d, pr, pm, vr, vi, pop, n, w, -1);
        phase(d, lr, lm, vr, vi, pop, n, w, -1);
        g_omega[k] = overlap_x(n, lr, lm, pr, pm) * dt;   /* d/domega: 2 Re <l|-i dt/2 X|p> */
        rotate(n, pr, pm, -0.5 * omega[k] * dt);
        rotate(n, lr, lm, -0.5 * omega[k] * dt);
    }
    return f;
}
