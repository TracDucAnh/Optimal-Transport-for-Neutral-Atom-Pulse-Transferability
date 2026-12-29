/* One noisy trajectory of a global detuning sweep. Returns the excitation probability of atom 0.
 * kick: random phase of each excited atom in each step (steps x n). phase_*: exp(-i V dt) of every configuration. */
#include <math.h>
#include <stdlib.h>

double sweep(int n, int steps, const double *angle, const double *turn, const double *kick,
             const float *phase_r, const float *phase_i) {
    const long d = 1L << n;
    float *re = calloc(2 * d, sizeof(float)), *im = re + d;
    re[0] = 1;
    for (int k = 0; k < steps; k++) {
        const float c = cos(angle[k] / 2), s = sin(angle[k] / 2);
        for (int i = 0; i < n; i++) {
            const long h = 1L << i;
            const double f = turn[k] + kick[k * n + i];
            const float a = cos(f), b = sin(f);                     /* the excited state gains exp(i f) */
            for (long z = 0; z < d; z += 2 * h) {
                float *restrict r0 = re + z, *restrict m0 = im + z, *restrict r1 = re + z + h, *restrict m1 = im + z + h;
                for (long j = 0; j < h; j++) {
                    float x = r0[j], y = m0[j], u = r1[j], v = m1[j];
                    r0[j] = c * x + s * v;  m0[j] = c * y - s * u;
                    float p = c * u + s * y, q = c * v - s * x;
                    r1[j] = a * p - b * q;  m1[j] = a * q + b * p;
                }
            }
        }
        for (long z = 0; z < d; z++) {
            float x = re[z], y = im[z];
            re[z] = x * phase_r[z] - y * phase_i[z];  im[z] = x * phase_i[z] + y * phase_r[z];
        }
    }
    double p = 0, all = 0;
    for (long z = 0; z < d; z++) { double w = (double)re[z] * re[z] + (double)im[z] * im[z]; all += w; if (z & 1) p += w; }
    free(re);
    return p / all;
}
