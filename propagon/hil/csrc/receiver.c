/* What a propagon.link.NeuralReceiver does around its networks: features from
 * the received grid and the channel estimate, soft symbols for the second
 * stage. */

/* y, h: [antenna][subcarrier][symbol] complex; f: [subcarrier][symbol][6 R + 9] */
static void pg_features(const float *y, const float *h, float n0, const float *dmrs, const unsigned char *data, int R,
                        int K, int T, float *f)
{
    const long n = (long)K * T;
    const int F = 6 * R + 9;
    double power = 0;
    for (long i = 0; i < 2 * R * n; i++)
        power += (double)h[i] * h[i];
    power /= (double)(R * n);
    if (!(power > 0))
        power = 1;
    const float s = (float)(1 / sqrt(power));
    const float nv = (float)fmax(n0 / power, 1e-12), log_nv = log10f(nv);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (long i = 0; i < n; i++) {
        float *o = f + i * F, g = 0, zr = 0, zi = 0;
        for (int r = 0; r < R; r++) {
            const float *yy = y + 2 * (r * n + i), *hh = h + 2 * (r * n + i);
            const float a = yy[0] * s, b = yy[1] * s, c = hh[0] * s, d = hh[1] * s;
            const float ur = c * a + d * b, ui = c * b - d * a;                   /* conj(h) y */
            o[r] = a;
            o[R + r] = b;
            o[2 * R + r] = c;
            o[3 * R + r] = d;
            o[4 * R + r] = ur;
            o[5 * R + r] = ui;
            g += c * c + d * d;
            zr += ur;
            zi += ui;
        }
        o += 6 * R;
        o[0] = g;
        o[1] = zr / (g + nv);
        o[2] = zi / (g + nv);
        o[3] = log_nv;
        o[4] = log10f((g > 1e-6f ? g : 1e-6f) / nv);
        o[5] = dmrs[2 * i] != 0 || dmrs[2 * i + 1] != 0;
        o[6] = data[i] != 0;
        o[7] = dmrs[2 * i];
        o[8] = dmrs[2 * i + 1];
    }
}

/* Second stage, left out of receivers with one stage: log(1 / (1 + exp(x))). */
static float pg_log_sigmoid_neg(float x)
{
    return x > 0 ? -x - log1pf(expf(-x)) : -log1pf(expf(x));
}

/* Input of the second stage: the features and what the first stage decided. */
static void pg_soft(const float *f, const float *llr, const float *points, const unsigned char *labels, int Qm, int R,
                    long n, float *out)
{
    const int F = 6 * R + 9, G = F + 2 * R + 3 + Qm, M = 1 << Qm;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (long i = 0; i < n; i++) {
        const float *a = f + i * F, *l = llr + i * Qm;
        float *o = out + i * G, zero[10], one[10], xr = 0, xi = 0, var = 0;
        const float *q = a + 6 * R;
        memcpy(o, a, sizeof(float) * (size_t)F);
        o += F;
        if (q[6] > 0) {
            for (int b = 0; b < Qm; b++) {
                zero[b] = pg_log_sigmoid_neg(-l[b]);
                one[b] = pg_log_sigmoid_neg(l[b]);
            }
            for (int m = 0; m < M; m++) {
                float lp = 0;
                for (int b = 0; b < Qm; b++)
                    lp += labels[m * Qm + b] ? one[b] : zero[b];
                const float p = expf(lp), c = points[2 * m], d = points[2 * m + 1];
                xr += p * c;
                xi += p * d;
                var += p * (c * c + d * d);
            }
            var -= xr * xr + xi * xi;
            var = var > 0 ? var : 0;
        } else if (q[5] > 0) {
            xr = q[7];
            xi = q[8];
        }
        for (int r = 0; r < R; r++) {
            o[r] = a[r] * xr + a[R + r] * xi;                                     /* y conj(x) */
            o[R + r] = a[R + r] * xr - a[r] * xi;
        }
        o += 2 * R;
        o[0] = xr;
        o[1] = xi;
        o[2] = var;
        for (int b = 0; b < Qm; b++)
            o[3 + b] = q[6] > 0 ? tanhf(0.5f * l[b]) : 0;
    }
}
