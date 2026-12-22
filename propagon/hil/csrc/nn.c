/* Runs the convolutional networks of propagon.link.nn: arrays are
 * [subcarrier][symbol][channel]. No library but the C one, no allocation.
 *
 * Part of Propagon, Apache License 2.0. Powered by JuliaSpace LLC.
 */
#include <math.h>
#include <string.h>

enum { PG_CONV, PG_DEPTHWISE, PG_NORM_GRID, PG_NORM_CHANNELS, PG_RELU, PG_SAVE, PG_ADD };

typedef struct {
    int op, c_in, c_out, kf, kt, df, dt;
    const float *w, *b;          /* weights of a convolution lie in blocks of 16 outputs: [block][input][16] */
} pg_layer;

#define PG_PAD16(n) (((n) + 15) / 16 * 16)

#if defined(__GNUC__)
/* n resource elements next to each other, 16 outputs: held in registers. */
typedef float pg_v8 __attribute__((vector_size(32), aligned(4), may_alias));
#define PG_ROW(r) pg_v8 a##r = b0, c##r = b1;
#define PG_FMA(r) a##r += p[(r) * c_in + c] * w0; c##r += p[(r) * c_in + c] * w1;
#define PG_PUT(r) *(pg_v8 *)(y + (r) * stride) = a##r; *(pg_v8 *)(y + (r) * stride + 8) = c##r;
#define PG_KERNEL(name, EACH)                                                                      \
    static void name(const float *const *taps, int n_taps, long at, int c_in, const float *w,      \
                     const float *b, float *y, int stride)                                         \
    {                                                                                              \
        const pg_v8 b0 = *(const pg_v8 *)b, b1 = *(const pg_v8 *)(b + 8);                          \
        EACH(PG_ROW)                                                                               \
        for (int q = 0; q < n_taps; q++) {                                                         \
            const float *p = taps[q] + at;                                                         \
            for (int c = 0; c < c_in; c++, w += 16) {                                              \
                const pg_v8 w0 = *(const pg_v8 *)w, w1 = *(const pg_v8 *)(w + 8);                  \
                EACH(PG_FMA)                                                                       \
            }                                                                                      \
        }                                                                                          \
        EACH(PG_PUT)                                                                               \
    }
#define PG_5(X) X(0) X(1) X(2) X(3) X(4)
#define PG_1(X) X(0)
PG_KERNEL(pg_kernel5, PG_5)
PG_KERNEL(pg_kernel1, PG_1)
#else
static void pg_kernel1(const float *const *taps, int n_taps, long at, int c_in, const float *w, const float *b,
                       float *y, int stride)
{
    (void)stride;
    memcpy(y, b, 16 * sizeof(float));
    for (int q = 0; q < n_taps; q++)
        for (int c = 0; c < c_in; c++, w += 16)
            for (int o = 0; o < 16; o++)
                y[o] += taps[q][at + c] * w[o];
}
static void pg_kernel5(const float *const *taps, int n_taps, long at, int c_in, const float *w, const float *b,
                       float *y, int stride)
{
    for (int r = 0; r < 5; r++)
        pg_kernel1(taps, n_taps, at + r * c_in, c_in, w, b, y + r * stride, stride);
}
#endif

/* x with a border of zeros. */
static void pg_border(const float *x, int K, int T, int C, int pf, int pt, float *out)
{
    const long row = (long)(T + 2 * pt) * C;
    memset(out, 0, sizeof(float) * (size_t)row * (size_t)(K + 2 * pf));
    for (int k = 0; k < K; k++)
        memcpy(out + (k + pf) * row + (long)pt * C, x + (long)k * T * C, sizeof(float) * (size_t)T * (size_t)C);
}

/* y has PG_PAD16(c_out) channels, the last of which mean nothing. */
static void pg_conv(const pg_layer *l, const float *x, int K, int T, float *y)
{
    const int pt = l->dt * (l->kt - 1) / 2, C = l->c_in, S = PG_PAD16(l->c_out);
    const long row = (long)(T + 2 * pt) * C;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int k = 0; k < K; k++) {
        const float *taps[81];
        for (int i = 0; i < l->kf; i++)
            for (int j = 0; j < l->kt; j++)
                taps[i * l->kt + j] = x + (k + (long)i * l->df) * row + (long)j * l->dt * C;
        for (int o = 0; o < S; o += 16) {
            const float *w = l->w + (long)o * l->kf * l->kt * C;
            float *out = y + (long)k * T * S + o;
            int t = 0;
            for (; t + 5 <= T; t += 5)
                pg_kernel5(taps, l->kf * l->kt, (long)t * C, C, w, l->b + o, out + (long)t * S, S);
            for (; t < T; t++)
                pg_kernel1(taps, l->kf * l->kt, (long)t * C, C, w, l->b + o, out + (long)t * S, S);
        }
    }
}

static void pg_depthwise(const pg_layer *l, const float *x, int K, int T, float *y)
{
    const int pt = l->dt * (l->kt - 1) / 2, C = l->c_in;
    const long row = (long)(T + 2 * pt) * C;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int k = 0; k < K; k++)
        for (int t = 0; t < T; t++) {
            float *out = y + ((long)k * T + t) * C;
            memset(out, 0, sizeof(float) * (size_t)C);
            for (int i = 0; i < l->kf; i++)
                for (int j = 0; j < l->kt; j++) {
                    const float *p = x + (k + (long)i * l->df) * row + (t + (long)j * l->dt) * C;
                    const float *w = l->w + (long)(i * l->kt + j) * C;
                    for (int c = 0; c < C; c++)
                        out[c] += p[c] * w[c];
                }
        }
}

static void pg_norm(const pg_layer *l, float *x, long n)
{
    const int C = l->c_in, whole = l->op == PG_NORM_GRID;
    const long groups = whole ? 1 : n, size = whole ? n * C : C;
    for (long g = 0; g < groups; g++) {
        float *v = x + g * C;
        double sum = 0, square = 0;
        for (long i = 0; i < size; i++)
            sum += v[i];
        const float mean = (float)(sum / size);
        for (long i = 0; i < size; i++)
            square += (double)(v[i] - mean) * (v[i] - mean);
        const float scale = (float)(1.0 / sqrt(square / size + 1e-5));
        for (long i = 0; i < size; i++)
            v[i] = (v[i] - mean) * scale * l->w[i % C] + l->b[i % C];
    }
}

/* Floats of work space for a grid of K x T with up to C channels, a border of
 * pf, pt and `depth` residual blocks inside each other. */
static long pg_space(int K, int T, int C, int pf, int pt, int depth)
{
    return (long)(K + 2 * pf) * (T + 2 * pt) * PG_PAD16(C) + (long)(2 + depth) * K * T * PG_PAD16(C);
}

/* The input x [K][T][c_in of the first layer] is not changed. */
static void pg_run(const pg_layer *layers, int count, const float *x, int K, int T, int C_max, int pf_max, int pt_max,
                   float *out, float *work)
{
    const long n = (long)K * T, room = n * PG_PAD16(C_max);
    float *wide = work, *now = work + (long)(K + 2 * pf_max) * (T + 2 * pt_max) * PG_PAD16(C_max), *next = now + room;
    float *kept = next + room;
    int C = layers[0].c_in;
    memcpy(now, x, sizeof(float) * (size_t)(n * C));
    for (int i = 0; i < count; i++) {
        const pg_layer *l = &layers[i];
        switch (l->op) {
        case PG_CONV:
        case PG_DEPTHWISE: {
            const int pf = l->df * (l->kf - 1) / 2, pt = l->dt * (l->kt - 1) / 2;
            const float *in = now;
            if (pf || pt) {
                pg_border(now, K, T, C, pf, pt, wide);
                in = wide;
            }
            (l->op == PG_CONV ? pg_conv : pg_depthwise)(l, in, K, T, next);
            C = l->c_out;
            const int S = l->op == PG_CONV ? PG_PAD16(C) : C;
            if (S != C)                                       /* close the gaps */
                for (long r = 1; r < n; r++)
                    memmove(next + r * C, next + r * S, sizeof(float) * (size_t)C);
            float *t = now;
            now = next;
            next = t;
            break;
        }
        case PG_NORM_GRID:
        case PG_NORM_CHANNELS:
            pg_norm(l, now, n);
            break;
        case PG_RELU:
            for (long r = 0; r < n * C; r++)
                now[r] = now[r] > 0 ? now[r] : 0;
            break;
        case PG_SAVE:
            memcpy(kept, now, sizeof(float) * (size_t)(n * C));
            kept += room;
            break;
        case PG_ADD:
            kept -= room;
            for (long r = 0; r < n * C; r++)
                now[r] += kept[r];
            break;
        }
    }
    memcpy(out, now, sizeof(float) * (size_t)(n * C));
}
