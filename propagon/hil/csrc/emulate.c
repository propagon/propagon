/* The inner loop of the channel emulator: a complex FIR filter whose taps
 * change on a straight line, for one receive antenna.
 *
 * Part of Propagon, Apache License 2.0. Powered by JuliaSpace LLC.
 */
#include <pthread.h>

#define GROUP 32

/* One piece of work: n samples of one receive antenna.
 * xr, xi: n_tx rows of `stride` samples; the row of an antenna starts taps - 1
 *         samples before the first output.
 * h, d:   n_tx rows of `taps` complex numbers (re, im), the last delay first:
 *         the taps at place 0 and their change until place 1.
 * place:  where the first output lies between the two, step: per sample.
 * exact:  0 holds the taps for GROUP samples, 1 changes them at every sample,
 *         in twice the time.
 * offset: samples of the first group that came before the first output, so
 *         that the groups do not depend on how the stream is cut.
 * out:    n complex samples (re, im), added to what is there. */
typedef struct {
    const float *xr, *xi, *h, *d;
    float *out;
    double place, step;
    long stride, n;
    int n_tx, taps, exact, offset;
} propagon_job;

static void filter(const float *restrict sr, const float *restrict si, const float *h, const float *d, float f,
                   int taps, int m, float *restrict yr, float *restrict yi)
{
    if (m == GROUP) {                                  /* a fixed length lets the compiler use wide registers */
        for (int l = 0; l < taps; l++) {
            const float r = h[2 * l] + f * d[2 * l], q = h[2 * l + 1] + f * d[2 * l + 1];
            for (int k = 0; k < GROUP; k++) {
                yr[k] += r * sr[l + k] - q * si[l + k];
                yi[k] += r * si[l + k] + q * sr[l + k];
            }
        }
    } else {
        for (int l = 0; l < taps; l++) {
            const float r = h[2 * l] + f * d[2 * l], q = h[2 * l + 1] + f * d[2 * l + 1];
            for (int k = 0; k < m; k++) {
                yr[k] += r * sr[l + k] - q * si[l + k];
                yi[k] += r * si[l + k] + q * sr[l + k];
            }
        }
    }
}

static void run(const propagon_job *j)
{
    int before = j->offset, m;
    for (long a = 0; a < j->n; a += m, before = 0) {
        float yr[GROUP] = {0}, yi[GROUP] = {0}, zr[GROUP] = {0}, zi[GROUP] = {0};
        const double middle = 0.5 * (GROUP - 1) - before;
        const float f = (float)(j->place + j->step * (a + middle));
        m = j->n - a < GROUP - before ? (int)(j->n - a) : GROUP - before;
        for (int u = 0; u < j->n_tx; u++) {
            const float *sr = j->xr + u * j->stride + a, *si = j->xi + u * j->stride + a;
            const float *h = j->h + 2L * u * j->taps, *d = j->d + 2L * u * j->taps;
            filter(sr, si, h, d, f, j->taps, m, yr, yi);
            if (j->exact)
                filter(sr, si, d, d, 0.0f, j->taps, m, zr, zi);
        }
        for (int k = 0; k < m; k++) {
            const float g = j->exact ? (float)(j->step * (k - middle)) : 0.0f;
            j->out[2 * (a + k)] += yr[k] + g * zr[k];
            j->out[2 * (a + k) + 1] += yi[k] + g * zi[k];
        }
    }
}

typedef struct {
    const propagon_job *jobs;
    int first, count, every;
} share;

static void *work(void *p)
{
    const share *s = p;
    for (int i = s->first; i < s->count; i += s->every)
        run(&s->jobs[i]);
    return 0;
}

/* Do all jobs with up to 64 threads. */
void propagon_fir(const propagon_job *jobs, int count, int threads)
{
    pthread_t id[64];
    share s[64];
    int started = 0;
    threads = threads > count ? count : threads;
    threads = threads > 64 ? 64 : threads < 1 ? 1 : threads;
    for (int t = 0; t < threads; t++)
        s[t] = (share){jobs, t, count, threads};
    for (int t = 1; t < threads; t++, started++)
        if (pthread_create(&id[t], 0, work, &s[t]))
            break;
    work(&s[0]);
    for (int t = started + 1; t < threads; t++)
        work(&s[t]);
    for (int t = 1; t <= started; t++)
        pthread_join(id[t], 0);
}
