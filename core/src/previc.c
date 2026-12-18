/*
 * PreViC core -- dependency-free C99 implementation.
 * Copyright 2026 Seungeon Lee
 * SPDX-License-Identifier: Apache-2.0
 *
 * Semantics follow python/previc/_torch_backend.py (METHOD-001):
 *   - budget  K = min(F*T, max(floor*F, round_half_even(F*T*clamp(ratio, 0.05, 1))))
 *   - R1      anchors = frame 0 + top-(A-1) frames by mean squared frame-to-frame change
 *   - R3      K_anchor = min(round_half_even(share*K), A*T); anchor overflow scored by distance to
 *             the anchor-pool mean
 *   - R2      non-anchor tokens scored by the ridge residual against their k cosine-nearest
 *             anchor tokens; top-(K - K_anchor) kept
 *   - floor   frames with fewer than `floor` kept tokens get their first unkept positions
 *   - exact   optional: trim/add boundary tokens so that exactly K tokens are returned
 * Ties in every top-K are broken towards the lower index.
 */
#include "previc.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#define PREVIC_MAX_KNN 64

previc_params previc_default_params(void) {
    previc_params p;
    p.retain_ratio = 0.3;
    p.n_anchors = 2;
    p.anchor_share = 0.3;
    p.knn = 4;
    p.min_keep_per_frame = 4;
    p.ridge_eps = 1e-3;
    p.budget_mode = PREVIC_BUDGET_PAPER;
    p.n_threads = 0;
    return p;
}

const char *previc_version_string(void) { return "0.1.0"; }

static int params_valid(const previc_params *p) {
    if (!p) return 0;
    if (!(p->retain_ratio > 0.0) || !isfinite(p->retain_ratio)) return 0;
    if (p->n_anchors < 1 || p->knn < 1 || p->knn > PREVIC_MAX_KNN) return 0;
    if (!(p->anchor_share >= 0.0 && p->anchor_share <= 1.0)) return 0;
    if (p->min_keep_per_frame < 0 || !(p->ridge_eps > 0.0)) return 0;
    if (p->budget_mode != PREVIC_BUDGET_PAPER && p->budget_mode != PREVIC_BUDGET_EXACT) return 0;
    return 1;
}

/* Python's round(): round half to even (default FE_TONEAREST rounding mode). */
static int64_t round_half_even(double x) { return (int64_t)nearbyint(x); }

int32_t previc_target_count(int32_t n_frames, int32_t n_tok, const previc_params *p) {
    if (n_frames < 1 || n_tok < 1 || !params_valid(p)) return PREVIC_ERR_INVALID_ARG;
    int64_t n = (int64_t)n_frames * (int64_t)n_tok;
    if (n > INT32_MAX) return PREVIC_ERR_INVALID_ARG;
    double r = p->retain_ratio < 0.05 ? 0.05 : (p->retain_ratio > 1.0 ? 1.0 : p->retain_ratio);
    int64_t k = round_half_even((double)n * r);
    int64_t floor_total = (int64_t)p->min_keep_per_frame * n_frames;
    if (k < floor_total) k = floor_total;
    if (k > n) k = n;
    return (int32_t)k;
}

int32_t previc_max_keep(int32_t n_frames, int32_t n_tok, const previc_params *p) {
    int32_t k = previc_target_count(n_frames, n_tok, p);
    if (k < 0) return k;
    int64_t n = (int64_t)n_frames * n_tok;
    int64_t m = (int64_t)k + (int64_t)p->min_keep_per_frame * n_frames;
    return (int32_t)(m > n ? n : m);
}

void previc_gather_rows(const void *src, int64_t row_bytes, const int32_t *keep_idx, int32_t n_keep,
                        void *dst) {
    const char *s = (const char *)src;
    char *d = (char *)dst;
    for (int32_t j = 0; j < n_keep; ++j) {
        memcpy(d + (int64_t)j * row_bytes, s + (int64_t)keep_idx[j] * row_bytes, (size_t)row_bytes);
    }
}

/* ------------------------------------------------------------------------------------------ */
/* small helpers                                                                              */

static float dotf(const float *a, const float *b, int32_t n) {
    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f, s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
    int32_t i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        s4 += a[i + 4] * b[i + 4];
        s5 += a[i + 5] * b[i + 5];
        s6 += a[i + 6] * b[i + 6];
        s7 += a[i + 7] * b[i + 7];
    }
    float s = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

typedef struct {
    float score;
    int32_t idx;
} scored;

/* descending score, ascending index */
static int cmp_desc(const void *x, const void *y) {
    const scored *a = (const scored *)x, *b = (const scored *)y;
    if (a->score > b->score) return -1;
    if (a->score < b->score) return 1;
    return (a->idx > b->idx) - (a->idx < b->idx);
}

/* ascending score, ascending index */
static int cmp_asc(const void *x, const void *y) {
    const scored *a = (const scored *)x, *b = (const scored *)y;
    if (a->score < b->score) return -1;
    if (a->score > b->score) return 1;
    return (a->idx > b->idx) - (a->idx < b->idx);
}

/* Write the indices of the k largest scores (ties -> lower index) into out. Returns 0/-OOM. */
static int topk_stable(const float *score, int32_t n, int32_t k, int32_t *out) {
    if (k <= 0) return 0;
    scored *buf = (scored *)malloc((size_t)n * sizeof(scored));
    if (!buf) return PREVIC_ERR_OOM;
    for (int32_t i = 0; i < n; ++i) {
        buf[i].score = score[i];
        buf[i].idx = i;
    }
    qsort(buf, (size_t)n, sizeof(scored), cmp_desc);
    for (int32_t i = 0; i < k; ++i) out[i] = buf[i].idx;
    free(buf);
    return 0;
}

/* Solve (G) c = b for a k x k SPD matrix by Cholesky; falls back to Gaussian elimination with
 * partial pivoting.  G and b are overwritten.  Returns 0 on success. */
static int solve_small(double *G, double *b, int32_t k, double *c) {
    double L[PREVIC_MAX_KNN * PREVIC_MAX_KNN];
    int ok = 1;
    for (int32_t i = 0; i < k && ok; ++i) {
        for (int32_t j = 0; j <= i; ++j) {
            double s = G[i * k + j];
            for (int32_t m = 0; m < j; ++m) s -= L[i * k + m] * L[j * k + m];
            if (i == j) {
                if (!(s > 0.0)) {
                    ok = 0;
                    break;
                }
                L[i * k + i] = sqrt(s);
            } else {
                L[i * k + j] = s / L[j * k + j];
            }
        }
    }
    if (ok) {
        double y[PREVIC_MAX_KNN];
        for (int32_t i = 0; i < k; ++i) {
            double s = b[i];
            for (int32_t m = 0; m < i; ++m) s -= L[i * k + m] * y[m];
            y[i] = s / L[i * k + i];
        }
        for (int32_t i = k - 1; i >= 0; --i) {
            double s = y[i];
            for (int32_t m = i + 1; m < k; ++m) s -= L[m * k + i] * c[m];
            c[i] = s / L[i * k + i];
        }
        return 0;
    }
    /* Gaussian elimination fallback */
    for (int32_t col = 0; col < k; ++col) {
        int32_t piv = col;
        for (int32_t r = col + 1; r < k; ++r)
            if (fabs(G[r * k + col]) > fabs(G[piv * k + col])) piv = r;
        if (fabs(G[piv * k + col]) < 1e-300) {
            for (int32_t i = 0; i < k; ++i) c[i] = 0.0;
            return -1;
        }
        if (piv != col) {
            for (int32_t m = 0; m < k; ++m) {
                double t = G[col * k + m];
                G[col * k + m] = G[piv * k + m];
                G[piv * k + m] = t;
            }
            double t = b[col];
            b[col] = b[piv];
            b[piv] = t;
        }
        for (int32_t r = col + 1; r < k; ++r) {
            double f = G[r * k + col] / G[col * k + col];
            for (int32_t m = col; m < k; ++m) G[r * k + m] -= f * G[col * k + m];
            b[r] -= f * b[col];
        }
    }
    for (int32_t i = k - 1; i >= 0; --i) {
        double s = b[i];
        for (int32_t m = i + 1; m < k; ++m) s -= G[i * k + m] * c[m];
        c[i] = s / G[i * k + i];
    }
    return 0;
}

/* ------------------------------------------------------------------------------------------ */
/* algorithm stages                                                                           */

#define ROW(i) (feats + (int64_t)(i) * row_stride)

static int compute_residuals(const float *feats, int32_t row_stride, int32_t n_dim,
                             const int32_t *target_rows, int32_t n_targets, const int32_t *pool_rows,
                             int32_t n_pool, int32_t knn, double eps, int32_t n_threads,
                             float *residual) {
    int32_t k = knn < n_pool ? knn : n_pool;
    float *pool_norm = (float *)malloc((size_t)(n_pool > 0 ? n_pool : 1) * sizeof(float));
    if (!pool_norm) return PREVIC_ERR_OOM;
    for (int32_t j = 0; j < n_pool; ++j) {
        float nn = sqrtf(dotf(ROW(pool_rows[j]), ROW(pool_rows[j]), n_dim));
        pool_norm[j] = nn > 1e-12f ? nn : 1e-12f;
    }
    int status = 0;
    (void)n_threads;
#ifdef _OPENMP
    int nt = n_threads > 0 ? n_threads : omp_get_max_threads();
#pragma omp parallel num_threads(nt)
#endif
    {
        float *dots = (float *)malloc((size_t)(n_pool > 0 ? n_pool : 1) * sizeof(float));
        float *recon = (float *)malloc((size_t)n_dim * sizeof(float));
        if (!dots || !recon) {
#ifdef _OPENMP
#pragma omp critical(previc_status)
#endif
            status = PREVIC_ERR_OOM;
        } else {
            int32_t i; /* declared outside the loop: MSVC's OpenMP 2.0 rejects `for (int32_t i = ...)` */
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (i = 0; i < n_targets; ++i) {
                const float *t = ROW(target_rows[i]);
                if (n_pool == 0) {
                    residual[i] = sqrtf(dotf(t, t, n_dim));
                    continue;
                }
                float tn = sqrtf(dotf(t, t, n_dim));
                tn = tn > 1e-12f ? tn : 1e-12f;
                /* k nearest by cosine similarity (set; insertion into a small sorted list) */
                int32_t nn_idx[PREVIC_MAX_KNN];
                float nn_sim[PREVIC_MAX_KNN];
                int32_t filled = 0;
                for (int32_t j = 0; j < n_pool; ++j) {
                    float d = dotf(t, ROW(pool_rows[j]), n_dim);
                    dots[j] = d;
                    float s = (d / tn) / pool_norm[j];
                    if (filled < k || s > nn_sim[filled - 1]) {
                        int32_t pos = filled < k ? filled++ : k - 1;
                        while (pos > 0 && nn_sim[pos - 1] < s) {
                            nn_sim[pos] = nn_sim[pos - 1];
                            nn_idx[pos] = nn_idx[pos - 1];
                            --pos;
                        }
                        nn_sim[pos] = s;
                        nn_idx[pos] = j;
                    }
                }
                double G[PREVIC_MAX_KNN * PREVIC_MAX_KNN], b[PREVIC_MAX_KNN], c[PREVIC_MAX_KNN];
                double diag = 0.0;
                for (int32_t a = 0; a < k; ++a) {
                    const float *pa = ROW(pool_rows[nn_idx[a]]);
                    for (int32_t bb = 0; bb <= a; ++bb) {
                        double g = (double)dotf(pa, ROW(pool_rows[nn_idx[bb]]), n_dim);
                        G[a * k + bb] = g;
                        G[bb * k + a] = g;
                    }
                    diag += G[a * k + a];
                    b[a] = (double)dots[nn_idx[a]];
                }
                double lam = eps * (diag / k);
                if (lam < eps) lam = eps;
                for (int32_t a = 0; a < k; ++a) G[a * k + a] += lam;
                solve_small(G, b, k, c);
                for (int32_t d = 0; d < n_dim; ++d) recon[d] = t[d];
                for (int32_t a = 0; a < k; ++a) {
                    const float *pa = ROW(pool_rows[nn_idx[a]]);
                    float ca = (float)c[a];
                    for (int32_t d = 0; d < n_dim; ++d) recon[d] -= ca * pa[d];
                }
                residual[i] = sqrtf(dotf(recon, recon, n_dim));
            }
        }
        free(dots);
        free(recon);
    }
    free(pool_norm);
    return status;
}

static void finish_report(previc_report *report, int32_t target, int32_t realized, int32_t n_in,
                          int32_t path, const int32_t *anchors, int32_t n_anchors) {
    if (!report) return;
    report->target_tokens = target;
    report->realized_tokens = realized;
    report->input_tokens = n_in;
    report->path = path;
    report->n_anchor_frames = n_anchors;
    for (int32_t i = 0; i < PREVIC_MAX_REPORTED_ANCHORS; ++i)
        report->anchor_frames[i] = (i < n_anchors) ? anchors[i] : -1;
}

/* Edit the keep mask so that exactly k_total tokens are kept (see _torch_backend._enforce_exact). */
static int enforce_exact(uint8_t *keep, int32_t n_frames, int32_t n_tok, int32_t k_total,
                         const uint8_t *is_anchor, const float *score, int32_t floor_k) {
    int64_t n = (int64_t)n_frames * n_tok;
    int64_t kept = 0;
    for (int64_t i = 0; i < n; ++i) kept += keep[i];
    int64_t diff = kept - k_total;
    if (diff == 0) return 0;
    int32_t *counts = (int32_t *)calloc((size_t)n_frames, sizeof(int32_t));
    scored *cand = (scored *)malloc((size_t)n * sizeof(scored));
    if (!counts || !cand) {
        free(counts);
        free(cand);
        return PREVIC_ERR_OOM;
    }
    for (int64_t i = 0; i < n; ++i) counts[i / n_tok] += keep[i];
    for (int tier = 0; tier < 2 && diff != 0; ++tier) {
        uint8_t want_anchor = (uint8_t)tier; /* tier 0: non-anchor frames, tier 1: anchor frames */
        int32_t m = 0;
        for (int64_t i = 0; i < n; ++i) {
            if (is_anchor[i / n_tok] != want_anchor) continue;
            if ((diff > 0) == (keep[i] != 0)) {
                cand[m].score = score[i];
                cand[m].idx = (int32_t)i;
                ++m;
            }
        }
        if (m == 0) continue;
        if (diff > 0) {
            qsort(cand, (size_t)m, sizeof(scored), cmp_asc);
            for (int32_t j = 0; j < m && diff > 0; ++j) {
                int32_t f = cand[j].idx / n_tok;
                if (counts[f] > floor_k) {
                    keep[cand[j].idx] = 0;
                    counts[f]--;
                    diff--;
                }
            }
        } else {
            qsort(cand, (size_t)m, sizeof(scored), cmp_desc);
            for (int32_t j = 0; j < m && diff < 0; ++j) {
                keep[cand[j].idx] = 1;
                counts[cand[j].idx / n_tok]++;
                diff++;
            }
        }
    }
    free(counts);
    free(cand);
    return 0;
}

int32_t previc_select(const float *feats, int32_t n_frames, int32_t n_tok, int32_t n_dim,
                      int32_t row_stride, const previc_params *p, int32_t *keep_idx, int32_t keep_cap,
                      int32_t *kept_per_frame, previc_report *report) {
    if (!feats || !keep_idx || n_dim < 1 || row_stride < n_dim) return PREVIC_ERR_INVALID_ARG;
    int32_t k_total = previc_target_count(n_frames, n_tok, p);
    if (k_total < 0) return k_total;
    if (keep_cap < previc_max_keep(n_frames, n_tok, p)) return PREVIC_ERR_BUFFER_TOO_SMALL;
    const int32_t n_in = n_frames * n_tok;
    for (int32_t i = 0; i < n_in; ++i) {
        const float *r = ROW(i);
        for (int32_t d = 0; d < n_dim; ++d)
            if (!isfinite(r[d])) return PREVIC_ERR_NONFINITE;
    }

    /* identity */
    if (k_total >= n_in) {
        for (int32_t i = 0; i < n_in; ++i) keep_idx[i] = i;
        if (kept_per_frame)
            for (int32_t f = 0; f < n_frames; ++f) kept_per_frame[f] = n_tok;
        finish_report(report, k_total, n_in, n_in, PREVIC_PATH_IDENTITY, NULL, 0);
        return n_in;
    }

    int status = 0;
    uint8_t *keep = (uint8_t *)calloc((size_t)n_in, 1);
    float *score = (float *)calloc((size_t)n_in, sizeof(float)); /* tiered scores, for exact mode */
    float *buf = (float *)malloc((size_t)n_in * sizeof(float));
    int32_t *ibuf = (int32_t *)malloc((size_t)n_in * sizeof(int32_t));
    int32_t anchors[256];
    int32_t n_anchor_frames = 0;
    int32_t path = PREVIC_PATH_PREVIC;
    if (!keep || !score || !buf || !ibuf) {
        status = PREVIC_ERR_OOM;
        goto done;
    }

    if (n_frames == 1) {
        /* spatial fallback: cosine distance to the mean token */
        path = PREVIC_PATH_SPATIAL_FALLBACK;
        float *mean = (float *)calloc((size_t)n_dim, sizeof(float));
        if (!mean) {
            status = PREVIC_ERR_OOM;
            goto done;
        }
        for (int32_t i = 0; i < n_tok; ++i)
            for (int32_t d = 0; d < n_dim; ++d) mean[d] += ROW(i)[d];
        for (int32_t d = 0; d < n_dim; ++d) mean[d] /= (float)n_tok;
        float mn = sqrtf(dotf(mean, mean, n_dim));
        mn = mn > 1e-12f ? mn : 1e-12f;
        for (int32_t i = 0; i < n_tok; ++i) {
            float vn = sqrtf(dotf(ROW(i), ROW(i), n_dim));
            vn = vn > 1e-12f ? vn : 1e-12f;
            float s = 1.0f - dotf(ROW(i), mean, n_dim) / vn / mn;
            buf[i] = s > 0.f ? s : 0.f;
        }
        free(mean);
        int32_t k1 = k_total > p->min_keep_per_frame ? k_total : p->min_keep_per_frame;
        if (k1 > n_tok) k1 = n_tok;
        if ((status = topk_stable(buf, n_tok, k1, ibuf)) != 0) goto done;
        for (int32_t j = 0; j < k1; ++j) keep[ibuf[j]] = 1;
        anchors[0] = 0;
        n_anchor_frames = 1;
        goto emit;
    }

    {
        /* R1: anchor frames */
        int32_t A = p->n_anchors < n_frames ? p->n_anchors : n_frames;
        buf[0] = INFINITY;
        for (int32_t f = 1; f < n_frames; ++f) {
            double acc = 0.0;
            for (int32_t t = 0; t < n_tok; ++t) {
                const float *a = ROW(f * n_tok + t), *b = ROW((f - 1) * n_tok + t);
                float s = 0.f;
                for (int32_t d = 0; d < n_dim; ++d) {
                    float df = a[d] - b[d];
                    s += df * df;
                }
                acc += s;
            }
            buf[f] = (float)(acc / n_tok);
        }
        if ((status = topk_stable(buf, n_frames, A, ibuf)) != 0) goto done;
        /* ascending order */
        for (int32_t i = 1; i < A; ++i) {
            int32_t v = ibuf[i], j = i - 1;
            while (j >= 0 && ibuf[j] > v) {
                ibuf[j + 1] = ibuf[j];
                --j;
            }
            ibuf[j + 1] = v;
        }
        uint8_t *is_anchor = (uint8_t *)calloc((size_t)n_frames, 1);
        int32_t *pool_rows = (int32_t *)malloc((size_t)A * n_tok * sizeof(int32_t));
        int32_t *target_rows = (int32_t *)malloc((size_t)(n_frames - A) * n_tok * sizeof(int32_t) + 4);
        float *mean = (float *)calloc((size_t)n_dim, sizeof(float));
        float *resid = (float *)malloc((size_t)(n_frames - A) * n_tok * sizeof(float) + 4);
        if (!is_anchor || !pool_rows || !target_rows || !mean || !resid) {
            free(is_anchor), free(pool_rows), free(target_rows), free(mean), free(resid);
            status = PREVIC_ERR_OOM;
            goto done;
        }
        n_anchor_frames = A;
        for (int32_t i = 0; i < A; ++i) {
            if (i < 256) anchors[i] = ibuf[i];
            is_anchor[ibuf[i]] = 1;
        }
        int32_t n_pool = 0, n_targets = 0;
        for (int32_t i = 0; i < A; ++i)
            for (int32_t t = 0; t < n_tok; ++t) pool_rows[n_pool++] = ibuf[i] * n_tok + t;
        for (int32_t f = 0; f < n_frames; ++f)
            if (!is_anchor[f])
                for (int32_t t = 0; t < n_tok; ++t) target_rows[n_targets++] = f * n_tok + t;

        /* R3: budget split */
        int64_t ka = round_half_even(p->anchor_share * (double)k_total);
        int32_t k_anchor = (int32_t)(ka < n_pool ? ka : n_pool);
        int32_t k_pred = k_total - k_anchor;

        /* anchor scores: distance to the pool mean */
        for (int32_t j = 0; j < n_pool; ++j)
            for (int32_t d = 0; d < n_dim; ++d) mean[d] += ROW(pool_rows[j])[d];
        for (int32_t d = 0; d < n_dim; ++d) mean[d] /= (float)n_pool;
        for (int32_t j = 0; j < n_pool; ++j) {
            const float *r = ROW(pool_rows[j]);
            float s = 0.f;
            for (int32_t d = 0; d < n_dim; ++d) {
                float df = r[d] - mean[d];
                s += df * df;
            }
            buf[j] = sqrtf(s);
            score[pool_rows[j]] = buf[j];
        }
        if (k_anchor >= n_pool) {
            for (int32_t j = 0; j < n_pool; ++j) keep[pool_rows[j]] = 1;
        } else {
            if ((status = topk_stable(buf, n_pool, k_anchor, ibuf)) != 0) goto r_fail;
            for (int32_t j = 0; j < k_anchor; ++j) keep[pool_rows[ibuf[j]]] = 1;
        }

        /* R2: predictive residuals */
        if (n_targets > 0) {
            status = compute_residuals(feats, row_stride, n_dim, target_rows, n_targets, pool_rows,
                                       n_pool, p->knn, p->ridge_eps, p->n_threads, resid);
            if (status != 0) goto r_fail;
            for (int32_t i = 0; i < n_targets; ++i) score[target_rows[i]] = resid[i];
            if (k_pred > 0) {
                int32_t kp = k_pred < n_targets ? k_pred : n_targets;
                if ((status = topk_stable(resid, n_targets, kp, ibuf)) != 0) goto r_fail;
                for (int32_t j = 0; j < kp; ++j) keep[target_rows[ibuf[j]]] = 1;
            }
        }

        /* per-frame floor: first unkept positions */
        for (int32_t f = 0; f < n_frames; ++f) {
            int32_t cnt = 0;
            for (int32_t t = 0; t < n_tok; ++t) cnt += keep[f * n_tok + t];
            for (int32_t t = 0; t < n_tok && cnt < p->min_keep_per_frame; ++t) {
                if (!keep[f * n_tok + t]) {
                    keep[f * n_tok + t] = 1;
                    ++cnt;
                }
            }
        }

        if (p->budget_mode == PREVIC_BUDGET_EXACT)
            status = enforce_exact(keep, n_frames, n_tok, k_total, is_anchor, score,
                                   p->min_keep_per_frame);
    r_fail:
        free(is_anchor), free(pool_rows), free(target_rows), free(mean), free(resid);
        if (status != 0) goto done;
    }

emit : {
    int32_t m = 0;
    if (kept_per_frame)
        for (int32_t f = 0; f < n_frames; ++f) kept_per_frame[f] = 0;
    for (int32_t i = 0; i < n_in; ++i) {
        if (keep[i]) {
            if (m >= keep_cap) {
                status = PREVIC_ERR_BUFFER_TOO_SMALL;
                goto done;
            }
            keep_idx[m++] = i;
            if (kept_per_frame) kept_per_frame[i / n_tok]++;
        }
    }
    finish_report(report, k_total, m, n_in, path, anchors,
                  n_anchor_frames < PREVIC_MAX_REPORTED_ANCHORS ? n_anchor_frames
                                                                : PREVIC_MAX_REPORTED_ANCHORS);
    if (report) report->n_anchor_frames = n_anchor_frames;
    status = m;
}

done:
    free(keep);
    free(score);
    free(buf);
    free(ibuf);
    return status;
}
