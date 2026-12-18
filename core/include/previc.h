/*
 * PreViC: Predictive Visual Compression -- training-free visual token pruning for video VLMs.
 * Copyright 2026 Seungeon Lee
 * SPDX-License-Identifier: Apache-2.0
 *
 * Dependency-free C99 core.  Input: post-projector visual tokens of one video laid out as
 * [n_frames][n_tok][row_stride] float32 (row-major).  Output: the sorted flat indices of the
 * tokens to keep.  The caller removes the other tokens (and their placeholder tokens /
 * positions) before the LLM prefill.
 *
 * Defaults (previc_default_params) are METHOD-001, the configuration evaluated in the paper.
 */
#ifndef PREVIC_H
#define PREVIC_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32) && defined(PREVIC_BUILD_SHARED)
#define PREVIC_API __declspec(dllexport)
#elif defined(_WIN32) && defined(PREVIC_USE_SHARED)
#define PREVIC_API __declspec(dllimport)
#elif defined(__GNUC__)
#define PREVIC_API __attribute__((visibility("default")))
#else
#define PREVIC_API
#endif

#define PREVIC_VERSION_MAJOR 0
#define PREVIC_VERSION_MINOR 1
#define PREVIC_VERSION_PATCH 0

typedef enum {
    PREVIC_BUDGET_PAPER = 0, /* METHOD-001: realized count may differ from target (per-frame floor) */
    PREVIC_BUDGET_EXACT = 1  /* realized == previc_target_count(); boundary tokens trimmed/added */
} previc_budget_mode;

typedef enum {
    PREVIC_PATH_PREVIC = 0,           /* temporal algorithm (>= 2 frames) */
    PREVIC_PATH_SPATIAL_FALLBACK = 1, /* single frame (image): cosine-outlier top-K */
    PREVIC_PATH_IDENTITY = 2          /* target >= input: everything kept */
} previc_path;

typedef enum {
    PREVIC_OK = 0,
    PREVIC_ERR_INVALID_ARG = -1,
    PREVIC_ERR_BUFFER_TOO_SMALL = -2,
    PREVIC_ERR_NONFINITE = -3,
    PREVIC_ERR_OOM = -4
} previc_status;

typedef struct {
    double retain_ratio;        /* requested fraction of tokens to keep, (0, 1]; clamped to [0.05, 1] */
    int32_t n_anchors;          /* R1 anchor frames (frame 0 always included). default 2 */
    double anchor_share;        /* R3 anchor budget share. default 0.3 */
    int32_t knn;                /* R2 neighbours for ridge reconstruction. default 4 */
    int32_t min_keep_per_frame; /* per-frame floor. default 4 */
    double ridge_eps;           /* adaptive ridge: lambda = max(eps, eps*mean(diag(BB^T))). default 1e-3 */
    int32_t budget_mode;        /* previc_budget_mode. default PREVIC_BUDGET_PAPER */
    int32_t n_threads;          /* <= 0: implementation default (OpenMP if built with it), 1: serial */
} previc_params;

#define PREVIC_MAX_REPORTED_ANCHORS 16

typedef struct {
    int32_t target_tokens;   /* previc_target_count() */
    int32_t realized_tokens; /* number of indices written */
    int32_t input_tokens;    /* n_frames * n_tok */
    int32_t path;            /* previc_path */
    int32_t n_anchor_frames;
    int32_t anchor_frames[PREVIC_MAX_REPORTED_ANCHORS];
} previc_report;

PREVIC_API previc_params previc_default_params(void);

/* Tokens PreViC targets: min(F*T, max(min_keep*F, round_half_even(F*T*clamp(ratio)))).
 * In PREVIC_BUDGET_EXACT mode this is exactly the number of indices returned.
 * Returns a negative previc_status on invalid arguments. */
PREVIC_API int32_t previc_target_count(int32_t n_frames, int32_t n_tok, const previc_params *p);

/* Upper bound on the number of indices previc_select() can write (buffer sizing). */
PREVIC_API int32_t previc_max_keep(int32_t n_frames, int32_t n_tok, const previc_params *p);

/* Select tokens of one video.
 *   feats       float32, n_frames*n_tok rows, row i starts at feats + i*row_stride.
 *   n_dim       number of leading columns used for scoring (row_stride >= n_dim; extra columns,
 *               e.g. Qwen3-VL DeepStack planes, are ignored for scoring but travel with the row).
 *   keep_idx    output, ascending flat token indices; capacity keep_cap (>= previc_max_keep()).
 *   kept_per_frame  optional output [n_frames].
 *   report      optional output.
 * Returns the number of kept tokens (>= 1) or a negative previc_status. */
PREVIC_API int32_t previc_select(const float *feats, int32_t n_frames, int32_t n_tok, int32_t n_dim,
                                 int32_t row_stride, const previc_params *p, int32_t *keep_idx,
                                 int32_t keep_cap, int32_t *kept_per_frame, previc_report *report);

/* Copy the selected rows: dst[j] = src[keep_idx[j]] for rows of row_bytes bytes. */
PREVIC_API void previc_gather_rows(const void *src, int64_t row_bytes, const int32_t *keep_idx,
                                   int32_t n_keep, void *dst);

PREVIC_API const char *previc_version_string(void);

#ifdef __cplusplus
}
#endif
#endif /* PREVIC_H */
