/* Invariant tests for the PreViC C core. SPDX-License-Identifier: Apache-2.0 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "previc.h"

static int failures = 0;
#define CHECK(cond, msg)                                              \
    do {                                                              \
        if (!(cond)) {                                                \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, msg); \
            ++failures;                                               \
        }                                                             \
    } while (0)

static unsigned long long rng = 88172645463325252ULL;
static float frand(void) { /* xorshift -> roughly N(0,1) via sum of uniforms */
    float s = 0.f;
    for (int i = 0; i < 4; ++i) {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        s += (float)((rng >> 11) * (1.0 / 9007199254740992.0)) - 0.5f;
    }
    return s * 1.7f;
}

static void run_case(int F, int T, int D, double ratio, int mode) {
    float *x = (float *)malloc(sizeof(float) * F * T * D);
    for (int i = 0; i < F * T * D; ++i) x[i] = frand();
    previc_params p = previc_default_params();
    p.retain_ratio = ratio;
    p.budget_mode = mode;
    int cap = previc_max_keep(F, T, &p);
    int *idx = (int *)malloc(sizeof(int) * (cap > 0 ? cap : 1));
    int *per = (int *)malloc(sizeof(int) * F);
    previc_report rep;
    int n = previc_select(x, F, T, D, D, &p, idx, cap, per, &rep);
    int target = previc_target_count(F, T, &p);
    char msg[160];
    snprintf(msg, sizeof msg, "F=%d T=%d D=%d r=%.2f mode=%d n=%d target=%d", F, T, D, ratio, mode, n, target);
    CHECK(n > 0, msg);
    CHECK(rep.realized_tokens == n && rep.target_tokens == target, msg);
    for (int i = 1; i < n; ++i) CHECK(idx[i] > idx[i - 1], "indices ascending");
    int sum = 0;
    for (int f = 0; f < F; ++f) {
        sum += per[f];
        if (target < F * T && F > 1) CHECK(per[f] >= (p.min_keep_per_frame < T ? p.min_keep_per_frame : T), "floor");
    }
    CHECK(sum == n, "kept_per_frame sums to n");
    if (mode == PREVIC_BUDGET_EXACT) CHECK(n == target, msg);
    if (F > 1 && target < F * T) CHECK(rep.anchor_frames[0] == 0, "frame 0 is an anchor");
    /* determinism */
    int *idx2 = (int *)malloc(sizeof(int) * (cap > 0 ? cap : 1));
    int n2 = previc_select(x, F, T, D, D, &p, idx2, cap, NULL, NULL);
    CHECK(n2 == n, "deterministic count");
    for (int i = 0; i < n && i < n2; ++i) CHECK(idx[i] == idx2[i], "deterministic indices");
    free(x), free(idx), free(idx2), free(per);
}

int main(void) {
    int modes[2] = {PREVIC_BUDGET_PAPER, PREVIC_BUDGET_EXACT};
    double ratios[6] = {0.01, 0.1, 0.3, 0.5, 0.9, 1.0};
    for (int m = 0; m < 2; ++m)
        for (int r = 0; r < 6; ++r) {
            run_case(8, 16, 32, ratios[r], modes[m]);
            run_case(2, 49, 64, ratios[r], modes[m]);
            run_case(4, 196, 24, ratios[r], modes[m]);
            run_case(1, 64, 16, ratios[r], modes[m]);
            run_case(16, 3, 8, ratios[r], modes[m]);
        }
    /* target count: python round-half-even (F*T*r = 2.5 -> 2, 3.5 -> 4) */
    previc_params p = previc_default_params();
    p.min_keep_per_frame = 0;
    p.retain_ratio = 0.5;
    CHECK(previc_target_count(1, 5, &p) == 2, "round half even 2.5 -> 2");
    CHECK(previc_target_count(1, 7, &p) == 4, "round half even 3.5 -> 4");
    p.retain_ratio = 0.0;
    CHECK(previc_target_count(2, 4, &p) < 0, "ratio 0 rejected");
    /* row stride: extra columns are ignored for scoring */
    {
        int F = 6, T = 20, D = 16, S = 40;
        float *a = (float *)malloc(sizeof(float) * F * T * D), *b = (float *)malloc(sizeof(float) * F * T * S);
        for (int i = 0; i < F * T; ++i)
            for (int d = 0; d < S; ++d) {
                float v = frand();
                if (d < D) a[i * D + d] = v;
                b[i * S + d] = (d < D) ? a[i * D + d] : 1000.f * v;
            }
        previc_params q = previc_default_params();
        int cap = previc_max_keep(F, T, &q);
        int *i1 = (int *)malloc(sizeof(int) * cap), *i2 = (int *)malloc(sizeof(int) * cap);
        int n1 = previc_select(a, F, T, D, D, &q, i1, cap, NULL, NULL);
        int n2 = previc_select(b, F, T, D, S, &q, i2, cap, NULL, NULL);
        CHECK(n1 == n2, "row_stride count");
        for (int i = 0; i < n1 && i < n2; ++i) CHECK(i1[i] == i2[i], "row_stride indices");
        free(a), free(b), free(i1), free(i2);
    }
    if (failures) {
        fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    printf("previc C tests passed (version %s)\n", previc_version_string());
    return 0;
}
