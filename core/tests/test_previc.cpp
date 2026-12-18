// C++ wrapper smoke test. SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <random>
#include <vector>

#include "previc.hpp"

int main() {
    const int F = 8, T = 196, D = 64;
    std::mt19937 gen(0);
    std::normal_distribution<float> nd;
    std::vector<float> x(static_cast<size_t>(F) * T * D);
    for (auto &v : x) v = nd(gen);
    auto p = previc::default_params();
    p.retain_ratio = 0.25;
    p.budget_mode = PREVIC_BUDGET_EXACT;
    auto sel = previc::select(x, F, T, D, p);
    if (static_cast<int>(sel.indices.size()) != previc::target_count(F, T, p)) {
        std::fprintf(stderr, "exact mode count mismatch\n");
        return 1;
    }
    auto kept = previc::gather(x.data(), D, sel.indices);
    if (kept.size() != sel.indices.size() * D) return 1;
    std::printf("previc C++ test passed: kept %zu/%d tokens\n", sel.indices.size(), F * T);
    return 0;
}
