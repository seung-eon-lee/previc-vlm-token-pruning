// PreViC C++ convenience wrapper (header-only, C++17).
// Copyright 2026 Seungeon Lee
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "previc.h"

namespace previc {

struct Selection {
    std::vector<int32_t> indices;         // ascending flat token indices
    std::vector<int32_t> kept_per_frame;  // size n_frames
    previc_report report{};
};

inline previc_params default_params() { return previc_default_params(); }

inline int32_t target_count(int32_t n_frames, int32_t n_tok, const previc_params &p) {
    int32_t k = previc_target_count(n_frames, n_tok, &p);
    if (k < 0) throw std::invalid_argument("previc: invalid arguments");
    return k;
}

// feats: n_frames * n_tok rows of row_stride floats (scoring uses the first n_dim columns).
inline Selection select(const float *feats, int32_t n_frames, int32_t n_tok, int32_t n_dim,
                        const previc_params &p, int32_t row_stride = -1) {
    if (row_stride < 0) row_stride = n_dim;
    int32_t cap = previc_max_keep(n_frames, n_tok, &p);
    if (cap < 0) throw std::invalid_argument("previc: invalid arguments");
    Selection s;
    s.indices.resize(static_cast<size_t>(cap));
    s.kept_per_frame.resize(static_cast<size_t>(n_frames));
    int32_t n = previc_select(feats, n_frames, n_tok, n_dim, row_stride, &p, s.indices.data(), cap,
                              s.kept_per_frame.data(), &s.report);
    if (n < 0) throw std::runtime_error("previc_select failed with status " + std::to_string(n));
    s.indices.resize(static_cast<size_t>(n));
    return s;
}

inline Selection select(const std::vector<float> &feats, int32_t n_frames, int32_t n_tok,
                        int32_t n_dim, const previc_params &p) {
    if (feats.size() != static_cast<size_t>(n_frames) * n_tok * n_dim)
        throw std::invalid_argument("previc: feats size != n_frames*n_tok*n_dim");
    return select(feats.data(), n_frames, n_tok, n_dim, p, n_dim);
}

// Gather kept rows into a new buffer of n_keep * row_len elements.
template <typename T>
std::vector<T> gather(const T *rows, int64_t row_len, const std::vector<int32_t> &indices) {
    std::vector<T> out(static_cast<size_t>(row_len) * indices.size());
    previc_gather_rows(rows, row_len * static_cast<int64_t>(sizeof(T)), indices.data(),
                       static_cast<int32_t>(indices.size()), out.data());
    return out;
}

}  // namespace previc
