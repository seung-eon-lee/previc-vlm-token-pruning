// PreViC for llama.cpp, see previc-mtmd.h.
// Copyright 2026 Seungeon Lee
// SPDX-License-Identifier: Apache-2.0
#include "previc-mtmd.h"

#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "mtmd-helper.h"

namespace {

struct batch_ext_deleter {
    void operator()(llama_batch_ext *b) const { llama_batch_ext_free(b); }
};
using batch_ext_ptr = std::unique_ptr<llama_batch_ext, batch_ext_deleter>;

struct video {
    std::string key;             // the part of the frame ID before '+'
    std::vector<size_t> chunks;  // indices into the prompt's chunk list
    int64_t last_frame = -1;
    int32_t n_tok = 0;  // per chunk
    llama_pos n_pos = 0;

    // filled by encode_and_select()
    std::vector<int32_t> keep;            // ascending flat indices
    std::vector<int32_t> kept_per_chunk;  // size chunks.size()
    std::vector<float> rows;              // kept rows
};

struct plan {
    std::vector<video> videos;
    std::vector<int32_t> video_of;  // per chunk: index into videos, or -1
    std::vector<int32_t> frame_of;  // per chunk: position inside the video
    bool mrope = false;
};

double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

std::string format(const char *fmt, ...) {
    char buf[320];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    return buf;
}

// "<key>+<digits>"
bool parse_frame_id(const char *id, std::string &key, int64_t &frame) {
    if (!id) return false;
    const char *plus = strrchr(id, '+');
    if (!plus || plus == id || !plus[1] || strlen(plus + 1) > 9) return false;
    for (const char *c = plus + 1; *c; ++c) {
        if (*c < '0' || *c > '9') return false;
    }
    key.assign(id, plus);
    frame = atoll(plus + 1);
    return true;
}

// The public API does not expose the position type of a chunk. Read every position back and compare
// it with the two layouts we know how to prune. All others (one temporal position with zero-based
// h/w, layouts with extra begin/end/newline rows, canvases of tiles) differ from both.
bool known_positions(const mtmd_input_chunk *chunk, bool mrope) {
    const mtmd_image_tokens *img = mtmd_input_chunk_get_tokens_image(chunk);
    const size_t n = mtmd_input_chunk_get_n_tokens(chunk);
    const llama_pos n_pos = mtmd_input_chunk_get_n_pos(chunk);
    const uint32_t p0 = 1000;  // not 0, so that absolute and relative coordinates differ
    if (!img || n == 0) return false;

    std::vector<mtmd_decoder_pos> pos(n);
    mtmd_helper_image_get_decoder_pos(img, (llama_pos)p0, pos.data());

    if (!mrope) {
        for (size_t i = 0; i < n; ++i) {
            const uint32_t p = p0 + (uint32_t)i;
            if (pos[i].t != p || pos[i].x != p || pos[i].y != p || pos[i].z != p) return false;
        }
        return n_pos == (llama_pos)n;
    }
    size_t nx = 1;
    while (nx < n && pos[nx].y == p0) ++nx;
    if (n % nx != 0) return false;
    for (size_t i = 0; i < n; ++i) {
        if (pos[i].t != p0 || pos[i].x != p0 + i % nx || pos[i].y != p0 + i / nx || pos[i].z != 0) return false;
    }
    return n_pos == (llama_pos)std::max(nx, n / nx);
}

// Group the chunks into videos. Returns an empty string, or the reason why the prompt is refused.
std::string make_plan(const mtmd_context *mctx, const llama_model *model, const mtmd_input_chunks *chunks, plan &pl) {
    if (!mctx || !model || !chunks) return "NULL argument";
    if (llama_model_has_encoder(model)) return "encoder-decoder language models are not supported";

    const size_t n_chunks = mtmd_input_chunks_size(chunks);
    pl.mrope = mtmd_decode_use_mrope(mctx);
    pl.video_of.assign(n_chunks, -1);
    pl.frame_of.assign(n_chunks, -1);

    int32_t open = -1;  // video the previous image chunk belongs to
    for (size_t i = 0; i < n_chunks; ++i) {
        const mtmd_input_chunk *chunk = mtmd_input_chunks_get(chunks, i);
        const auto type = mtmd_input_chunk_get_type(chunk);
        if (type == MTMD_INPUT_CHUNK_TYPE_TEXT) continue;
        if (type != MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            return format("chunk %zu is audio; prompts with audio are not supported", i);
        }

        std::string key;
        int64_t frame = -1;
        if (!parse_frame_id(mtmd_input_chunk_get_id(chunk), key, frame)) {
            open = -1;  // a still image, decoded as it is
            continue;
        }
        if (open >= 0 && pl.videos[open].key == key && frame == pl.videos[open].last_frame) {
            return format("frame %lld of a video was split into several image chunks; image slicing is not supported",
                          (long long)frame);
        }
        // the same file given twice in a row restarts at frame 0
        if (open < 0 || pl.videos[open].key != key || frame < pl.videos[open].last_frame) {
            open = (int32_t)pl.videos.size();
            pl.videos.emplace_back();
            pl.videos[open].key = key;
        }

        if (mtmd_decode_use_non_causal(mctx, chunk)) {
            return "this model decodes images with a non-causal attention mask, which is not supported";
        }
        if (!known_positions(chunk, pl.mrope)) {
            return "this model gives image tokens a position layout that is not supported";
        }
        video &v = pl.videos[open];
        const int32_t n_tok = (int32_t)mtmd_input_chunk_get_n_tokens(chunk);
        const llama_pos n_pos = mtmd_input_chunk_get_n_pos(chunk);
        if (!v.chunks.empty() && (n_tok != v.n_tok || n_pos != v.n_pos)) {
            return format("the frames of a video have different token grids (%d and %d tokens); resize them to one size",
                          v.n_tok, n_tok);
        }
        v.n_tok = n_tok;
        v.n_pos = n_pos;
        v.last_frame = frame;
        pl.video_of[i] = open;
        pl.frame_of[i] = (int32_t)v.chunks.size();
        v.chunks.push_back(i);
    }

    if (pl.videos.empty()) {
        return "no video found: load it with mtmd_helper_bitmap_init_from_file(), or tag your own frames with "
               "previc_mtmd_mark_frame()";
    }
    for (const video &v : pl.videos) {
        if (v.chunks.size() < 2) {
            return "a video has only one image chunk; PreViC compares frames and needs at least two "
                   "(Qwen-VL merges two frames into one chunk, so at least three frames)";
        }
    }
    return "";
}

// Encode all chunks of one video, select, and keep only the selected rows.
int32_t encode_and_select(mtmd_context *mctx, llama_context *lctx, const mtmd_input_chunks *chunks, int32_t i_video,
                          video &v, const previc_mtmd_params &params, previc_mtmd_report &rep, std::string &err) {
    const llama_model *model = llama_get_model(lctx);
    const size_t width = (size_t)llama_model_n_embd_inp(model);
    // DeepStack models append extra planes after the main embedding; only the main one is scored
    const int32_t n_dim = std::min(llama_model_n_embd(model), (int32_t)width);
    const int32_t F = (int32_t)v.chunks.size();
    const int32_t T = v.n_tok;

    previc_params sp = params.select;
    if (sp.n_threads <= 0) sp.n_threads = std::max(1, llama_n_threads_batch(lctx));
    const int32_t cap = previc_max_keep(F, T, &sp);
    if (cap < 0) {
        err = "invalid PreViC parameters";
        return PREVIC_MTMD_ERR_SELECT;
    }

    const double t0 = now_ms();
    std::vector<float> feats((size_t)F * T * width);
    for (int32_t f = 0; f < F; ++f) {
        const mtmd_input_chunk *chunk = mtmd_input_chunks_get(chunks, v.chunks[f]);
        mtmd::batch_ptr batch(mtmd_batch_init(mctx));
        int32_t ret = mtmd_batch_add_chunk(batch.get(), chunk);
        if (ret == 0) ret = mtmd_batch_encode(batch.get());
        const float *out = ret == 0 ? mtmd_batch_get_output_embd(batch.get(), chunk) : nullptr;
        if (!out) {
            err = format("encoding image chunk %zu failed", v.chunks[f]);
            return PREVIC_MTMD_ERR_ENCODE;
        }
        std::copy(out, out + (size_t)T * width, feats.begin() + (size_t)f * T * width);
    }
    const double t1 = now_ms();

    previc_report sel_rep;
    v.keep.resize((size_t)cap);
    v.kept_per_chunk.resize((size_t)F);
    const int32_t n_keep = previc_select(feats.data(), F, T, n_dim, (int32_t)width, &sp, v.keep.data(), cap,
                                         v.kept_per_chunk.data(), &sel_rep);
    if (n_keep < 0) {
        err = format("previc_select() failed with status %d%s", n_keep,
                     n_keep == PREVIC_ERR_NONFINITE ? " (NaN or Inf in the image embeddings)" : "");
        return PREVIC_MTMD_ERR_SELECT;
    }
    v.keep.resize((size_t)n_keep);
    v.rows.resize((size_t)n_keep * width);
    previc_gather_rows(feats.data(), (int64_t)(width * sizeof(float)), v.keep.data(), n_keep, v.rows.data());
    const double t2 = now_ms();

    rep.t_encode_ms += t1 - t0;
    rep.t_select_ms += t2 - t1;
    rep.n_video_chunks += F;
    rep.n_video_tokens += F * T;
    rep.n_video_kept += n_keep;

    if (params.on_select) {
        const previc_mtmd_selection s = {i_video,          feats.data(), F,      T,       n_dim, (int32_t)width,
                                         v.keep.data(), n_keep,       &sel_rep};
        if (params.on_select(&s, params.on_select_user_data) != 0) {
            err = "aborted by on_select";
            return PREVIC_MTMD_ERR_CALLBACK;
        }
    }
    return 0;
}

// Collects prompt entries and decodes them, n_batch at a time.
struct decoder {
    llama_context *lctx;
    llama_seq_id seq_id;
    int32_t n_batch;
    batch_ext_ptr batch;
    int32_t n_queued = 0;
    int32_t n_decoded = 0;

    decoder(llama_context *lctx, llama_seq_id seq_id, int32_t n_batch)
        : lctx(lctx), seq_id(seq_id), n_batch(n_batch), batch(llama_batch_ext_init(lctx)) {}

    int32_t flush() {
        if (n_queued == 0) return 0;
        const int32_t ret = llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret == 0) n_decoded += n_queued;
        llama_batch_ext_clear(batch.get());
        n_queued = 0;
        return ret;
    }

    int32_t push(int32_t idx, const llama_pos *pos, bool output) {
        if (idx < 0) return idx;
        if (!llama_batch_ext_set_pos(batch.get(), idx, pos)) return -1;
        if (output && !llama_batch_ext_set_output_logits(batch.get(), idx, true)) return -1;
        return ++n_queued == n_batch ? flush() : 0;
    }

    int32_t add_text(const mtmd_input_chunk *chunk, bool logits_last, llama_pos &n_past) {
        size_t n = 0;
        const llama_token *tokens = mtmd_input_chunk_get_tokens_text(chunk, &n);
        for (size_t i = 0; i < n; ++i) {
            const int32_t idx = llama_batch_ext_add_token(batch.get(), seq_id, tokens[i]);
            const int32_t ret = push(idx, &n_past, logits_last && i + 1 == n);
            if (ret != 0) return ret;
            ++n_past;
        }
        return 0;
    }

    // the kept rows [j0, j0 + n) of one image chunk
    int32_t add_kept(const mtmd_input_chunk *chunk, const video &v, int32_t i_frame, size_t j0, int32_t n, bool mrope,
                     llama_pos &n_past) {
        const mtmd_image_tokens *img = mtmd_input_chunk_get_tokens_image(chunk);
        const size_t width = (size_t)llama_model_n_embd_inp(llama_get_model(lctx));
        for (int32_t k = 0; k < n; ++k) {
            const size_t j = j0 + (size_t)k;
            llama_pos pos[4] = {n_past + k, 0, 0, 0};
            if (mrope) {
                const int32_t i = v.keep[j] - i_frame * v.n_tok;  // index inside the unpruned chunk
                const mtmd_decoder_pos p = mtmd_image_tokens_get_decoder_pos(img, n_past, (size_t)i);
                pos[0] = (llama_pos)p.t;
                pos[1] = (llama_pos)p.y;
                pos[2] = (llama_pos)p.x;
                pos[3] = (llama_pos)p.z;
            }
            const int32_t idx = llama_batch_ext_add_embd(batch.get(), seq_id, {v.rows.data() + j * width, 1, width});
            const int32_t ret = push(idx, pos, false);
            if (ret != 0) return ret;
        }
        n_past += mrope ? mtmd_input_chunk_get_n_pos(chunk) : n;
        return 0;
    }
};

// Decode the whole prompt. merge: text and kept tokens share batches. Otherwise one decode call per
// chunk, the same calls as mtmd_helper_eval_chunks() makes.
int32_t decode_prompt(mtmd_context *mctx, llama_context *lctx, const mtmd_input_chunks *chunks, const plan &pl,
                      llama_seq_id seq_id, int32_t n_batch, bool logits_last, bool merge, llama_pos n_past,
                      llama_pos *new_n_past, int32_t &n_decoded, std::string &err) {
    decoder dec(lctx, seq_id, n_batch);
    const size_t n_chunks = mtmd_input_chunks_size(chunks);
    std::vector<size_t> next_row(pl.videos.size(), 0);
    int32_t n_images = 0;
    int32_t ret = 0;
    for (size_t i = 0; i < n_chunks && ret == 0; ++i) {
        const mtmd_input_chunk *chunk = mtmd_input_chunks_get(chunks, i);
        const int32_t iv = pl.video_of[i];
        if (iv >= 0) {
            const video &v = pl.videos[iv];
            const int32_t f = pl.frame_of[i];
            const int32_t n = v.kept_per_chunk[f];
            ret = dec.add_kept(chunk, v, f, next_row[iv], n, pl.mrope, n_past);
            next_row[iv] += (size_t)n;
        } else if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            ret = dec.add_text(chunk, logits_last && i + 1 == n_chunks, n_past);
        } else {  // still image: stock path
            ret = dec.flush();
            if (ret == 0) {
                ret = mtmd_helper_eval_chunk_single(mctx, lctx, chunk, n_past, seq_id, n_batch, false, &n_past);
                ++n_images;
            }
        }
        if (ret == 0 && (!merge || i + 1 == n_chunks)) ret = dec.flush();
        if (ret != 0) err = format("decoding chunk %zu failed with status %d", i, ret);
    }
    n_decoded = dec.n_decoded + n_images;
    if (ret == 0) *new_n_past = n_past;
    return ret;
}

int32_t eval_impl(mtmd_context *mctx, llama_context *lctx, const mtmd_input_chunks *chunks, llama_pos n_past,
                  llama_seq_id seq_id, int32_t n_batch, bool logits_last, llama_pos *new_n_past,
                  const previc_mtmd_params &params, previc_mtmd_report &rep, std::string &err) {
    if (!lctx || !new_n_past || n_batch < 1) {
        err = "invalid argument";
        return PREVIC_MTMD_REFUSED;
    }
    plan pl;
    err = make_plan(mctx, llama_get_model(lctx), chunks, pl);
    if (!err.empty()) return PREVIC_MTMD_REFUSED;
    n_batch = std::min(n_batch, (int32_t)llama_n_batch(lctx));

    // encode and select everything first: until here the KV cache is untouched
    for (size_t iv = 0; iv < pl.videos.size(); ++iv) {
        const int32_t ret = encode_and_select(mctx, lctx, chunks, (int32_t)iv, pl.videos[iv], params, rep, err);
        if (ret != 0) return ret;
    }
    rep.n_videos = (int32_t)pl.videos.size();

    const size_t n_chunks = mtmd_input_chunks_size(chunks);
    int32_t n_total = rep.n_video_kept;
    for (size_t i = 0; i < n_chunks; ++i) {
        if (pl.video_of[i] < 0) n_total += (int32_t)mtmd_input_chunk_get_n_tokens(mtmd_input_chunks_get(chunks, i));
    }
    if (n_total > (int32_t)llama_n_ctx_seq(lctx)) {
        err = format("the pruned prompt has %d tokens but the context holds %u per sequence", n_total,
                     llama_n_ctx_seq(lctx));
        return PREVIC_MTMD_REFUSED;
    }

    const double t0 = now_ms();
    int32_t n_decoded = 0;
    int32_t ret = decode_prompt(mctx, lctx, chunks, pl, seq_id, n_batch, logits_last, params.merge_batches, n_past,
                                new_n_past, n_decoded, err);
    rep.merged_batches = params.merge_batches;
    if (ret == -1 && params.merge_batches && n_decoded == 0) {
        // some architectures reject batches with both tokens and embeddings, before touching the KV cache
        err.clear();
        rep.merged_batches = false;
        ret = decode_prompt(mctx, lctx, chunks, pl, seq_id, n_batch, logits_last, false, n_past, new_n_past, n_decoded, err);
    }
    if (ret != 0) return ret;
    llama_synchronize(lctx);
    rep.t_decode_ms = now_ms() - t0;
    rep.n_prompt_tokens = n_total;
    return 0;
}

}  // namespace

previc_mtmd_params previc_mtmd_default_params(void) {
    previc_mtmd_params p = {};
    p.select = previc_default_params();
    return p;
}

void previc_mtmd_mark_frame(mtmd_bitmap *bitmap, const char *video_id, int32_t i_frame) {
    const std::string id = std::string(video_id ? video_id : "video") + "+" + std::to_string(i_frame);
    mtmd_bitmap_set_id(bitmap, id.c_str());
    mtmd_bitmap_set_mergeable(bitmap, true);
    mtmd_bitmap_set_is_video(bitmap, true);
}

int32_t previc_mtmd_check(const mtmd_context *mctx, const llama_model *model, const mtmd_input_chunks *chunks,
                          char *msg, int32_t msg_len) {
    plan pl;
    const std::string err = make_plan(mctx, model, chunks, pl);
    if (msg && msg_len > 0) snprintf(msg, (size_t)msg_len, "%s", err.c_str());
    return err.empty() ? 0 : PREVIC_MTMD_REFUSED;
}

int32_t previc_mtmd_max_tokens(const mtmd_context *mctx, const llama_model *model, const mtmd_input_chunks *chunks,
                               const previc_mtmd_params *params) {
    plan pl;
    if (!params || !make_plan(mctx, model, chunks, pl).empty()) return PREVIC_MTMD_REFUSED;
    int64_t n = 0;
    for (size_t i = 0; i < pl.video_of.size(); ++i) {
        if (pl.video_of[i] < 0) n += (int64_t)mtmd_input_chunk_get_n_tokens(mtmd_input_chunks_get(chunks, i));
    }
    for (const video &v : pl.videos) {
        const int32_t k = previc_max_keep((int32_t)v.chunks.size(), v.n_tok, &params->select);
        if (k < 0) return PREVIC_MTMD_ERR_SELECT;
        n += k;
    }
    return n > INT32_MAX ? PREVIC_MTMD_REFUSED : (int32_t)n;
}

int32_t previc_mtmd_eval_chunks(mtmd_context *mctx, llama_context *lctx, const mtmd_input_chunks *chunks,
                                llama_pos n_past, llama_seq_id seq_id, int32_t n_batch, bool logits_last,
                                llama_pos *new_n_past, const previc_mtmd_params *params,
                                previc_mtmd_report *report) {
    const previc_mtmd_params p = params ? *params : previc_mtmd_default_params();
    previc_mtmd_report rep = {};
    std::string err;
    int32_t ret;
    try {
        ret = eval_impl(mctx, lctx, chunks, n_past, seq_id, n_batch, logits_last, new_n_past, p, rep, err);
    } catch (const std::exception &e) {
        err = e.what();
        ret = PREVIC_MTMD_ERR_INTERNAL;
    }
    if (ret != 0) {
        snprintf(rep.message, sizeof(rep.message), "previc: %s", err.c_str());
        if (!report) fprintf(stderr, "%s\n", rep.message);
    }
    if (report) *report = rep;
    return ret;
}
