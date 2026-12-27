// 1. Prompts PreViC cannot handle are refused before anything reaches the KV cache.
// 2. The kept tokens are decoded at the right positions: the logits must equal those of a reference
//    that copies the same rows with libmtmd's own mtmd_batch_transfer_output().
// 3. merge_batches changes the logits by about as much as another n_batch does.
// Copyright 2026 Seungeon Lee
// SPDX-License-Identifier: Apache-2.0
//
//   test-previc-mtmd model.gguf mmproj.gguf ok|TEXT
//
// The third argument is the expected outcome for a well-formed 8-frame video: "ok", or a part of the
// refusal message (e.g. "non-causal" for Gemma 3). Images and audio are synthetic.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "mtmd-helper.h"
#include "previc-mtmd.h"

namespace {

int n_fail = 0;

void quiet(ggml_log_level level, const char *text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

mtmd::bitmap image(int nx, int ny, int seed) {
    std::vector<unsigned char> px((size_t)nx * ny * 3);
    for (int y = 0; y < ny; ++y) {
        for (int x = 0; x < nx; ++x) {
            unsigned char *p = &px[((size_t)y * nx + x) * 3];
            p[0] = (unsigned char)(x + 20 * seed);
            p[1] = (unsigned char)(y * 2);
            p[2] = (unsigned char)((x / 32 + y / 32 + seed) % 2 * 255);
        }
    }
    return mtmd::bitmap((uint32_t)nx, (uint32_t)ny, px.data());
}

struct fixture {
    llama_model *model;
    llama_context *lctx;
    mtmd_context *mctx;

    // expect: "ok" or a part of the message
    void run(const char *name, std::vector<mtmd::bitmap> bitmaps, const std::string &expect,
             const previc_mtmd_params *params = nullptr, int32_t want_ret = PREVIC_MTMD_REFUSED) {
        std::string text = "Describe: ";
        std::vector<const mtmd_bitmap *> ptrs;
        for (auto &b : bitmaps) {
            text += mtmd_get_marker(mctx);
            ptrs.push_back(b.ptr.get());
        }
        text += " Answer:";
        const mtmd_input_text input = {text.c_str(), text.size(), true, true};
        mtmd::input_chunks chunks(mtmd_input_chunks_init());
        if (mtmd_tokenize(mctx, chunks.ptr.get(), &input, ptrs.data(), ptrs.size()) != 0) {
            printf("FAIL  %-28s mtmd_tokenize failed\n", name);
            ++n_fail;
            return;
        }
        llama_memory_clear(llama_get_memory(lctx), true);
        llama_pos n_past = 0;
        previc_mtmd_report rep;
        const int32_t ret = previc_mtmd_eval_chunks(mctx, lctx, chunks.ptr.get(), 0, 0, 512, true, &n_past, params, &rep);
        const llama_pos last = llama_memory_seq_pos_max(llama_get_memory(lctx), 0);
        bool pass;
        if (expect == "ok") {
            pass = ret == 0 && last >= 0 && rep.n_video_kept < rep.n_video_tokens && n_past == last + 1;
            printf("%s  %-28s ret %d, %d video(s), kept %d of %d in %d chunks, %d tokens decoded\n",
                   pass ? "ok  " : "FAIL", name, ret, rep.n_videos, rep.n_video_kept, rep.n_video_tokens,
                   rep.n_video_chunks, rep.n_prompt_tokens);
            if (ret != 0) printf("      %s\n", rep.message);
        } else {
            pass = ret == want_ret && last == -1 && n_past == 0 && strstr(rep.message, expect.c_str());
            printf("%s  %-28s ret %d, KV cache %s: %s\n", pass ? "ok  " : "FAIL", name, ret,
                   last == -1 ? "empty" : "NOT EMPTY", rep.message);
        }
        n_fail += !pass;
    }

    void run_positions(const char *name, std::vector<mtmd::bitmap> bitmaps, double ratio);
    void run_merged(const char *name, std::vector<mtmd::bitmap> bitmaps, double ratio);
};

std::vector<mtmd::bitmap> frames(int n, int nx, int ny) {
    std::vector<mtmd::bitmap> v;
    for (int i = 0; i < n; ++i) {
        v.push_back(image(nx, ny, i));
        previc_mtmd_mark_frame(v.back().ptr.get(), "test", i);
    }
    return v;
}

struct kept {
    std::vector<int32_t> idx;
    int32_t n_tok = 0;
};

void fixture::run_positions(const char *name, std::vector<mtmd::bitmap> bitmaps, double ratio) {
    std::string text = "Describe: ";
    std::vector<const mtmd_bitmap *> ptrs;
    for (auto &b : bitmaps) {
        text += mtmd_get_marker(mctx);
        ptrs.push_back(b.ptr.get());
    }
    text += " Answer:";
    const mtmd_input_text input = {text.c_str(), text.size(), true, true};
    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    llama_memory_t mem = llama_get_memory(lctx);
    const size_t n_vocab = (size_t)llama_vocab_n_tokens(llama_model_get_vocab(model));
    bool pass = mtmd_tokenize(mctx, chunks.ptr.get(), &input, ptrs.data(), ptrs.size()) == 0;

    kept k;
    previc_mtmd_params p = previc_mtmd_default_params();
    p.select.retain_ratio = ratio;
    p.on_select = [](const previc_mtmd_selection *s, void *user) -> int32_t {
        kept &out = *static_cast<kept *>(user);
        out.idx.assign(s->keep_idx, s->keep_idx + s->n_keep);
        out.n_tok = s->n_tok;
        return 0;
    };
    p.on_select_user_data = &k;
    llama_memory_clear(mem, true);
    llama_pos n_past = 0;
    pass = pass && previc_mtmd_eval_chunks(mctx, lctx, chunks.ptr.get(), 0, 0, 512, true, &n_past, &p, nullptr) == 0;
    std::vector<float> got;
    if (pass) got.assign(llama_get_logits_ith(lctx, -1), llama_get_logits_ith(lctx, -1) + n_vocab);

    llama_memory_clear(mem, true);
    llama_pos n_ref = 0;
    size_t j = 0;
    int32_t f = 0;
    for (size_t i = 0; pass && i < chunks.size(); ++i) {
        const mtmd_input_chunk *chunk = chunks[i];
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            pass = mtmd_helper_eval_chunk_single(mctx, lctx, chunk, n_ref, 0, 512, i + 1 == chunks.size(), &n_ref) == 0;
            continue;
        }
        mtmd::batch_ptr enc(mtmd_batch_init(mctx));
        pass = mtmd_batch_add_chunk(enc.get(), chunk) == 0 && mtmd_batch_encode(enc.get()) == 0;
        std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(lctx),
                                                                                llama_batch_ext_free);
        llama_pos n = 0;
        for (; pass && j < k.idx.size() && k.idx[j] / k.n_tok == f; ++j, ++n) {
            const int32_t at = mtmd_batch_transfer_output(enc.get(), chunk, batch.get(), 0, n_ref, k.idx[j] % k.n_tok, 1);
            pass = at >= 0;
            const llama_pos next = n_ref + n;
            if (pass && !mtmd_decode_use_mrope(mctx)) llama_batch_ext_set_pos(batch.get(), at, &next);
        }
        pass = pass && llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
        n_ref += mtmd_decode_use_mrope(mctx) ? mtmd_input_chunk_get_n_pos(chunk) : n;
        ++f;
    }
    double diff = -1;
    if (pass) {
        const float *ref = llama_get_logits_ith(lctx, -1);
        diff = 0;
        for (size_t i = 0; i < n_vocab; ++i) diff = std::max(diff, (double)std::fabs(ref[i] - got[i]));
        pass = diff == 0 && n_ref == n_past && j == k.idx.size();
    }
    printf("%s  %-28s r=%g, %zu tokens kept, next position %d (reference %d), largest logit difference %g\n",
           pass ? "ok  " : "FAIL", name, ratio, k.idx.size(), n_past, n_ref, diff);
    n_fail += !pass;
}

double max_diff(const std::vector<float> &a, const std::vector<float> &b) {
    double d = 0;
    for (size_t i = 0; i < a.size(); ++i) d = std::max(d, (double)std::fabs(a[i] - b[i]));
    return d;
}

void fixture::run_merged(const char *name, std::vector<mtmd::bitmap> bitmaps, double ratio) {
    std::string text = "Describe: ";
    std::vector<const mtmd_bitmap *> ptrs;
    for (auto &b : bitmaps) {
        text += mtmd_get_marker(mctx);
        ptrs.push_back(b.ptr.get());
    }
    text += " Answer:";
    const mtmd_input_text input = {text.c_str(), text.size(), true, true};
    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    bool pass = mtmd_tokenize(mctx, chunks.ptr.get(), &input, ptrs.data(), ptrs.size()) == 0;
    const size_t n_vocab = (size_t)llama_vocab_n_tokens(llama_model_get_vocab(model));

    std::vector<float> logits[3];  // one call per chunk; the same in batches of 32; merged
    llama_pos n_past[3] = {0, 0, 0};
    for (int k = 0; pass && k < 3; ++k) {
        previc_mtmd_params p = previc_mtmd_default_params();
        p.select.retain_ratio = ratio;
        p.merge_batches = k == 2;
        previc_mtmd_report rep;
        llama_memory_clear(llama_get_memory(lctx), true);
        pass = previc_mtmd_eval_chunks(mctx, lctx, chunks.ptr.get(), 0, 0, k == 1 ? 32 : 512, true, &n_past[k], &p,
                                       &rep) == 0;
        if (pass) logits[k].assign(llama_get_logits_ith(lctx, -1), llama_get_logits_ith(lctx, -1) + n_vocab);
        if (k == 2 && pass && !rep.merged_batches) printf("      (this model does not accept merged batches)\n");
    }
    if (pass) {
        const auto top = [&](int k) { return std::max_element(logits[k].begin(), logits[k].end()) - logits[k].begin(); };
        pass = n_past[0] == n_past[1] && n_past[0] == n_past[2] && top(0) == top(2);
        const auto mm = std::minmax_element(logits[0].begin(), logits[0].end());
        printf("%s  %-28s r=%g, largest logit difference: merged %.3g, n_batch 32 %.3g (logits span %.3g)\n",
               pass ? "ok  " : "FAIL", name, ratio, max_diff(logits[0], logits[2]), max_diff(logits[0], logits[1]),
               (double)(*mm.second - *mm.first));
    } else {
        printf("FAIL  %-28s evaluation failed\n", name);
    }
    n_fail += !pass;
}

}  // namespace

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: %s model.gguf mmproj.gguf ok|TEXT\n", argv[0]);
        return 1;
    }
    const std::string expect = argv[3];
    llama_log_set(quiet, nullptr);
    mtmd_helper_log_set(quiet, nullptr);
    ggml_backend_load_all();

    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], llama_model_default_params()), llama_model_free);
    if (!model) return 1;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096;
    std::unique_ptr<llama_context, decltype(&llama_free)> lctx(llama_init_from_model(model.get(), cp), llama_free);
    mtmd_context_params vp = mtmd_context_params_default();
    vp.print_timings = false;
    mtmd::context_ptr mctx(mtmd_init_from_file(argv[2], model.get(), vp));
    if (!lctx || !mctx) return 1;
    fixture fx = {model.get(), lctx.get(), mctx.get()};

    fx.run("text only", {}, "no video found");
    if (mtmd_support_vision(mctx.get())) {
        const bool ok = expect == "ok";
        fx.run("8 frames", frames(8, 320, 240), expect);
        {
            std::vector<mtmd::bitmap> v;
            v.push_back(image(320, 240, 0));
            v.push_back(image(320, 240, 1));
            fx.run("2 images without frame IDs", std::move(v), "no video found");
        }
        fx.run("1 frame", frames(1, 320, 240), ok ? "only one image chunk" : expect);
        if (ok) {
            if (mtmd_decode_use_mrope(mctx.get())) {  // other models keep one token count
                std::vector<mtmd::bitmap> v = frames(4, 320, 240);
                std::vector<mtmd::bitmap> w = frames(8, 640, 480);
                for (int i = 4; i < 8; ++i) v.push_back(std::move(w[i]));
                fx.run("frame size changes", std::move(v), "different token grids");
            }
            {
                std::vector<mtmd::bitmap> v = frames(4, 320, 240);
                for (auto &b : v) {
                    previc_mtmd_mark_frame(b.ptr.get(), "test", 0);
                    mtmd_bitmap_set_mergeable(b.ptr.get(), false);
                }
                fx.run("same frame ID twice", std::move(v), "split into several");
            }
            fx.run_positions("positions", frames(8, 420, 300), 0.3);
            fx.run_positions("positions", frames(8, 420, 300), 1.0);
            previc_mtmd_params p = previc_mtmd_default_params();
            p.merge_batches = true;
            for (const bool merge : {false, true}) {
                previc_mtmd_params p = previc_mtmd_default_params();
                p.merge_batches = merge;
                std::vector<mtmd::bitmap> v;
                v.push_back(image(320, 240, 5));  // still image, decoded unpruned
                std::vector<mtmd::bitmap> w = frames(6, 320, 240), x = frames(6, 420, 300);
                for (auto &b : w) v.push_back(std::move(b));
                for (size_t i = 0; i < x.size(); ++i) {
                    previc_mtmd_mark_frame(x[i].ptr.get(), "second", (int32_t)i);
                    v.push_back(std::move(x[i]));
                }
                fx.run(merge ? "image + 2 videos, merged" : "image + 2 videos", std::move(v), "ok", &p);
            }
            fx.run_merged("merged batches", frames(8, 420, 300), 0.3);
            fx.run_merged("merged batches", frames(8, 420, 300), 1.0);
            fx.run("8 frames, merged batches", frames(8, 320, 240), "ok", &p);
            p = previc_mtmd_default_params();
            p.on_select = [](const previc_mtmd_selection *, void *) -> int32_t { return 1; };
            fx.run("callback aborts", frames(8, 320, 240), "aborted", &p, PREVIC_MTMD_ERR_CALLBACK);
            p = previc_mtmd_default_params();
            p.select.retain_ratio = -1;
            fx.run("bad ratio", frames(8, 320, 240), "invalid PreViC parameters", &p, PREVIC_MTMD_ERR_SELECT);

            cp.n_ctx = 32;
            std::unique_ptr<llama_context, decltype(&llama_free)> small(llama_init_from_model(model.get(), cp), llama_free);
            fixture fs = {model.get(), small.get(), mctx.get()};
            if (llama_n_ctx_seq(small.get()) < 300) {
                fs.run("context too small", frames(16, 420, 300), "the context holds");
            }
        }
    }
    if (mtmd_support_audio(mctx.get())) {
        const int rate = mtmd_get_audio_sample_rate(mctx.get());
        std::vector<float> pcm((size_t)rate * 2);
        for (size_t i = 0; i < pcm.size(); ++i) pcm[i] = 0.2f * std::sin(2 * 3.14159f * 440 * (float)i / (float)rate);
        std::vector<mtmd::bitmap> v;
        v.emplace_back(mtmd_bitmap_init_from_audio(pcm.size(), pcm.data()));
        fx.run("audio", std::move(v), "audio");
    }
    printf("%s\n", n_fail ? "FAILED" : "all passed");
    return n_fail ? 1 : 0;
}
