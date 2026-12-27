// Ask a question about a video, unpruned and with PreViC, and compare tokens, time and KV cache.
// Copyright 2026 Seungeon Lee
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "mtmd-helper.h"
#include "previc-mtmd.h"

namespace {

struct args {
    std::string model, mmproj, video, prompt = "Describe what happens in this video.", system, dump;
    std::vector<std::string> images;
    std::vector<double> ratios = {0.5, 0.3};
    bool stock = true, verbose = false, mmproj_gpu = true, exact = false, merge = false;
    float fps = 1.0f;
    int n_predict = 48, n_ctx = 0, n_batch = 2048, n_ubatch = 512, n_threads = 0, n_gpu_layers = -1, repeat = 3;
};

void usage(const char *argv0) {
    printf(
        "usage: %s -m model.gguf --mmproj mmproj.gguf (--video FILE | --image F1 --image F2 ...) [options]\n\n"
        "  -m FILE               language model (GGUF)\n"
        "  --mmproj FILE         multimodal projector (GGUF)\n"
        "  --video FILE          video file; needs ffmpeg and ffprobe in PATH\n"
        "  --image FILE          one video frame; repeat in temporal order\n"
        "  --fps F               --video: frames sampled per second (Qwen3-VL ignores it and uses 2)\n"
        "                        --image: frame rate of the images, used for the timestamps (default 1)\n"
        "  -p TEXT               question\n"
        "  -sys TEXT             system prompt (default: none)\n"
        "  -r LIST               retain ratios, e.g. 0.5,0.3,0.1 (default 0.5,0.3)\n"
        "  --exact               keep exactly round(ratio * tokens) instead of the paper's budget\n"
        "  --merge-batches       decode text and kept tokens in shared batches (faster on a GPU)\n"
        "  --no-stock            skip the run with the unmodified mtmd_helper_eval_chunks()\n"
        "  -n N                  tokens to generate, greedy (default 48)\n"
        "  --repeat N            timed runs per setting after one warm-up run, median reported (default 3)\n"
        "  -c N                  context size (default 0: just enough for each setting)\n"
        "  -b N, -ub N           logical / physical batch size (default 2048 / 512)\n"
        "  -t N                  threads (default: ggml's default)\n"
        "  -ngl N                layers on the GPU (default: all if a GPU backend is built)\n"
        "  --no-mmproj-offload   run the vision encoder on the CPU\n"
        "  --dump DIR            write embeddings and kept indices, for check_selection.py\n"
        "  -v                    llama.cpp log output\n",
        argv0);
}

bool parse(int argc, char **argv, args &a) {
    for (int i = 1; i < argc; ++i) {
        const std::string o = argv[i];
        auto next = [&]() -> const char * {
            if (i + 1 >= argc) {
                fprintf(stderr, "error: %s needs a value\n", o.c_str());
                exit(1);
            }
            return argv[++i];
        };
        if (o == "-m") a.model = next();
        else if (o == "--mmproj") a.mmproj = next();
        else if (o == "--video") a.video = next();
        else if (o == "--image") a.images.push_back(next());
        else if (o == "--fps") a.fps = (float)atof(next());
        else if (o == "-p") a.prompt = next();
        else if (o == "-sys") a.system = next();
        else if (o == "--exact") a.exact = true;
        else if (o == "--merge-batches") a.merge = true;
        else if (o == "--no-stock") a.stock = false;
        else if (o == "-n") a.n_predict = atoi(next());
        else if (o == "--repeat") a.repeat = atoi(next());
        else if (o == "-c") a.n_ctx = atoi(next());
        else if (o == "-b") a.n_batch = atoi(next());
        else if (o == "-ub") a.n_ubatch = atoi(next());
        else if (o == "-t") a.n_threads = atoi(next());
        else if (o == "-ngl") a.n_gpu_layers = atoi(next());
        else if (o == "--no-mmproj-offload") a.mmproj_gpu = false;
        else if (o == "--dump") a.dump = next();
        else if (o == "-v") a.verbose = true;
        else if (o == "-r") {
            a.ratios.clear();
            for (const char *s = next(); *s;) {
                char *end = nullptr;
                const double r = strtod(s, &end);
                if (end == s || !(r > 0.0 && r <= 1.0)) {
                    fprintf(stderr, "error: ratios must be in (0, 1]\n");
                    return false;
                }
                a.ratios.push_back(r);
                s = *end == ',' ? end + 1 : end;
            }
        } else {
            fprintf(stderr, "error: unknown option %s\n", o.c_str());
            return false;
        }
    }
    if (a.model.empty() || a.mmproj.empty() || a.video.empty() == a.images.empty()) {
        fprintf(stderr, "error: -m, --mmproj and exactly one of --video / --image are required\n");
        return false;
    }
    if (a.n_predict < 1 || a.repeat < 1 || a.fps <= 0) {
        fprintf(stderr, "error: -n, --repeat and --fps must be positive\n");
        return false;
    }
    return true;
}

void log_quiet(ggml_log_level level, const char *text, void *) {
    if (level == GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// Frames given as images: feed them to mtmd_tokenize() the way mtmd-helper feeds a video file, with
// the timestamps the model was trained on.
struct frame_list {
    std::vector<mtmd::bitmap_ptr> frames;
    mtmd_video_template tmpl = MTMD_VIDEO_TEMPLATE_DEFAULT;
    double fps = 1.0;
    size_t i_next = 0;
    bool text_done = false;

    static int next(size_t, void *user, mtmd_bitmap **bmp, char **text) {
        frame_list &fl = *static_cast<frame_list *>(user);
        if (fl.i_next >= fl.frames.size()) return -1;
        const bool stamps = fl.tmpl != MTMD_VIDEO_TEMPLATE_DEFAULT;
        if (stamps && fl.i_next % 2 == 0 && !fl.text_done) {
            const size_t last = std::min(fl.i_next + 1, fl.frames.size() - 1);
            char buf[64];
            snprintf(buf, sizeof(buf), "<%.1f seconds>", 0.5 * (double)(fl.i_next + last) / fl.fps);
            *text = strdup(buf);
            fl.text_done = true;
            return 0;
        }
        fl.text_done = false;
        *bmp = fl.frames[fl.i_next++].release();  // mtmd frees it
        return 0;
    }
};

struct dump_ctx {
    std::string dir;
    double ratio = 0;
    bool exact = false;
};

int32_t dump_selection(const previc_mtmd_selection *s, void *user) {
    const dump_ctx &d = *static_cast<const dump_ctx *>(user);
    char name[64];
    snprintf(name, sizeof(name), "/video%d_r%.3f", s->i_video, d.ratio);
    const std::string base = d.dir + name;
    FILE *f = fopen((base + ".feats.f32").c_str(), "wb");
    FILE *k = fopen((base + ".keep.i32").c_str(), "wb");
    FILE *j = fopen((base + ".json").c_str(), "w");
    const size_t n = (size_t)s->n_frames * s->n_tok * s->row_stride;
    bool ok = f && k && j;
    if (ok) {
        ok = fwrite(s->feats, sizeof(float), n, f) == n;
        ok = fwrite(s->keep_idx, sizeof(int32_t), (size_t)s->n_keep, k) == (size_t)s->n_keep && ok;
        fprintf(j, "{\"n_frames\": %d, \"n_tok\": %d, \"n_dim\": %d, \"row_stride\": %d, \"n_keep\": %d, "
                   "\"retain_ratio\": %.17g, \"budget_mode\": \"%s\"}\n",
                s->n_frames, s->n_tok, s->n_dim, s->row_stride, s->n_keep, d.ratio, d.exact ? "exact" : "paper");
    }
    if (f) fclose(f);
    if (k) fclose(k);
    if (j) fclose(j);
    if (!ok) fprintf(stderr, "error: cannot write %s.*\n", base.c_str());
    return ok ? 0 : 1;
}

struct run_result {
    int video_tokens = 0, prompt_tokens = 0;
    double ttft = 0, encode = 0, select = 0, prefill = 0, gen_tps = 0;
    size_t kv_bytes = 0;
    std::vector<llama_token> tokens;
};

std::string to_text(const llama_vocab *vocab, const std::vector<llama_token> &tokens) {
    std::string s;
    for (llama_token t : tokens) {
        char buf[256];
        const int n = llama_token_to_piece(vocab, t, buf, sizeof(buf), 0, false);
        if (n > 0) s.append(buf, (size_t)n);
    }
    return s;
}

}  // namespace

int main(int argc, char **argv) {
    args a;
    if (argc < 2) {
        usage(argv[0]);
        return 1;
    }
    if (!parse(argc, argv, a)) return 1;

    if (!a.verbose) {
        llama_log_set(log_quiet, nullptr);
        mtmd_helper_log_set(log_quiet, nullptr);
    }
    ggml_backend_load_all();
    llama_backend_init();

    // --- models
    llama_model_params mp = llama_model_default_params();
    if (a.n_gpu_layers >= 0) mp.n_gpu_layers = a.n_gpu_layers;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(a.model.c_str(), mp),
                                                                    llama_model_free);
    if (!model) {
        fprintf(stderr, "error: cannot load %s\n", a.model.c_str());
        return 1;
    }
    const llama_vocab *vocab = llama_model_get_vocab(model.get());

    llama_context_params cp = llama_context_default_params();
    if (a.n_threads > 0) cp.n_threads = cp.n_threads_batch = a.n_threads;
    cp.n_batch = (uint32_t)a.n_batch;
    cp.n_ubatch = (uint32_t)a.n_ubatch;

    mtmd_context_params vp = mtmd_context_params_default();
    vp.use_gpu = a.mmproj_gpu && a.n_gpu_layers != 0;
    vp.print_timings = false;
    vp.n_threads = cp.n_threads_batch;
    mtmd::context_ptr mctx(mtmd_init_from_file(a.mmproj.c_str(), model.get(), vp));
    if (!mctx || !mtmd_support_vision(mctx.get())) {
        fprintf(stderr, "error: cannot load a vision projector from %s\n", a.mmproj.c_str());
        return 1;
    }

    // --- video. The bitmap is lazy: its frames are read inside mtmd_tokenize().
    mtmd::bitmap_ptr video;
    mtmd_helper::video_ptr video_ctx;
    frame_list frames;
    mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
    opt.video_params.fps_target = a.fps;
    if (!a.video.empty()) {
        const mtmd_helper_bitmap_wrapper w =
            mtmd_helper_bitmap_init_from_file(mctx.get(), a.video.c_str(), false, opt);
        video.reset(w.bitmap);
        video_ctx.reset(w.video_ctx);
        if (!video || !video_ctx) {
            fprintf(stderr, "error: cannot read %s as a video (are ffmpeg and ffprobe in PATH?)\n", a.video.c_str());
            return 1;
        }
    } else {
        for (size_t i = 0; i < a.images.size(); ++i) {
            const mtmd_helper_bitmap_wrapper w =
                mtmd_helper_bitmap_init_from_file(mctx.get(), a.images[i].c_str(), false, opt);
            if (!w.bitmap || w.video_ctx || mtmd_bitmap_is_audio(w.bitmap)) {
                fprintf(stderr, "error: cannot read %s as an image\n", a.images[i].c_str());
                return 1;
            }
            previc_mtmd_mark_frame(w.bitmap, "frames", (int32_t)i);
            frames.frames.emplace_back(w.bitmap);
        }
        const mtmd_bitmap *f0 = frames.frames[0].get();
        frames.fps = a.fps;
        frames.tmpl = mtmd_get_video_config(mctx.get(), (int32_t)mtmd_bitmap_get_nx(f0), (int32_t)mtmd_bitmap_get_ny(f0),
                                            (int32_t)frames.frames.size(), a.fps).tmpl;
        if (frames.tmpl != MTMD_VIDEO_TEMPLATE_DEFAULT && frames.tmpl != MTMD_VIDEO_TEMPLATE_QWEN3VL &&
            frames.tmpl != MTMD_VIDEO_TEMPLATE_LFM3) {
            fprintf(stderr, "error: this model needs a video layout that --image does not provide; use --video\n");
            return 1;
        }
        video.reset(mtmd_bitmap_init_lazy(mctx.get(), "frames", &frames, frame_list::next));
        mtmd_bitmap_set_is_video(video.get(), true);
    }

    // --- prompt
    const char *tmpl = llama_model_chat_template(model.get(), nullptr);
    const std::string user = std::string(mtmd_get_marker(mctx.get())) + a.prompt;
    std::vector<llama_chat_message> msgs;
    if (!a.system.empty()) msgs.push_back({"system", a.system.c_str()});
    msgs.push_back({"user", user.c_str()});
    std::vector<char> buf(user.size() + a.system.size() + 1024);
    const int n_chars =
        tmpl ? llama_chat_apply_template(tmpl, msgs.data(), msgs.size(), true, buf.data(), (int32_t)buf.size()) : -1;
    if (n_chars < 0 || n_chars > (int)buf.size()) {
        fprintf(stderr, "error: llama_chat_apply_template() does not know this model's chat template\n");
        return 1;
    }
    const std::string text(buf.data(), (size_t)n_chars);
    const mtmd_input_text input = {text.c_str(), text.size(), true, true};
    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    const mtmd_bitmap *bitmaps[] = {video.get()};
    double t = now_ms();
    if (mtmd_tokenize(mctx.get(), chunks.ptr.get(), &input, bitmaps, 1) != 0) {
        fprintf(stderr, "error: mtmd_tokenize() failed\n");
        return 1;
    }
    const double t_tokenize = now_ms() - t;

    char why[320];
    const bool supported = previc_mtmd_check(mctx.get(), model.get(), chunks.ptr.get(), why, sizeof(why)) == 0;
    if (!supported) {
        fprintf(stderr, "PreViC refuses this prompt: %s\n", why);
        return 2;
    }

    char desc[128];
    llama_model_desc(model.get(), desc, sizeof(desc));
    printf("model   : %s\n", desc);
    printf("devices :");
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        printf("%s %s", i ? "," : "", ggml_backend_dev_description(ggml_backend_dev_get(i)));
    }
    printf("\nthreads : %d, n_batch %d, n_ubatch %d\n", cp.n_threads_batch, a.n_batch, a.n_ubatch);
    printf("decoding and preprocessing the frames: %.0f ms (not in TTFT)\n\n", t_tokenize);

    // --- runs: -1 is the stock helper
    std::vector<double> settings;
    if (a.stock) settings.push_back(-1);
    settings.insert(settings.end(), a.ratios.begin(), a.ratios.end());
    std::vector<run_result> results;

    printf("%-14s %8s %8s %7s %10s %10s %10s %11s %9s %8s\n", "setting", "video", "prompt", "n_ctx", "encode ms",
           "select ms", "prefill ms", "TTFT ms", "KV MiB", "tok/s");
    for (const double ratio : settings) {
        const bool stock = ratio < 0;
        previc_mtmd_params pp = previc_mtmd_default_params();
        pp.select.retain_ratio = stock ? 1.0 : ratio;
        pp.select.budget_mode = a.exact ? PREVIC_BUDGET_EXACT : PREVIC_BUDGET_PAPER;
        pp.merge_batches = a.merge;
        dump_ctx dump = {a.dump, ratio, a.exact};

        const int32_t n_max = previc_mtmd_max_tokens(mctx.get(), model.get(), chunks.ptr.get(), &pp);
        cp.n_ctx = a.n_ctx > 0 ? (uint32_t)a.n_ctx : (uint32_t)(n_max + a.n_predict);
        std::unique_ptr<llama_context, decltype(&llama_free)> lctx(llama_init_from_model(model.get(), cp), llama_free);
        if (!lctx) {
            fprintf(stderr, "error: cannot create a context of %u tokens\n", cp.n_ctx);
            return 1;
        }
        std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> greedy(llama_sampler_init_greedy(),
                                                                            llama_sampler_free);

        run_result res;
        std::vector<double> ttft, enc, sel, pre, tps;
        for (int rep = 0; rep <= a.repeat; ++rep) {  // run 0 warms up and is not timed
            llama_memory_clear(llama_get_memory(lctx.get()), true);
            llama_pos n_past = 0;
            previc_mtmd_report report = {};
            pp.on_select = (rep == 0 && !stock && !a.dump.empty()) ? dump_selection : nullptr;
            pp.on_select_user_data = &dump;

            const double t0 = now_ms();
            const int32_t ret =
                stock ? mtmd_helper_eval_chunks(mctx.get(), lctx.get(), chunks.ptr.get(), 0, 0, a.n_batch, true, &n_past)
                      : previc_mtmd_eval_chunks(mctx.get(), lctx.get(), chunks.ptr.get(), 0, 0, a.n_batch, true, &n_past,
                                                &pp, &report);
            if (ret != 0) {
                fprintf(stderr, "error: evaluating the prompt failed (%d) %s\n", ret, report.message);
                return 1;
            }
            std::vector<llama_token> out = {llama_sampler_sample(greedy.get(), lctx.get(), -1)};
            const double t1 = now_ms();
            if (rep == 0) res.kv_bytes = llama_state_seq_get_size(lctx.get(), 0);

            const double t2 = now_ms();
            std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(lctx.get()),
                                                                                    llama_batch_ext_free);
            while ((int)out.size() < a.n_predict && !llama_vocab_is_eog(vocab, out.back())) {
                llama_batch_ext_clear(batch.get());
                const int32_t idx = llama_batch_ext_add_token(batch.get(), 0, out.back());
                llama_batch_ext_set_pos(batch.get(), idx, &n_past);
                llama_batch_ext_set_output_logits(batch.get(), idx, true);
                if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                    fprintf(stderr, "error: decoding failed\n");
                    return 1;
                }
                ++n_past;
                out.push_back(llama_sampler_sample(greedy.get(), lctx.get(), -1));
            }
            const double t3 = now_ms();

            if (rep == 0) {
                if (!stock && a.merge && !report.merged_batches) {
                    printf("note: this model does not accept batches with text and embeddings; --merge-batches is off\n");
                }
                res.tokens = out;
                res.prompt_tokens = stock ? (int)mtmd_helper_get_n_tokens(chunks.ptr.get()) : report.n_prompt_tokens;
                res.video_tokens = report.n_video_kept;
                continue;
            }
            if (out != res.tokens) printf("note: run %d gave a different answer than run 0\n", rep);
            ttft.push_back(t1 - t0);
            enc.push_back(report.t_encode_ms);
            sel.push_back(report.t_select_ms);
            pre.push_back(report.t_decode_ms);
            if (out.size() > 1) tps.push_back(1000.0 * (double)(out.size() - 1) / (t3 - t2));
        }
        if (stock) {
            for (size_t i = 0; i < chunks.size(); ++i) {
                if (mtmd_input_chunk_get_type(chunks[i]) == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
                    res.video_tokens += (int)mtmd_input_chunk_get_n_tokens(chunks[i]);
                }
            }
        }
        char name[32];
        snprintf(name, sizeof(name), stock ? "stock helper" : "PreViC r=%g", ratio);
        printf("%-14s %8d %8d %7u ", name, res.video_tokens, res.prompt_tokens, llama_n_ctx(lctx.get()));
        if (stock) printf("%10s %10s %10s", "-", "-", "-");
        else printf("%10.1f %10.1f %10.1f", median(enc), median(sel), median(pre));
        printf(" %11.1f %9.1f %8.1f\n", median(ttft), (double)res.kv_bytes / 1048576.0, tps.empty() ? 0.0 : median(tps));
        fflush(stdout);
        results.push_back(std::move(res));
    }

    printf("\n(encode, select, prefill, TTFT, tok/s: median of %d runs after one warm-up. TTFT = encode + select +\n"
           " prefill + first token. KV MiB = llama_state_seq_get_size() after the prompt.)\n\n", a.repeat);
    for (size_t i = 0; i < settings.size(); ++i) {
        if (settings[i] < 0) printf("[stock helper] ");
        else printf("[PreViC r=%g] ", settings[i]);
        printf("%s\n", to_text(vocab, results[i].tokens).c_str());
    }
    if (a.stock) {
        for (size_t i = 1; i < settings.size(); ++i) {
            if (settings[i] == 1.0) {
                printf("\nr=1 and the stock helper: %s token ids (%zu)\n",
                       results[i].tokens == results[0].tokens ? "identical" : "DIFFERENT", results[0].tokens.size());
            }
        }
    }
    llama_backend_free();
    return 0;
}
