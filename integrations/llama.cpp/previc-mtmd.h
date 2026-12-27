/*
 * PreViC for llama.cpp: prune the video tokens of an mtmd prompt before the language model sees them.
 * Copyright 2026 Seungeon Lee
 * SPDX-License-Identifier: Apache-2.0
 *
 * Out of tree: uses only the public headers llama.h, mtmd.h and mtmd-helper.h, no fork and no patch.
 * previc_mtmd_eval_chunks() takes the place of mtmd_helper_eval_chunks(). For every video in the
 * prompt it encodes all frames, runs previc_select() on the embeddings, and decodes only the kept
 * ones. Text chunks and still images go through the stock helper unchanged.
 *
 * How a video is recognised: libmtmd has no notion of a video after tokenization, only a list of
 * image chunks, so the frames are recognised by their bitmap ID "<video>+<frame index>".
 * mtmd_helper_bitmap_init_from_file() and _from_buf() already set such IDs for video files. If you
 * decode the frames yourself, call previc_mtmd_mark_frame() on each bitmap.
 */
#ifndef PREVIC_MTMD_H
#define PREVIC_MTMD_H

#include <stdbool.h>
#include <stdint.h>

#include "llama.h"
#include "mtmd.h"
#include "previc.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Return values. 0 is success. Other values are forwarded from libmtmd or llama_process(). */
#define PREVIC_MTMD_REFUSED (-100) /* prompt or model not supported; nothing was decoded */
#define PREVIC_MTMD_ERR_SELECT (-101) /* previc_select() failed; nothing was decoded */
#define PREVIC_MTMD_ERR_ENCODE (-102) /* the vision encoder failed; nothing was decoded */
#define PREVIC_MTMD_ERR_CALLBACK (-103) /* on_select returned non-zero; nothing was decoded */
#define PREVIC_MTMD_ERR_INTERNAL (-104) /* C++ exception, e.g. out of memory; the KV cache may hold part of the prompt */

/* What was selected for one video. The pointers are valid only during the callback. */
struct previc_mtmd_selection {
    int32_t i_video;           /* 0-based, in prompt order */
    const float *feats;        /* [n_frames][n_tok][row_stride] encoder output */
    int32_t n_frames;          /* image chunks of this video (Qwen-VL: one chunk = two frames) */
    int32_t n_tok;             /* tokens per chunk */
    int32_t n_dim;             /* columns used for scoring */
    int32_t row_stride;        /* columns per row (Qwen3-VL: main + DeepStack embeddings) */
    const int32_t *keep_idx;   /* ascending flat indices */
    int32_t n_keep;
    const previc_report *report;
};

/* Optional, called once per video before anything is decoded. Non-zero aborts. */
typedef int32_t (*previc_mtmd_select_callback)(const struct previc_mtmd_selection *sel, void *user_data);

struct previc_mtmd_params {
    previc_params select; /* retain_ratio etc.; n_threads <= 0 means llama_n_threads_batch() */
    /* false (default): one decode call per chunk, exactly like mtmd_helper_eval_chunks().
     * true: text and kept tokens share batches of up to n_batch. Fewer, larger decode calls, faster on a
     * GPU; answers can differ slightly because llama.cpp's results depend on the batch composition.
     * Falls back to false for architectures that reject such batches. */
    bool merge_batches;
    previc_mtmd_select_callback on_select;
    void *on_select_user_data;
};

struct previc_mtmd_report {
    int32_t n_videos;
    int32_t n_video_chunks;   /* image chunks that belong to a video */
    int32_t n_video_tokens;   /* before pruning */
    int32_t n_video_kept;     /* after pruning */
    int32_t n_prompt_tokens;  /* entries decoded = KV cells used by this prompt */
    bool merged_batches;      /* whether merge_batches took effect */
    double t_encode_ms;       /* vision encoder, video chunks only */
    double t_select_ms;       /* previc_select() and gathering the kept rows */
    double t_decode_ms;       /* everything decoded, including text (still images: encoder too) */
    char message[320];        /* reason when the return value is not 0 */
};

struct previc_mtmd_params previc_mtmd_default_params(void);

/* Tag a bitmap you decoded yourself as frame number i_frame (0, 1, 2, ...) of the video video_id.
 * Sets the bitmap ID and the flags the Qwen-VL models need to merge pairs of frames. */
void previc_mtmd_mark_frame(mtmd_bitmap *bitmap, const char *video_id, int32_t i_frame);

/* Check model and prompt without encoding anything. Returns 0 or PREVIC_MTMD_REFUSED, and the
 * reason in msg (may be NULL). previc_mtmd_eval_chunks() does the same check first. */
int32_t previc_mtmd_check(const mtmd_context *mctx, const struct llama_model *model,
                          const mtmd_input_chunks *chunks, char *msg, int32_t msg_len);

/* Upper bound on the entries previc_mtmd_eval_chunks() will decode for this prompt. Needs no
 * llama_context, so use it to choose n_ctx: the KV cache is allocated from n_ctx, and pruning
 * lowers memory only if n_ctx is lowered too. Returns < 0 if the prompt is refused. */
int32_t previc_mtmd_max_tokens(const mtmd_context *mctx, const struct llama_model *model,
                               const mtmd_input_chunks *chunks, const struct previc_mtmd_params *params);

/* Same contract as mtmd_helper_eval_chunks(), with the video tokens pruned.
 *
 * Positions. M-RoPE models: a kept token keeps the (t, y, x) it has in the unpruned prompt, and
 * n_past advances by the full extent of the chunk. Models with one position per token: the kept
 * tokens are renumbered consecutively, because llama.cpp rejects gaps.
 *
 * Refused before anything is decoded (PREVIC_MTMD_REFUSED, reason in report->message, or on stderr
 * if report is NULL): no tagged video, fewer than two image chunks in a video, audio, encoder-decoder
 * models, non-causal image decoding (Gemma 3), position layouts other than the two above, and frames
 * with different or irregular token grids. You can then call mtmd_helper_eval_chunks() instead.
 *
 * Not thread-safe, like the helper it replaces. */
int32_t previc_mtmd_eval_chunks(mtmd_context *mctx, struct llama_context *lctx,
                                const mtmd_input_chunks *chunks, llama_pos n_past,
                                llama_seq_id seq_id, int32_t n_batch, bool logits_last,
                                llama_pos *new_n_past, const struct previc_mtmd_params *params,
                                struct previc_mtmd_report *report);

#ifdef __cplusplus
}
#endif
#endif /* PREVIC_MTMD_H */
