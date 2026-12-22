// recurrent state cases

#include "test-case.h"

#include "test-log.h"
#include "test-util.h"

#include "common.h"

#include "../../src/llama-ext.h" // llama_arch_from_string

#include <algorithm>
#include <cmath>
#include <numeric>
#include <string>
#include <vector>

// roll back multiple sequences, then replay them in a single batch whose per-seq token count exceeds n_ubatch: each
// seq's replay spans several ubatches while its rollback restore is still pending. Compared against a reference context
// that never advanced past the rollback point and decodes the identical replay batch. Only the first replayed token of
// each seq is compared.
struct case_multi_seq_split_replay : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "replay"; }

    const char * description() const override {
        return "replay rolled-back sequences in a batch wider than n_ubatch, against a reference context";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr uint32_t  n_seqs     = 2;
        constexpr uint32_t  n_ubatch   = 16;
        constexpr uint32_t  n_prompt   = 20;
        constexpr uint32_t  n_rollback = 3;
        constexpr uint32_t  n_replay   = 40; // > n_ubatch so each seq spans multiple ubatches
        constexpr llama_pos p0         = n_prompt - n_rollback;

        // both contexts have the same layout, only what they decode differs
        const auto make_ctx_multi = [&]() {
            ctx_opts opts;
            opts.n_ctx      = 512;
            opts.n_batch    = 256;
            opts.n_ubatch   = n_ubatch;
            opts.n_seq_max  = n_seqs;
            opts.n_rs_seq   = 8;
            opts.kv_unified = 0;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx_roll = make_ctx_multi();
        llama_context_ptr ctx_ref  = make_ctx_multi();
        if (!ctx_roll || !ctx_ref) {
            return case_result::fail();
        }

        if (llama_n_rs_seq(ctx_roll.get()) < n_rollback) {
            return case_result::skip("n_rs_seq is too small");
        }

        const auto tok = [&](uint32_t seq, llama_pos pos) {
            return gen_token(n_vocab, (llama_seq_id) seq, pos);
        };

        bool ok = true;

        // keep the anchor at p0 - 1 when rolling back the tail
        for (uint32_t s = 0; s < n_seqs && ok; ++s) {
            ok = ok && decode_gen(ctx_roll.get(), n_vocab, (llama_seq_id) s, 0, (llama_pos) p0 - 1);
            ok = ok && decode_gen(ctx_ref.get(),  n_vocab, (llama_seq_id) s, 0, (llama_pos) p0 - 1);

            ok = ok && decode_gen(ctx_roll.get(), n_vocab, (llama_seq_id) s, (llama_pos) p0 - 1, (llama_pos) n_prompt);
            ok = ok && decode_gen(ctx_ref.get(),  n_vocab, (llama_seq_id) s, (llama_pos) p0 - 1, (llama_pos) p0);

            ok = ok && llama_memory_seq_rm(llama_get_memory(ctx_roll.get()), (llama_seq_id) s, p0, -1);

            // a second partial removal while one is pending must be refused
            ok = ok && !llama_memory_seq_rm(llama_get_memory(ctx_roll.get()), (llama_seq_id) s, p0 - 1, -1);
        }
        CTX_REQUIRE(ok, "the multi-seq prefill / rollback failed");

        // all seqs replay in a single batch
        const auto decode_replay = [&](llama_context * ctx) {
            common_batch batch(ctx);
            for (uint32_t s = 0; s < n_seqs; ++s) {
                for (uint32_t i = 0; i < n_replay; ++i) {
                    const llama_pos pos = p0 + (llama_pos) i;
                    batch.add(tok(s, pos), pos, (llama_seq_id) s, true);
                }
            }
            return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
        };

        ok = decode_replay(ctx_roll.get()) && decode_replay(ctx_ref.get());
        CTX_REQUIRE(ok, "the multi-seq replay decode failed");

        // the first replayed token of each seq reads the state right after the rollback, so its
        //   logits should match; the later tokens are not compared because small state
        //   differences at the start grow with each replayed token
        // random dummy models can still drift up to ~1.7e-5, so the bound is 1e-4
        constexpr float nmse_eps = 1e-4f;

        logits_diff diff;
        for (uint32_t s = 0; s < n_seqs; ++s) {
            const uint32_t i = s*n_replay; // first replayed token of this seq

            const float * l_roll = llama_get_logits_ith(ctx_roll.get(), i);
            const float * l_ref  = llama_get_logits_ith(ctx_ref.get(),  i);
            if (l_roll == nullptr || l_ref == nullptr) {
                TLOG_ERR("%s: missing multi-seq logits at index %u\n", __func__, i);
                return case_result::fail();
            }

            diff.add(l_roll, l_ref, n_vocab);
        }

        CTX_REQUIRE(diff.nmse() <= nmse_eps,
                "multi-seq split replay logits mismatch (max diff " + std::to_string(diff.diff_max) +
                ", nmse " + std::to_string(diff.nmse()) + ", first difference at index " + std::to_string(diff.i_first) + ")");

        TLOG_INF("%s: multi-seq split replay matched (max diff %g, nmse %g)\n", __func__, (double) diff.diff_max, diff.nmse());

        // the replay above can leave the 2 contexts in slightly different states, and the tail
        //   below assumes they start from the same state - so copy the roll state into ref
        for (uint32_t s = 0; s < n_seqs && ok; ++s) {
            std::vector<uint8_t> state;

            ok = ok && get_seq_state(ctx_roll.get(), (llama_seq_id) s, 0, state);
            ok = ok && set_seq_state(ctx_ref.get(),  (llama_seq_id) s, 0, state);

            // do a second round of state save/load to negate any SWA-positioning effects
            if (ok) {
                std::vector<uint8_t> restored;
                ok = ok && get_seq_state(ctx_ref.get(), (llama_seq_id) s, 0, restored);

                // what was loaded into ref must come back out bit-identical
                CTX_REQUIRE(ok && state == restored,
                        "the seq " + std::to_string(s) + " state did not round-trip bit-exact (sizes " +
                        std::to_string(state.size()) + "/" + std::to_string(restored.size()) + ")");

                ok = ok && set_seq_state(ctx_roll.get(), (llama_seq_id) s, 0, restored);
            }
        }
        CTX_REQUIRE(ok, "the multi-seq state copy failed");

        // seq-1-only decodes must be independent of seq 0's content: diverge seq 0
        //   in ctx_ref only, then compare identical seq-1-only continuations
        constexpr uint32_t n_tail = 4;

        {
            common_batch batch_tail(ctx_ref.get());
            for (uint32_t i = 0; i < n_tail; ++i) {
                const llama_pos pos = p0 + (llama_pos) (n_replay + i);
                batch_tail.add(tok(0, pos + 7), pos, 0, false);
            }
            ok = llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, batch_tail.get()) == 0;
        }

        logits_diff diff_tail;
        for (uint32_t i = 0; i < n_tail && ok; ++i) {
            const llama_pos pos = p0 + (llama_pos) (n_replay + i);
            ok = decode_one(ctx_roll.get(), tok(1, pos), pos, 1) &&
                 decode_one(ctx_ref.get(),  tok(1, pos), pos, 1);
            if (!ok) {
                break;
            }

            const float * l_roll = llama_get_logits_ith(ctx_roll.get(), 0);
            const float * l_ref  = llama_get_logits_ith(ctx_ref.get(),  0);
            if (l_roll == nullptr || l_ref == nullptr) {
                TLOG_ERR("%s: missing tail logits at step %u\n", __func__, i);
                return case_result::fail();
            }

            diff_tail.add(l_roll, l_ref, n_vocab);
        }

        CTX_REQUIRE(ok && diff_tail.nmse() <= 0.0f,
                "a seq-1-only decode leaked the state of seq 0 (nmse " + std::to_string(diff_tail.nmse()) + ")");

        TLOG_INF("%s: seq-1-only decode is independent of seq 0 (max diff %g, nmse %g)\n",
                __func__, (double) diff_tail.diff_max, diff_tail.nmse());

        return case_result::pass();
    }
};

// save a rolled-back single-seq state, restore it into a fresh and into a dirty context, and
// verify exact logit matches on replay
struct case_rollback : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "rollback"; }

    const char * description() const override {
        return "a rolled-back recurrent state restores into fresh and dirty contexts with identical replay";
    }

    case_result run(model_run & mr) const override {
        const llama_vocab * vocab   = llama_model_get_vocab(mr.model);
        const int           n_vocab = llama_vocab_n_tokens(vocab);

        const auto make_rs_ctx = [&]() {
            ctx_opts opts;
            opts.n_seq_max = 1;
            opts.n_rs_seq  = 8;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx_src = make_rs_ctx();
        llama_context_ptr ctx_dst = make_rs_ctx();
        if (!ctx_src || !ctx_dst) {
            return case_result::fail();
        }

        const uint32_t n_rs_seq = llama_n_rs_seq(ctx_src.get());
        if (n_rs_seq == 0) {
            return case_result::skip("n_rs_seq is disabled");
        }

        constexpr uint32_t n_rollback = 3;
        if (n_rs_seq < n_rollback) {
            return case_result::skip("n_rs_seq is too small");
        }

        llama_tokens tokens;
        if (!mr.has_vocab()) {
            tokens = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        } else {
            tokens = common_tokenize(ctx_src.get(), "The quick brown fox jumps over the lazy dog", true);
        }
        if (tokens.empty()) {
            TLOG_ERR("%s: not enough prompt tokens\n", __func__);
            return case_result::fail();
        }
        tokens.resize(n_rs_seq + 1, tokens.back());

        const llama_pos rollback_pos = (llama_pos) tokens.size() - n_rollback;

        // Decode the full prompt on the source, then roll back three positions.
        // Replaying them crosses DSV4's ratio-4 compressor boundary.
        // Rollback leaves the recurrent memory in a snapshot state (rs_idx != 0).
        if (!decode_tokens(ctx_src.get(), tokens)) {
            TLOG_ERR("%s: failed to decode the prompt\n", __func__);
            return case_result::fail();
        }
        if (!llama_memory_seq_rm(llama_get_memory(ctx_src.get()), 0, rollback_pos, -1)) {
            TLOG_ERR("%s: rollback failed\n", __func__);
            return case_result::fail();
        }

        // Save the rolled-back state and restore it into a fresh context.
        common_prompt_checkpoint ckpt;
        ckpt.update_tgt(ctx_src.get(), 0, 0);
        ckpt.load_tgt(ctx_dst.get(), 0, 0);

        // exact match - the same context configuration replaying the same tokens
        constexpr float nmse_eps = 0.0;

        std::vector<std::vector<float>> logits_src_replay(n_rollback);
        for (uint32_t i = 0; i < n_rollback; ++i) {
            const llama_pos pos = rollback_pos + i;
            if (!decode_one(ctx_src.get(), tokens[pos], pos) ||
                !decode_one(ctx_dst.get(), tokens[pos], pos)) {
                TLOG_ERR("%s: replay failed at position %d\n", __func__, pos);
                return case_result::fail();
            }

            const float * logits_src = llama_get_logits_ith(ctx_src.get(), 0);
            const float * logits_dst = llama_get_logits_ith(ctx_dst.get(), 0);
            if (logits_src == nullptr || logits_dst == nullptr) {
                TLOG_ERR("%s: missing replay logits at position %d\n", __func__, pos);
                return case_result::fail();
            }

            logits_src_replay[i].assign(logits_src, logits_src + n_vocab);

            const logits_diff diff = compare_logits(logits_src, logits_dst, n_vocab);
            CTX_REQUIRE(diff.nmse() <= nmse_eps,
                    "replay logits mismatch at position " + std::to_string(pos) + ", nmse " + std::to_string(diff.nmse()));
        }

        // the replay ran in single-token ubatches, which hold no snapshot that deep
        CTX_REQUIRE(!llama_memory_seq_rm(llama_get_memory(ctx_src.get()), 0, rollback_pos, -1) &&
                    !llama_memory_seq_rm(llama_get_memory(ctx_dst.get()), 0, rollback_pos, -1),
                "a rollback past the snapshots of single-token ubatches was accepted");

        // Repeat the load into a context that already has its own rollback state:
        // groups 1..n_rs_seq hold a different prompt's history, and rs_idx[0] is
        // non-zero at load time. The restore must wipe that state and still match.
        llama_context_ptr ctx_dirty = make_rs_ctx();
        if (!ctx_dirty) {
            return case_result::fail();
        }

        llama_tokens noise = tokens;
        for (auto & tok : noise) {
            tok = (tok + 1) % n_vocab;
            if (tok < 0) {
                tok = 0;
            }
        }
        if (!decode_tokens(ctx_dirty.get(), noise)) {
            TLOG_ERR("%s: failed to decode the dirty prompt\n", __func__);
            return case_result::fail();
        }
        if (!llama_memory_seq_rm(llama_get_memory(ctx_dirty.get()), 0, rollback_pos, -1)) {
            TLOG_ERR("%s: dirty rollback failed\n", __func__);
            return case_result::fail();
        }

        ckpt.load_tgt(ctx_dirty.get(), 0, 0);

        for (uint32_t i = 0; i < n_rollback; ++i) {
            const llama_pos pos = rollback_pos + i;
            if (!decode_one(ctx_dirty.get(), tokens[pos], pos)) {
                TLOG_ERR("%s: dirty replay failed at position %d\n", __func__, pos);
                return case_result::fail();
            }

            const float * logits_dirty = llama_get_logits_ith(ctx_dirty.get(), 0);
            if (logits_dirty == nullptr) {
                TLOG_ERR("%s: missing dirty logits at position %d\n", __func__, pos);
                return case_result::fail();
            }

            const logits_diff diff = compare_logits(logits_src_replay[i].data(), logits_dirty, n_vocab);
            CTX_REQUIRE(diff.nmse() <= nmse_eps,
                    "dirty-ctx logits mismatch at position " + std::to_string(pos) + ", nmse " + std::to_string(diff.nmse()));
        }

        TLOG_INF("%s: recurrent rollback checkpoint restored successfully\n", __func__);

        return case_result::pass();
    }
};

// after a ubatch of n tokens, probe rollbacks from deepest to shallowest: every rollback past the
// snapshots that ubatch guarantees is refused and the deepest guaranteed one is accepted
struct case_rollback_bound : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "rollback_bound"; }

    const char * description() const override {
        return "seq_rm accepts exactly the rollbacks whose snapshots the last ubatch wrote";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr llama_pos n_prefix = 16;

        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        const llm_arch arch = llama_arch_from_string(arch_name);

        // the DSV4 cache rebuilds snapshot d from the state before the ubatch, so d <= n is exact;
        // the recurrent memory gets snapshots 0..n-1 from ggml_ssm_scan, only for n <= n_rs_seq + 1
        const bool from_ubatch_start = arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41;

        const auto make_ctx = [&]() {
            ctx_opts opts;
            opts.n_batch   = 64;
            opts.n_ubatch  = 64;
            opts.n_seq_max = 1;
            opts.n_rs_seq  = 8;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx = make_ctx();
        if (!ctx) {
            return case_result::fail();
        }

        const uint32_t n_rs_seq = llama_n_rs_seq(ctx.get());
        if (n_rs_seq == 0) {
            return case_result::skip("n_rs_seq is disabled");
        }

        for (const uint32_t n : { 1u, 2u, n_rs_seq + 1, n_rs_seq + 2 }) {
            const uint32_t r_max = from_ubatch_start ? std::min(n, n_rs_seq) : (n <= n_rs_seq + 1 ? n - 1 : 0);

            ctx = make_ctx();
            if (!ctx) {
                return case_result::fail();
            }

            const llama_pos pos_end = n_prefix + (llama_pos) n;

            CTX_REQUIRE(decode_gen(ctx.get(), n_vocab, 0, 0, n_prefix) &&
                        decode_gen(ctx.get(), n_vocab, 0, n_prefix, pos_end),
                    "the prefix / ubatch decode failed");

            for (uint32_t r = n_rs_seq + 1; r > r_max; --r) {
                CTX_REQUIRE(!llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, pos_end - (llama_pos) r, -1),
                        "rollback " + std::to_string(r) + " after a " + std::to_string(n) + "-token ubatch was accepted");
            }

            if (r_max > 0) {
                CTX_REQUIRE(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, pos_end - (llama_pos) r_max, -1),
                        "rollback " + std::to_string(r_max) + " after a " + std::to_string(n) + "-token ubatch was refused");
            }
        }

        TLOG_INF("%s: rollback bounds hold for ubatches of 1, 2, %u and %u tokens\n", __func__, n_rs_seq + 1, n_rs_seq + 2);

        return case_result::pass();
    }
};

// decode a prompt into seq 0, share its cells with the other sequences, then keep decoding all of them
struct case_shared_seq_reserve : ctx_test {
    enum share_mode {
        SHARE_CP,          // seq_cp of the prompt
        SHARE_CP_FULL,     // same, and the sequences hold more tokens together than the cache has cells
        SHARE_TOKENS_FULL, // same, with the prompt decoded as tokens of all the sequences
    };

    explicit case_shared_seq_reserve(share_mode mode_) : mode(mode_) {}

    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override {
        return mode == SHARE_CP ? "shared" : mode == SHARE_CP_FULL ? "shared_full" : "shared_tokens";
    }

    const char * description() const override {
        return mode == SHARE_CP      ? "sequences sharing cells keep decoding correctly after a seq_cp" :
               mode == SHARE_CP_FULL ? "sequences sharing most cells of the cache keep decoding correctly after a seq_cp" :
                                       "sequences sharing most cells of the cache keep decoding correctly after tokens of all sequences";
    }

    std::string skip_reason(model_run & mr) const override {
        if (arch_reserves_single_seq(mr.model)) {
            return "the shared-seq batch is a multi-seq graph";
        }

        if (mode == SHARE_TOKENS_FULL) {
            char arch_name[64] = {};
            llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));

            // of the models with a pool list per sequence, qwen4exp does not take such tokens (PLE n-gram embeddings)
            if (llama_arch_from_string(arch_name) != LLM_ARCH_GLM5_NEXT) {
                return "covers the pool list of glm5-next";
            }
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        const bool full = mode != SHARE_CP;

        const uint32_t n_seqs     = full ? 4 : 2;
        const uint32_t n_prompt   = full ? 192 : 128;
        const uint32_t n_continue = full ? 16 : 32;

        ctx_opts opts;
        opts.n_ctx      = 256;
        opts.n_batch    = 256;
        opts.n_ubatch   = 64;
        opts.n_seq_max  = n_seqs;
        opts.kv_unified = 1; // only a unified cache shares cells on seq_cp

        auto ctx = mr.ctx(opts);
        if (!ctx) {
            return case_result::fail();
        }

        if (mode == SHARE_TOKENS_FULL) {
            std::vector<llama_seq_id> seq_ids(n_seqs);
            std::iota(seq_ids.begin(), seq_ids.end(), 0);

            common_batch batch(ctx.get());
            for (llama_pos pos = 0; pos < (llama_pos) n_prompt; ++pos) {
                batch.add(gen_token(n_vocab, 0, pos), pos, seq_ids, false);
            }
            CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "shared prompt decode failed");
        } else {
            if (!decode_gen(ctx.get(), n_vocab, 0, 0, (llama_pos) n_prompt)) {
                TLOG_ERR("%s: prompt decode failed\n", __func__);
                return case_result::fail();
            }

            // this is what llama-batched-bench does for -pps
            for (uint32_t s = 1; s < n_seqs; ++s) {
                llama_memory_seq_cp(llama_get_memory(ctx.get()), 0, (llama_seq_id) s, -1, -1);
            }
        }

        for (uint32_t i = 0; i < n_continue; ++i) {
            const llama_pos pos = (llama_pos) (n_prompt + i);

            common_batch batch(ctx.get());
            for (uint32_t s = 0; s < n_seqs; ++s) {
                batch.add(gen_token(n_vocab, (llama_seq_id) s, pos), pos, (llama_seq_id) s, true);
            }
            CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0,
                    "shared-seq decode failed at step " + std::to_string(i));

            for (uint32_t s = 0; s < n_seqs; ++s) {
                const float * logits = llama_get_logits_ith(ctx.get(), (int) s);
                if (logits == nullptr) {
                    TLOG_ERR("%s: missing shared-seq logits at index %u\n", __func__, s);
                    return case_result::fail();
                }

                bool finite = true;
                for (int t_ = 0; t_ < n_vocab; ++t_) {
                    finite = finite && std::isfinite(logits[t_]);
                }

                CTX_REQUIRE(finite, "non-finite shared-seq logit at step " + std::to_string(i) + ", seq " + std::to_string(s));
            }
        }

        TLOG_INF("%s: shared-seq decode succeeded (%u tokens after the shared prompt)\n", __func__, n_continue*n_seqs);

        return case_result::pass();
    }

    const share_mode mode;
};

// a rollback reads snapshots that only the last ubatch of the sequence wrote into its own cell: after a state load
// (which restores the final state only) or after a decode of other sequences moved the cell (which copies the final
// state only), the other snapshots are stale and every rollback must be refused
struct case_rollback_stale : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "rollback_stale"; }

    const char * description() const override {
        return "seq_rm refuses rollbacks after a state load or after a decode of other sequences moved the state";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr llama_pos n_prefix = 16;
        constexpr llama_pos n_tail   = 3; // a ubatch whose snapshots serve rollbacks of 1 and 2

        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        const llm_arch arch = llama_arch_from_string(arch_name);
        const bool is_dsv4 = arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41;

        const auto make_ctx = [&](uint32_t n_seq_max) {
            ctx_opts opts;
            opts.n_batch   = 64;
            opts.n_ubatch  = 64;
            opts.n_seq_max = n_seq_max;
            opts.n_rs_seq  = 8;
            return mr.ctx(opts);
        };

        const auto decode_with_tail = [&](llama_context * ctx, llama_seq_id seq_id) {
            return decode_gen(ctx, n_vocab, seq_id, 0, n_prefix) &&
                   decode_gen(ctx, n_vocab, seq_id, n_prefix, n_prefix + n_tail);
        };

        // state load
        {
            llama_context_ptr ctx_src = make_ctx(1);
            llama_context_ptr ctx_dst = make_ctx(1);
            if (!ctx_src || !ctx_dst) {
                return case_result::fail();
            }
            if (llama_n_rs_seq(ctx_src.get()) == 0) {
                return case_result::skip("n_rs_seq is disabled");
            }

            CTX_REQUIRE(decode_with_tail(ctx_src.get(), 0), "the source decode failed");

            std::vector<uint8_t> state;
            CTX_REQUIRE(get_seq_state(ctx_src.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, state) &&
                        set_seq_state(ctx_dst.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, state),
                    "the state save / load failed");

            // control: the source still serves the rollback
            CTX_REQUIRE(llama_memory_seq_rm(llama_get_memory(ctx_src.get()), 0, n_prefix + n_tail - 1, -1),
                    "a rollback of 1 after a 3-token ubatch was refused");
            CTX_REQUIRE(!llama_memory_seq_rm(llama_get_memory(ctx_dst.get()), 0, n_prefix + n_tail - 1, -1),
                    "a rollback after a state load was accepted");
            CTX_REQUIRE(llama_memory_seq_pos_max(llama_get_memory(ctx_dst.get()), 0) == n_prefix + n_tail - 1,
                    "a refused rollback changed the position");
        }

        // the DSV4 cache keeps its snapshots per sequence, not in cells that move
        if (is_dsv4 || arch_reserves_single_seq(mr.model)) {
            return case_result::pass();
        }

        // moved state: seqs 0, 2, 1 take cells 0, 1, 2; a decode of seqs 0 and 1 gathers them into cells 0 and 1,
        // which moves seq 2 to cell 2 with only its final state copied
        {
            llama_context_ptr ctx = make_ctx(3);
            if (!ctx) {
                return case_result::fail();
            }

            CTX_REQUIRE(decode_with_tail(ctx.get(), 0) && decode_with_tail(ctx.get(), 2) && decode_with_tail(ctx.get(), 1),
                    "the per-sequence decodes failed");

            const llama_pos pos = n_prefix + n_tail;
            common_batch batch(ctx.get());
            for (const llama_seq_id s : { 0, 1 }) {
                batch.add(gen_token(n_vocab, s, pos), pos, s, true);
            }
            CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "the two-sequence decode failed");

            CTX_REQUIRE(!llama_memory_seq_rm(llama_get_memory(ctx.get()), 2, n_prefix + n_tail - 1, -1),
                    "a rollback of a sequence whose state another decode moved was accepted");
            CTX_REQUIRE(llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 2) == n_prefix + n_tail - 1,
                    "a refused rollback changed the position");
        }

        return case_result::pass();
    }
};

// A restored cells snapshot must place the next ubatches exactly as the memory would have placed them at snapshot time.
// Cell data is not restored, so each comparison reads only state the detour between snapshot and restore left untouched,
// against a context that never took the detour. Memories that keep no cells snapshot (DeepSeek V4, and the hybrid
// memories with sliding window attention) must return none.
struct case_cells_snapshot : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "cells_snapshot"; }

    const char * description() const override {
        return "a restored recurrent cells snapshot places the next ubatches like a context that never took the detour, and replays them alike";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr uint32_t n_ubatch = 16;

        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        const llm_arch arch = llama_arch_from_string(arch_name);
        const bool no_snapshot = arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 || llama_model_n_swa(mr.model) > 0;

        const auto make_opts = [&](uint32_t n_seq_max, uint32_t n_rs_seq) {
            ctx_opts opts;
            opts.n_ctx      = 256*n_seq_max;
            opts.n_batch    = 256;
            opts.n_ubatch   = n_ubatch;
            opts.n_seq_max  = n_seq_max;
            opts.n_rs_seq   = n_rs_seq;
            opts.kv_unified = 0;
            return opts;
        };
        const auto make_ctx = [&](uint32_t n_seq_max, uint32_t n_rs_seq) {
            return mr.ctx(make_opts(n_seq_max, n_rs_seq));
        };

        // decode tokens [p0, p1) of `stream` into seq 0 in one batch; with `logits`, every token is an output and its logits are appended
        const auto decode_stream = [&](llama_context * ctx, llama_seq_id stream, llama_pos p0, llama_pos p1, std::vector<float> * logits) {
            common_batch batch(ctx);
            for (llama_pos pos = p0; pos < p1; ++pos) {
                batch.add(gen_token(n_vocab, stream, pos), pos, 0, logits != nullptr || pos + 1 == p1);
            }
            bool ok = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
            for (int32_t i = 0; ok && logits != nullptr && i < p1 - p0; ++i) {
                const float * l = llama_get_logits_ith(ctx, i);
                ok = l != nullptr;
                if (ok) {
                    logits->insert(logits->end(), l, l + n_vocab);
                }
            }
            return ok;
        };

        const auto pos_max = [](llama_context * ctx) {
            return llama_memory_seq_pos_max(llama_get_memory(ctx), 0);
        };

        // same ubatch shapes of more than 8 tokens on both sides, so a correct restore matches bitwise
        const auto max_diff = [](const std::vector<float> & a, const std::vector<float> & b) {
            float diff = a.size() == b.size() ? 0.0f : INFINITY;
            for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
                diff = std::max(diff, std::fabs(a[i] - b[i]));
            }
            return diff;
        };

        if (no_snapshot) {
            llama_context_ptr ctx = make_ctx(1, 0);
            if (!ctx) {
                return case_result::fail();
            }
            llama_memory_cells_t snap = llama_memory_cells_snapshot(llama_get_memory(ctx.get()), 0);
            const bool none = snap == nullptr;
            llama_memory_cells_free(snap);
            CTX_REQUIRE(none, std::string("unexpected cells snapshot for ") + arch_name);
            return case_result::pass();
        }

        for (const uint32_t n_rs_seq : { 0u, 2u, 8u }) {
            const std::string tag = "n_rs_seq " + std::to_string(n_rs_seq) + ": ";

            // a fresh sequence: after the restore its cell has no source again, so the next decode starts from the
            // zeroed state and position 0, as if the multi-ubatch detour never happened
            {
                llama_context_ptr ctx     = make_ctx(1, n_rs_seq);
                llama_context_ptr ctx_ref = make_ctx(1, n_rs_seq);
                if (!ctx || !ctx_ref) {
                    return case_result::fail();
                }

                llama_memory_cells_t snap = llama_memory_cells_snapshot(llama_get_memory(ctx.get()), 0);
                CTX_REQUIRE(snap != nullptr, tag + "no cells snapshot for a recurrent memory");

                const bool detour_ok = decode_stream(ctx.get(), 1, 0, 3*n_ubatch, nullptr) && pos_max(ctx.get()) == 3*n_ubatch - 1;
                llama_memory_cells_restore(llama_get_memory(ctx.get()), 0, snap);
                llama_memory_cells_free(snap);
                CTX_REQUIRE(detour_ok, tag + "the fresh detour failed");
                CTX_REQUIRE(pos_max(ctx.get()) == -1, tag + "the restored fresh sequence is not empty");

                std::vector<float> logits;
                std::vector<float> logits_ref;
                CTX_REQUIRE(decode_stream(ctx.get(),     2, 0, 2*n_ubatch, &logits) &&
                            decode_stream(ctx_ref.get(), 2, 0, 2*n_ubatch, &logits_ref), tag + "the fresh decode failed");
                const float diff = max_diff(logits, logits_ref);
                CTX_REQUIRE(diff == 0.0f, tag + "fresh sequence logits differ from the reference, max diff " + std::to_string(diff));
            }

            // a replayed prompt: the same ubatches submitted again after a restore are placed, and with an indexer cache
            // re-pooled, as the first submission was, so every pass computes the same logits
            {
                llama_context_ptr ctx = make_ctx(1, n_rs_seq);
                if (!ctx) {
                    return case_result::fail();
                }

                llama_memory_cells_t snap = llama_memory_cells_snapshot(llama_get_memory(ctx.get()), 0);
                CTX_REQUIRE(snap != nullptr, tag + "no cells snapshot to replay from");

                std::vector<float> logits_first;
                std::vector<float> logits_replay;
                bool ok = decode_stream(ctx.get(), 2, 0, 3*n_ubatch, &logits_first);
                for (int pass = 0; ok && pass < 2; ++pass) {
                    llama_memory_cells_restore(llama_get_memory(ctx.get()), 0, snap);
                    logits_replay.clear();
                    ok = pos_max(ctx.get()) == -1 && decode_stream(ctx.get(), 2, 0, 3*n_ubatch, &logits_replay);
                }
                llama_memory_cells_free(snap);
                CTX_REQUIRE(ok, tag + "the replayed decode failed");
                const float diff = max_diff(logits_first, logits_replay);
                CTX_REQUIRE(diff == 0.0f, tag + "replayed prompt logits differ from the first pass, max diff " + std::to_string(diff));
            }

            // a pending partial removal: the restore must make it pending again though the detour consumed it; the detour
            // decodes n_rollback tokens, so it writes snapshots 0 .. n_rollback - 1 and leaves snapshot n_rollback, the one
            // the pending removal restores, as the prompt decode left it. A replaying memory keeps the removal's pending
            // inputs and one state plane in cell data, which the detour overwrites and a cells snapshot does not carry, so
            // there the scenario does not apply
            if (!llama_model_memory_plan(mr.model, make_cparams(mr.params, make_opts(1, n_rs_seq))).rs_replay) {
                llama_context_ptr ctx     = make_ctx(1, n_rs_seq);
                llama_context_ptr ctx_ref = make_ctx(1, n_rs_seq);
                if (!ctx || !ctx_ref) {
                    return case_result::fail();
                }

                const uint32_t n_rollback = std::min<uint32_t>(llama_n_rs_seq(ctx.get()), 3);
                if (n_rollback > 0) {
                    const llama_pos n_prompt = 2*n_ubatch;
                    const llama_pos p0       = n_prompt - (llama_pos) n_rollback;
                    // the prompt ends in a ubatch of n_rollback + 1 tokens, whose snapshots serve the removal
                    const llama_pos p_tail   = p0 - 1;

                    const auto decode_prompt = [&](llama_context * c) {
                        return decode_stream(c, 1, 0, p_tail, nullptr) && decode_stream(c, 1, p_tail, n_prompt, nullptr) &&
                               llama_memory_seq_rm(llama_get_memory(c), 0, p0, -1);
                    };
                    CTX_REQUIRE(decode_prompt(ctx.get()) && decode_prompt(ctx_ref.get()), tag + "the prompt decode and removal failed");

                    llama_memory_cells_t snap = llama_memory_cells_snapshot(llama_get_memory(ctx.get()), 0);
                    const bool detour_ok = snap != nullptr && decode_stream(ctx.get(), 3, p0, n_prompt, nullptr) && pos_max(ctx.get()) == n_prompt - 1;
                    llama_memory_cells_restore(llama_get_memory(ctx.get()), 0, snap);
                    llama_memory_cells_free(snap);
                    CTX_REQUIRE(detour_ok, tag + "the pending detour failed");
                    CTX_REQUIRE(pos_max(ctx.get()) == p0 - 1, tag + "the restore did not bring back the removal");

                    std::vector<float> logits;
                    std::vector<float> logits_ref;
                    CTX_REQUIRE(decode_stream(ctx.get(),     2, p0, p0 + n_ubatch, &logits) &&
                                decode_stream(ctx_ref.get(), 2, p0, p0 + n_ubatch, &logits_ref), tag + "the pending decode failed");
                    const float diff = max_diff(logits, logits_ref);
                    CTX_REQUIRE(diff == 0.0f, tag + "pending removal logits differ from the reference, max diff " + std::to_string(diff));
                }
            }

            // a snapshot of a memory with other cell counts leaves the cells alone
            {
                llama_context_ptr ctx   = make_ctx(1, n_rs_seq);
                llama_context_ptr ctx_2 = make_ctx(2, n_rs_seq);
                if (!ctx || !ctx_2) {
                    return case_result::fail();
                }

                llama_memory_cells_t snap = llama_memory_cells_snapshot(llama_get_memory(ctx_2.get()), 0);
                const bool ok = snap != nullptr && decode_stream(ctx.get(), 1, 0, n_ubatch, nullptr);
                if (ok) {
                    llama_memory_cells_restore(llama_get_memory(ctx.get()), 0, snap);
                }
                llama_memory_cells_free(snap);
                CTX_REQUIRE(ok && pos_max(ctx.get()) == n_ubatch - 1, tag + "a snapshot of another memory size changed the cells");
            }
        }

        return case_result::pass();
    }
};

// decode, clear the memory without wiping it and decode again: the first ubatch after the clear reads zeroed states, the
// next ones read the states in place. Compared token by token against a fresh context.
struct case_clear : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "clear"; }

    const char * description() const override {
        return "decoding after a memory clear matches a fresh context";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        ctx_opts opts;
        opts.n_ctx     = 64;
        opts.n_batch   = 32;
        opts.n_seq_max = 1;

        llama_context_ptr ctx     = mr.ctx(opts);
        llama_context_ptr ctx_ref = mr.ctx(opts);
        if (!ctx || !ctx_ref) {
            return case_result::fail();
        }

        CTX_REQUIRE(decode_gen(ctx.get(), n_vocab, 0, 0, 16), "the prompt decode failed");

        llama_memory_clear(llama_get_memory(ctx.get()), false);

        for (llama_pos pos = 0; pos < 4; ++pos) {
            const llama_token tok = gen_token(n_vocab, 0, pos);

            std::vector<float> logits;
            std::vector<float> logits_ref;
            CTX_REQUIRE(decode_one(ctx.get(), tok, pos) && decode_one(ctx_ref.get(), tok, pos) &&
                        get_current_logits(ctx.get(), logits) && get_current_logits(ctx_ref.get(), logits_ref),
                    "the replay decode failed at pos " + std::to_string(pos));

            const logits_diff diff = compare_logits(logits.data(), logits_ref.data(), logits.size());
            CTX_REQUIRE(diff.nmse() <= NMSE_THRESHOLD,
                    "decoding after a clear differs from a fresh context at pos " + std::to_string(pos) +
                    " (nmse " + std::to_string(diff.nmse()) + ")");
        }

        return case_result::pass();
    }
};

std::vector<ctx_test_ptr> make_rs_cases() {
    std::vector<ctx_test_ptr> cases;

    cases.push_back(std::make_unique<case_rollback>());
    cases.push_back(std::make_unique<case_rollback_bound>());
    cases.push_back(std::make_unique<case_rollback_stale>());
    cases.push_back(std::make_unique<case_cells_snapshot>());
    cases.push_back(std::make_unique<case_multi_seq_split_replay>());
    cases.push_back(std::make_unique<case_shared_seq_reserve>(case_shared_seq_reserve::SHARE_CP));
    cases.push_back(std::make_unique<case_shared_seq_reserve>(case_shared_seq_reserve::SHARE_CP_FULL));
    cases.push_back(std::make_unique<case_shared_seq_reserve>(case_shared_seq_reserve::SHARE_TOKENS_FULL));
    cases.push_back(std::make_unique<case_clear>());

    return cases;
}
