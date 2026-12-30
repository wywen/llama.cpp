#include "llama-io.h"
#include "llama-kv-cache.h"
#include "llama-model.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

static void init_model(llama_model & model, uint32_t n_layer) {
    model.hparams = {};
    model.hparams.n_layer_all = n_layer;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(n_layer);
}

int main() {
    for (int bit = 0; bit < 64; ++bit) {
        GGML_ASSERT(ctz64(uint64_t{1} << bit) == bit);
        GGML_ASSERT(ctz64(UINT64_MAX << bit) == bit);
    }

    {
        llama_kv_cells cells;
        cells.resize(128);
        auto add = [&](uint32_t i, llama_pos pos, llama_seq_id seq) {
            cells.pos_set(i, pos);
            cells.seq_add(i, seq);
        };

        add(70, 10, 0);
        cells.seq_add(70, 1);
        add(71, 11, 0);
        add( 2, 12, 0);
        add( 5, 10, 1);
        add( 4, 12, 1);

        std::vector<int32_t> rows(5*5);
        cells.get_seq_cells({ {{0}, -1}, {{1}, -1}, {{0}, 11}, {{2}, -1}, {{0, 1}, -1} }, rows.data(), 5);
        const std::vector<int32_t> expected = {
            70, 71,  2, -1, -1,
             5, 70,  4, -1, -1,
            71,  2, -1, -1, -1,
            -1, -1, -1, -1, -1,
             2,  4,  5, 70, 71,
        };
        GGML_ASSERT(rows == expected);
    }

    llama_backend_init();

    {
        std::string errors;
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            if (level == GGML_LOG_LEVEL_ERROR) {
                *static_cast<std::string *>(user_data) += text;
            }
        }, &errors);

        for (llm_arch arch : { LLM_ARCH_DEEPSEEK2, LLM_ARCH_DEEPSEEK32, LLM_ARCH_DEEPSEEK4,
                LLM_ARCH_DEEPSEEK41, LLM_ARCH_GLM_DSA, LLM_ARCH_GLM_LOOP, LLM_ARCH_GLM5_NEXT, LLM_ARCH_DOTS3NOTE,
                LLM_ARCH_MISTRAL_LARGE4, LLM_ARCH_HY_V4, LLM_ARCH_MINIMAX_M3, LLM_ARCH_QWEN4EXP,
                LLM_ARCH_DFLASH }) {
            std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
            init_model(*model, 1);
            if (arch == LLM_ARCH_DEEPSEEK2) {
                model->hparams.n_embd_head_k_mla_impl = 4;
                model->hparams.n_embd_head_v_mla_impl = 4;
            }

            for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                    if (type_k == GGML_TYPE_F16 && type_v == GGML_TYPE_F16) {
                        continue;
                    }
                    auto params = llama_context_default_params();
                    params.type_k = type_k;
                    params.type_v = type_v;
                    errors.clear();
                    llama_context * ctx = llama_init_from_model(model.get(), params);
                    GGML_ASSERT(ctx == nullptr);
                    if (type_k == type_v || (!model->hparams.is_mla() && arch != LLM_ARCH_DEEPSEEK4 && arch != LLM_ARCH_DEEPSEEK41)) {
                        GGML_ASSERT(errors.find("FP8 cache is not supported for architecture") != std::string::npos);
                    } else {
                        GGML_ASSERT(errors.find("model does not support different K") != std::string::npos);
                    }
                }
            }
        }

        llama_log_set(nullptr, nullptr);
    }

    {
        std::unique_ptr<llama_model> target(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
        std::unique_ptr<llama_model> assistant(llama_model_create(LLM_ARCH_GEMMA4_ASSISTANT, llama_model_default_params()));
        init_model(*target, 3);
        init_model(*assistant, 2);

        ggml_context_ptr ctx(ggml_init({ 4096, nullptr, false }));
        target->layers[2].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        target->layers[2].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[1].k_cache_s = assistant->layers[0].k_cache_s;
        assistant->layers[1].v_cache_s = assistant->layers[0].v_cache_s;
        *static_cast<float *>(target->layers[2].k_cache_s->data) = 0.5f;
        *static_cast<float *>(target->layers[2].v_cache_s->data) = 0.25f;
        *static_cast<float *>(assistant->layers[0].k_cache_s->data) = 2.0f;
        *static_cast<float *>(assistant->layers[0].v_cache_s->data) = 4.0f;

        for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
            for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                llama_kv_cache source(*target, false, target->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr,
                        [](uint32_t il) { return il == 0 ? 2 : -1; }, nullptr);
                llama_kv_cache shared(*assistant, false, assistant->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, &source, nullptr, nullptr,
                        [](int32_t il) { return il == 0 ? 2 : 1; });

                GGML_ASSERT(source.get_k_scale(2) == (type_k == GGML_TYPE_F8_E4M3 ? target->layers[2].k_cache_s : nullptr));
                GGML_ASSERT(source.get_v_scale(2) == (type_v == GGML_TYPE_F8_E4M3 ? target->layers[2].v_cache_s : nullptr));
                GGML_ASSERT(source.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(source.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_storage(0) == source.get_k_storage(2));
                GGML_ASSERT(shared.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(shared.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_scale(1) == nullptr);
                GGML_ASSERT(shared.get_v_scale(1) == nullptr);
            }
        }
    }

    // seq_rm removes [p0, p1) of one sequence, a negative bound is open
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        // returns the first cell that takes the tokens
        auto add = [&](llama_seq_id seq_id, llama_pos p0, uint32_t n) {
            std::vector<llama_token>    token(n, 1);
            std::vector<llama_pos>      pos(n);
            std::vector<int32_t>        n_seq_id(n, 1);
            std::vector<llama_seq_id *> seq_ids(n, &seq_id);
            std::iota(pos.begin(), pos.end(), p0);

            llama_ubatch ubatch = {};
            ubatch.n_tokens     = n;
            ubatch.n_seq_tokens = n;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = token.data();
            ubatch.pos          = pos.data();
            ubatch.n_seq_id     = n_seq_id.data();
            ubatch.seq_id       = seq_ids.data();
            ubatch.seq_id_unq   = &seq_id;

            const auto sinfo = kv.find_slot(ubatch, false);
            GGML_ASSERT(!sinfo.empty());
            kv.apply_ubatch(sinfo, ubatch);

            return sinfo.head();
        };

        GGML_ASSERT(add(0, 0, 8) == 0);
        GGML_ASSERT(add(1, 0, 4) == 8);

        // the tail of sequence 0, the other sequence keeps its cells
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_min(0) == 0 && kv.seq_pos_max(0) == 4);
        GGML_ASSERT(kv.seq_pos_min(1) == 0 && kv.seq_pos_max(1) == 3);

        // the next tokens go to the lowest freed cell
        GGML_ASSERT(add(0, 5, 2) == 5);

        // p1 is not part of the range
        GGML_ASSERT(kv.seq_rm(0, -1, 2));
        GGML_ASSERT(kv.seq_pos_min(0) == 2 && kv.seq_pos_max(0) == 6);
        GGML_ASSERT(kv.seq_rm(0, 6, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 6);

        // freed cells are taken in cell order, so a higher position can sit in a lower cell
        GGML_ASSERT(add(0, 7, 3) == 0);
        GGML_ASSERT(kv.seq_rm(0, 6, -1));
        GGML_ASSERT(add(0, 6, 1) == 0);

        // a cell shared with another sequence stays for that sequence
        kv.seq_cp(0, 1, 5, -1);
        GGML_ASSERT(kv.seq_rm(0, 5, -1));
        GGML_ASSERT(kv.seq_pos_max(0) == 4 && kv.seq_pos_max(1) == 6);

        // every cell of a repeated position is removed
        add(0, 5, 1);
        add(0, 5, 1);
        GGML_ASSERT(kv.seq_rm(0, 5, 6));
        GGML_ASSERT(kv.seq_pos_max(0) == 4);
    }

    // the caller chooses the cells of a batch, and states which cells hold a sequence
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        const uint32_t n_chunk = 4;

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 3, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        // the chunks of each sequence, in the order of its positions
        std::vector<std::vector<int32_t>> chunks = { { 5, 1 }, { 5, 3 }, {} };

        const auto choose = [](llama_seq_id seq_id, llama_pos pos, void * user_data) -> int32_t {
            const auto & list = (*static_cast<std::vector<std::vector<int32_t>> *>(user_data))[seq_id];
            const size_t i = pos/4;
            return i < list.size() ? list[i]*4 + pos%4 : -1;
        };

        // the cells the tokens take, none when they are refused
        auto add = [&](llama_seq_id seq_id, llama_pos p0, uint32_t n, bool cont = false) {
            std::vector<llama_token>    token(n, 1);
            std::vector<llama_pos>      pos(n);
            std::vector<int32_t>        n_seq_id(n, 1);
            std::vector<llama_seq_id *> seq_ids(n, &seq_id);
            std::iota(pos.begin(), pos.end(), p0);

            llama_ubatch ubatch = {};
            ubatch.n_tokens     = n;
            ubatch.n_seq_tokens = n;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = token.data();
            ubatch.pos          = pos.data();
            ubatch.n_seq_id     = n_seq_id.data();
            ubatch.seq_id       = seq_ids.data();
            ubatch.seq_id_unq   = &seq_id;

            const auto sinfo = kv.find_slot(ubatch, cont);
            if (sinfo.empty()) {
                return std::vector<uint32_t>();
            }
            kv.apply_ubatch(sinfo, ubatch);
            return std::vector<uint32_t>(sinfo.idxs[0].begin(), sinfo.idxs[0].end());
        };

        const std::vector<llama_token> tokens(8, 1);

        GGML_ASSERT(kv.set_cell_callback(choose, &chunks, false));

        // a batch goes across two chunks that are apart, unless it asks for contiguous cells
        GGML_ASSERT(add(0, 0, 6, true).empty());
        GGML_ASSERT(kv.seq_pos_max(0) == -1);
        GGML_ASSERT(add(0, 0, 6) == std::vector<uint32_t>({ 20, 21, 22, 23, 4, 5 }));

        // a second sequence joins the shared chunk and writes in its own
        const std::vector<int32_t> shared = { 20, 21, 22, 23 };
        GGML_ASSERT(kv.seq_set_cells(1, 0, shared.data(), tokens.data(), n_chunk));
        GGML_ASSERT(kv.seq_pos_min(1) == 0 && kv.seq_pos_max(1) == 3);
        GGML_ASSERT(add(1, 4, 2) == std::vector<uint32_t>({ 12, 13 }));
        GGML_ASSERT(add(0, 6, 2) == std::vector<uint32_t>({ 6, 7 }));

        // a cell in use, and a position with no chunk, refuse the batch and change nothing
        GGML_ASSERT(add(1, 3, 1).empty());
        GGML_ASSERT(add(1, 7, 2).empty());
        GGML_ASSERT(kv.seq_pos_max(1) == 5);

        // a cell that holds another position, a cell twice, and a cell out of range refuse the statement
        for (const std::vector<int32_t> & bad : { std::vector<int32_t> { 21, 20 }, { 24, 24 }, { 24, 32 }, { 24, -1 } }) {
            GGML_ASSERT(!kv.seq_set_cells(2, 0, bad.data(), tokens.data(), bad.size()));
            GGML_ASSERT(kv.seq_pos_max(2) == -1);
        }

        // the cells of a copied chunk take the place of the ones the sequence had
        const std::vector<int32_t> copied = { 28, 29 };
        GGML_ASSERT(kv.seq_set_cells(1, 4, copied.data(), tokens.data(), copied.size()));
        chunks[1][1] = 7;
        chunks[2] = { 3 };
        GGML_ASSERT(kv.seq_pos_min(1) == 0 && kv.seq_pos_max(1) == 5);
        GGML_ASSERT(add(2, 0, 2) == std::vector<uint32_t>({ 12, 13 }));
        GGML_ASSERT(add(1, 6, 1) == std::vector<uint32_t>({ 30 }));

        // cells no sequence is in come back at the positions stated for them
        GGML_ASSERT(kv.seq_rm(0, -1, -1) && kv.seq_rm(1, -1, -1));
        GGML_ASSERT(kv.seq_set_cells(0, 0, shared.data(), tokens.data(), n_chunk));
        GGML_ASSERT(kv.seq_pos_min(0) == 0 && kv.seq_pos_max(0) == 3);
        GGML_ASSERT(add(0, 4, 1) == std::vector<uint32_t>({ 4 }));

        // a state does not say which cells were chosen, so it is refused before anything is read or removed
        {
            struct : llama_io_read_i {
                void   read(void *, size_t) override { GGML_ABORT("read of a refused state"); }
                void   read_tensor(ggml_tensor *, size_t, size_t) override { GGML_ABORT("read of a refused state"); }
                size_t n_bytes() override { return 0; }
            } io;
            for (const llama_seq_id seq_id : { -1, 0 }) {
                bool refused = false;
                try {
                    kv.state_read(io, seq_id, 0);
                } catch (const std::runtime_error &) {
                    refused = true;
                }
                GGML_ASSERT(refused && kv.seq_pos_max(0) == 4);
            }
        }

        // cells whose data waits for a shift are not stated anew
        kv.seq_add(0, 0, -1, 1);
        GGML_ASSERT(kv.get_has_shift());
        GGML_ASSERT(!kv.seq_set_cells(0, 1, shared.data(), tokens.data(), n_chunk));

        // without a callback the cache searches again
        GGML_ASSERT(kv.set_cell_callback(nullptr, nullptr, false));
        GGML_ASSERT(add(2, 2, 1).size() == 1);

        // a cache whose sequences each have a stream takes no chosen cells
        llama_kv_cache apart(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, false, 32, 2, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
        GGML_ASSERT(!apart.set_cell_callback(choose, &chunks, false));
        GGML_ASSERT(!apart.seq_set_cells(0, 0, shared.data(), tokens.data(), n_chunk));
    }

    // with a column for each position, the mask is as wide as the sequence and does not depend on where its cells are
    for (const uint32_t n_swa : { 0, 3 }) {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16, false, false, true, 1024, 2,
                n_swa, n_swa ? LLAMA_SWA_TYPE_STANDARD : LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        // positions 0..3 are at cells 900..903 and 4..7 at 40..43; the others are at empty cells and past the end
        const auto choose = [](llama_seq_id, llama_pos pos, void *) -> int32_t {
            return pos >= 4 && pos < 8 ? 36 + pos : pos >= 1024 ? pos - 1024 : 900 + pos;
        };

        std::vector<llama_token>    token(6, 1);
        std::vector<llama_pos>      pos(6);
        std::vector<int32_t>        n_seq_id(6, 1);
        llama_seq_id                seq_id = 1;
        std::vector<llama_seq_id *> seq_ids(6, &seq_id);
        std::iota(pos.begin(), pos.end(), 0);

        llama_ubatch ubatch = {};
        ubatch.n_tokens     = 6;
        ubatch.n_seq_tokens = 6;
        ubatch.n_seqs       = 1;
        ubatch.n_seqs_unq   = 1;
        ubatch.n_pos        = 1;
        ubatch.token        = token.data();
        ubatch.pos          = pos.data();
        ubatch.n_seq_id     = n_seq_id.data();
        ubatch.seq_id       = seq_ids.data();
        ubatch.seq_id_unq   = &seq_id;

        for (const bool by_pos : { false, true }) {
            GGML_ASSERT(kv.set_cell_callback(choose, nullptr, by_pos));
            kv.clear(false);

            const auto sinfo = kv.find_slot(ubatch, false);
            GGML_ASSERT(!sinfo.empty());
            kv.apply_ubatch(sinfo, ubatch);

            const uint32_t n_kv = kv.get_n_kv(sinfo);
            GGML_ASSERT(n_kv == (by_pos ? 256 : 1024));

            // a reserved graph has the layout of a decode's
            GGML_ASSERT((llama_kv_cache_context(&kv).get_n_kv_rows() == 0) == by_pos);

            // a position past the last column is refused, though it has a cell
            for (llama_pos & p : pos) {
                p += 1024;
            }
            GGML_ASSERT(kv.find_slot(ubatch, false).empty() == by_pos);
            for (llama_pos & p : pos) {
                p -= 1024;
            }

            ggml_context_ptr ctx(ggml_init({ 1024*1024, nullptr, false }));
            ggml_backend_buffer_ptr buf(ggml_backend_cpu_buffer_from_ptr(ggml_get_mem_buffer(ctx.get()), ggml_get_mem_size(ctx.get())));
            llm_attn_mask mask;
            mask.raw = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_kv, 6);
            mask.raw->buffer = buf.get();
            kv.set_input_attn_mask(mask, &ubatch, true);

            const float * data = (const float *) mask.raw->data;
            for (uint32_t i = 0; i < 6; ++i) {
                std::vector<bool> seen(n_kv, false);
                for (uint32_t p = n_swa && i >= n_swa ? i - n_swa + 1 : 0; p <= i; ++p) {
                    seen[by_pos ? p : choose(1, p, nullptr)] = true;
                }
                for (uint32_t j = 0; j < n_kv; ++j) {
                    GGML_ASSERT((data[i*n_kv + j] == 0.0f) == seen[j]);
                }
            }
        }
    }

    // relative position buckets are filled by cell, so their columns cannot be positions
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);
        model->hparams.n_rel_attn_bkts = 32;

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);

        const auto choose = [](llama_seq_id, llama_pos pos, void *) -> int32_t { return pos; };
        GGML_ASSERT( kv.set_cell_callback(choose, nullptr, false));
        GGML_ASSERT(!kv.set_cell_callback(choose, nullptr, true));
    }

    // SWA cells shared by several sequences (e.g. after seq_cp in a unified cache) must be reused once they
    // are masked for all of their sequences, otherwise they stay occupied forever
    // ref: https://github.com/ggml-org/llama.cpp/issues/32258
    {
        std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_LLAMA, llama_model_default_params()));
        init_model(*model, 1);

        const uint32_t kv_size = 8;
        const uint32_t n_swa   = 4;

        llama_kv_cache kv(*model, false, model->hparams, GGML_TYPE_F16, GGML_TYPE_F16,
                false, false, true, kv_size, 2, n_swa, LLAMA_SWA_TYPE_STANDARD, nullptr, nullptr, nullptr, nullptr);
        GGML_ASSERT(kv.get_size() == kv_size);

        auto add = [&](llama_seq_id seq_id, llama_pos pos) {
            llama_token  token    = 0;
            int32_t      n_seq_id = 1;
            llama_seq_id seq_ids[1] = { seq_id };
            llama_seq_id * seq_id_ptr = seq_ids;
            int32_t      seq_idx[LLAMA_MAX_SEQ];
            int8_t       output   = 1;
            std::fill(seq_idx, seq_idx + LLAMA_MAX_SEQ, -1);
            seq_idx[seq_id] = 0;

            llama_ubatch ubatch = {};
            ubatch.b_equal_seqs = 1;
            ubatch.n_tokens     = 1;
            ubatch.n_seq_tokens = 1;
            ubatch.n_seqs       = 1;
            ubatch.n_seqs_unq   = 1;
            ubatch.n_pos        = 1;
            ubatch.token        = &token;
            ubatch.pos          = &pos;
            ubatch.n_seq_id     = &n_seq_id;
            ubatch.seq_id       = &seq_id_ptr;
            ubatch.seq_id_unq   = seq_ids;
            ubatch.seq_idx      = seq_idx;
            ubatch.output       = &output;

            const auto sinfo = kv.find_slot(ubatch, false);
            if (sinfo.empty()) {
                return false;
            }
            kv.apply_ubatch(sinfo, ubatch);
            return true;
        };

        // shared prefix [0, 1] of seq 0 and seq 1
        GGML_ASSERT(add(0, 0));
        GGML_ASSERT(add(0, 1));
        kv.seq_cp(0, 1, -1, -1);

        // fill the rest of the cache with tokens of each sequence that are still inside the window
        for (llama_pos pos = 2; pos < 5; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
        }

        // the cache is full and only the shared cells are masked for both sequences
        for (llama_pos pos = 5; pos < 16; ++pos) {
            GGML_ASSERT(add(0, pos));
            GGML_ASSERT(add(1, pos));
            GGML_ASSERT(kv.seq_pos_max(0) == pos && kv.seq_pos_max(1) == pos);
            GGML_ASSERT(kv.seq_pos_min(0) == kv.seq_pos_min(1));
            GGML_ASSERT(kv.seq_pos_max(0) - kv.seq_pos_min(0) + 1 >= (llama_pos) n_swa);
        }
    }

    llama_backend_free();
    return 0;
}
