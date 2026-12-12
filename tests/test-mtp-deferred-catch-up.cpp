// A deferred MTP catch-up drafts what the catch-up decode drafts: greedy rounds driven through
// common_speculative_process, and through common_speculative_process_deferred with the catch-up written by the next
// draft's first step or flushed on its own, draft and commit the same tokens and leave the draft's memory at the same
// position. A draft call that drafts nothing writes a catch-up, and a process call over one unwritten fails once.

#include "../src/llama-ext.h"
#include "common.h"
#include "speculative.h"

#include <cstdio>
#include <exception>
#include <string>
#include <vector>

namespace {

constexpr int32_t kRounds = 12;
constexpr int32_t kDepth  = 3;

struct backend_owner {
    ~backend_owner() { llama_backend_free(); }
};

struct sampler_owner {
    llama_sampler * sampler = llama_sampler_init_greedy();

    ~sampler_owner() { llama_sampler_free(sampler); }
};

int fail(const char * message) {
    fprintf(stderr, "test-mtp-deferred-catch-up: %s\n", message);
    return 1;
}

// how a round processes its verify batch: a catch-up decode, a catch-up the next draft's first step writes, or a
// catch-up flushed on its own before the next draft
enum class round_mode { decoded, merged, flushed };

struct generation {
    std::vector<llama_tokens> drafts;
    llama_tokens              committed;
    llama_pos                 draft_pos_max = -1;
};

// Prefills the prompt, then runs greedy rounds processed as `mode` says. Returns false on any failure.
bool generate(llama_context * ctx_tgt, llama_context * ctx_dft, common_params & params, const llama_tokens & prompt,
              round_mode mode, generation & out) {
    const bool deferred = mode != round_mode::decoded;
    llama_memory_clear(llama_get_memory(ctx_tgt), true);
    llama_memory_clear(llama_get_memory(ctx_dft), true);

    common_speculative_ptr spec(common_speculative_init(params.speculative, 1));
    if (!spec) {
        return false;
    }

    common_batch batch(ctx_tgt);
    for (size_t i = 0; i < prompt.size(); ++i) {
        batch.add(prompt[i], (llama_pos) i, 0, i + 1 == prompt.size());
    }
    if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0 ||
        !common_speculative_process(spec.get(), batch)) {
        return false;
    }
    common_speculative_begin(spec.get(), 0, prompt);

    sampler_owner sampler;
    llama_token   leading = llama_sampler_sample(sampler.sampler, ctx_tgt, -1);
    llama_pos     pos0    = (llama_pos) prompt.size();

    for (int32_t round = 0; round < kRounds; ++round) {
        llama_tokens drafted;
        auto & request   = common_speculative_get_draft_params(spec.get(), 0);
        request.drafting = true;
        request.n_max    = kDepth;
        request.pos0     = pos0;
        request.id_last  = leading;
        request.prompt   = &out.committed;
        request.result   = &drafted;
        common_speculative_draft(spec.get());
        out.drafts.push_back(drafted);

        // the draft steps' rows are the round's own; the rows before pos0 are the catch-up's
        llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, pos0, -1);

        batch.clear();
        batch.add(leading, pos0, 0, true);
        for (size_t i = 0; i < drafted.size(); ++i) {
            batch.add(drafted[i], pos0 + 1 + (llama_pos) i, 0, true);
        }
        if (llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            return false;
        }
        const bool processed = deferred ? common_speculative_process_deferred(spec.get(), batch)
                                        : common_speculative_process(spec.get(), batch);
        if (!processed) {
            return false;
        }

        int32_t accepted = 0;
        llama_token next = llama_sampler_sample(sampler.sampler, ctx_tgt, 0);
        while (accepted < (int32_t) drafted.size() && next == drafted[accepted]) {
            ++accepted;
            next = llama_sampler_sample(sampler.sampler, ctx_tgt, accepted);
        }
        common_speculative_accept(spec.get(), 0, (uint16_t) accepted);
        if (mode == round_mode::flushed && !common_speculative_flush(spec.get())) {
            return false;
        }

        out.committed.push_back(leading);
        out.committed.insert(out.committed.end(), drafted.begin(), drafted.begin() + accepted);
        pos0 += 1 + accepted;
        llama_memory_seq_rm(llama_get_memory(ctx_tgt), 0, pos0, -1);
        llama_memory_seq_rm(llama_get_memory(ctx_dft), 0, pos0, -1);
        leading = next;
    }

    if (deferred && !common_speculative_flush(spec.get())) {
        return false;
    }
    out.draft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0);

    // a draft call that drafts nothing writes a deferred catch-up alone; a process call that finds one unwritten
    // fails once, and the next one processes
    if (deferred) {
        const auto decode_one = [&](llama_pos pos) {
            batch.clear();
            batch.add(leading, pos, 0, true);
            return llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
        };
        if (!decode_one(pos0) || !common_speculative_process_deferred(spec.get(), batch)) {
            return false;
        }
        common_speculative_get_draft_params(spec.get(), 0).drafting = false;
        common_speculative_draft(spec.get());
        if (llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0) != pos0) {
            fprintf(stderr, "test-mtp-deferred-catch-up: a draft call that drafted nothing left the catch-up unwritten\n");
            return false;
        }
        if (!decode_one(pos0 + 1) || !common_speculative_process_deferred(spec.get(), batch)) {
            return false;
        }
        if (!decode_one(pos0 + 2) || common_speculative_process(spec.get(), batch)) {
            fprintf(stderr, "test-mtp-deferred-catch-up: a process call over an unwritten catch-up succeeded\n");
            return false;
        }
        // the failing call still processed its own batch
        if (llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0) != pos0 + 2) {
            fprintf(stderr, "test-mtp-deferred-catch-up: a process call that failed once dropped its own batch\n");
            return false;
        }
        if (!decode_one(pos0 + 3) || !common_speculative_process(spec.get(), batch)) {
            fprintf(stderr, "test-mtp-deferred-catch-up: a process call after a dropped catch-up failed\n");
            return false;
        }
    }
    return true;
}

// whether `deferred` drafted and committed what `decoded` did, and left the draft's memory where it did
bool same_rounds(const generation & decoded, const generation & deferred, const char * name) {
    for (int32_t round = 0; round < kRounds; ++round) {
        if (decoded.drafts[round] == deferred.drafts[round]) {
            continue;
        }
        fprintf(stderr, "test-mtp-deferred-catch-up: the %s rounds drafted differently in round %d\n", name, round);
        for (int32_t r = 0; r <= round; ++r) {
            std::string a;
            std::string b;
            for (const llama_token t : decoded.drafts[r]) {
                a += std::to_string(t) + " ";
            }
            for (const llama_token t : deferred.drafts[r]) {
                b += std::to_string(t) + " ";
            }
            fprintf(stderr, "  round %d: decoded [%s] %s [%s]\n", r, a.c_str(), name, b.c_str());
        }
        return false;
    }
    if (decoded.committed != deferred.committed) {
        fprintf(stderr, "test-mtp-deferred-catch-up: the %s rounds committed different tokens\n", name);
        return false;
    }
    if (decoded.draft_pos_max != deferred.draft_pos_max) {
        fprintf(stderr, "test-mtp-deferred-catch-up: draft memory ends at %d with a catch-up decode, %d %s\n",
                (int) decoded.draft_pos_max, (int) deferred.draft_pos_max, name);
        return false;
    }
    return true;
}

int run(const char * target_path) {
    common_params params;
    params.model.path        = target_path;
    params.n_ctx             = 512;
    params.n_batch           = 64;
    params.n_ubatch          = 64;
    params.n_parallel        = 1;
    params.n_sequences       = 1;
    params.warmup            = false;
    params.fit_params        = false;
    params.no_perf           = true;
    params.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
    params.speculative.draft.n_max = kDepth;
    params.speculative.draft.p_min = 0.0f;
    postprocess_cpu_params(params.cpuparams, nullptr);
    postprocess_cpu_params(params.cpuparams_batch, &params.cpuparams);
    postprocess_cpu_params(params.speculative.draft.cpuparams, &params.cpuparams);
    postprocess_cpu_params(params.speculative.draft.cpuparams_batch, &params.cpuparams_batch);

    const auto output_limits     = common_speculative_get_output_limits(params.n_batch, 1, kDepth);
    params.n_outputs_max         = output_limits.total;
    params.n_outputs_max_per_seq = output_limits.per_seq;

    auto target = common_init_from_params(params);
    if (!target || !target->model() || !target->context()) {
        return fail("could not initialize target model and context");
    }
    llama_context * ctx_tgt = target->context();

    auto draft_params = common_base_params_to_speculative(params);
    auto draft        = common_speculative_init_from_params(draft_params, target->model(), ctx_tgt);
    if (!draft || !draft->context()) {
        return fail("could not initialize MTP context");
    }
    llama_context * ctx_dft = draft->context();
    if (llama_get_memory_other(ctx_dft) == llama_get_memory(ctx_tgt)) {
        return fail("the draft shares the target's memory, so it runs no catch-up to defer");
    }

    params.speculative.draft.ctx_tgt = ctx_tgt;
    params.speculative.draft.ctx_dft = ctx_dft;

    const llama_tokens prompt = common_tokenize(ctx_tgt, "The capital of France is Paris. The capital of Germany is", true, true);
    if (prompt.empty() || prompt.size() > (size_t) params.n_batch) {
        return fail("prompt does not fit the configured batch");
    }

    generation decoded;
    if (!generate(ctx_tgt, ctx_dft, params, prompt, round_mode::decoded, decoded)) {
        return fail("the rounds with a catch-up decode failed");
    }
    for (const round_mode mode : { round_mode::merged, round_mode::flushed }) {
        const char * name = mode == round_mode::merged ? "merged" : "flushed";
        generation deferred;
        if (!generate(ctx_tgt, ctx_dft, params, prompt, mode, deferred)) {
            fprintf(stderr, "test-mtp-deferred-catch-up: the %s rounds failed\n", name);
            return 1;
        }
        if (!same_rounds(decoded, deferred, name)) {
            return 1;
        }
    }

    const int32_t accepted = (int32_t) decoded.committed.size() - kRounds;
    printf("test-mtp-deferred-catch-up: OK (rounds=%d accepted=%d draft-pos-max=%d)\n", kRounds, accepted,
           (int) decoded.draft_pos_max);
    return 0;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s TARGET_GGUF (an MTP target with one appended head)\n", argv[0]);
        return 2;
    }

    common_init();
    llama_backend_init();
    backend_owner backend;

    try {
        return run(argv[1]);
    } catch (const std::exception & error) {
        fprintf(stderr, "test-mtp-deferred-catch-up: %s\n", error.what());
        return 1;
    }
}
