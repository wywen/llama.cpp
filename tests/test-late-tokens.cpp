// Checks that a context takes a batch whose token is late (llama_batch_ext_add_late).
//
// For generated models, a context whose driver can hold a graph decodes every other token as a late one: the
// decode enters its graph, which the driver holds. The token is stated (llama_state_late_tokens), only then does
// the graph run, and the decode is finished (llama_finish_decode), which queues its outputs. A context that
// holds no graph decodes the same tokens.
// Every token's logits must be equal bit for bit: they follow from every token before them, through the cache
// each graph wrote and, where a model reads earlier token ids, through the memory's record of them.
// Late tokens are stated for the batch decoded last, by the graph the context still holds, one id each.

#include "llama.h"
#include "llama-cpp.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "../ggml/src/ggml-impl.h"
#include "sched-driver.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

// qwen4exp makes its n-gram rows from the ids of the tokens before
const char * const late_models[] = { "llama-dense.gguf", "qwen3moe-moe.gguf", "qwen4exp-moe.gguf" };

constexpr size_t COMPUTE_SIZE = 64u << 20;

struct arena {
    ggml_backend_buffer_ptr buffer;
    bool                    hold = false;
    ggml_backend_sched_t    held = nullptr;
};

// the CPU is the last backend of every scheduler
ggml_backend_t cpu_of(ggml_backend_sched_t sched) {
    return ggml_backend_sched_get_backend(sched, ggml_backend_sched_get_n_backends(sched) - 1);
}

bool place(ggml_backend_sched_t sched, ggml_cgraph * graph, void * /*user_data*/) {
    ggml_backend_t cpu = cpu_of(sched);
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_backend_sched_set_tensor_backend(sched, ggml_graph_node(graph, i), cpu);
    }
    for (int i = 0; i < graph->n_leafs; ++i) {
        ggml_backend_sched_set_tensor_backend(sched, graph->leafs[i], cpu);
    }
    return true;
}

// gives every tensor its own bytes, each graph from the start of the buffer
bool alloc(ggml_backend_sched_t sched, ggml_cgraph * graph, bool /*reserve*/, void * user_data) {
    auto * mem = static_cast<arena *>(user_data);

    ggml_backend_buffer_type_t buft  = ggml_backend_buffer_get_type(mem->buffer.get());
    const size_t               align = ggml_backend_buft_get_alignment(buft);

    size_t offset = 0;
    const auto give = [&](ggml_tensor * t) {
        if (t == nullptr || t->data != nullptr || t->view_src != nullptr) {
            return true;
        }
        if (!ggml_backend_sched_alloc_tensor(sched, t, 0, offset)) {
            return false;
        }
        offset += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align);
        return true;
    };
    for (int i = 0; i < graph->n_leafs; ++i) {
        if (!give(graph->leafs[i])) {
            return false;
        }
    }
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_tensor * node = ggml_graph_node(graph, i);
        for (ggml_tensor * src : node->src) {
            if (!give(src != nullptr && src->view_src != nullptr ? src->view_src : src)) {
                return false;
            }
        }
        if (!give(node)) {
            return false;
        }
    }
    return true;
}

// holds the graph when asked to: nothing of it runs until the test runs it
ggml_status run(ggml_backend_sched_t sched, void * user_data) {
    auto * mem = static_cast<arena *>(user_data);
    if (mem->hold) {
        mem->held = sched;
        return GGML_STATUS_SUCCESS;
    }
    return sched_driver_run(sched, nullptr);
}

bool install_arena(ggml_backend_sched_t sched, llama_context * /*ctx*/, void * user_data) {
    auto * mem = static_cast<arena *>(user_data);
    ggml_backend_sched_driver driver = {};
    driver.place     = place;
    driver.alloc     = alloc;
    driver.run       = run;
    driver.user_data = user_data;
    ggml_backend_buffer_type_t buft = ggml_backend_sched_get_buffer_type(sched, cpu_of(sched));
    if (!mem->buffer) {
        mem->buffer.reset(ggml_backend_buft_alloc_buffer(buft, COMPUTE_SIZE));
    }
    ggml_backend_buffer_t buffer = mem->buffer.get();
    return ggml_backend_sched_set_driver(sched, &driver) && ggml_backend_sched_set_compute_buffers(sched, buft, &buffer, 1);
}

llama_context_ptr make_context(llama_model * model, arena * mem) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = 256;
    cparams.n_batch         = 64;
    cparams.n_ubatch        = 64;
    cparams.n_seq_max       = 1;
    cparams.n_threads       = 2;
    cparams.n_threads_batch = 2;
    if (mem != nullptr) {
        cparams.cb_sched_new           = install_arena;
        cparams.cb_sched_new_user_data = mem;
    }
    return llama_context_ptr(llama_init_from_model(model, cparams));
}

int check_model(const std::string & path) {
    const std::string name = std::filesystem::path(path).filename().string();

    llama_model_params mparams = llama_model_default_params();
    static ggml_backend_dev_t no_devices[] = { nullptr };
    mparams.devices = no_devices;
    llama_model_ptr model(llama_model_load_from_file(path.c_str(), mparams));
    if (!model) {
        fprintf(stderr, "%s: could not load\n", name.c_str());
        return 1;
    }

    // both contexts have a driver, since a context may build other graphs without one
    arena mem_plain;
    arena mem;
    llama_context_ptr plain = make_context(model.get(), &mem_plain);
    llama_context_ptr late  = make_context(model.get(), &mem);
    if (!plain || !late) {
        fprintf(stderr, "%s: could not create the contexts\n", name.c_str());
        return 1;
    }

    int n_fail = 0;
    const auto check = [&](bool ok, const char * what, int at) {
        if (!ok) {
            printf("  %-24s decode %d: %s  FAIL\n", name.c_str(), at, what);
            ++n_fail;
        }
    };

    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    llama_token   next    = 1;

    check(llama_takes_late_tokens(late.get()), "the architecture takes no late tokens", -1);
    check(!llama_state_late_tokens(late.get(), &next, 1), "late tokens stated before any batch", -1);

    llama_batch_ext_ptr batch(llama_batch_ext_init(late.get()));

    constexpr int N_DECODES = 12;
    int n_held = 0;
    llama_pos n_pos = 0;
    for (int i = 0; i < N_DECODES; ++i) {
        // every other decode is of a known token and then a late one: its graph is held, and its outputs are
        // queued once it ran
        const bool hold = i % 2 == 1;

        const llama_token known = (next = (next*31 + 7) % n_vocab);
        check(llama_decode(plain.get(), llama_batch_get_one(const_cast<llama_token *>(&known), 1)) == 0, "the ordinary decode failed", i);
        llama_token token = known;
        if (hold) {
            token = (next = (next*31 + 7) % n_vocab);
            check(llama_decode(plain.get(), llama_batch_get_one(&token, 1)) == 0, "the ordinary decode failed", i);
        }

        llama_batch_ext_clear(batch.get());
        const auto place = [&](int32_t idx) {
            const llama_pos pos[GGML_MROPE_SECTIONS] = { n_pos++, 0, 0, 0 };
            return idx >= 0 && llama_batch_ext_set_pos(batch.get(), idx, pos) && llama_batch_ext_set_output_logits(batch.get(), idx, true);
        };
        check(place(llama_batch_ext_add_token(batch.get(), 0, known)), "the batch refused the token", i);
        if (hold) {
            check(place(llama_batch_ext_add_late(batch.get(), 0)), "the batch refused the late token", i);
        }

        mem.hold = hold;
        const bool ok = llama_process(late.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
        mem.hold = false;
        check(ok, "failed", i);
        if (!ok) {
            return n_fail;
        }

        const auto same_logits = [&]() {
            return memcmp(llama_get_logits_ith(plain.get(), -1), llama_get_logits_ith(late.get(), -1), n_vocab*sizeof(float)) == 0;
        };
        if (!hold) {
            check(!llama_state_late_tokens(late.get(), &token, 1), "a late token stated for a batch without one", i);
            check(!llama_finish_decode(late.get()), "a decode that entered nothing was finished", i);
            check(same_logits(), "the logits differ", i);
            continue;
        }

        check(mem.held != nullptr, "the graph was not held", i);
        if (mem.held == nullptr) {
            return n_fail;
        }

        const llama_token two[] = { token, token };
        check(!llama_state_late_tokens(late.get(), two, 2), "two tokens stated for one late token", i);
        check(!llama_finish_decode(late.get()), "a decode was finished before its late token was stated", i);

        llama_kept_graph * kept = llama_kept_graph_new(late.get());
        if (kept != nullptr && i == 1) {
            // the graph swapped in did not run the batch
            check(llama_kept_graph_swap(late.get(), kept), "the swap is refused", i);
            check(!llama_state_late_tokens(late.get(), &token, 1), "a token stated into a graph that did not run it", i);
            check(llama_kept_graph_swap(late.get(), kept), "the swap back is refused", i);
        }

        check(llama_state_late_tokens(late.get(), &token, 1), "the late token was not stated", i);

        check(sched_driver_run(mem.held, nullptr) == GGML_STATUS_SUCCESS, "the held graph failed", i);
        mem.held = nullptr;
        ++n_held;

        check(llama_finish_decode(late.get()), "the decode was not finished", i);
        check(!llama_finish_decode(late.get()), "the decode was finished twice", i);
        check(same_logits(), "the held graph's logits differ", i);

        if (kept != nullptr) {
            llama_kept_graph_free(late.get(), kept);
        }
    }

    printf("  %-24s %d of %d tokens decoded late and stated  %s\n", name.c_str(), n_held, N_DECODES,
            n_fail == 0 ? "OK" : "FAIL");
    return n_fail;
}

} // namespace

int main(int argc, char ** argv) {
    std::string models_dir;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--models") == 0 && i + 1 < argc) {
            models_dir = argv[++i];
        } else {
            fprintf(stderr, "usage: %s --models DIR\n", argv[0]);
            return 1;
        }
    }
    if (models_dir.empty() || !std::filesystem::is_directory(models_dir)) {
        fprintf(stderr, "%s: --models must name a directory of generated models\n", argv[0]);
        return 1;
    }

    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    llama_backend_init();

    int n_fail = 0;
    for (const char * file : late_models) {
        const std::filesystem::path path = std::filesystem::path(models_dir) / file;
        if (!std::filesystem::exists(path)) {
            fprintf(stderr, "missing %s\n", path.string().c_str());
            ++n_fail;
            continue;
        }
        n_fail += check_model(path.string());
    }

    llama_backend_free();
    printf("%s\n", n_fail == 0 ? "OK" : "FAIL");
    return n_fail == 0 ? 0 : 1;
}
