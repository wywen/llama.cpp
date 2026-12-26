// Checks that a context swaps graphs with ones its caller keeps (llama_kept_graph_swap).
//
// For generated models, a context whose driver allocates decodes batches of two sizes, the caller swapping in the
// graph it keeps for each size, and an ordinary context decodes the same batches. The logits must be equal bit for
// bit, though both graphs use the same memory, and a graph that fits the batch must be reused although the other
// computed since. A reserve empties the kept graph: each is built again. A context whose driver does not allocate
// keeps no graph.

#include "llama.h"
#include "llama-cpp.h"
#include "../src/llama-ext.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "../ggml/src/ggml-impl.h"
#include "sched-driver.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

const char * const slot_models[] = { "llama-dense.gguf", "qwen3moe-moe.gguf" };

constexpr size_t COMPUTE_SIZE = 64u << 20;

struct arena {
    ggml_backend_buffer_ptr buffer;
    size_t n_allocs = 0;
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
bool alloc(ggml_backend_sched_t sched, ggml_cgraph * graph, bool reserve, void * user_data) {
    auto * mem = static_cast<arena *>(user_data);
    mem->n_allocs += !reserve;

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

bool install_arena(ggml_backend_sched_t sched, llama_context * /*ctx*/, void * user_data) {
    auto * mem = static_cast<arena *>(user_data);
    ggml_backend_sched_driver driver = {};
    driver.place     = place;
    driver.alloc     = alloc;
    driver.run       = sched_driver_run;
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

    arena mem;
    llama_context_ptr plain = make_context(model.get(), nullptr);
    llama_context_ptr slots = make_context(model.get(), &mem);
    if (!plain || !slots) {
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

    check(llama_kept_graph_new(plain.get()) == nullptr, "a kept graph without a driver that allocates", -1);

    // the graph of the size the context does not hold: the context starts with that of size 0
    llama_kept_graph * kept = llama_kept_graph_new(slots.get());
    check(kept != nullptr, "no kept graph", -1);
    if (kept == nullptr) {
        return n_fail;
    }
    int held = 0;

    const int32_t n_vocab    = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const int32_t n_tokens[] = { 1, 5 };
    int32_t       next       = 1;

    constexpr int N_DECODES = 12;
    constexpr int EXPIRE_AT = 6;
    for (int i = 0; i < N_DECODES; ++i) {
        const int size = i % 2;
        if (i == EXPIRE_AT) {
            // a reserve moves nothing here, and still no graph allocated before it may be reused
            llama_set_embeddings_layer_inp(slots.get(), 0, false);
            check(llama_sched_reserve_now(slots.get()), "the reserve failed", i);
            check(llama_kept_graph_size(slots.get(), kept) == 0, "an expired kept graph holds memory", i);
        }

        std::vector<llama_token> tokens(n_tokens[size]);
        for (llama_token & token : tokens) {
            token = (next = (next*31 + 7) % n_vocab);
        }

        if (size != held) {
            check(llama_kept_graph_swap(slots.get(), kept), "the swap is refused", i);
            held = size;
        }
        const size_t before = mem.n_allocs;
        const bool   ok     = llama_decode(plain.get(), llama_batch_get_one(tokens.data(), (int32_t) tokens.size())) == 0 &&
                              llama_decode(slots.get(), llama_batch_get_one(tokens.data(), (int32_t) tokens.size())) == 0;
        check(ok, "failed", i);
        if (!ok) {
            llama_kept_graph_free(slots.get(), kept);
            return n_fail;
        }

        const bool first = i % EXPIRE_AT < 2;
        check(mem.n_allocs - before == (first ? 1u : 0u), first ? "the graph was not built" : "the kept graph was built again", i);
        check(memcmp(llama_get_logits_ith(plain.get(), -1), llama_get_logits_ith(slots.get(), -1), n_vocab*sizeof(float)) == 0,
                "the logits differ", i);
    }

    check(llama_kept_graph_size(slots.get(), kept) > 0, "a kept graph holds no memory", N_DECODES);
    printf("  %-24s %zu graphs allocated in %d decodes, graphs of %zu and %zu bytes  %s\n", name.c_str(), mem.n_allocs, N_DECODES,
            llama_kept_graph_size(slots.get(), nullptr), llama_kept_graph_size(slots.get(), kept), n_fail == 0 ? "OK" : "FAIL");
    llama_kept_graph_free(slots.get(), kept);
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
    for (const char * file : slot_models) {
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
