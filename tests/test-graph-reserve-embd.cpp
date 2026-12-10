// Checks that llama_graph_reserve_embd reserves the graph decode builds for a batch of embedding rows.
//
// For every generated model of the architectures below, on the CPU, a token reserve computes the lookup of its tokens
// in the token embedding (a GET_ROWS of token_embd.weight), and an embedding reserve of the same shape, plain and at an
// extent, builds that lookup without computing it: the graph selects its F32 input of the model's input width per
// token instead (ggml_build_forward_select).

#include "llama.h"
#include "llama-cpp.h"

#include "../src/llama-ext.h"

#include "ggml.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace {

const char * const reserve_archs[] = { "qwen35", "qwen35moe" };

bool is_reserve_arch(const std::string & file) {
    return std::any_of(std::begin(reserve_archs), std::end(reserve_archs), [&](const char * arch) {
        return file.rfind(std::string(arch) + "-", 0) == 0;
    });
}

bool ends_with(const std::string & s, const std::string & suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// whether gf computes a lookup of rows in the token embedding
bool looks_up_tokens(ggml_cgraph * gf) {
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->op == GGML_OP_GET_ROWS && (node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && node->src[0] != nullptr &&
            strcmp(ggml_get_name(node->src[0]), "token_embd.weight") == 0) {
            return true;
        }
    }
    return false;
}

// whether gf reads an F32 input of n_embd floats for each of n_tokens rows
bool reads_embedding_rows(ggml_cgraph * gf, int64_t n_embd, int64_t n_tokens) {
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);
        for (int s = 0; s < GGML_MAX_SRC && node->src[s] != nullptr; ++s) {
            const ggml_tensor * src = node->src[s];
            if ((src->flags & GGML_TENSOR_FLAG_INPUT) != 0 && src->type == GGML_TYPE_F32 && src->ne[0] == n_embd &&
                src->ne[1] == n_tokens) {
                return true;
            }
        }
    }
    return false;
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

    std::vector<std::string> files;
    for (const auto & entry : std::filesystem::directory_iterator(models_dir)) {
        const std::string file = entry.path().filename().string();
        if (entry.is_regular_file() && ends_with(file, ".gguf") && is_reserve_arch(file) &&
            file.find("-only") == std::string::npos) {
            files.push_back(file);
        }
    }
    std::sort(files.begin(), files.end());

    int failures = 0;
    const auto fail = [&](const std::string & what) {
        fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    };
    for (const std::string & file : files) {
        llama_model_params mparams = llama_model_default_params();
        static ggml_backend_dev_t no_devices[] = { nullptr };
        mparams.devices = no_devices;
        llama_model_ptr model(llama_model_load_from_file((std::filesystem::path(models_dir) / file).c_str(), mparams));
        if (!model) {
            fail(file + ": could not load");
            continue;
        }
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx   = 512;
        cparams.n_batch = 64;
        cparams.n_ubatch = 64;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
        if (!ctx) {
            fail(file + ": could not create a context");
            continue;
        }
        const int64_t  n_embd   = llama_model_n_embd_inp(model.get());
        const uint32_t n_tokens = 8;

        ggml_cgraph * tokens = llama_graph_reserve(ctx.get(), n_tokens, 1, 0);
        if (tokens == nullptr || !looks_up_tokens(tokens)) {
            fail(file + ": a token reserve looks up no token embedding");
        }
        ggml_cgraph * embd = llama_graph_reserve_embd(ctx.get(), n_tokens, 1, 0);
        if (embd == nullptr) {
            fail(file + ": the embedding reserve failed");
            continue;
        }
        if (looks_up_tokens(embd)) {
            fail(file + ": an embedding reserve looks up the token embedding");
        }
        if (!reads_embedding_rows(embd, n_embd, n_tokens)) {
            fail(file + ": an embedding reserve reads no row of the model's input width per token");
        }
        ggml_cgraph * extent = llama_graph_reserve_embd_extent(ctx.get(), n_tokens, 1, 0, 256);
        if (extent != nullptr && looks_up_tokens(extent)) {
            fail(file + ": an embedding reserve at an extent looks up the token embedding");
        }
        printf("ok: %s\n", file.c_str());
    }
    if (files.empty()) {
        fail("no generated model of a reserve architecture");
    }
    llama_backend_free();
    return failures == 0 ? 0 : 1;
}
