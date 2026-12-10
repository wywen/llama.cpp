// Checks that llama_context_params::layer_name_base renumbers every layer a context names.
//
// For each generated model below, on the CPU, a memory plan, a context and a graph reserve with a base of
// kBase name each layer il as il + kBase: the memory's tensors (<name>_l<il>) and the plan's il of each, the il
// cb_memory_buft receives, and the graph's nodes (<name>-<il>). With a base of 0 they keep the model's numbers.

#include "llama.h"
#include "llama-cpp.h"

#include "../src/llama-ext.h"

#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kBase = 40;

const char * const models[] = { "llama-dense.gguf", "qwen35-dense.gguf" };

// the layer a name ends with after `sep` (cache_k_l3 -> 3 with sep "_l", attn_norm-3 -> 3 with sep "-"), or -1
int32_t named_layer(const char * name, const char * sep) {
    const char * at = strstr(name, sep);
    for (const char * next = at; next != nullptr; next = strstr(next + 1, sep)) {
        at = next;
    }
    if (at == nullptr || at[strlen(sep)] == '\0') {
        return -1;
    }
    char * end = nullptr;
    const long il = strtol(at + strlen(sep), &end, 10);
    return *end == '\0' && il >= 0 ? (int32_t) il : -1;
}

// the plan's layered tensors, by name, with the il the plan records for each
std::map<std::string, int32_t> planned_layers(const llama_model * model, llama_context_params params) {
    std::map<std::string, int32_t> res;
    for (const llama_memory_plan_buffer & buf : llama_model_memory_plan(model, params).buffers) {
        for (const llama_memory_plan_tensor & t : buf.tensors) {
            if (t.il >= 0) {
                res[t.name] = t.il;
            }
        }
    }
    return res;
}

struct callback_layers {
    int32_t lowest = -1;
};

ggml_backend_buffer_type_t note_layer(
        llama_memory_plan_buffer_kind, int32_t il, const char *, ggml_backend_buffer_type_t buft, void * user_data) {
    auto * seen = static_cast<callback_layers *>(user_data);
    if (il >= 0 && (seen->lowest < 0 || il < seen->lowest)) {
        seen->lowest = il;
    }
    return buft;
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

    int failures = 0;
    const auto fail = [&](const std::string & what) {
        fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    };
    for (const char * file : models) {
        llama_model_params mparams = llama_model_default_params();
        static ggml_backend_dev_t no_devices[] = { nullptr };
        mparams.devices = no_devices;
        llama_model_ptr model(llama_model_load_from_file((std::filesystem::path(models_dir) / file).c_str(), mparams));
        if (!model) {
            fail(std::string(file) + ": could not load");
            continue;
        }
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx    = 512;
        cparams.n_batch  = 64;
        cparams.n_ubatch = 64;

        const std::map<std::string, int32_t> own = planned_layers(model.get(), cparams);
        cparams.layer_name_base = kBase;
        const std::map<std::string, int32_t> based = planned_layers(model.get(), cparams);
        if (own.empty() || own.size() != based.size()) {
            fail(std::string(file) + ": the plans name " + std::to_string(own.size()) + " and " +
                 std::to_string(based.size()) + " layered tensors");
        }
        for (const auto & [name, il] : own) {
            const std::string stem = name.substr(0, name.rfind("_l"));
            const std::string renamed = stem + "_l" + std::to_string(il + kBase);
            const auto it = based.find(renamed);
            if (it == based.end() || it->second != (int32_t) (il + kBase)) {
                fail(std::string(file) + ": " + name + " is not planned as " + renamed);
            }
        }

        callback_layers seen;
        cparams.cb_memory_buft           = note_layer;
        cparams.cb_memory_buft_user_data = &seen;
        llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
        if (!ctx) {
            fail(std::string(file) + ": could not create a context");
            continue;
        }
        if (seen.lowest < (int32_t) kBase) {
            fail(std::string(file) + ": cb_memory_buft received layer " + std::to_string(seen.lowest));
        }
        ggml_cgraph * gf = llama_graph_reserve(ctx.get(), 8, 1, 0);
        if (gf == nullptr) {
            fail(std::string(file) + ": the reserve failed");
            continue;
        }
        int named = 0;
        int caches = 0;
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            const ggml_tensor * node = ggml_graph_node(gf, i);
            const int32_t il = named_layer(ggml_get_name(node), "-");
            if (il >= 0) {
                ++named;
                if (il < (int32_t) kBase) {
                    fail(std::string(file) + ": node " + ggml_get_name(node) + " keeps the model's layer");
                }
            }
            for (int s = 0; s < GGML_MAX_SRC && node->src[s] != nullptr; ++s) {
                // a view of a cache is named after it: "cache_k_l3 (view) (permuted)"
                const std::string src  = ggml_get_name(node->src[s]);
                const std::string leaf = src.substr(0, src.find(' '));
                if (leaf.rfind("cache_k_l", 0) == 0) {
                    ++caches;
                    if (named_layer(leaf.c_str(), "_l") < (int32_t) kBase) {
                        fail(std::string(file) + ": node " + ggml_get_name(node) + " reads " + src);
                    }
                }
            }
        }
        if (named == 0 || caches == 0) {
            fail(std::string(file) + ": the graph names no layer or reads no cache");
        }
        printf("ok: %s\n", file);
    }
    llama_backend_free();
    return failures == 0 ? 0 : 1;
}
