// Checks what a caller that plans a context's graphs ahead relies on, on the CPU, with the generated models.
//
// With llama_context_params::fixed_output_graph, a ubatch runs the same nodes whichever of its tokens output: none, the
// first, the last or all. Without it DeepSeek V4.1 does not, so the comparison is known to tell. The last token's
// logits do not depend on what else outputs.
//
// A graph names the memory's tensors as the memory plan does.

#include "llama.h"
#include "llama-cpp.h"

#include "../src/llama-ext.h"

#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

namespace {

constexpr int32_t kTokens = 64;

enum class outputs { none, first, last, all };

struct decoded {
    std::vector<std::string> nodes;
    std::vector<float>       last_logits;
};

bool note_node(ggml_tensor * t, bool ask, void * user_data) {
    if (ask) {
        static_cast<std::vector<std::string> *>(user_data)->push_back(std::string(ggml_op_name(t->op)) + " " + t->name);
    }
    return false;
}

bool decode(llama_model * model, bool fixed, outputs which, decoded & out) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx              = 256;
    cparams.n_batch            = kTokens;
    cparams.n_ubatch           = kTokens;
    cparams.fixed_output_graph = fixed;
    cparams.cb_eval            = note_node;
    cparams.cb_eval_user_data  = &out.nodes;
    llama_context_ptr ctx(llama_init_from_model(model, cparams));
    if (!ctx) {
        return false;
    }
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    llama_batch batch = llama_batch_init(kTokens, 0, 1);
    bool ok = true;
    for (int32_t first = 0; ok && first < 2*kTokens; first += kTokens) {
        batch.n_tokens = kTokens;
        for (int32_t i = 0; i < kTokens; ++i) {
            batch.token[i]     = ((first + i)*7 + 3) % n_vocab;
            batch.pos[i]       = first + i;
            batch.n_seq_id[i]  = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i]    = which == outputs::all || (which == outputs::first && i == 0) ||
                                 (which == outputs::last && i + 1 == kTokens);
        }
        out.nodes.clear();
        ok = llama_decode(ctx.get(), batch) == 0;
    }
    if (ok && (which == outputs::last || which == outputs::all)) {
        const float * logits = llama_get_logits_ith(ctx.get(), kTokens - 1);
        out.last_logits.assign(logits, logits + n_vocab);
    }
    llama_batch_free(batch);
    return ok;
}

double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    double err = 0.0;
    double ref = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        err += (a[i] - b[i])*(double) (a[i] - b[i]);
        ref += a[i]*(double) a[i];
    }
    return err/ref;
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
    const auto load = [&](const char * file) {
        llama_model_params mparams = llama_model_default_params();
        static ggml_backend_dev_t no_devices[] = { nullptr };
        mparams.devices = no_devices;
        llama_model_ptr model(llama_model_load_from_file((std::filesystem::path(models_dir) / file).c_str(), mparams));
        if (!model) {
            fail(std::string(file) + ": could not load");
        }
        return model;
    };

    if (llama_model_ptr model = load("deepseek41-moe.gguf")) {
        decoded all;
        decoded last;
        decoded some;
        if (!decode(model.get(), true, outputs::all, all) || !decode(model.get(), true, outputs::last, last)) {
            fail("deepseek41: could not decode");
        } else {
            if (last.nodes != all.nodes) {
                fail("deepseek41: outputting the last token alone runs other nodes");
            }
            const double err = nmse(all.last_logits, last.last_logits);
            if (!(err < 1e-10)) {
                fail("deepseek41: the last token's logits depend on what else outputs, nmse " + std::to_string(err));
            }
        }
        for (const outputs which : { outputs::none, outputs::first }) {
            if (!decode(model.get(), true, which, some) || some.nodes != all.nodes) {
                fail("deepseek41: outputting the first token or none runs other nodes");
            }
        }
        if (!decode(model.get(), false, outputs::none, some) || some.nodes == all.nodes) {
            fail("deepseek41: the graph is the same without fixed_output_graph, so this test tells nothing");
        }
    }

    if (llama_model_ptr model = load("kimi-linear-moe.gguf")) {
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx    = 256;
        cparams.n_batch  = kTokens;
        cparams.n_ubatch = kTokens;
        std::set<std::string> planned;
        for (const llama_memory_plan_buffer & buf : llama_model_memory_plan(model.get(), cparams).buffers) {
            for (const llama_memory_plan_tensor & t : buf.tensors) {
                if (t.nbytes > 0) {
                    planned.insert(t.name);
                }
            }
        }
        llama_context_ptr ctx(llama_init_from_model(model.get(), cparams));
        ggml_cgraph * gf = ctx ? llama_graph_reserve(ctx.get(), kTokens, 1, 1) : nullptr;
        if (gf == nullptr || planned.empty()) {
            fail("kimi-linear: no graph or no memory plan");
        } else {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                for (const ggml_tensor * src : ggml_graph_node(gf, i)->src) {
                    if (src != nullptr) {
                        planned.erase((src->view_src ? src->view_src : src)->name);
                    }
                }
            }
            for (const std::string & name : planned) {
                fail("kimi-linear: no node reads the memory's " + name + " by that name");
            }
        }
    }
    llama_backend_free();
    if (failures == 0) {
        printf("ok\n");
    }
    return failures == 0 ? 0 : 1;
}
