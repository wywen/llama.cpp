#include "llama-memory-alloc.h"

#include "llama-memory.h"

#include "ggml-alloc.h"

#include <cstdlib>
#include <cstring>
#include <string>

static thread_local llama_memory_alloc_recorder * memory_alloc_recorder = nullptr;
static thread_local llama_memory_buft_params      memory_buft_params;

llama_memory_alloc_recorder::llama_memory_alloc_recorder(llama_memory_alloc_mode mode) :
    mode(mode), outer(memory_alloc_recorder) {
    memory_alloc_recorder = this;
}

llama_memory_alloc_recorder::~llama_memory_alloc_recorder() {
    memory_alloc_recorder = outer;
}

bool llama_memory_alloc_planning() {
    return memory_alloc_recorder != nullptr && memory_alloc_recorder->mode == llama_memory_alloc_mode::plan;
}

static int32_t llama_memory_tensor_layer(const char * name) {
    const char * sep = strrchr(name, '_');
    if (sep == nullptr || sep[1] != 'l' || sep[2] == '\0') {
        return -1;
    }

    char * end = nullptr;
    const long il = strtol(sep + 2, &end, 10);
    if (*end != '\0' || il < 0) {
        return -1;
    }

    return (int32_t) il;
}

// renumbers each tensor named for a layer (<name>_l<il>) by the scope's layer_name_base, before allocation, so that the
// buffer type and the plan see the numbers the context's graphs name
static void llama_memory_rebase_tensor_names(ggml_context * ctx, uint32_t base) {
    if (base == 0) {
        return;
    }
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        const std::string name = ggml_get_name(t);
        const int32_t il = llama_memory_tensor_layer(name.c_str());
        if (il < 0) {
            continue;
        }
        const size_t sep = name.rfind('_');
        ggml_format_name(t, "%s_l%u", name.substr(0, sep).c_str(), (uint32_t) il + base);
    }
}

static std::vector<llama_memory_plan_tensor> llama_memory_storage_tensors(ggml_context * ctx) {
    std::vector<llama_memory_plan_tensor> res;

    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        // the same tensors ggml_backend_alloc_ctx_tensors_from_buft places in the buffer
        if (t->data != nullptr || t->view_src != nullptr) {
            continue;
        }

        llama_memory_plan_tensor & rec = res.emplace_back();
        rec.name   = ggml_get_name(t);
        rec.il     = llama_memory_tensor_layer(rec.name.c_str());
        rec.type   = t->type;
        rec.nbytes = ggml_nbytes(t);
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            rec.ne[i] = t->ne[i];
            rec.nb[i] = t->nb[i];
        }
    }

    return res;
}

ggml_backend_buffer_ptr llama_memory_alloc_buffer(
        ggml_context                  * ctx,
        ggml_backend_buffer_type_t      buft,
        bool                            no_alloc,
        llama_memory_plan_buffer_kind   kind,
        const char                    * name) {
    llama_memory_rebase_tensor_names(ctx, memory_buft_params.layer_name_base);

    llama_memory_alloc_recorder * recorder = memory_alloc_recorder;
    if (recorder == nullptr) {
        return llama_memory_bufs::alloc_buf(ctx, buft, no_alloc, name);
    }

    // the storage-owning tensors are only distinguishable before allocation assigns their data
    std::vector<llama_memory_plan_tensor> tensors = llama_memory_storage_tensors(ctx);

    ggml_backend_buffer_ptr buf = llama_memory_bufs::alloc_buf(ctx, buft, no_alloc, name);

    recorder->recorded.push_back({
        /*.kind    =*/ kind,
        /*.buft    =*/ buft,
        // as llama_memory_bufs::memory_breakdown reports it
        /*.size    =*/ no_alloc ? ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, buft) : ggml_backend_buffer_get_size(buf.get()),
        /*.tensors =*/ std::move(tensors),
    });

    return buf;
}


llama_memory_buft_scope::llama_memory_buft_scope(const llama_memory_buft_params & params) : outer(memory_buft_params) {
    memory_buft_params = params;
}

llama_memory_buft_scope::~llama_memory_buft_scope() {
    memory_buft_params = outer;
}

const llama_memory_buft_params & llama_memory_buft_scope::current() {
    return memory_buft_params;
}

ggml_backend_buffer_type_t llama_memory_buft(
        llama_memory_plan_buffer_kind kind, int32_t il, const char * tag, ggml_backend_buffer_type_t buft) {
    const llama_memory_buft_params & params = memory_buft_params;
    if (params.buft == nullptr) {
        return buft;
    }
    const int32_t named = il >= 0 ? il + (int32_t) params.layer_name_base : il;
    ggml_backend_buffer_type_t res = params.buft(kind, named, tag, buft, params.buft_user_data);
    return res != nullptr ? res : buft;
}
