// checks the tensors that a caller claims (llama_model_params.claimed_tensors):
//   - a NO_DATA tensor is created as metadata at its natural shape and strides, with no buffer and no data, also where
//     it is declared (llama_model_params.declared_tensors); a NOT_CREATED tensor is never created
//   - the range of a claimed tensor is not kept mapped, and loading still reaches its end: the claimed bytes are not
//     among the bytes that loading reports progress over
//   - bad claims are refused, and the MoE cache is refused with tensors claimed with no data
// and the buffer types whose tensors the caller fills (llama_model_params.alloc_only_bufts), on a device whose buffers
// have no access, so that any read or write of their data faults:
//   - without mmap, the tensors placed there are allocated and never read, the other tensors hold the file's bytes,
//     the token embeddings duplicated as the output there are apart from the loaded ones, the load reaches its end
//     also when every tensor is alloc-only, and no file is mapped
//   - with mlock, the alloc-only buffers are not locked; with mmap, the weights only they hold are unmapped
//   - bad lists are refused
//
// the models are the MoE models written by test-llama-archs (-o <dir>)

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"

// the test checks whether the model has tensors claimed with no data
#include "../src/llama-model.h"
// the alloc-only buffer type and its device
#include "../ggml/src/ggml-backend-impl.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <regex>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef _WIN32
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifdef __APPLE__
#include <libproc.h>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#endif

#ifdef __linux__
#include <sys/sysmacros.h>
#include <fstream>
#include <sstream>
#endif

static std::string g_log;

struct checker {
    int n_fail = 0;

    void operator()(bool ok, const std::string & what) {
        printf("  %-100s %s\n", what.c_str(), ok ? "OK" : "FAIL");
        n_fail += ok ? 0 : 1;
    }
};

// a tensor of a model file
struct file_tensor {
    std::string name;
    ggml_type   type;
    int64_t     ne[GGML_MAX_DIMS];
    size_t      offs;   // from the start of the file
    size_t      nbytes;
};

static std::vector<file_tensor> read_file_tensors(const std::string & path) {
    ggml_context * meta = nullptr;
    gguf_context_ptr ctx(gguf_init_from_file(path.c_str(), { /*.no_alloc =*/ true, /*.ctx =*/ &meta }));
    if (!ctx) {
        throw std::runtime_error("failed to read " + path);
    }
    ggml_context_ptr meta_ptr(meta);

    std::vector<file_tensor> res;
    for (int64_t i = 0; i < gguf_get_n_tensors(ctx.get()); ++i) {
        const char * name = gguf_get_tensor_name(ctx.get(), i);
        const ggml_tensor * t = ggml_get_tensor(meta, name);
        file_tensor ft;
        ft.name   = name;
        ft.type   = t->type;
        std::copy(t->ne, t->ne + GGML_MAX_DIMS, ft.ne);
        ft.offs   = gguf_get_data_offset(ctx.get()) + gguf_get_tensor_offset(ctx.get(), i);
        ft.nbytes = ggml_nbytes(t);
        res.push_back(ft);
    }
    return res;
}

static const file_tensor * find(const std::vector<file_tensor> & tensors, const std::string & name) {
    for (const auto & ft : tensors) {
        if (ft.name == name) {
            return &ft;
        }
    }
    return nullptr;
}

// writes the model at path without the tensor 'removed', and, if 'extra' is set, with a copy of its data named 'extra',
// which the model does not use
static void write_derived(const std::string & path, const std::string & removed, const char * extra, const std::string & out) {
    ggml_context * data = nullptr;
    gguf_context_ptr src(gguf_init_from_file(path.c_str(), { /*.no_alloc =*/ false, /*.ctx =*/ &data }));
    if (!src) {
        throw std::runtime_error("failed to read " + path);
    }
    ggml_context_ptr data_ptr(data);

    gguf_context_ptr dst(gguf_init_empty());
    gguf_set_kv(dst.get(), src.get());
    for (int64_t i = 0; i < gguf_get_n_tensors(src.get()); ++i) {
        const char * name = gguf_get_tensor_name(src.get(), i);
        if (removed != name) {
            gguf_add_tensor(dst.get(), ggml_get_tensor(data, name));
        }
    }

    const ggml_tensor * rm = ggml_get_tensor(data, removed.c_str());
    ggml_context_ptr extra_ctx(ggml_init({ /*.mem_size =*/ ggml_tensor_overhead() + ggml_nbytes(rm) + 1024, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ false }));
    if (extra != nullptr) {
        ggml_tensor * t_extra = ggml_dup_tensor(extra_ctx.get(), rm);
        memcpy(t_extra->data, rm->data, ggml_nbytes(rm));
        ggml_set_name(t_extra, extra);
        gguf_add_tensor(dst.get(), t_extra);
    }

    if (!gguf_write_to_file(dst.get(), out.c_str(), false)) {
        throw std::runtime_error("failed to write " + out);
    }
}

struct load_result {
    llama_model_ptr model;
    float last_progress = -1.0f;
    float max_progress  = -1.0f;
};

static bool on_progress(float progress, void * ud) {
    auto * res = (load_result *) ud;
    res->last_progress = progress;
    res->max_progress  = std::max(res->max_progress, progress);
    return true;
}

// loads on the CPU, mapped and locked: the claimed ranges must stay out of the lock and be unmapped after the load
static void load_model(load_result & res, const std::string & path, const std::function<void(llama_model_params &)> & set_params) {
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers                = 0;
    mparams.load_mode                   = LLAMA_LOAD_MODE_MMAP_MLOCK;
    mparams.progress_callback           = on_progress;
    mparams.progress_callback_user_data = &res;
    if (set_params) {
        set_params(mparams);
    }
    g_log.clear();
    res.model.reset(llama_model_load_from_file(path.c_str(), mparams));
}

static bool refused(const std::string & path, const std::function<void(llama_model_params &)> & set_params, const char * message) {
    load_result res;
    load_model(res, path, set_params);
    return !res.model && g_log.find(message) != std::string::npos;
}

static bool has_natural_strides(const ggml_tensor * t) {
    return t->nb[0] == ggml_type_size(t->type) &&
        t->nb[1] == ggml_row_size(t->type, t->ne[0]) &&
        t->nb[2] == t->nb[1]*t->ne[1] &&
        t->nb[3] == t->nb[2]*t->ne[2];
}

// the tensor of the model named like ft, with ft's type and shape, natural strides, no buffer and no data
static bool is_no_data(const llama_model * model, const file_tensor & ft) {
    const ggml_tensor * t = llama_model_get_tensor(model, ft.name.c_str());
    return t != nullptr && t->type == ft.type && std::equal(ft.ne, ft.ne + GGML_MAX_DIMS, t->ne) &&
        has_natural_strides(t) && t->buffer == nullptr && t->data == nullptr && t->view_src == nullptr;
}

static bool loads_to_the_end(const load_result & res) {
    return res.last_progress == 1.0f && res.max_progress <= 1.0f;
}

#ifndef _WIN32
// whether the page that holds p is mapped in the process
static bool page_is_mapped(const uint8_t * p) {
    const uintptr_t page = (uintptr_t) sysconf(_SC_PAGESIZE);
    return msync((void *) ((uintptr_t) p / page * page), (size_t) page, MS_ASYNC) == 0;
}

// checks that the file ranges of 'claimed' are unmapped after the load, against the mapping that holds the loaded
// tensor 'anchor' (a CPU tensor wrapped in place in the mapping)
static void check_unmapped(const llama_model * model, const file_tensor & anchor, const std::vector<const file_tensor *> & claimed,
        const std::string & label, checker & check) {
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);

    const ggml_tensor * t = llama_model_get_tensor(model, anchor.name.c_str());
    const uint8_t * base = t != nullptr && t->data != nullptr ? (const uint8_t *) t->data - anchor.offs : nullptr;
    const bool found = base != nullptr && (uintptr_t) base % page == 0 && page_is_mapped((const uint8_t *) t->data);
    check(found, label + ": the loaded tensor " + anchor.name + " lies in the mapping of the file");
    if (!found) {
        return;
    }

    size_t n_pages  = 0;
    bool   unmapped = true;
    for (const file_tensor * ft : claimed) {
        const size_t first = (ft->offs + page - 1)/page*page;
        const size_t last  = (ft->offs + ft->nbytes)/page*page;
        for (size_t offs = first; offs < last; offs += page) {
            unmapped = unmapped && !page_is_mapped(base + offs);
            n_pages++;
        }
    }
    if (n_pages == 0) {
        printf("  %-100s SKIP\n", (label + ": no claimed range holds a whole page").c_str());
        return;
    }
    check(unmapped, label + ": the " + std::to_string(n_pages) + " whole pages of the claimed ranges are unmapped");
}
#endif

static void test_model(const std::string & dir, const std::string & name, checker & check) {
    const std::string path = dir + "/" + name;
    const std::string stem = std::filesystem::path(path).stem().string();
    printf("%s\n", stem.c_str());

    const std::vector<file_tensor> tensors = read_file_tensors(path);
    const std::regex expert_weight(R"(^blk\.\d+\.ffn_(gate|up|gate_up|down)_exps\.weight$)");
    std::vector<const file_tensor *> experts;
    for (const auto & ft : tensors) {
        if (std::regex_match(ft.name, expert_weight)) {
            experts.push_back(&ft);
        }
    }
    const file_tensor * anchor = find(tensors, "output_norm.weight");
    if (experts.empty() || anchor == nullptr) {
        throw std::runtime_error("the model has no expert weights or no output_norm.weight");
    }
    const std::string e0 = experts.front()->name;

    // a stock load
    {
        load_result res;
        load_model(res, path, nullptr);
        check(res.model && !res.model->has_no_data_tensors() && loads_to_the_end(res),
            stem + ": a stock load reaches its end, without tensors claimed with no data");
    }

    // every expert weight claimed with no data
    {
        std::vector<llama_tensor_claim> claims;
        for (const file_tensor * ft : experts) {
            claims.push_back({ ft->name.c_str(), LLAMA_TENSOR_CLAIM_NO_DATA });
        }
        // a repeated claim with the same flags is accepted
        claims.push_back({ e0.c_str(), LLAMA_TENSOR_CLAIM_NO_DATA });

        load_result res;
        load_model(res, path, [&](llama_model_params & p) { p.claimed_tensors = claims.data(); p.n_claimed_tensors = claims.size(); });
        check((bool) res.model, stem + ": loads with " + std::to_string(experts.size()) + " expert weights claimed with no data");
        if (!res.model) {
            fprintf(stderr, "%s", g_log.c_str());
            return;
        }

        bool all_no_data = true;
        for (const file_tensor * ft : experts) {
            all_no_data = all_no_data && is_no_data(res.model.get(), *ft);
        }
        check(all_no_data, stem + ": each one is metadata at the file's shape and natural strides, with no buffer and no data");
        check(res.model->has_no_data_tensors(), stem + ": the model has tensors claimed with no data");
        check(loads_to_the_end(res), stem + ": the load reaches its end without the claimed bytes");
#ifndef _WIN32
        check_unmapped(res.model.get(), *anchor, experts, stem, check);
#endif

        // the MoE cache reads the expert weights' data, which the model does not hold
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx          = 0;
        cparams.n_ubatch       = 64;
        cparams.moe_cache_size = 1024*1024;
        g_log.clear();
        llama_context_ptr lctx(llama_init_from_model(res.model.get(), cparams));
        check(!lctx && g_log.find("MoE cache cannot be used") != std::string::npos,
            stem + ": the MoE cache is refused with tensors claimed with no data");
    }

    // a declared tensor claimed with no data, and a tensor of the files that the model does not use, claimed as never
    // created: the file holds the extra tensor in place of the declared one
    {
        const file_tensor & removed = *experts.front();
        const char * extra = "claims.extra.weight";
        const std::string derived = dir + "/" + stem + "-claims.gguf";
        write_derived(path, removed.name, extra, derived);
        const std::vector<file_tensor> derived_tensors = read_file_tensors(derived);
        const file_tensor * extra_ft  = find(derived_tensors, extra);
        const file_tensor * anchor_ft = find(derived_tensors, anchor->name);

        llama_tensor_decl decl = { removed.name.c_str(), removed.type, {} };
        std::copy(removed.ne, removed.ne + GGML_MAX_DIMS, decl.ne);
        const llama_tensor_claim both[] = {
            { removed.name.c_str(), LLAMA_TENSOR_CLAIM_NO_DATA },
            { extra,                LLAMA_TENSOR_CLAIM_NOT_CREATED },
        };

        {
            load_result res;
            load_model(res, derived, [&](llama_model_params & p) {
                p.declared_tensors = &decl; p.n_declared_tensors = 1;
                p.claimed_tensors = both; p.n_claimed_tensors = 2;
            });
            check((bool) res.model, stem + ": loads with a declared tensor claimed with no data and an unused tensor claimed");
            if (res.model) {
                check(is_no_data(res.model.get(), removed), stem + ": the declared tensor is metadata at its natural strides, with no buffer and no data");
                check(llama_model_get_tensor(res.model.get(), extra) == nullptr, stem + ": the tensor claimed as never created is not in the model");
                check(loads_to_the_end(res), stem + ": the load reaches its end without the declared and claimed bytes");
#ifndef _WIN32
                check_unmapped(res.model.get(), *anchor_ft, { extra_ft }, stem + " (derived)", check);
#endif
            } else {
                fprintf(stderr, "%s", g_log.c_str());
            }
        }

        const struct {
            const char * what;
            const char * message;
            std::function<void(llama_model_params &)> set;
        } cases[] = {
            { "an unused tensor of the files that is not claimed", "wrong number of tensors", [&](llama_model_params & p) {
                p.declared_tensors = &decl; p.n_declared_tensors = 1; p.claimed_tensors = both; p.n_claimed_tensors = 1; } },
            { "a declared tensor that is not claimed", "not claimed with no data", [&](llama_model_params & p) {
                p.declared_tensors = &decl; p.n_declared_tensors = 1; p.claimed_tensors = both + 1; p.n_claimed_tensors = 1; } },
        };
        for (const auto & c : cases) {
            check(refused(derived, c.set, c.message), stem + ": " + c.what + " is refused");
        }

        const llama_tensor_claim plain[] = { { removed.name.c_str(), LLAMA_TENSOR_CLAIM_NOT_CREATED }, both[1] };
        check(refused(derived, [&](llama_model_params & p) {
                p.declared_tensors = &decl; p.n_declared_tensors = 1; p.claimed_tensors = plain; p.n_claimed_tensors = 2; },
            "declared, but not claimed with no data"), stem + ": a declared tensor claimed as never created is refused");

        std::filesystem::remove(derived);
    }

    // bad claims and declarations of the stock file
    {
        const llama_tensor_decl in_files = { "token_embd.weight", GGML_TYPE_F32, { 1, 1, 1, 1 } };
        const llama_tensor_decl stray    = { "stray.weight",      GGML_TYPE_F32, { 32, 1, 1, 1 } };
        const llama_tensor_claim created[]   = { { e0.c_str(), LLAMA_TENSOR_CLAIM_NOT_CREATED } };
        const llama_tensor_claim missing[]   = { { "no.such.weight", LLAMA_TENSOR_CLAIM_NO_DATA } };
        const llama_tensor_claim unknown[]   = { { e0.c_str(), 1u << 1 } };
        const llama_tensor_claim conflict[]  = { { e0.c_str(), LLAMA_TENSOR_CLAIM_NO_DATA }, { e0.c_str(), LLAMA_TENSOR_CLAIM_NOT_CREATED } };
        const auto claim = [](const llama_tensor_claim * c, size_t n) {
            return [c, n](llama_model_params & p) { p.claimed_tensors = c; p.n_claimed_tensors = n; };
        };
        const struct {
            const char * what;
            const char * message;
            std::function<void(llama_model_params &)> set;
        } cases[] = {
            { "a tensor claimed as never created that the model creates", "but the model creates it", claim(created, 1) },
            { "a claimed tensor not in the files", "not in the model files", claim(missing, 1) },
            { "a claim with an unknown flag", "unknown flags", claim(unknown, 1) },
            { "a tensor claimed twice with different flags", "claimed twice with different flags", claim(conflict, 2) },
            { "a declared tensor of the files", "already in the model files", [&](llama_model_params & p) { p.declared_tensors = &in_files; p.n_declared_tensors = 1; } },
            { "a declared tensor the model does not use", "wrong number of tensors", [&](llama_model_params & p) { p.declared_tensors = &stray; p.n_declared_tensors = 1; } },
        };
        for (const auto & c : cases) {
            check(refused(path, c.set, c.message), stem + ": " + c.what + " is refused");
        }

        // without an output weight, the model creates the token embeddings again as the output
        if (find(tensors, "output.weight") == nullptr) {
            const llama_tensor_claim embd[] = { { "token_embd.weight", LLAMA_TENSOR_CLAIM_NO_DATA } };
            check(refused(path, claim(embd, 1), "creates it as a duplicate"), stem + ": a duplicated tensor claimed with no data is refused");
        }
    }
}

#ifndef _WIN32
//
// the alloc-only buffer type: host memory with no access, on a device of its own that takes every op, as a GPU whose
// weights the caller fills would
//

// map the buffers read-write (untouched) in place of no access, to see whether llama locks them
static bool g_alloc_only_rw = false;

static std::vector<std::pair<void *, size_t>> g_alloc_only_buffers;

[[noreturn]] static void alloc_only_abort(const char * what) {
    fprintf(stderr, "llama touched the data of an alloc-only buffer: %s\n", what);
    abort();
}

static void alloc_only_free_buffer(ggml_backend_buffer_t buf) {
    munmap(buf->context, buf->size);
    g_alloc_only_buffers.erase(std::remove(g_alloc_only_buffers.begin(), g_alloc_only_buffers.end(), std::make_pair(buf->context, buf->size)),
        g_alloc_only_buffers.end());
}

static void * alloc_only_get_base(ggml_backend_buffer_t buf) {
    return buf->context;
}

[[noreturn]] static void alloc_only_memset_tensor(ggml_backend_buffer_t, ggml_tensor *, uint8_t, size_t, size_t) {
    alloc_only_abort("memset_tensor");
}

[[noreturn]] static void alloc_only_set_tensor(ggml_backend_buffer_t, ggml_tensor *, const void *, size_t, size_t) {
    alloc_only_abort("set_tensor");
}

[[noreturn]] static void alloc_only_get_tensor(ggml_backend_buffer_t, const ggml_tensor *, void *, size_t, size_t) {
    alloc_only_abort("get_tensor");
}

static bool alloc_only_cpy_tensor(ggml_backend_buffer_t, const ggml_tensor *, ggml_tensor *) {
    alloc_only_abort("cpy_tensor");
}

[[noreturn]] static void alloc_only_clear(ggml_backend_buffer_t, uint8_t) {
    alloc_only_abort("clear");
}

static const ggml_backend_buffer_i alloc_only_buffer_i = {
    /* .free_buffer   = */ alloc_only_free_buffer,
    /* .get_base      = */ alloc_only_get_base,
    /* .init_tensor   = */ nullptr,
    /* .memset_tensor = */ alloc_only_memset_tensor,
    /* .set_tensor    = */ alloc_only_set_tensor,
    /* .get_tensor    = */ alloc_only_get_tensor,
    /* .set_tensor_2d = */ nullptr,
    /* .get_tensor_2d = */ nullptr,
    /* .cpy_tensor    = */ alloc_only_cpy_tensor,
    /* .clear         = */ alloc_only_clear,
    /* .reset         = */ nullptr,
    /* .set_tensor_n  = */ nullptr,
    /* .get_tensor_n  = */ nullptr,
    /* .cpy_tensor_n  = */ nullptr,
};

static const char * alloc_only_buft_name(ggml_backend_buffer_type_t) {
    return "AllocOnlyTest";
}

static ggml_backend_buffer_t alloc_only_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    const size_t page = (size_t) sysconf(_SC_PAGESIZE);
    size = (size + page - 1)/page*page;
    void * p = mmap(nullptr, size, g_alloc_only_rw ? PROT_READ | PROT_WRITE : PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) {
        return nullptr;
    }
    g_alloc_only_buffers.emplace_back(p, size);
    return ggml_backend_buffer_init(buft, alloc_only_buffer_i, p, size);
}

static size_t alloc_only_get_alignment(ggml_backend_buffer_type_t) {
    return 64;
}

// a host type: without mmap, llama would read a loaded tensor straight into its data
static bool alloc_only_is_host(ggml_backend_buffer_type_t) {
    return true;
}

// its device is set once the device is defined, see test_alloc_only
static ggml_backend_buffer_type g_alloc_only_buft = {
    /* .iface   = */ {
        /* .get_name         = */ alloc_only_buft_name,
        /* .alloc_buffer     = */ alloc_only_alloc_buffer,
        /* .alloc_buffer_n   = */ nullptr,
        /* .get_alignment    = */ alloc_only_get_alignment,
        /* .get_max_size     = */ nullptr,
        /* .get_alloc_size   = */ nullptr,
        /* .get_alloc_size_n = */ nullptr,
        /* .is_host          = */ alloc_only_is_host,
    },
    /* .device  = */ nullptr,
    /* .context = */ nullptr,
};

static const char * alloc_only_dev_name(ggml_backend_dev_t) {
    return "AllocOnlyTest";
}

static void alloc_only_dev_memory(ggml_backend_dev_t, size_t * free, size_t * total) {
    *free  = (size_t) 1 << 40;
    *total = (size_t) 1 << 40;
}

static enum ggml_backend_dev_type alloc_only_dev_type(ggml_backend_dev_t) {
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void alloc_only_dev_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    memset(props, 0, sizeof(*props));
    props->name        = alloc_only_dev_name(dev);
    props->description = alloc_only_dev_name(dev);
    alloc_only_dev_memory(dev, &props->memory_free, &props->memory_total);
    props->type        = GGML_BACKEND_DEVICE_TYPE_GPU;
}

static ggml_backend_buffer_type_t alloc_only_dev_buft(ggml_backend_dev_t) {
    return &g_alloc_only_buft;
}

static bool alloc_only_dev_supports_op(ggml_backend_dev_t, const ggml_tensor *) {
    return true;
}

static bool alloc_only_dev_supports_buft(ggml_backend_dev_t, ggml_backend_buffer_type_t buft) {
    return buft == &g_alloc_only_buft;
}

static size_t alloc_only_reg_dev_count(ggml_backend_reg_t) {
    return 1;
}

// the context is the device, set with the type's
static ggml_backend_dev_t alloc_only_reg_dev(ggml_backend_reg_t reg, size_t) {
    return (ggml_backend_dev_t) reg->context;
}

static void * alloc_only_reg_proc_address(ggml_backend_reg_t, const char *) {
    return nullptr;
}

static ggml_backend_reg g_alloc_only_reg = {
    /* .api_version = */ GGML_BACKEND_API_VERSION,
    /* .iface       = */ {
        /* .get_name         = */ [](ggml_backend_reg_t) { return "AllocOnlyTest"; },
        /* .get_device_count = */ alloc_only_reg_dev_count,
        /* .get_device       = */ alloc_only_reg_dev,
        /* .get_proc_address = */ alloc_only_reg_proc_address,
    },
    /* .context     = */ nullptr,
};

static ggml_backend_device g_alloc_only_dev = {
    /* .iface   = */ {
        /* .get_name             = */ alloc_only_dev_name,
        /* .get_description      = */ alloc_only_dev_name,
        /* .get_memory           = */ alloc_only_dev_memory,
        /* .get_type             = */ alloc_only_dev_type,
        /* .get_props            = */ alloc_only_dev_props,
        /* .init_backend         = */ nullptr,
        /* .get_buffer_type      = */ alloc_only_dev_buft,
        /* .get_host_buffer_type = */ nullptr,
        /* .buffer_from_host_ptr = */ nullptr,
        /* .supports_op          = */ alloc_only_dev_supports_op,
        /* .supports_buft        = */ alloc_only_dev_supports_buft,
        /* .offload_op           = */ nullptr,
        /* .event_new            = */ nullptr,
        /* .event_free           = */ nullptr,
        /* .event_synchronize    = */ nullptr,
        /* .add_custom_op        = */ nullptr,
    },
    /* .reg     = */ &g_alloc_only_reg,
    /* .context = */ nullptr,
};

static ggml_backend_buffer_type_t buft_of(const ggml_tensor * t) {
    return t->buffer ? ggml_backend_buffer_get_type(t->buffer) : nullptr;
}

// whether the process maps the file at path; -1 where the test cannot tell
static int maps_file(const std::string & path) {
    struct stat st;
    if (stat(path.c_str(), &st) != 0) {
        return -1;
    }
#if defined(__APPLE__)
    uint64_t addr = 0;
    for (;;) {
        proc_regionwithpathinfo info;
        // the region at addr, or the next one after it
        if (proc_pidinfo(getpid(), PROC_PIDREGIONPATHINFO, addr, &info, sizeof(info)) != (int) sizeof(info)) {
            return 0;
        }
        if (info.prp_vip.vip_vi.vi_stat.vst_ino == st.st_ino && (dev_t) info.prp_vip.vip_vi.vi_stat.vst_dev == st.st_dev) {
            return 1;
        }
        addr = info.prp_prinfo.pri_address + info.prp_prinfo.pri_size;
    }
#elif defined(__linux__)
    std::ifstream maps("/proc/self/maps");
    if (!maps) {
        return -1;
    }
    std::string line;
    while (std::getline(maps, line)) {
        std::istringstream fields(line);
        std::string range, perms, offs, dev;
        unsigned long long inode = 0;
        if (fields >> range >> perms >> offs >> dev >> inode && inode == (unsigned long long) st.st_ino) {
            unsigned int major = 0, minor = 0;
            if (sscanf(dev.c_str(), "%x:%x", &major, &minor) == 2 && makedev(major, minor) == st.st_dev) {
                return 1;
            }
        }
    }
    return 0;
#else
    return -1;
#endif
}

// whether the page that holds p is wired (locked); -1 where the test cannot tell
static int is_wired(const void * p) {
#if defined(__APPLE__)
    mach_vm_address_t addr  = (mach_vm_address_t) p;
    mach_vm_size_t    size  = 0;
    natural_t         depth = 0;
    vm_region_submap_info_data_64_t info;
    mach_msg_type_number_t count = VM_REGION_SUBMAP_INFO_COUNT_64;
    if (mach_vm_region_recurse(mach_task_self(), &addr, &size, &depth, (vm_region_recurse_info_t) &info, &count) != KERN_SUCCESS ||
            addr > (mach_vm_address_t) p) {
        return -1;
    }
    return info.user_wired_count > 0 ? 1 : 0;
#elif defined(__linux__)
    std::ifstream smaps("/proc/self/smaps");
    if (!smaps) {
        return -1;
    }
    const uintptr_t a = (uintptr_t) p;
    bool in_region = false;
    std::string line;
    while (std::getline(smaps, line)) {
        unsigned long long first = 0, last = 0;
        if (sscanf(line.c_str(), "%llx-%llx ", &first, &last) == 2 && line.find(':') > line.find(' ')) {
            in_region = first <= a && a < last;
        } else if (in_region && line.rfind("Locked:", 0) == 0) {
            unsigned long long kb = 0;
            sscanf(line.c_str() + 7, "%llu", &kb);
            return kb > 0 ? 1 : 0;
        }
    }
    return -1;
#else
    GGML_UNUSED(p);
    return -1;
#endif
}

static bool holds_file_bytes(const std::string & path, const file_tensor & ft, const ggml_tensor * t) {
    if (t->data == nullptr || !ggml_backend_buffer_is_host(t->buffer) || ggml_nbytes(t) != ft.nbytes) {
        return false;
    }
    std::vector<uint8_t> bytes(ft.nbytes);
    FILE * f = fopen(path.c_str(), "rb");
    if (f == nullptr) {
        return false;
    }
    const bool ok = fseek(f, (long) ft.offs, SEEK_SET) == 0 && fread(bytes.data(), 1, ft.nbytes, f) == ft.nbytes;
    fclose(f);
    return ok && memcmp(bytes.data(), t->data, ft.nbytes) == 0;
}

static void check_maps_no_file(const std::string & path, const std::string & label, checker & check) {
    const int mapped = maps_file(path);
    if (mapped < 0) {
        printf("  %-100s SKIP\n", (label + ": the test cannot see the mapped files on this platform").c_str());
        return;
    }
    check(mapped == 0, label + ": the model file is not mapped");
}

static void test_alloc_only(const std::string & dir, const std::string & name, checker & check) {
    const std::string src  = dir + "/" + name;
    const std::string stem = std::filesystem::path(src).stem().string() + " (alloc-only)";
    printf("%s\n", stem.c_str());

    g_alloc_only_buft.device  = &g_alloc_only_dev;
    g_alloc_only_reg.context  = &g_alloc_only_dev;

    // without an output weight, the model creates the token embeddings again as the output, on the device
    std::string path = src;
    if (find(read_file_tensors(src), "output.weight") != nullptr) {
        path = dir + "/" + std::filesystem::path(src).stem().string() + "-tied.gguf";
        write_derived(src, "output.weight", nullptr, path);
    }
    const std::vector<file_tensor> tensors = read_file_tensors(path);

    ggml_backend_dev_t devices[] = { &g_alloc_only_dev, nullptr };
    ggml_backend_buffer_type_t alloc_only[] = { &g_alloc_only_buft };

    // the input layer on the CPU, the other layers on the device
    const auto on_device = [&](llama_load_mode mode) {
        return [&, mode](llama_model_params & p) {
            p.devices            = devices;
            p.n_gpu_layers       = 999;
            p.load_mode          = mode;
            p.lazy_mode          = LLAMA_LAZY_MODE_OFF;
            p.use_extra_bufts    = false;
            p.alloc_only_bufts   = alloc_only;
            p.n_alloc_only_bufts = 1;
        };
    };

    // the instances that the model places in the alloc-only type, and the others
    struct placement {
        std::vector<const ggml_tensor *> alloc_only;
        std::vector<const ggml_tensor *> loaded;
    };
    const auto place = [](const llama_model * model) {
        placement res;
        for (const auto & [_, t] : model->tensors_by_name) {
            (buft_of(t) == &g_alloc_only_buft ? res.alloc_only : res.loaded).push_back(t);
        }
        return res;
    };
    const auto all_allocated = [](const std::vector<const ggml_tensor *> & ts) {
        return std::all_of(ts.begin(), ts.end(), [](const ggml_tensor * t) { return t->buffer != nullptr && t->data != nullptr; });
    };

    // without mmap: the other layers alloc-only, the input layer read from the file
    {
        load_result res;
        load_model(res, path, on_device(LLAMA_LOAD_MODE_NONE));
        check((bool) res.model, stem + ": loads without mmap with the device's buffer type alloc-only");
        if (!res.model) {
            fprintf(stderr, "%s", g_log.c_str());
            return;
        }
        const placement pl = place(res.model.get());
        check(!pl.alloc_only.empty() && all_allocated(pl.alloc_only),
            stem + ": the " + std::to_string(pl.alloc_only.size()) + " tensors in the alloc-only type each have a buffer and data");

        size_t n_file = 0;
        bool   loaded = !pl.loaded.empty();
        for (const ggml_tensor * t : pl.loaded) {
            const file_tensor * ft = find(tensors, ggml_get_name(t));
            if (ft != nullptr) {
                loaded = loaded && holds_file_bytes(path, *ft, t);
                n_file++;
            }
        }
        check(loaded && n_file > 0, stem + ": the " + std::to_string(n_file) + " other tensors of the files hold the file's bytes");

        const llama_model * m = res.model.get();
        const file_tensor * embd = find(tensors, "token_embd.weight");
        check(m->tok_embd != nullptr && m->output != nullptr && m->tok_embd != m->output && embd != nullptr &&
                buft_of(m->output) == &g_alloc_only_buft && buft_of(m->tok_embd) != &g_alloc_only_buft &&
                holds_file_bytes(path, *embd, m->tok_embd),
            stem + ": the token embeddings duplicated as the output are alloc-only, and the CPU instance holds the file's bytes");
        check(loads_to_the_end(res), stem + ": the load reaches its end without the alloc-only bytes");
        check_maps_no_file(path, stem, check);
    }

    // without mmap: every tensor alloc-only, so the load reads no byte
    {
        const llama_model_tensor_buft_override all[] = { { ".", &g_alloc_only_buft }, { nullptr, nullptr } };
        load_result res;
        load_model(res, path, [&](llama_model_params & p) {
            on_device(LLAMA_LOAD_MODE_NONE)(p);
            p.tensor_buft_overrides = all;
        });
        check((bool) res.model, stem + ": loads without mmap with every tensor alloc-only");
        if (res.model) {
            const placement pl = place(res.model.get());
            check(pl.loaded.empty() && all_allocated(pl.alloc_only), stem + ": every tensor is in the alloc-only type, with a buffer and data");
            check(loads_to_the_end(res), stem + ": the load reaches its end with no byte to read");
            check_maps_no_file(path, stem + " (every tensor)", check);
        } else {
            fprintf(stderr, "%s", g_log.c_str());
        }
    }

    // locked without mmap: the alloc-only buffers are not locked; a lock would fault on the no-access pages
    {
        load_result res;
        load_model(res, path, on_device(LLAMA_LOAD_MODE_MLOCK));
        check((bool) res.model && loads_to_the_end(res), stem + ": loads locked without mmap, with no-access alloc-only buffers");

        res.model.reset();
        g_alloc_only_rw = true;
        load_model(res, path, on_device(LLAMA_LOAD_MODE_MLOCK));
        g_alloc_only_rw = false;
        if (res.model) {
            const int embd_wired = is_wired(res.model->tok_embd->data);
            if (embd_wired < 0) {
                printf("  %-100s SKIP\n", (stem + ": the test cannot see locked pages on this platform").c_str());
            } else {
                check(embd_wired == 1, stem + ": the loaded CPU tensors are locked");
                bool wired = false;
                for (const auto & [p, size] : g_alloc_only_buffers) {
                    wired = wired || is_wired(p) != 0;
                }
                check(!g_alloc_only_buffers.empty() && !wired,
                    stem + ": the " + std::to_string(g_alloc_only_buffers.size()) + " alloc-only buffers are not locked");
            }
        } else {
            check(false, stem + ": loads locked without mmap, with read-write alloc-only buffers");
            fprintf(stderr, "%s", g_log.c_str());
        }
    }

    // mapped and locked: the input layer is wrapped in the mapping, and the weights that only alloc-only tensors hold are
    // unmapped after the load
    {
        load_result res;
        load_model(res, path, on_device(LLAMA_LOAD_MODE_MMAP_MLOCK));
        check((bool) res.model && loads_to_the_end(res), stem + ": loads mapped and locked with the device's buffer type alloc-only");
        if (res.model) {
            const int mapped = maps_file(path);
            if (mapped >= 0) {
                check(mapped == 1, stem + ": the model file is mapped, as the test sees it");
            }

            const placement pl = place(res.model.get());
            std::vector<const file_tensor *> unread;
            for (const auto & ft : tensors) {
                const bool is_loaded = std::any_of(pl.loaded.begin(), pl.loaded.end(), [&](const ggml_tensor * t) { return ft.name == ggml_get_name(t); });
                if (!is_loaded) {
                    unread.push_back(&ft);
                }
            }
            check_unmapped(res.model.get(), *find(tensors, "token_embd.weight"), unread, stem, check);
        } else {
            fprintf(stderr, "%s", g_log.c_str());
        }
    }

    // bad lists
    {
        const ggml_backend_buffer_type_t null_entry[] = { nullptr };
        const ggml_backend_buffer_type_t twice[]      = { &g_alloc_only_buft, &g_alloc_only_buft };
        const auto with = [&](const ggml_backend_buffer_type_t * bufts, size_t n) {
            return [&, bufts, n](llama_model_params & p) {
                on_device(LLAMA_LOAD_MODE_NONE)(p);
                p.alloc_only_bufts   = bufts;
                p.n_alloc_only_bufts = n;
            };
        };
        check(refused(path, with(null_entry, 1), "alloc-only buffer type 0 is null"), stem + ": a null alloc-only buffer type is refused");
        check(refused(path, with(twice, 2), "is listed twice"), stem + ": an alloc-only buffer type listed twice is refused");
        check(refused(path, with(nullptr, 1), "the list is null"), stem + ": a null list of alloc-only buffer types is refused");
    }

    if (path != src) {
        std::filesystem::remove(path);
    }
}
#endif

// a per-layer token embedding table and its scale in an alloc-only buffer: llama reads the scale from the file
static void test_alloc_only_scale(const std::string & dir, checker & check) {
    const std::string src  = dir + "/qwen4exp-moe.gguf";
    const std::string path = dir + "/qwen4exp-moe-ple-scale.gguf";
    printf("qwen4exp-moe (alloc-only per-layer scale)\n");

    g_alloc_only_buft.device = &g_alloc_only_dev;
    g_alloc_only_reg.context = &g_alloc_only_dev;

    {
        ggml_context * data = nullptr;
        gguf_context_ptr in(gguf_init_from_file(src.c_str(), { /*.no_alloc =*/ false, /*.ctx =*/ &data }));
        if (!in) {
            throw std::runtime_error("failed to read " + src);
        }
        ggml_context_ptr data_ptr(data);
        gguf_context_ptr out(gguf_init_empty());
        gguf_set_kv(out.get(), in.get());
        for (int64_t i = 0; i < gguf_get_n_tensors(in.get()); ++i) {
            gguf_add_tensor(out.get(), ggml_get_tensor(data, gguf_get_tensor_name(in.get(), i)));
        }
        ggml_context_ptr scale_ctx(ggml_init({ /*.mem_size =*/ ggml_tensor_overhead() + 64, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ false }));
        ggml_tensor * scale = ggml_new_tensor_1d(scale_ctx.get(), GGML_TYPE_F32, 1);
        ggml_set_name(scale, "per_layer_token_embd.scale");
        *(float *) scale->data = 0.375f;
        gguf_add_tensor(out.get(), scale);
        if (!gguf_write_to_file(out.get(), path.c_str(), false)) {
            throw std::runtime_error("failed to write " + path);
        }
    }

    ggml_backend_dev_t devices[] = { &g_alloc_only_dev, nullptr };
    ggml_backend_buffer_type_t alloc_only[] = { &g_alloc_only_buft };
    const llama_model_tensor_buft_override overrides[] = {
        { "^per_layer_token_embd\\.", &g_alloc_only_buft },
        { nullptr, nullptr },
    };
    load_result res;
    load_model(res, path, [&](llama_model_params & p) {
        p.devices               = devices;
        p.n_gpu_layers          = 999;
        p.load_mode             = LLAMA_LOAD_MODE_NONE;
        p.lazy_mode             = LLAMA_LAZY_MODE_OFF;
        p.use_extra_bufts       = false;
        p.alloc_only_bufts      = alloc_only;
        p.n_alloc_only_bufts    = 1;
        p.tensor_buft_overrides = overrides;
    });
    check(res.model != nullptr, "qwen4exp-moe: loads with its per-layer table and scale alloc-only");
    if (res.model) {
        const ggml_tensor * s = res.model->per_layer_tok_embd_s;
        check(s != nullptr && s->buffer != nullptr && ggml_backend_buffer_get_type(s->buffer) == &g_alloc_only_buft,
            "qwen4exp-moe: the per-layer scale is placed in the alloc-only type");
        check(res.model->per_layer_tok_embd_scale == 0.375f, "qwen4exp-moe: the per-layer scale is read from the file");
    }
    res.model.reset();
    std::filesystem::remove(path);
}

int main(int argc, char ** argv) {
    std::string dir_models;
    if (argc == 3 && strcmp(argv[1], "--models") == 0) {
        dir_models = argv[2];
    }
    if (dir_models.empty()) {
        fprintf(stderr, "usage: %s --models <dir written by test-llama-archs -o>\n", argv[0]);
        return 1;
    }

    llama_backend_init();
    // the log of a load is printed when it fails
    llama_log_set([](ggml_log_level, const char * text, void *) {
        g_log += text;
    }, nullptr);

    // separate gate and up experts, fused gate_up experts, and fused gate_up experts with a per-expert down scale
    const char * models[] = { "qwen3moe-moe.gguf", "qwen35moe-moe.gguf", "gemma4-moe.gguf" };

    checker check;
    for (const char * name : models) {
        try {
            if (!std::filesystem::exists(dir_models + "/" + name)) {
                throw std::runtime_error("missing " + dir_models + "/" + name);
            }
            test_model(dir_models, name, check);
#ifndef _WIN32
            test_alloc_only(dir_models, name, check);
#endif
        } catch (const std::exception & e) {
            fprintf(stderr, "%s: %s\n", name, e.what());
            check(false, std::string(name) + ": runs");
        }
    }
#ifndef _WIN32
    try {
        test_alloc_only_scale(dir_models, check);
    } catch (const std::exception & e) {
        fprintf(stderr, "qwen4exp-moe: %s\n", e.what());
        check(false, "qwen4exp-moe (alloc-only per-layer scale): runs");
    }
#endif

    llama_backend_free();
    printf("%s\n", check.n_fail == 0 ? "OK" : "FAIL");
    return check.n_fail == 0 ? 0 : 1;
}
