// checks that a Metal flash attention node's buffer reservation is monotone in the KV length when the node carries
// an n_kv_max (ggml_flash_attn_ext_set_n_kv_max):
//   - the Metal buffer type sizes a node at a longer KV no smaller than the same node at a shorter KV, across the
//     sparse bound, where a shorter graph takes the sparse path and a longer one the dense path
//   - a graph allocator reserved with a dense graph allocates a shorter, sparse graph without growing its buffer,
//     and the shorter graph computed there matches the CPU backend
//
// a graph reserved at its longest KV must cover every shorter graph of the same shape: a caller that reserves once
// and never reallocates depends on it
//
// the cases cover the vec path (one query) and the tiled path, with F16 and quantized KV. Without a Metal device the
// test is skipped.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cpp.h"

#include "ggml-metal.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

struct reserve_case {
    int64_t   nb; // queries
    ggml_type type_kv;
};

static const reserve_case CASES[] = {
    {  1, GGML_TYPE_F16  },
    { 32, GGML_TYPE_F16  },
    { 32, GGML_TYPE_Q8_0 },
};

static const int64_t D         = 128;
static const int64_t N_HEAD_KV = 2;
static const int64_t N_GQA     = 2;

// KV lengths on both sides of the Metal sparse path's bound on n_kv_max
static const int64_t N_KV[] = { 256, 1024, 2048, 4096, 4352, 8192 };

// a graph past the bound, dense, reserves the buffer; a graph at the bound, sparse, is then computed in it
static const int64_t N_KV_RESERVED = 4352;
static const int64_t N_KV_SHORT    = 4096;

static const double MAX_NMSE = 5e-4;

struct fa_graph {
    ggml_context_ptr ctx;
    ggml_cgraph *    gf  = nullptr;
    ggml_tensor *    q   = nullptr;
    ggml_tensor *    k   = nullptr;
    ggml_tensor *    v   = nullptr;
    ggml_tensor *    m   = nullptr;
    ggml_tensor *    out = nullptr;
};

// a flash attention graph over n_kv cells, every cell visible to every query, with n_kv_max = n_kv
static fa_graph build_graph(const reserve_case & c, int64_t n_kv) {
    fa_graph g;

    ggml_init_params params = {
        /*.mem_size   =*/ 16*ggml_tensor_overhead() + ggml_graph_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    g.ctx.reset(ggml_init(params));
    ggml_context * ctx = g.ctx.get();

    g.q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, c.nb, N_HEAD_KV*N_GQA, 1);
    g.k = ggml_new_tensor_4d(ctx, c.type_kv, D, n_kv, N_HEAD_KV, 1);
    g.v = ggml_new_tensor_4d(ctx, c.type_kv, D, n_kv, N_HEAD_KV, 1);
    g.m = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, c.nb, 1, 1);
    for (ggml_tensor * t : { g.q, g.k, g.v, g.m }) {
        ggml_set_input(t);
    }

    g.out = ggml_flash_attn_ext(ctx, g.q, g.k, g.v, g.m, 1.0f/std::sqrt((float) D), 0.0f, 0.0f);
    ggml_flash_attn_ext_set_n_kv_max(g.out, (int32_t) n_kv);
    ggml_set_output(g.out);

    g.gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(g.gf, g.out);

    return g;
}

static std::vector<float> random_values(size_t n, std::mt19937 & rng) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> out(n);
    for (float & x : out) {
        x = dist(rng);
    }
    return out;
}

static void set_values(ggml_tensor * t, const std::vector<float> & values) {
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
        return;
    }
    const ggml_type_traits_cpu * traits = ggml_get_type_traits_cpu(t->type);
    std::vector<uint8_t> bytes(ggml_nbytes(t));
    traits->from_float(values.data(), bytes.data(), (int64_t) values.size());
    ggml_backend_tensor_set(t, bytes.data(), 0, bytes.size());
}

// the inputs of `g`, the same for every backend
static void set_inputs(const fa_graph & g, uint32_t seed) {
    std::mt19937 rng(seed);
    set_values(g.q, random_values(ggml_nelements(g.q), rng));
    set_values(g.k, random_values(ggml_nelements(g.k), rng));
    set_values(g.v, random_values(ggml_nelements(g.v), rng));
    set_values(g.m, std::vector<float>(ggml_nelements(g.m), 0.0f));
}

static std::vector<float> get_output(const fa_graph & g) {
    std::vector<float> out(ggml_nelements(g.out));
    ggml_backend_tensor_get(g.out, out.data(), 0, ggml_nbytes(g.out));
    return out;
}

static double nmse(const std::vector<float> & a, const std::vector<float> & b) {
    double err = 0.0;
    double ref = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        err += (a[i] - b[i])*(a[i] - b[i]);
        ref += b[i]*b[i];
    }
    return err/ref;
}

// the node's size grows with n_kv through the sparse bound
static bool check_sizes_monotone(ggml_backend_buffer_type_t buft, const reserve_case & c) {
    size_t prev = 0;
    for (const int64_t n_kv : N_KV) {
        const fa_graph g = build_graph(c, n_kv);
        const size_t size = ggml_backend_buft_get_alloc_size(buft, g.out);
        if (size < prev) {
            printf("  FAIL nb=%lld %s: the node at n_kv=%lld takes %zu bytes, less than %zu at the shorter KV before it\n",
                    (long long) c.nb, ggml_type_name(c.type_kv), (long long) n_kv, size, prev);
            return false;
        }
        prev = size;
    }
    return true;
}

// the dense graph's reservation covers the shorter sparse one, which then matches the CPU
static bool check_reserved_compute(ggml_backend_t metal, ggml_backend_t cpu, const reserve_case & c) {
    ggml_gallocr_ptr galloc(ggml_gallocr_new(ggml_backend_get_default_buffer_type(metal)));

    const fa_graph longest = build_graph(c, N_KV_RESERVED);
    if (!ggml_gallocr_reserve(galloc.get(), longest.gf)) {
        printf("  FAIL nb=%lld %s: cannot reserve the dense graph\n", (long long) c.nb, ggml_type_name(c.type_kv));
        return false;
    }
    const size_t reserved = ggml_gallocr_get_buffer_size(galloc.get(), 0);

    const fa_graph shorter = build_graph(c, N_KV_SHORT);
    if (!ggml_gallocr_alloc_graph(galloc.get(), shorter.gf)) {
        printf("  FAIL nb=%lld %s: cannot allocate the shorter graph\n", (long long) c.nb, ggml_type_name(c.type_kv));
        return false;
    }
    const size_t allocated = ggml_gallocr_get_buffer_size(galloc.get(), 0);
    if (allocated != reserved) {
        printf("  FAIL nb=%lld %s: the shorter graph grew the reserved buffer from %zu to %zu bytes\n",
                (long long) c.nb, ggml_type_name(c.type_kv), reserved, allocated);
        return false;
    }

    set_inputs(shorter, 1);
    if (ggml_backend_graph_compute(metal, shorter.gf) != GGML_STATUS_SUCCESS) {
        printf("  FAIL nb=%lld %s: the Metal compute failed\n", (long long) c.nb, ggml_type_name(c.type_kv));
        return false;
    }
    const std::vector<float> got = get_output(shorter);

    const fa_graph reference = build_graph(c, N_KV_SHORT);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(reference.ctx.get(), cpu));
    set_inputs(reference, 1);
    if (ggml_backend_graph_compute(cpu, reference.gf) != GGML_STATUS_SUCCESS) {
        printf("  FAIL nb=%lld %s: the CPU compute failed\n", (long long) c.nb, ggml_type_name(c.type_kv));
        return false;
    }
    const double err = nmse(got, get_output(reference));
    if (!(err <= MAX_NMSE)) {
        printf("  FAIL nb=%lld %s: NMSE %g against the CPU, above %g\n",
                (long long) c.nb, ggml_type_name(c.type_kv), err, MAX_NMSE);
        return false;
    }
    return true;
}

int main() {
    ggml_backend_ptr metal(ggml_backend_metal_init());
    if (!metal) {
        printf("test-metal-fa-reserve: SKIP (no Metal device)\n");
        return 0;
    }
    ggml_backend_ptr cpu(ggml_backend_cpu_init());
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(metal.get());

    int failed = 0;
    for (const reserve_case & c : CASES) {
        failed += check_sizes_monotone(buft, c) ? 0 : 1;
        failed += check_reserved_compute(metal.get(), cpu.get(), c) ? 0 : 1;
    }

    printf("test-metal-fa-reserve: %s (%d of %zu checks failed)\n", failed ? "FAIL" : "OK", failed, 2*std::size(CASES));
    return failed ? 1 : 0;
}
