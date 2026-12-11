// single source of truth for the fusions supported by the Metal backend
//
// every fusable subgraph is declared exactly once as a ggml_metal_fusion entry in
// the table in ggml-metal-fusion.cpp. both the graph optimizer (ggml_metal_fusion_max)
// and the op encoders (ggml_metal_fusion_next) consult this same table with the same device
// properties. a check that passes in FULL mode also passes in STRUCTURAL mode, so the encoders
// fuse only groups that the optimizer may pack.

#pragma once

#include "ggml-impl.h"
#include "ggml-metal.h"

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_metal_device_props;
struct ggml_mem_ranges;

// the maximum number of nodes that can be fused in a single kernel
// (also the maximum length of a packed fusion group during graph optimization)
#define GGML_METAL_FUSION_MAX 16

typedef enum ggml_metal_fusion_mode {
    // structural checks for the graph optimizer, which runs before the graph tensors are allocated (weights
    // already are); a check may skip conditions that differ between batch sizes, and so accept more than FULL
    GGML_METAL_FUSION_STRUCTURAL = 0,
    // full checks, including buffer placement; used by the op encoders
    GGML_METAL_FUSION_FULL,
    // the FULL checks that do not read buffers, with every check that does read them taken to pass; used to compile
    // a graph's pipelines before its tensors have memory, so it accepts every fusion that FULL may accept
    GGML_METAL_FUSION_DRY,
} ggml_metal_fusion_mode;

// ggml_metal_fusion_id, the identifier of each fusion pattern, is declared in ggml-metal.h

struct ggml_metal_fusion; // defined in ggml-metal-fusion.cpp

typedef struct ggml_metal_fusion ggml_metal_fusion;

// access the fusion identifier without exposing the full pattern definition
ggml_metal_fusion_id ggml_metal_fusion_get_id(const struct ggml_metal_fusion * fusion);

// apply any alloc-dependencies required by the fused kernels during graph optimize
void ggml_metal_fusion_add_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, struct ggml_tensor *, struct ggml_tensor *),
        struct ggml_cgraph * gf);

// ---- shared fusion info ---------------------------------------------------

// shared fusion debugging context, owned by the device; newly created backend contexts for that
// device register with it so the fusion counters are race-free and accumulate across contexts.
struct ggml_metal_fusion_info; // defined in ggml-metal-fusion.cpp

struct ggml_metal_fusion_info * ggml_metal_fusion_info_init(bool enabled, int debug);
void ggml_metal_fusion_info_free(struct ggml_metal_fusion_info * finfo);

bool ggml_metal_fusion_info_enabled(const struct ggml_metal_fusion_info * finfo);
bool ggml_metal_fusion_info_stats  (const struct ggml_metal_fusion_info * finfo);
int  ggml_metal_fusion_info_debug  (const struct ggml_metal_fusion_info * finfo);

int          ggml_metal_fusion_info_n_fusions(const struct ggml_metal_fusion_info * finfo);
const char * ggml_metal_fusion_info_label    (const struct ggml_metal_fusion_info * finfo, int idx);
uint64_t     ggml_metal_fusion_info_count    (const struct ggml_metal_fusion_info * finfo, int idx);

void ggml_metal_fusion_info_count_fusion(struct ggml_metal_fusion_info * finfo, const struct ggml_metal_fusion * fusion);
void ggml_metal_fusion_info_set_enabled (struct ggml_metal_fusion_info * finfo, bool enabled);

void ggml_metal_fusion_info_stats_init (      struct ggml_metal_fusion_info * finfo);
void ggml_metal_fusion_info_stats_reset(      struct ggml_metal_fusion_info * finfo);
int  ggml_metal_fusion_info_stats_get  (const struct ggml_metal_fusion_info * finfo, const char ** labels, uint64_t * counts, int n);
void ggml_metal_fusion_info_labels_init(      struct ggml_metal_fusion_info * finfo);

// compute phase: longest fusion starting at idx (a position in node_idxs) that matches in `mode` on a device with
// props. returns the matching pattern (nullptr if no fusion) and sets *n_out to the number of nodes consumed.
const ggml_metal_fusion * ggml_metal_fusion_next(
        const struct ggml_cgraph * gf,
        const int * node_idxs,
        int n_idxs,
        int idx,
        ggml_metal_fusion_mode mode,
        int * n_out);

// compute phase: the pattern `id` of `n` nodes starting at idx (a position in node_idxs), when it matches in `mode`;
// nullptr when no pattern of that identifier and length matches there. the encoders ask this in place of
// ggml_metal_fusion_next when the caller states the kernels of a graph (ggml_backend_metal_encode_kernels)
const ggml_metal_fusion * ggml_metal_fusion_stated(
        const struct ggml_cgraph * gf,
        const int * node_idxs,
        int n_idxs,
        int idx,
        ggml_metal_fusion_id id,
        int n,
        ggml_metal_fusion_mode mode);

// compile phase: every fusion starting at idx (a position in node_idxs) that matches in DRY mode, i.e. that FULL may
// choose for some placement of the graph's tensors in memory. writes up to n_max patterns to fusions and their node
// counts to n_fused, and returns how many match (which may exceed n_max).
int ggml_metal_fusion_candidates(
        const struct ggml_cgraph * gf,
        const int * node_idxs,
        int n_idxs,
        int idx,
        const ggml_metal_fusion ** fusions,
        int * n_fused,
        int n_max);

// compute phase: true if the node at idx (a position in node_idxs) can run concurrently with the ranges in mrs,
// together with the nodes that the encoder fuses into its kernel when use_fusion is set
bool ggml_metal_fusion_concurrent(
        struct ggml_mem_ranges * mrs,
        const struct ggml_cgraph * gf,
        const int * node_idxs,
        int n_idxs,
        int idx,
        bool use_fusion);

// compute phase: as ggml_metal_fusion_concurrent, for a kernel of n_fuse nodes starting at idx
bool ggml_metal_fusion_concurrent_n(
        struct ggml_mem_ranges * mrs,
        const struct ggml_cgraph * gf,
        const int * node_idxs,
        int idx,
        int n_fuse);

// optimize phase: maximum number of nodes starting at idx (a raw sequential graph index) that
// could be fused on a device with props, chaining patterns back-to-back. returns at least 1.
int ggml_metal_fusion_max(const struct ggml_cgraph * gf, int idx);

#ifdef __cplusplus
}
#endif
