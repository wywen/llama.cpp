#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"
#include "llama-arch.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

//
// llama architecture queries
//

// all the LLM architectures known to the library
LLAMA_API std::vector<llm_arch> llama_arch_all();

// the canonical name of an architecture (e.g. "llama"), or "unknown"
LLAMA_API const char * llama_arch_name(llm_arch arch);

// the architecture with the given canonical name, or LLM_ARCH_UNKNOWN
LLAMA_API llm_arch llama_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "llama.context_length"
LLAMA_API std::string llama_arch_kv_name(llm_arch arch, llm_kv key);

LLAMA_API bool llama_arch_supports_sm_tensor(llm_arch arch);

LLAMA_API bool llama_arch_supports_mixed_batch(llm_arch arch);

// TODO: remove this soon when mtmd moves into libllama
// copy n_tokens rows from a contiguous F32 tensor [n_embd, n_rows], starting at offset
// src must be ready to read and can be freed on return. Set positions separately
// returns the first batch index, a llama_batch_ext_add() error code or -4 (allocation failed)
LLAMA_API int32_t llama_batch_ext_add_embd_tensor(
        llama_batch_ext * batch,
        llama_seq_id seq_id,
        const ggml_tensor * src,
        int32_t offset,
        int32_t n_tokens);

// FIXME temporary function for better error messages
LLAMA_API bool llama_arch_supports_save(llm_arch arch);

LLAMA_API bool llama_uses_kv_rows(const struct llama_context * ctx);

// Make the layer inputs enabled with llama_set_embeddings_layer_inp() read the input of the layer's attention
// instead of the layer input. Returns false if the model has no such tap (only hyper-connection models do).
LLAMA_API bool llama_set_embeddings_layer_inp_attn(struct llama_context * ctx, bool value);

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
// n_outputs may be 0: the graph decode builds for a ubatch with no output row.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Reserves the widest prompt graph, the one a scheduler reserve sizes the compute buffers for last.
// The result is valid as llama_graph_reserve's.
LLAMA_API struct ggml_cgraph * llama_graph_reserve_widest(struct llama_context * ctx);

// As llama_graph_reserve and llama_graph_reserve_widest, over memory whose sequences span at most n_cells cells (n_cells > 0):
// each attention cache's graph views min(n_cells, cache size) cells instead of every cell.
// Returns nullptr when the context's memory cannot simulate a shorter extent.
LLAMA_API struct ggml_cgraph * llama_graph_reserve_extent(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs,
        uint32_t n_cells);
LLAMA_API struct ggml_cgraph * llama_graph_reserve_widest_extent(struct llama_context * ctx, uint32_t n_cells);

// As llama_graph_reserve and llama_graph_reserve_extent, for a ubatch of embedding rows of the model's input width
// (n_embd_inp_enc) instead of tokens: the graph decode builds for an embedding batch, such as a DFlash draft's
// injection of its target's layer inputs, which a token reserve never builds.
LLAMA_API struct ggml_cgraph * llama_graph_reserve_embd(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);
LLAMA_API struct ggml_cgraph * llama_graph_reserve_embd_extent(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs,
        uint32_t n_cells);

// Whether the next decode reserves the scheduler again because a setting changed (a backend sampler,
// an adapter, the attention type, ...); that reserve may reallocate the compute buffers.
LLAMA_API bool llama_sched_reserve_pending(const struct llama_context * ctx);

// Runs a pending scheduler reserve now instead of at the next decode; does nothing when none is pending.
// Returns false when the reserve failed: discard the context.
LLAMA_API bool llama_sched_reserve_now(struct llama_context * ctx);

// Reserves the output buffer for n_outputs rows, after the embedding and backend sampler setup and before decoding.
// Rejects 0 or more than n_batch or n_outputs_max rows without changing the context. Returns false for a valid
// request when the allocation failed: discard the context, its previous output buffer may have been released.
LLAMA_API bool llama_output_reserve(struct llama_context * ctx, uint32_t n_outputs);

// The output buffer, valid until it grows or the context is freed.
LLAMA_API ggml_backend_buffer_t llama_get_output_buffer(const struct llama_context * ctx);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(const quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// The type that target_bpw_type() uses for this tensor
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API ggml_type llama_quant_get_fallback_type(const ggml_tensor * tensor, ggml_type type);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
    size_t model_lazy = 0; // part of mb.model that is read on demand from the mapped file and not loaded (host only)
    uint32_t moe_borrow_n_tokens = 0; // see llama_model_moe_cache_borrow_n_tokens (devices only)
    size_t moe_borrow = 0; // see llama_get_moe_cache_borrow_size (devices only)
    bool compute_shareable = false; // see llama_get_compute_shareable
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

// Number of weight layers for device placement, including NextN and excluding extra KV slots.
LLAMA_API uint32_t llama_model_n_layer_offload(const struct llama_model * model);

// bytes of the host tensors that are read on demand from the mapped file (--lazy-mode), whatever the load mode
LLAMA_API size_t llama_model_lazy_size(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

// RAM that the system can give without swapping: MemAvailable, or less under a cgroup memory limit, 0 if unknown
LLAMA_API size_t llama_get_memory_available();

// the ubatches of up to this many tokens leave the compute buffer of dev to the MoE cache of the model, which keeps experts in it until a larger ubatch runs
// 0 if dev does not lend its compute buffer
LLAMA_API uint32_t llama_model_moe_cache_borrow_n_tokens(const struct llama_model * model, ggml_backend_dev_t dev);

// size of the experts that the MoE cache of the context keeps in the compute buffer of dev while only small ubatches run, 0 if none
// for a model that is loaded without allocations: of those that it would keep there
LLAMA_API size_t llama_get_moe_cache_borrow_size(const struct llama_context * ctx, ggml_backend_dev_t dev);

// whether the context and one that is paired with it (llama_context_params::ctx_other) on the same devices use the same compute buffers
// e.g. a draft context and its target, false if the MoE cache keeps experts in them
LLAMA_API bool llama_get_compute_shareable(const struct llama_context * ctx);

// the MoE cache layers that a device keeps in its compute buffer while only small ubatches run
// Useful for testing purposes.
struct llama_test_moe_cache_borrow_info {
    int32_t  n_layers; // 0 if none
    uint32_t n_tokens; // the ubatches of up to this many tokens keep them
    int64_t  n_fill;   // times they were filled
};

LLAMA_API llama_test_moe_cache_borrow_info llama_test_get_moe_cache_borrow_info(const struct llama_context * ctx, ggml_backend_dev_t dev);

LLAMA_API std::vector<ggml_tensor *> llama_memory_get_tensors(const llama_memory_t mem);

// the backend buffers that a state write of this memory would touch - empty caches report none
LLAMA_API std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem);

// sequence state layout and RoPE settings, independent of the tokens in the context
// callers must also check the model weights and adapters
LLAMA_API uint64_t llama_state_seq_compat_id(const llama_context * ctx);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
LLAMA_API void llama_model_set_attn_rot(struct llama_model * model, bool value);

//
// qwen4exp n-gram (PLE) rows
//

// What a token's n-gram rows of per_layer_token_embd depend on besides its tokens: the hash of
// the n-grams of 2..ngram_size tokens ending at it, heads_per_ngram heads each. The arrays hold
// ngram_size multipliers and (ngram_size - 1) * heads_per_ngram head ranges.
struct llama_ple_ngram_params {
    uint32_t         ngram_size       = 0;  // 0: the model has no n-gram rows
    uint32_t         heads_per_ngram  = 0;
    llama_token      eos              = LLAMA_TOKEN_NULL;
    const uint64_t * multipliers      = nullptr;
    const uint32_t * head_offsets     = nullptr;
    const uint32_t * head_vocab_sizes = nullptr;
};

// The n-gram params of a loaded model, pointing into its hparams; ngram_size 0 when it has none.
LLAMA_API llama_ple_ngram_params llama_model_ple_ngram_params(const struct llama_model * model);

// Writes the (ngram_size - 1) * heads_per_ngram rows token `tok` reads. `prev` holds its
// ngram_size - 1 predecessors, oldest first, LLAMA_TOKEN_NULL where there is none. A missing
// predecessor or an EOS among them cuts the context: it and everything before it read as EOS.
// The token's own EOS does not cut.
LLAMA_API void llama_ple_ngram_rows(const llama_ple_ngram_params & params,
                                    llama_token                    tok,
                                    const llama_token *            prev,
                                    int32_t *                      rows);

//
// memory planning
//

struct llama_memory_plan_tensor {
    std::string name;                // e.g. cache_k_l3, cache_idx_k_l3, cache_idx_pool_l3, cache_r_l0, dsv4_csa_state_kv_l2, cache_k_rot_l3
    int32_t     il;                  // layer from the trailing _l<N> of the name; -1 when it has none
    ggml_type   type;
    int64_t     ne[GGML_MAX_DIMS];
    size_t      nb[GGML_MAX_DIMS];
    size_t      nbytes;              // ggml_nbytes, before buffer alignment
};

struct llama_memory_plan_buffer {
    llama_memory_plan_buffer_kind kind;
    ggml_backend_buffer_type_t    buft;
    // the sum of the tensor sizes, each padded to the buffer type's alignment, as memory_breakdown reports;
    // a backend may round the allocation up further
    size_t                        size;
    std::vector<llama_memory_plan_tensor> tensors; // the tensors owning storage, in allocation order
};

// the memory a context would build for a set of context parameters
struct llama_memory_plan {
    // the resolved shape the memory is built with
    uint32_t n_ctx;
    uint32_t n_ctx_seq;
    uint32_t n_seq_max;
    uint32_t n_ubatch;
    uint32_t n_rs_seq;
    bool     rs_replay;   // rollback replays the kept tokens from one state plane instead of keeping n_rs_seq snapshots
    bool     flash_attn;  // as the memory is built; automatic flash attention counts as enabled
    bool     kv_unified;
    bool     offload_kqv;

    bool has_memory; // false when the architecture keeps no memory, or the model is vocab-only

    std::vector<llama_memory_plan_buffer> buffers; // in allocation order
};

// Builds the memory that a context created from `params` would own, recording its buffer allocations instead of
// making them, then destroys it. Allocates no tensor data (the host-side cell metadata is still built).
// Throws std::runtime_error for a null model or for parameters that context creation refuses; later failures of
// context creation (backends, samplers, output and compute buffers) are not checked.
LLAMA_API llama_memory_plan llama_model_memory_plan(const struct llama_model * model, const llama_context_params & params);

//
// plan contexts
//

// Creates a plan context: as llama_init_from_model would, over memory that allocates nothing (as llama_model_memory_plan
// builds it), without an output buffer and with logs below errors silenced while it is created. Every graph the context
// reserves (its scheduler reserve at creation, llama_graph_reserve and its variants, llama_sched_reserve_now) is built,
// rewritten for GGML_BACKEND_SCHED_REWRITE_RESERVE, split and placed as the real context's, and then handed to the
// measure of the driver that params.cb_sched_new installs, if any, in place of allocating its compute
// buffers; without one the compute buffers are only sized. Every callback of params is called or installed as for a
// real context. The context reads
// placeholder memory and must never decode: query it, reserve graphs on it, or pass it as the ctx_other of another
// plan context, and free it with llama_free. Returns NULL, as llama_init_from_model, when creation fails.
LLAMA_API struct llama_context * llama_init_plan_from_model(
                 struct llama_model * model,
        struct llama_context_params   params);

// span id of an entry, 0 (default) = no span
// a span is one run of entries in one sequence, a batch with spans must fit in one ubatch
// with mean, cls or last pooling, each span is pooled instead of each sequence
// note: spans cannot overlap
// to pool overlapping or disjoint ranges, cut them into spans, then join the results:
//   mean       = sum(n_tokens(span) * mean(span)) / sum(n_tokens(span)), before normalization
//   cls / last = result of the first / last span
LLAMA_API bool llama_batch_ext_set_pool_span(struct llama_batch_ext * batch, int32_t idx, int32_t span);

// role of a span, read by a decision head (clef, vllm-decision2)
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// An option belongs to the last question before it
enum llama_pool_span_type {
    LLAMA_POOL_SPAN_TYPE_DEFAULT                  = 0, // pooled with the context pooling type
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL   = 1, // text of a question
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE = 2,
    LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE  = 3,
    LLAMA_POOL_SPAN_TYPE_DECISION_OPTION          = 4, // text of an option
};
LLAMA_API bool llama_batch_ext_set_pool_span_type(struct llama_batch_ext * batch, int32_t span, enum llama_pool_span_type type);

// result of a span of the last batch, nullptr if none
// n_embd_out pooled values, or 1 score for an option span of a decision head
LLAMA_API float * llama_get_embeddings_pool_span(struct llama_context * ctx, int32_t span);

// max spans accepted in one ubatch: 64 when pooling, 1024 for decision heads
LLAMA_API uint32_t llama_n_spans_max(const struct llama_context * ctx);

// max number of spans pooled in one batch
#define LLAMA_MAX_POOL_SPANS 64

// entries packed after a shared prefix in one sequence, contexts without memory only
// 0 (default) is seen by all, scope k > 0 is hidden from other scopes in full attn layers
LLAMA_API bool llama_batch_ext_set_attn_scope(struct llama_batch_ext * batch, int32_t idx, int32_t scope);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);

// The memory of ctx_other that this context's memory is a view of, or NULL when its memory is its own.
// A context can read the weights of ctx_other and still keep its own memory.
LLAMA_API llama_memory_t llama_get_memory_other(const struct llama_context * ctx);

// Calibration table of a decision model ("<arch>.decision.calibration.<name>"): raw, calibrated, raw, calibrated, ...; empty if none
LLAMA_API std::vector<float> llama_model_decision_calibration(const struct llama_model * model, const char * name);

//
// model/context data extraction
//

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);

// same as above, but only the rows of the given tokens, in order (n_tokens * n_embd elements)
// returns the number of elements written or 0 on error
LLAMA_API uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out);

// weights of the loaded model with this name, writing to them changes the model
// can be more than one, e.g. tied embeddings loaded in 2 buffers
// It will be removed as part of the quantization refactor (https://github.com/ggml-org/llama.cpp/issues/34801)
LLAMA_API std::vector<ggml_tensor *> llama_quant_get_tensors(const llama_model * model, const char * name);

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
LLAMA_API uint32_t llama_model_n_tokens_delay(const struct llama_model * model);

// each sequence is paired with an unconditional one at n_seq_max / 2 + seq_id, in a unified KV cache
LLAMA_API bool llama_model_classifier_free_guidance(const struct llama_model * model);
