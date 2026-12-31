#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-graph.h"

#include <map>
#include <memory>
#include <functional>
#include <vector>

struct llama_ubatch;

class llama_batch_allocr;

class llama_io_write_i;
class llama_io_read_i;

struct llama_memory_params {
    // kv cache
    ggml_type type_k;
    ggml_type type_v;

    // use full-size SWA cache
    bool swa_full;

    llama_context_type ctx_type;

    llama_memory_t mem_other;

    // only simulate the memory allocations
    bool no_alloc;
};

// the tensor contexts and backend buffers of a memory instance
// with no_alloc, dummy buffers are attached instead of allocating the tensor data, so the memory use can still be measured
// a memory instance built while a memory plan is recorded (see llama_memory_alloc_planning) is also no_alloc
struct llama_memory_bufs {
    explicit llama_memory_bufs(bool no_alloc);

    // allocate the tensors of ctx on buft, or attach a dummy buffer if no_alloc is set
    // `kind` is the memory component the buffer backs, as a memory plan records it
    // returns the buffer, for logging
    ggml_backend_buffer_t emplace(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft, const char * name, llama_memory_plan_buffer_kind kind);

    // the memory used by the tensors: the buffer sizes, or the simulated sizes if no_alloc is set
    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // allocate a single ctx buffer - for the memory instances that keep their own buffer layout
    static ggml_backend_buffer_ptr alloc_buf(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, const char * name);

    bool empty() const { return bufs.empty(); }

    auto begin()       { return bufs.begin(); }
    auto end()         { return bufs.end();   }
    auto begin() const { return bufs.begin(); }
    auto end()   const { return bufs.end();   }

    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> bufs;

    const bool no_alloc;
};

enum llama_memory_status {
    LLAMA_MEMORY_STATUS_SUCCESS = 0,
    LLAMA_MEMORY_STATUS_NO_UPDATE,
    LLAMA_MEMORY_STATUS_FAILED_PREPARE,
    LLAMA_MEMORY_STATUS_FAILED_COMPUTE,
};

// helper function for combining the status of two memory contexts
// useful for implementing hybrid memory types (e.g. iSWA)
llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1);

// helper function for checking if a memory status indicates a failure
bool llama_memory_status_is_fail(llama_memory_status status);

// the interface for managing the memory context during batch processing
// this interface is implemented per memory type. see:
//   - llama_kv_cache_context
//   - llama_kv_cache_iswa_context
//   ...
//
// the only method that should mutate the memory and the memory context is llama_memory_i::apply()
struct llama_memory_context_i {
    virtual ~llama_memory_context_i() = default;

    // consume the current ubatch from the context and proceed to the next one
    // return false if we are done
    virtual bool next() = 0;

    // apply the memory state for the current ubatch to the memory object
    // return false on failure
    virtual bool apply() = 0;

    // get the current ubatch
    virtual const llama_ubatch & get_ubatch() const = 0;

    // get the status of the memory context - used for error handling and checking if any updates would be applied
    virtual llama_memory_status get_status() const = 0;
};

using llama_memory_context_ptr = std::unique_ptr<llama_memory_context_i>;

// opaque owner of a sequence's saved cell metadata (see cells_snapshot), released with llama_memory_cells_free
struct llama_memory_cells_i {
    virtual ~llama_memory_cells_i() = default;
};

using llama_memory_cells_t = llama_memory_cells_i *;

// general concept of LLM memory
// the KV cache is a type of LLM memory, but there can be other types
struct llama_memory_i {
    // this callback is used to filter out layers that should not be included in the cache
    using layer_filter_cb = std::function<bool(int32_t il)>;

    // this callback is used to specify which layers should reuse memory from other layers
    // return negative value to indicate that the layer il should not reuse memory
    using layer_reuse_cb = std::function<int32_t(int32_t il)>;

    using layer_share_cb = std::function<int32_t(int32_t il)>;

    virtual ~llama_memory_i() = default;

    // split the input batch into a set of ubatches and verify that they can fit into the cache
    // return a context object containing the ubatches and memory state required to process them
    // check the llama_memory_context_i::get_status() for the result
    // embd_all: keep all the tokens of a sequence in one ubatch (all tokens are output, or the attention is non-causal)
    virtual llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) = 0;

    // simulate full cache, used for allocating worst-case compute buffers
    virtual llama_memory_context_ptr init_full() = 0;

    // simulate a full cache whose sequences span at most n_cells cells: each attention cache views min(n_cells, its size)
    // cells, used for allocating the compute buffers of the graphs over a shorter extent
    // returns nullptr if the memory cannot simulate a shorter extent
    virtual llama_memory_context_ptr init_full_extent(uint32_t n_cells) {
        GGML_UNUSED(n_cells);
        return nullptr;
    }

    // prepare for any pending memory updates, such as shifts, copies, etc.
    // status == LLAMA_MEMORY_STATUS_NO_UPDATE if there is nothing to update
    virtual llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) = 0;

    // getters
    virtual bool get_can_shift() const = 0;

    //
    // ops
    //

    // if data == true, the data buffers will also be cleared together with the metadata
    virtual void clear(bool data) = 0;

    virtual bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) = 0;
    virtual void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) = 0;
    virtual void seq_keep(llama_seq_id seq_id) = 0;
    virtual void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) = 0;
    virtual void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) = 0;

    virtual llama_pos seq_pos_min(llama_seq_id seq_id) const = 0;
    virtual llama_pos seq_pos_max(llama_seq_id seq_id) const = 0;

    // record tok as the token at position pos of seq_id, in place of the one its batch was decoded with
    // false if the memory keeps a record of tokens it cannot correct, or holds no cell there
    // see llama_state_late_tokens()
    virtual bool seq_tok_set(llama_seq_id /*seq_id*/, llama_pos /*pos*/, llama_token /*tok*/) { return false; }

    // see llama_memory_set_cell_callback and llama_memory_seq_set_cells
    virtual bool set_cell_callback(llama_memory_cell_callback /*cb*/, void * /*user_data*/) { return false; }
    virtual bool seq_set_cells(llama_seq_id /*seq_id*/, llama_pos /*p0*/, const int32_t * /*cells*/, const llama_token * /*tokens*/, size_t /*n*/) { return false; }

    // see llama_memory_seq_set_state
    virtual bool seq_set_state(llama_seq_id /*seq_id*/, uint32_t /*row*/, llama_pos /*pos*/) { return false; }

    // see llama_memory_seq_swa_placement; all zero for a memory without a sliding-window cache
    virtual llama_memory_swa_placement swa_placement(llama_seq_id /*seq_id*/) const { return {}; }

    // snapshot / restore a sequence's cell metadata (positions, sequence membership and the slot-search cursor), not the cell data
    // for a caller that submits the same ubatches in several passes and needs each pass placed identically, e.g. one
    // range of layers at a time: removing the span and submitting it again does not do that, because a sliding-window
    // cache recycles cells as positions scroll out
    // restore reports no failure; the recurrent and hybrid memories log a snapshot they cannot take and leave their cells unchanged
    virtual llama_memory_cells_t cells_snapshot(llama_seq_id /*seq_id*/) const { return nullptr; }
    virtual void cells_restore(llama_seq_id /*seq_id*/, const llama_memory_cells_i * /*snap*/) {}

    virtual std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const = 0;

    // number of layers whose K/V are in the --kv-offload-dir file
    virtual uint32_t n_layers_in_file() const { return 0; }

    //
    // state write/read
    //

    virtual void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const = 0;
    virtual void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) = 0;
};

using llama_memory_ptr = std::unique_ptr<llama_memory_i>;
