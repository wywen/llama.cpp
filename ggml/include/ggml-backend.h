#pragma once

#include "ggml.h"
#include "ggml-alloc.h"

#ifdef GGML_BACKEND_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__) && !defined(GGML_IS_DEVICE_COMPILE)
#        ifdef GGML_BACKEND_BUILD
#            define GGML_BACKEND_API __declspec(dllexport) extern
#        else
#            define GGML_BACKEND_API __declspec(dllimport) extern
#        endif
#    else
#        define GGML_BACKEND_API __attribute__ ((visibility ("default"))) extern
#    endif
#else
#    define GGML_BACKEND_API extern
#endif

#ifdef  __cplusplus
extern "C" {
#endif

    typedef struct ggml_backend_buffer_type * ggml_backend_buffer_type_t;
    typedef struct ggml_backend_buffer * ggml_backend_buffer_t;
    typedef struct ggml_backend_event * ggml_backend_event_t;
    typedef struct ggml_backend * ggml_backend_t;
    typedef void * ggml_backend_graph_plan_t;
    typedef struct ggml_backend_reg * ggml_backend_reg_t;
    typedef struct ggml_backend_device * ggml_backend_dev_t;


    //
    // Backend buffer type
    //

    GGML_API const char *          ggml_backend_buft_name            (ggml_backend_buffer_type_t buft);
    GGML_API ggml_backend_buffer_t ggml_backend_buft_alloc_buffer    (ggml_backend_buffer_type_t buft, size_t size);
    GGML_API ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_n  (ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors);
    GGML_API size_t                ggml_backend_buft_get_alignment   (ggml_backend_buffer_type_t buft);
    GGML_API size_t                ggml_backend_buft_get_max_size    (ggml_backend_buffer_type_t buft);
    GGML_API size_t                ggml_backend_buft_get_alloc_size  (ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor);
    GGML_API size_t                ggml_backend_buft_get_alloc_size_n(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors);
    GGML_API bool                  ggml_backend_buft_is_host         (ggml_backend_buffer_type_t buft);
    GGML_API ggml_backend_dev_t    ggml_backend_buft_get_device      (ggml_backend_buffer_type_t buft);

    //
    // Backend buffer
    //

    enum ggml_backend_buffer_usage {
        GGML_BACKEND_BUFFER_USAGE_ANY = 0,
        GGML_BACKEND_BUFFER_USAGE_WEIGHTS = 1,
        GGML_BACKEND_BUFFER_USAGE_COMPUTE = 2,
    };

    GGML_API const char *                   ggml_backend_buffer_name          (ggml_backend_buffer_t buffer);
    GGML_API void                           ggml_backend_buffer_free          (ggml_backend_buffer_t buffer);
    GGML_API void *                         ggml_backend_buffer_get_base      (ggml_backend_buffer_t buffer);
    GGML_API size_t                         ggml_backend_buffer_get_size      (ggml_backend_buffer_t buffer);
    GGML_API enum ggml_status               ggml_backend_buffer_init_tensor   (ggml_backend_buffer_t buffer, struct ggml_tensor * tensor);
    GGML_API size_t                         ggml_backend_buffer_get_alignment (ggml_backend_buffer_t buffer);
    GGML_API size_t                         ggml_backend_buffer_get_max_size  (ggml_backend_buffer_t buffer);
    GGML_API size_t                         ggml_backend_buffer_get_alloc_size(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor);
    GGML_API void                           ggml_backend_buffer_clear         (ggml_backend_buffer_t buffer, uint8_t value);
    GGML_API bool                           ggml_backend_buffer_is_host       (ggml_backend_buffer_t buffer);
    GGML_API void                           ggml_backend_buffer_set_usage     (ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage);
    GGML_API enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage     (ggml_backend_buffer_t buffer);
    GGML_API ggml_backend_buffer_type_t     ggml_backend_buffer_get_type      (ggml_backend_buffer_t buffer);
    GGML_API void                           ggml_backend_buffer_reset         (ggml_backend_buffer_t buffer);

    // tensor copy between different backends
    GGML_API void ggml_backend_tensor_copy  (const struct ggml_tensor * src, struct ggml_tensor * dst);
    GGML_API void ggml_backend_tensor_copy_n(const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors);

    //
    // Backend (stream)
    //

    GGML_API ggml_guid_t  ggml_backend_guid(ggml_backend_t backend);
    GGML_API const char * ggml_backend_name(ggml_backend_t backend);
    GGML_API void         ggml_backend_free(ggml_backend_t backend);

    GGML_API ggml_backend_buffer_type_t ggml_backend_get_default_buffer_type(ggml_backend_t backend);
    GGML_API ggml_backend_buffer_t      ggml_backend_alloc_buffer(ggml_backend_t backend, size_t size);
    GGML_API size_t                     ggml_backend_get_alignment(ggml_backend_t backend);
    GGML_API size_t                     ggml_backend_get_max_size(ggml_backend_t backend);

    GGML_API void ggml_backend_tensor_set_async   (ggml_backend_t backend,       struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);
    GGML_API void ggml_backend_tensor_get_async   (ggml_backend_t backend, const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size);
    GGML_API void ggml_backend_tensor_set_2d_async(ggml_backend_t backend,       struct ggml_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    GGML_API void ggml_backend_tensor_get_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);

    // "offset" refers to the offset in tensor->data for setting/getting data
    GGML_API void ggml_backend_tensor_set   (      struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);
    GGML_API void ggml_backend_tensor_get   (const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size);
    GGML_API void ggml_backend_tensor_set_2d(      struct ggml_tensor * tensor, const void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    GGML_API void ggml_backend_tensor_get_2d(const struct ggml_tensor * tensor,       void * data, size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data);
    GGML_API void ggml_backend_tensor_set_n (      struct ggml_tensor * const * tensors, const void * data, const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors);
    GGML_API void ggml_backend_tensor_get_n (const struct ggml_tensor * const * tensors,       void * data, const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors);
    GGML_API void ggml_backend_tensor_memset(      struct ggml_tensor * tensor,     uint8_t value, size_t offset, size_t size);

    GGML_API void ggml_backend_synchronize(ggml_backend_t backend);

    GGML_API ggml_backend_graph_plan_t ggml_backend_graph_plan_create(ggml_backend_t backend, struct ggml_cgraph * cgraph);
    GGML_API void                      ggml_backend_graph_plan_free  (ggml_backend_t backend, ggml_backend_graph_plan_t plan);

    GGML_API enum ggml_status ggml_backend_graph_plan_compute (ggml_backend_t backend, ggml_backend_graph_plan_t plan);
    GGML_API enum ggml_status ggml_backend_graph_compute      (ggml_backend_t backend, struct ggml_cgraph * cgraph);
    GGML_API enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, struct ggml_cgraph * cgraph);

    // NOTE: will be removed, use device version instead
    GGML_API bool ggml_backend_supports_op(ggml_backend_t backend, const struct ggml_tensor * op);
    GGML_API bool ggml_backend_supports_buft(ggml_backend_t backend, ggml_backend_buffer_type_t buft);
    GGML_API bool ggml_backend_offload_op(ggml_backend_t backend, const struct ggml_tensor * op);

    // asynchronous copy
    // the copy is performed after all the currently queued operations in backend_src
    // backend_dst will wait for the copy to complete before performing other operations
    // automatic fallback to sync copy if async is not supported
    GGML_API void ggml_backend_tensor_copy_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor * src, struct ggml_tensor * dst);

    GGML_API ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t backend);

    //
    // Events
    //

    GGML_API ggml_backend_event_t ggml_backend_event_new(ggml_backend_dev_t device);
    GGML_API void                 ggml_backend_event_free(ggml_backend_event_t event);
    GGML_API void                 ggml_backend_event_record(ggml_backend_event_t event, ggml_backend_t backend);
    GGML_API void                 ggml_backend_event_synchronize(ggml_backend_event_t event);
    GGML_API void                 ggml_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event);

    //
    // Backend device
    //

    enum ggml_backend_dev_type {
        // CPU device using system memory
        GGML_BACKEND_DEVICE_TYPE_CPU,
        // GPU device using dedicated memory
        GGML_BACKEND_DEVICE_TYPE_GPU,
        // integrated GPU device using host memory
        GGML_BACKEND_DEVICE_TYPE_IGPU,
        // accelerator devices intended to be used together with the CPU backend (e.g. BLAS or AMX)
        GGML_BACKEND_DEVICE_TYPE_ACCEL,
        // "meta" device wrapping multiple other devices for tensor parallelism
        GGML_BACKEND_DEVICE_TYPE_META,
    };

    // functionality supported by the device
    struct ggml_backend_dev_caps {
        // asynchronous operations
        bool async;
        // pinned host buffer
        bool host_buffer;
        // creating buffers from host ptr
        bool buffer_from_host_ptr;
        // event synchronization
        bool events;
        // mmap is supported for loading
        bool mmap_support;
        // set_tensor_async from host memory can be ordered with the graph computation and can therefore be faster than a blocking write
        bool fast_async_host_input;
    };

    // all the device properties
    struct ggml_backend_dev_props {
        // device name
        const char * name;
        // device description
        const char * description;
        // device free memory in bytes
        size_t memory_free;
        // device total memory in bytes
        size_t memory_total;
        // device type
        enum ggml_backend_dev_type type;
        // device id
        //   for PCI devices, this should be the lower-case PCI bus id formatted as "domain:bus:device.function" (e.g. "0000:c1:00.0")
        //   if the id is unknown, this should be NULL
        const char * device_id;
        // device capabilities
        struct ggml_backend_dev_caps caps;
    };

    GGML_API const char *                  ggml_backend_dev_name(ggml_backend_dev_t device);
    GGML_API const char *                  ggml_backend_dev_description(ggml_backend_dev_t device);
    GGML_API void                          ggml_backend_dev_memory(ggml_backend_dev_t device, size_t * free, size_t * total);
    GGML_API enum ggml_backend_dev_type    ggml_backend_dev_type(ggml_backend_dev_t device);
    GGML_API void                          ggml_backend_dev_get_props(ggml_backend_dev_t device, struct ggml_backend_dev_props * props);
    GGML_API ggml_backend_reg_t            ggml_backend_dev_backend_reg(ggml_backend_dev_t device);
    GGML_API ggml_backend_t                ggml_backend_dev_init(ggml_backend_dev_t device, const char * params);
    GGML_API ggml_backend_buffer_type_t    ggml_backend_dev_buffer_type(ggml_backend_dev_t device);
    GGML_API ggml_backend_buffer_type_t    ggml_backend_dev_host_buffer_type(ggml_backend_dev_t device);
    GGML_API ggml_backend_buffer_t         ggml_backend_dev_buffer_from_host_ptr(ggml_backend_dev_t device, void * ptr, size_t size, size_t max_tensor_size);

    GGML_API bool                          ggml_backend_dev_supports_op(ggml_backend_dev_t device, const struct ggml_tensor * op);
    GGML_API bool                          ggml_backend_dev_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft);
    GGML_API bool                          ggml_backend_dev_offload_op(ggml_backend_dev_t device, const struct ggml_tensor * op);

    //
    // Device implementations of GGML_OP_CUSTOM nodes
    //
    // A GGML_OP_CUSTOM node (ggml_custom_4d, ggml_custom_inplace) carries the CPU function that computes it. A caller
    // can register, on a device whose backend takes them, an implementation for the nodes of one CPU function, its key.
    // The device then supports such a node when the implementation's `supports` accepts it, so the scheduler can place
    // the node on the device, and the backend computes the node by calling `encode` in its place, with the backend's
    // native encoding context. The same graph still runs on the CPU through the function itself wherever a device does
    // not take the node.
    //
    // Contract:
    // - the node's work reads only the node's srcs and writes only the node itself; a tensor it also touches is passed
    //   as one more src (ggml_custom_4d takes up to GGML_MAX_SRC - 1 of them). The backend orders, synchronizes and
    //   reorders the node by these tensors' memory alone, as it does a stock op, so the node costs no barrier, split
    //   or encoder of its own; memory that is not a tensor of the graph is the caller's to order;
    // - `encode` records the node's work into the native context and leaves it open (it does not end, commit or
    //   submit it); returning false aborts the compute, naming the node;
    // - `supports` gives the same answer for the same node every time it is asked;
    // - `supports` and `encode` may be called from several threads at once;
    // - a CUSTOM node is never fused with another node;
    // - a buffer type may size a CUSTOM node past ggml_nbytes (get_alloc_size), for scratch the implementation uses
    //   past the node's data: the node then owns those bytes as it owns its data. An implementation that needs such
    //   scratch gives its size through `alloc_size`, and the device's buffer types then size its nodes with it;
    // - `alloc_size` gives the same answer for the same node every time it is asked, and may be called from several
    //   threads at once, also for a node the device does not compute.
    //
    // The native context of each backend that takes implementations:
    // - Metal: the id<MTLComputeCommandEncoder> the node is encoded into (see ggml-metal.h)
    // Reserved for backends that may take them later:
    // - CUDA: the cudaStream_t the node runs on
    // - Vulkan: the command buffer the node is recorded into, with a helper to bind tensors
    //

    // may the device take `node`, a GGML_OP_CUSTOM node whose function is the implementation's key?
    typedef bool (*ggml_backend_custom_supports_t)(void * user_data, const struct ggml_tensor * node);

    // record `node` into `native_ctx`, the backend's native encoding context; false on failure
    typedef bool (*ggml_backend_custom_encode_t)(void * user_data, const struct ggml_tensor * node, void * native_ctx);

    // the bytes the buffer of `node`, a GGML_OP_CUSTOM node whose function is the implementation's key, holds for it:
    // its data and the scratch past it; a value below ggml_nbytes(node) counts as ggml_nbytes(node)
    typedef size_t (*ggml_backend_custom_alloc_size_t)(void * user_data, const struct ggml_tensor * node);

    struct ggml_backend_custom_op {
        ggml_custom_op_t                 key;        // the CPU function of the nodes it implements
        ggml_backend_custom_supports_t   supports;   // NULL: every node with the key
        ggml_backend_custom_encode_t     encode;
        void *                           user_data;  // passed to each function, and kept alive by the caller as long as
                                                     // the device
        ggml_backend_custom_alloc_size_t alloc_size; // NULL: ggml_nbytes(node), no scratch
    };

    // register `op` on `device`, for the nodes asked about and graphs computed after the call; the entry is copied
    // and stays for the device's lifetime. False when the device's backend takes no implementations; false, with a
    // log line, when key or encode is NULL, the key is already registered on the device or the device holds no more
    GGML_API bool                          ggml_backend_dev_add_custom_op(ggml_backend_dev_t device, const struct ggml_backend_custom_op * op);

    //
    // Backend (reg)
    //

    GGML_API const char *       ggml_backend_reg_name(ggml_backend_reg_t reg);
    GGML_API size_t             ggml_backend_reg_dev_count(ggml_backend_reg_t reg);
    GGML_API ggml_backend_dev_t ggml_backend_reg_dev_get(ggml_backend_reg_t reg, size_t index);
    GGML_API void *             ggml_backend_reg_get_proc_address(ggml_backend_reg_t reg, const char * name);

    // Common functions that may be obtained using ggml_backend_reg_get_proc_address

    // Context management and operations for faster communication between backends, used for tensor parallelism (meta backend)
    typedef void * (*ggml_backend_comm_init_t)(ggml_backend_t * backends, size_t n_backends);

    // Builds the communicator for the case where each rank is a separate process, so a process
    // owns one backend of the communicator rather than all of them.
    //
    // The caller provides bootstrap_callback, which moves bytes between the ranks before the
    // communicator exists. Each rank passes size bytes in send_buf, and recv_buf receives
    // world_size * size bytes in rank order. The backend decides what to exchange and how many
    // times to call it, and every rank must make the same calls in the same order.
    // comm_init_rank blocks until all world_size ranks have joined.
    typedef bool   (*ggml_backend_comm_bootstrap_callback)(void * user_data, const void * send_buf, void * recv_buf, size_t size);
    typedef void * (*ggml_backend_comm_init_rank_t)(ggml_backend_t backend, int rank, int world_size, ggml_backend_comm_bootstrap_callback bootstrap_callback, void * bootstrap_callback_data);

    typedef void   (*ggml_backend_comm_free_t)(void * comm_ctx);
    typedef bool   (*ggml_backend_comm_allreduce_tensor_t)(void * comm_ctx, struct ggml_tensor ** tensors);

    // Split buffer type for tensor parallelism (old)
    typedef ggml_backend_buffer_type_t   (*ggml_backend_split_buffer_type_t)(int main_device, const float * tensor_split);
    // Set the number of threads for the backend
    typedef void                         (*ggml_backend_set_n_threads_t)(ggml_backend_t backend, int n_threads);
    // Get additional buffer types provided by the device (returns a NULL-terminated array)
    typedef ggml_backend_buffer_type_t * (*ggml_backend_dev_get_extra_bufts_t)(ggml_backend_dev_t device);
    // Preprocess a graph before scheduling, e.g. to prefetch supports_op results for all nodes so that later calls are cheap
    typedef void                         (*ggml_backend_dev_graph_preprocess_t)(ggml_backend_dev_t device, const struct ggml_cgraph * graph);
    // Set the abort callback for the backend
    typedef void                         (*ggml_backend_set_abort_callback_t)(ggml_backend_t backend, ggml_abort_callback abort_callback, void * abort_callback_data);
    // Get a list of feature flags supported by the backend (returns a NULL-terminated array)
    struct ggml_backend_feature {
        const char * name;
        const char * value;
    };
    typedef struct ggml_backend_feature * (*ggml_backend_get_features_t)(ggml_backend_reg_t reg);

    //
    // Backend registry
    //

    GGML_API void ggml_backend_register(ggml_backend_reg_t reg);

    GGML_API void ggml_backend_device_register(ggml_backend_dev_t device);

    // Backend (reg) enumeration
    GGML_API size_t             ggml_backend_reg_count(void);
    GGML_API ggml_backend_reg_t ggml_backend_reg_get(size_t index);
    GGML_API ggml_backend_reg_t ggml_backend_reg_by_name(const char * name);

    // Device enumeration
    GGML_API size_t             ggml_backend_dev_count(void);
    GGML_API ggml_backend_dev_t ggml_backend_dev_get(size_t index);
    GGML_API ggml_backend_dev_t ggml_backend_dev_by_name(const char * name);
    GGML_API ggml_backend_dev_t ggml_backend_dev_by_type(enum ggml_backend_dev_type type);

    // Direct backend (stream) initialization
    // = ggml_backend_dev_init(ggml_backend_dev_by_name(name), params)
    GGML_API ggml_backend_t ggml_backend_init_by_name(const char * name, const char * params);
    // = ggml_backend_dev_init(ggml_backend_dev_by_type(type), params)
    GGML_API ggml_backend_t ggml_backend_init_by_type(enum ggml_backend_dev_type type, const char * params);
    // = ggml_backend_dev_init(ggml_backend_dev_by_type(GPU) OR ggml_backend_dev_by_type(CPU), NULL)
    GGML_API ggml_backend_t ggml_backend_init_best(void);

    // Load a backend from a dynamic library and register it
    GGML_API ggml_backend_reg_t ggml_backend_load(const char * path);
    // Unload a backend if loaded dynamically and unregister it
    GGML_API void               ggml_backend_unload(ggml_backend_reg_t reg);
    // Load all known backends from dynamic libraries
    GGML_API void               ggml_backend_load_all(void);
    GGML_API void               ggml_backend_load_all_from_path(const char * dir_path);

    //
    // Backend scheduler
    //

    // The backend scheduler allows for multiple backend devices to be used together
    // Handles compute buffer allocation, assignment of tensors to backends, and copying of tensors between backends
    // The backends are selected based on:
    // - the backend that supports the operation
    // - the location of the pre-allocated tensors (e.g. the weights)
    /*
      Example usage:

        // operations that use tensors allocated in a buffer with USAGE_WEIGHTS will be assigned
        // preferably to run on the same backend as the buffer
        ggml_backend_buffer_set_usage(buf_weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        sched = ggml_backend_sched_new({backend_gpu, backend_gpu2, backend_cpu}, NULL, num_backends, GGML_DEFAULT_GRAPH_SIZE, false, true);

        // initialize buffers from a max size graph (optional)
        reserve_graph = build_graph(sched, max_batch_size);

        // manually assign nodes to a backend (optional, should not be needed in most cases)
        struct ggml_tensor * node = ggml_mul_mat(ctx, ...);
        ggml_backend_sched_set_tensor_backend(sched, node, backend_gpu);

        ggml_backend_sched_reserve(sched, reserve_graph);

        // compute
        graph = build_graph(sched); // the graph and its tensors are single-use in terms of allocation, multi-use in terms of computation
        for (int i = 0; i < 10; ++i) {
            ggml_backend_sched_graph_compute(sched, graph); // on the first iteration the graph is allocated automatically
        }

        // if there are graph inputs:
        graph = build_graph(sched); // get a new graph that is not allocated (the metadata for the old graph is freed once ggml_free is called)
        ggml_backend_sched_reset(sched); // clear the allocation of the previous graph
        ggml_backend_sched_alloc_graph(sched, graph); // explicitly allocate the new graph but do not execute it
        ggml_backend_tensor_set(input_tensor, ...); // copy data to the newly allocated graph tensors
        ggml_backend_sched_graph_compute(sched, graph); // execute the graph

        // as an alternative to the above it is also possible to assign the inputs to a dedicated context and
        // allocate them statically via ggml_backend_alloc_ctx_tensors
    }
    */

    typedef struct ggml_backend_sched * ggml_backend_sched_t;

    // Evaluation callback for each node in the graph (set with ggml_backend_sched_set_eval_callback)
    // when ask == true, the scheduler wants to know if the user wants to observe this node
    // this allows the scheduler to batch nodes together in order to evaluate them in a single call
    //
    // when ask == false, the scheduler is passing the node tensor to the user for observation
    // if the user returns false, the scheduler will cancel the graph compute
    //
    typedef bool (*ggml_backend_sched_eval_callback)(struct ggml_tensor * t, bool ask, void * user_data);

    // Callback while copying input weights of a split
    // if the user returns false the scheduler simply copies the entire weight
    // the callback is called only for input weights in host buffers
    // the callback is called after all non-weight inputs of the split have been copied
    // `src` is the tensor in the previous split
    // `dst` is the copy of `src` in the split
    // `graph` is the compute graph of the split
    typedef bool (*ggml_backend_sched_copy_callback)(ggml_backend_t backend, const struct ggml_tensor * src, struct ggml_tensor * dst, struct ggml_cgraph * graph, void * user_data);

    // Callback when the buffers reserved for a graph are not sufficient and have to be reserved again
    // it happens on the graph allocation path and costs a synchronization of the backends
    // `sched` is the scheduler
    // `graph` is the compute graph being allocated
    // `backend_ids_changed` is true if the backend assignment of the graph nodes changed since the last allocation
    // `graph_size_changed` is true if the graph size changed since the last allocation
    typedef void (*ggml_backend_sched_realloc_callback)(ggml_backend_sched_t sched, struct ggml_cgraph * graph, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // What the scheduler rewrites a graph for
    enum ggml_backend_sched_rewrite_purpose {
        // ggml_backend_sched_reserve, ggml_backend_sched_reserve_size and ggml_backend_sched_split_graph: the graph
        // measures or reserves the compute buffers, and is not computed
        GGML_BACKEND_SCHED_REWRITE_RESERVE,
        // ggml_backend_sched_alloc_graph: the graph is allocated to be computed
        GGML_BACKEND_SCHED_REWRITE_ALLOC,
        // a caller's ggml_backend_sched_rewrite_graph: the graph is inspected as rewritten, and is not split, placed or
        // allocated
        GGML_BACKEND_SCHED_REWRITE_PLAN,
    };

    // Initialize a backend scheduler, backends with low index are given priority over backends with high index
    // graph_size is the initial number of graph nodes, the scheduler grows to fit larger graphs
    GGML_API ggml_backend_sched_t ggml_backend_sched_new(ggml_backend_t * backends, ggml_backend_buffer_type_t * bufts, int n_backends, size_t graph_size, bool parallel, bool op_offload);
    GGML_API void                 ggml_backend_sched_free(ggml_backend_sched_t sched);

    // Initialize backend buffers from a measure graph
    // both split the graph with the backends assigned to its nodes before the call (reset the scheduler before building
    // the graph) and by the driver's rewrite, and leave the scheduler reset
    // both return false if the driver's rewrite fails; under a driver that measures, neither allocates
    // (see ggml_backend_sched_driver.measure)
    // under a driver that allocates, ggml_backend_sched_reserve_size reports for each backend the compute buffers the caller
    // gave it (see ggml_backend_sched_get_buffer_size)
    GGML_API bool                 ggml_backend_sched_reserve_size(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes);
    GGML_API bool                 ggml_backend_sched_reserve(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph); // returns success

    // Create a scheduler that allocates its graphs in the compute buffers of parent, the backends must use the same devices and buffer types
    // The buffers grow to fit the graphs of the parent and of all its children, see ggml_gallocr_new_child
    // Schedulers that share buffers must not compute at the same time: the caller synchronizes one before the other uses the buffers
    GGML_API ggml_backend_sched_t ggml_backend_sched_new_child(ggml_backend_sched_t parent, ggml_backend_t * backends, ggml_backend_buffer_type_t * bufts, int n_backends, size_t graph_size, bool parallel, bool op_offload);

    // Returns false if not allocated yet, or if a scheduler that uses the same buffers reallocated them since: build and allocate the graph again
    GGML_API bool                 ggml_backend_sched_can_reuse(ggml_backend_sched_t sched);

    // What a scheduler holds about one graph: its splits, the backends of its tensors and their copies.
    // Swapping it out keeps an allocated graph while the scheduler runs others. Swapped back in, the graph computes
    // again without ggml_backend_sched_alloc_graph: call ggml_backend_sched_prepare_graph and set every input, as other
    // graphs may have used the memory of any of its tensors in between.
    // Only for a scheduler whose driver allocates (ggml_backend_sched_set_driver). Reset or free every state when the
    // compute buffers or the driver change; the graph and its tensors must outlive the state that holds them
    typedef struct ggml_backend_sched_graph_state * ggml_backend_sched_graph_state_t;

    // An empty state with room for `graph_size` nodes and leafs, grown for a larger graph; NULL without a driver that allocates
    GGML_API ggml_backend_sched_graph_state_t ggml_backend_sched_graph_state_new (ggml_backend_sched_t sched, size_t graph_size);
    // Synchronize the scheduler first if it computed the graph of `state`
    GGML_API void                             ggml_backend_sched_graph_state_free(ggml_backend_sched_graph_state_t state);
    // The host memory of `state`, in bytes; NULL is the state the scheduler holds
    GGML_API size_t                           ggml_backend_sched_graph_state_size(ggml_backend_sched_t sched, ggml_backend_sched_graph_state_t state);
    // Exchanges the scheduler's state with `state`, which was made for this scheduler
    // Returns false, changing nothing, without a driver that allocates
    GGML_API bool                             ggml_backend_sched_swap_graph_state(ggml_backend_sched_t sched, ggml_backend_sched_graph_state_t state);

    GGML_API int                  ggml_backend_sched_get_n_backends(ggml_backend_sched_t sched);
    GGML_API ggml_backend_t       ggml_backend_sched_get_backend(ggml_backend_sched_t sched, int i);

    // Get the number of splits of the last graph
    GGML_API int                  ggml_backend_sched_get_n_splits(ggml_backend_sched_t sched);
    GGML_API int                  ggml_backend_sched_get_n_copies(ggml_backend_sched_t sched);

    GGML_API struct ggml_cgraph * ggml_backend_sched_get_graph(ggml_backend_sched_t sched);

    GGML_API ggml_backend_buffer_type_t ggml_backend_sched_get_buffer_type(ggml_backend_sched_t sched, ggml_backend_t backend);
    GGML_API size_t                     ggml_backend_sched_get_buffer_size(ggml_backend_sched_t sched, ggml_backend_t backend);

    GGML_API void                 ggml_backend_sched_set_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node, ggml_backend_t backend);
    GGML_API ggml_backend_t       ggml_backend_sched_get_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node);

    // Split graph without allocating it (returns false if the driver's rewrite fails, or its place refuses the
    // graph, see ggml_backend_sched_set_driver)
    // afterwards ggml_backend_sched_get_graph is the graph in the order the backends compute it: each split's nodes as
    // its backend's graph_optimize ordered them, after the copies of the split's inputs, and a view node after each node
    // until which a backend asked a tensor to stay allocated
    GGML_API bool                 ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph);

    // Allocate and compute graph on the backend scheduler
    GGML_API bool                 ggml_backend_sched_alloc_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph); // returns success
    GGML_API enum ggml_status     ggml_backend_sched_graph_compute(ggml_backend_sched_t sched, struct ggml_cgraph * graph);
    GGML_API enum ggml_status     ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, struct ggml_cgraph * graph);
    GGML_API void                 ggml_backend_sched_synchronize(ggml_backend_sched_t sched);

    // Reset all assignments and allocators - must be called before changing the node backends or allocating a new graph.
    // This in effect deallocates all tensors that were previously allocated and leaves them with dangling pointers.
    // The correct way to use this API is to discard the deallocated tensors and create new ones.
    GGML_API void                 ggml_backend_sched_reset(ggml_backend_sched_t sched);

    // Set a callback to be called for each resulting node during graph compute
    // a driver's run serves it, see ggml_backend_sched_get_eval_callback
    GGML_API void                 ggml_backend_sched_set_eval_callback(ggml_backend_sched_t sched, ggml_backend_sched_eval_callback callback, void * user_data);
    // The eval callback and, in `user_data`, its user data; NULL without one
    GGML_API ggml_backend_sched_eval_callback ggml_backend_sched_get_eval_callback(ggml_backend_sched_t sched, void ** user_data);

    // The plan of a split, for a driver's run, which makes the copies and hands each split's graph to its backend.
    // The scheduler's own loop takes the splits in order, and for each one: a synchronize of the backend of the split
    // before if the split has no input and runs on another backend, the copies that are not host weights, a
    // synchronize of the split backend if one of them reads host memory later, the copies of the next split's inputs
    // that this split's backend holds and this split does not write, the host weight copies through the copy
    // callback, then the compute, which serves the eval callback.
    GGML_API ggml_backend_t       ggml_backend_sched_get_split_backend(ggml_backend_sched_t sched, int split_id);
    // The nodes of the split, in the order its backend computes them
    GGML_API struct ggml_cgraph * ggml_backend_sched_get_split_graph(ggml_backend_sched_t sched, int split_id);
    GGML_API int                  ggml_backend_sched_get_split_n_inputs(ggml_backend_sched_t sched, int split_id);
    // The tensor input `input_id` of the split copies. `copy` is set to its copy on the split backend and
    // `requires_copy` to whether a computed node reads it: an input that none reads is not copied
    GGML_API struct ggml_tensor * ggml_backend_sched_get_split_input(ggml_backend_sched_t sched, int split_id, int input_id, struct ggml_tensor ** copy, bool * requires_copy);

    // Runs the driver's rewrite, if it has one, on a graph for `purpose` and restores its invariants, as a reserve
    // or an allocation does before it splits the graph; the graph is not split, placed or allocated
    // returns false if the rewrite fails or the rewritten graph reads a tensor that is neither a node nor a leaf of it
    GGML_API bool                 ggml_backend_sched_rewrite_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph, enum ggml_backend_sched_rewrite_purpose purpose);

    //
    // Driver: the caller's side of a scheduler. A scheduler with a driver runs no split loop of its own: the driver
    // runs every graph. A driver that places and allocates also takes the scheduler's graph allocator's place: it
    // places the nodes of each graph, names the copies of the tensors a backend reads from another, and gives every
    // tensor of the split graph its memory in compute buffers the caller owns.
    //

    // the most compute buffers a caller gives one buffer type
#define GGML_SCHED_MAX_CALLER_BUFFERS 16

    struct ggml_backend_sched_driver {
        // optional. Rewrites a graph in place before the scheduler splits it
        // it runs at the start of ggml_backend_sched_alloc_graph, ggml_backend_sched_reserve,
        // ggml_backend_sched_reserve_size and ggml_backend_sched_split_graph, so a reserved compute buffer is planned
        // for the rewritten graph; returning false fails the call
        // it may add nodes with ggml_build_forward_expand, change the srcs and op params of nodes, and remove a
        // node by setting its entry in ggml_graph_nodes(graph) to NULL, and assign a node's backend with
        // ggml_backend_sched_set_tensor_backend, which the split keeps unless `place` places the node; the tensors it
        // adds come from a ggml_context that the caller owns and keeps alive while the graph is in use; the graph's
        // node capacity bounds the nodes it can add
        // after it returns, the scheduler moves each node that is out of order to just before its first reader,
        // keeping the relative order of the other nodes, and recounts the uses of each tensor; the call fails if a node
        // reads a tensor that is neither a node nor a leaf of the graph
        // it sees a graph each time it is allocated or reserved: a graph that is passed again keeps the nodes of an
        // earlier rewrite, so it must recognize a graph that it has already rewritten
        // a graph that is computed again without ggml_backend_sched_alloc_graph is not rewritten again
        // `purpose` says what the rewritten graph is for, so a graph whose compute buffers are reserved can be
        // rewritten differently from one that is about to be computed
        bool (*rewrite)(ggml_backend_sched_t sched, struct ggml_cgraph * graph, enum ggml_backend_sched_rewrite_purpose purpose, void * user_data);
        // optional, set together with `alloc`. After `rewrite` and before the graph is split: the driver assigns a
        // backend to the nodes with ggml_backend_sched_set_tensor_backend (and may state the splits, see
        // ggml_backend_sched_set_splits), and names with ggml_backend_sched_set_tensor_copy the copy of each tensor
        // a split reads on a backend that cannot address it; returning false fails the call
        bool (*place)(ggml_backend_sched_t sched, struct ggml_cgraph * graph, void * user_data);
        // optional, set together with `place`: the scheduler then does not run its graph allocator. After the graph is
        // split, with the graph the backends compute (ggml_backend_sched_get_graph): the driver gives each of its
        // tensors that views nothing and has no memory its memory with ggml_backend_sched_alloc_tensor; the scheduler
        // then sets up the views, and fails the call if a tensor is left without memory or `alloc` returns false
        // `reserve` is true for ggml_backend_sched_reserve and ggml_backend_sched_reserve_size, whose tensors keep the
        // memory given to them
        bool (*alloc)(ggml_backend_sched_t sched, struct ggml_cgraph * graph, bool reserve, void * user_data);
        // optional, with `alloc`; NULL reserves through `alloc`. When set, ggml_backend_sched_reserve and
        // ggml_backend_sched_reserve_size allocate nothing: after the graph is split, they hand the graph the backends
        // compute (ggml_backend_sched_get_graph) to measure in place of `alloc`, and leave every tensor without memory.
        // ggml_backend_sched_split_graph and ggml_backend_sched_alloc_graph are unaffected.
        // Returning false fails the call
        bool (*measure)(ggml_backend_sched_t sched, struct ggml_cgraph * graph, void * user_data);
        // optional. Once per allocated graph, after every tensor has its address and before the inputs are set;
        // returning false fails ggml_backend_sched_alloc_graph
        // a graph that is computed again without ggml_backend_sched_alloc_graph needs ggml_backend_sched_prepare_graph
        bool (*prepare)(ggml_backend_sched_t sched, struct ggml_cgraph * graph, void * user_data);
        // required. Runs the splits of the allocated graph, once per graph compute, in place of the scheduler's split
        // loop, and returns the compute's status as ggml_backend_sched_graph_compute_async does: once every split is
        // submitted. It makes each split's copies and computes its graph from the split's plan
        // (ggml_backend_sched_get_split_*), and serves the eval callback (ggml_backend_sched_get_eval_callback)
        // and the copy callback (ggml_backend_sched_get_copy_callback) itself
        enum ggml_status (*run)(ggml_backend_sched_t sched, void * user_data);
        void * user_data;
    };

    // Sets the driver, or with NULL hands the scheduler its own split loop and graph allocator back; resets the
    // scheduler and forgets the compute buffers of an earlier driver
    // returns false, changing nothing, for a driver without `run`, for one with only one of `place` and `alloc` or
    // with `measure` and no `alloc`, and for a scheduler with more than one copy of its inputs (pipeline parallelism)
    GGML_API bool                 ggml_backend_sched_set_driver(ggml_backend_sched_t sched, const struct ggml_backend_sched_driver * driver);
    // The user data of the scheduler's driver, NULL without one
    GGML_API void *               ggml_backend_sched_get_driver_user_data(ggml_backend_sched_t sched);

    // The compute buffers of buffer type `buft` a driver allocates in, as chunks 0 to n_buffers - 1; replaces
    // earlier ones. They serve every backend whose compute buffer type (ggml_backend_sched_get_buffer_type) is `buft`,
    // and stay owned by the caller, which keeps them alive while the scheduler uses them
    // returns false, changing nothing, without a driver that allocates, for a buffer of another type, or past
    // GGML_SCHED_MAX_CALLER_BUFFERS buffers
    GGML_API bool                 ggml_backend_sched_set_compute_buffers(ggml_backend_sched_t sched, ggml_backend_buffer_type_t buft, ggml_backend_buffer_t * buffers, int n_buffers);

    // Names `copy` as the copy of `tensor` that the nodes on `backend` read: a tensor of the layout of `tensor`, without
    // memory, that the driver gives memory like any other. Call it from the driver's `place`; the copy lasts
    // until the scheduler is reset. A split that reads a tensor its backend cannot address fails without a named copy
    GGML_API void                 ggml_backend_sched_set_tensor_copy(ggml_backend_sched_t sched, struct ggml_tensor * tensor, ggml_backend_t backend, struct ggml_tensor * copy);

    // One tensor a stated split reads through its named copy on the split backend
    struct ggml_backend_sched_stated_input {
        struct ggml_tensor * tensor;
        // a computed node reads it: one of the split for a weight in host memory, which every split reading it copies
        // again, and one of the graph for any other tensor
        bool requires_copy;
    };

    // One split of a graph as the caller states it: the nodes i_start to i_end - 1 of the graph, on `backend`
    struct ggml_backend_sched_stated_split {
        ggml_backend_t backend;
        int i_start;
        int i_end;
        const struct ggml_backend_sched_stated_input * inputs;
        int n_inputs;
    };

    // States the splits of the graph being placed. Call it from the driver's `place`. The scheduler then takes the
    // splits and the backends as stated and assigns none itself: every node and leaf of the graph has a backend
    // (ggml_backend_sched_set_tensor_backend), the splits are in order and hold every node between them, the nodes of
    // a split that are not view ops are on its backend, which addresses the buffer one writes in place, and every
    // tensor one of them reads that its backend cannot address is an input, with a named copy
    // (ggml_backend_sched_set_tensor_copy), of that split or of an earlier one on the backend. The split fails where
    // the statement does not hold.
    // returns false, stating nothing, outside the driver's `place`, for splits that are not in order, or for a split
    // that states an input twice
    GGML_API bool                 ggml_backend_sched_set_splits(ggml_backend_sched_t sched, const struct ggml_backend_sched_stated_split * splits, int n_splits);

    // Gives `tensor` its memory at `offset` of compute buffer `chunk` of its backend's buffer type. Call it from the
    // driver's `alloc`, for a tensor of the split graph that views nothing and has no memory
    // returns false, changing nothing, past the buffer's end, at an offset its alignment does not admit, for a chunk the
    // caller did not give, or for a tensor that has no backend or already has memory
    GGML_API bool                 ggml_backend_sched_alloc_tensor(ggml_backend_sched_t sched, struct ggml_tensor * tensor, int chunk, size_t offset);

    // Calls the driver's `prepare` for a graph that is already allocated (returns true if it has none)
    GGML_API bool                 ggml_backend_sched_prepare_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph);

    // Set a callback to be called when the inputs weights of a split are being copied
    GGML_API void                 ggml_backend_sched_set_copy_callback(ggml_backend_sched_t sched, ggml_backend_sched_copy_callback callback, void * user_data);
    // The copy callback and, in `user_data`, its user data; NULL without one. A driver's run calls it for
    // each host weight it copies
    GGML_API ggml_backend_sched_copy_callback ggml_backend_sched_get_copy_callback(ggml_backend_sched_t sched, void ** user_data);

    // Set a callback to be called when the compute buffers of a graph are being reallocated
    GGML_API void                 ggml_backend_sched_set_realloc_callback(ggml_backend_sched_t sched, ggml_backend_sched_realloc_callback callback, void * user_data);

    //
    // Meta backend
    //

#define GGML_BACKEND_META_MAX_DEVICES 16

    enum ggml_backend_meta_split_axis {
        // tensor split by tensor dimensions:
        GGML_BACKEND_SPLIT_AXIS_0 = 0,
        GGML_BACKEND_SPLIT_AXIS_1 = 1,
        GGML_BACKEND_SPLIT_AXIS_2 = 2,
        GGML_BACKEND_SPLIT_AXIS_3 = 3,

        GGML_BACKEND_SPLIT_AXIS_MIRRORED = 10, // all values on all backends
        GGML_BACKEND_SPLIT_AXIS_PARTIAL  = 11, // each backend has a partial sum
        GGML_BACKEND_SPLIT_AXIS_NONE     = 98, // the entire data is on a single device, effectively running without parallelization

        // for internal bookkeeping only:
        GGML_BACKEND_SPLIT_AXIS_UNKNOWN = 99,
    };
    GGML_API const char * ggml_backend_meta_split_axis_name(enum ggml_backend_meta_split_axis split_axis);

    struct ggml_backend_meta_split_state {
        enum ggml_backend_meta_split_axis axis;

        // for tensors with axis >= 0 && axis < GGML_MAX_DIMS:
        //   - each device has a slice of the tensor along the split axis
        //   - most tensors have n_segments == 1 and a contiguous slice of the tensor data
        //   - some tensors have an inhomogenenous data layout along the split axis,
        //     those tensors are divided into segments which are each individually split across devices
        //     (this usually happens when multiple tensors are fused into a single one)
        //   - ne has one entry per segment and device and that segment repeats nr times,
        //     in total when accounting for repetitions the segments add up to ggml_tensor::ne for that axis,
        //     the outer/inner loops are over segments/devices like [seg0_dev0_r0, seg0_dev1_r0, seg0_dev0_r1, seg0_dev1_r1, seg1_dev0_r0, seg1_dev1_r0],
        //   - for example, a transformer may have a fused QKV matrix rather than 3 matrices, those would be 3 separate segments
        //     that each need to be split individually across devices so that each device gets a slice of Q, K, and V,
        //     the Q matrix can be larger than the K and V matrices so this can either be expressed as 3 segments or as 2 segments
        //     where the segment for K/V repeats twice
        // for tensors with axis == MIRRORED || axis == PARTIAL || axis == NONE:
        //   - n_segments == 1
        //   - nr[0] == 1
        // for tensors with axis == NONE:
        //   - ne[i] is nonzero if and only if the ith device holds the data
        int64_t  ne[16*GGML_BACKEND_META_MAX_DEVICES];
        uint32_t nr[16];
        uint32_t n_segments;
    };

    // function to assign split states for statically allocated tensors, compute tensor split states will be assigned to be compatible:
    typedef struct ggml_backend_meta_split_state(*ggml_backend_meta_get_split_state_t)(const struct ggml_tensor * tensor, void * userdata);

    // create a new meta device from "simple" devices, meta buffer type/buffer/backend is then derived from this:
    // TODO: this looks a bit strange - a backend API creates a device. I think we should try
    //       express this as a backend registry functionality instead
    GGML_API ggml_backend_dev_t ggml_backend_meta_device(
        ggml_backend_dev_t * devs, size_t n_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud);

    //
    // Utils
    //

    struct ggml_backend_graph_copy {
        ggml_backend_buffer_t buffer;
        struct ggml_context * ctx_allocated;
        struct ggml_context * ctx_unallocated;
        struct ggml_cgraph * graph;
    };

    // Copy a graph to a different backend
    GGML_API struct ggml_backend_graph_copy ggml_backend_graph_copy(ggml_backend_t backend, struct ggml_cgraph * graph);
    GGML_API void                           ggml_backend_graph_copy_free(struct ggml_backend_graph_copy copy);

    typedef bool (*ggml_backend_eval_callback)(int node_index, struct ggml_tensor * t1, struct ggml_tensor * t2, void * user_data);

    // Compare the output of two backends
    GGML_API bool ggml_backend_compare_graph_backend(ggml_backend_t backend1, ggml_backend_t backend2, struct ggml_cgraph * graph, ggml_backend_eval_callback callback, void * user_data, struct ggml_tensor const * const * test_nodes, size_t num_test_nodes);

    // Tensor initialization
    GGML_API enum ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, void * addr);
    GGML_API enum ggml_status ggml_backend_view_init(struct ggml_tensor * tensor);

    // CPU buffer types are always available
    GGML_API ggml_backend_buffer_t      ggml_backend_cpu_buffer_from_ptr(void * ptr, size_t size);
    GGML_API ggml_backend_buffer_type_t ggml_backend_cpu_buffer_type(void);

#ifdef  __cplusplus
}
#endif
