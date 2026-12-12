#pragma once

// The run of a scheduler driver for tests: the scheduler's split loop, made from each split's plan
// (ggml_backend_sched_get_split_*) as a caller's driver makes it. It takes the loop's plain routes only: it reads
// nothing ahead for the split after, and waits for the split's backend before each copy where the loop would
// queue a host input on a backend that orders the write with its computes (fast_async_host_input).

#include "ggml-backend.h"
#include "ggml-impl.h"
#include "ggml.h"

// computes `graph` on `backend`: the nodes of split `split_id` from its node `first` on
typedef enum ggml_status (*sched_driver_compute)(
        ggml_backend_sched_t sched, int split_id, int first,
        ggml_backend_t backend, struct ggml_cgraph * graph, void * user_data);

static inline bool sched_driver_is_host_weight(const struct ggml_tensor * t) {
    const ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    return buf != nullptr &&
        ggml_backend_buffer_get_usage(buf) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(buf);
}

// copies the inputs of the split that a computed node reads: its host weights if `host_weights`, else the others
static inline void sched_driver_copy_inputs(ggml_backend_sched_t sched, int split_id, bool host_weights) {
    const ggml_backend_t backend = ggml_backend_sched_get_split_backend(sched, split_id);
    void * copy_user_data = nullptr;
    const ggml_backend_sched_copy_callback copy_callback = ggml_backend_sched_get_copy_callback(sched, &copy_user_data);
    const int n_inputs = ggml_backend_sched_get_split_n_inputs(sched, split_id);
    for (int input_id = 0; input_id < n_inputs; input_id++) {
        struct ggml_tensor * copy = nullptr;
        bool requires_copy = false;
        struct ggml_tensor * input = ggml_backend_sched_get_split_input(sched, split_id, input_id, &copy, &requires_copy);
        if (!requires_copy || sched_driver_is_host_weight(input) != host_weights) {
            continue;
        }
        ggml_backend_synchronize(backend);
        if (input->flags & GGML_TENSOR_FLAG_INPUT) {
            ggml_backend_tensor_copy(input, copy);
            continue;
        }
        if (host_weights && copy_callback != nullptr &&
            copy_callback(backend, input, copy, ggml_backend_sched_get_split_graph(sched, split_id), copy_user_data)) {
            continue;
        }
        ggml_backend_tensor_copy_async(ggml_backend_sched_get_tensor_backend(sched, input), backend, input, copy);
    }
}

// computes the split: its graph whole or, with an eval callback, in views between the nodes the callback asks for,
// each handed to `compute` (NULL: the split's backend computes it)
static inline enum ggml_status sched_driver_compute_split(ggml_backend_sched_t sched, int split_id, sched_driver_compute compute, void * user_data) {
    const ggml_backend_t backend = ggml_backend_sched_get_split_backend(sched, split_id);
    struct ggml_cgraph * graph = ggml_backend_sched_get_split_graph(sched, split_id);
    void * eval_user_data = nullptr;
    const ggml_backend_sched_eval_callback eval = ggml_backend_sched_get_eval_callback(sched, &eval_user_data);
    const auto compute_graph = [&](int first, struct ggml_cgraph * part) {
        return compute != nullptr ? compute(sched, split_id, first, backend, part, user_data) : ggml_backend_graph_compute_async(backend, part);
    };
    if (eval == nullptr) {
        return compute_graph(0, graph);
    }
    for (int j0 = 0; j0 < graph->n_nodes; j0++) {
        struct ggml_tensor * t = graph->nodes[j0];
        bool need = eval(t, true, eval_user_data);
        int j1 = j0;
        while (!need && j1 < graph->n_nodes - 1) {
            t = graph->nodes[++j1];
            need = eval(t, true, eval_user_data);
        }
        struct ggml_cgraph view = ggml_graph_view(graph, j0, j1 + 1);
        const enum ggml_status status = compute_graph(j0, &view);
        if (status != GGML_STATUS_SUCCESS) {
            return status;
        }
        ggml_backend_synchronize(backend);
        if (need && !eval(t, false, eval_user_data)) {
            break;
        }
        j0 = j1;
    }
    return GGML_STATUS_SUCCESS;
}

// runs every split of the allocated graph in order, each graph handed to a backend through `compute` (NULL: the
// backend computes it)
static inline enum ggml_status sched_driver_run_splits(ggml_backend_sched_t sched, sched_driver_compute compute, void * user_data) {
    const int n_splits = ggml_backend_sched_get_n_splits(sched);
    for (int split_id = 0; split_id < n_splits; split_id++) {
        const ggml_backend_t backend = ggml_backend_sched_get_split_backend(sched, split_id);
        if (split_id > 0 && ggml_backend_sched_get_split_n_inputs(sched, split_id) == 0) {
            const ggml_backend_t prev = ggml_backend_sched_get_split_backend(sched, split_id - 1);
            if (prev != backend) {
                ggml_backend_synchronize(prev);
            }
        }
        sched_driver_copy_inputs(sched, split_id, false);
        sched_driver_copy_inputs(sched, split_id, true);
        const enum ggml_status status = sched_driver_compute_split(sched, split_id, compute, user_data);
        if (status != GGML_STATUS_SUCCESS) {
            return status;
        }
    }
    return GGML_STATUS_SUCCESS;
}

// a driver's run that runs the split loop and nothing else
static inline enum ggml_status sched_driver_run(ggml_backend_sched_t sched, void * /*user_data*/) {
    return sched_driver_run_splits(sched, nullptr, nullptr);
}
