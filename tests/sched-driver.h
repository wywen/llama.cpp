#pragma once

// The run of a scheduler driver for tests: the scheduler's split loop over its step functions
// (ggml_backend_sched_split_*), as a caller's driver runs it.

#include "ggml-backend.h"
#include "ggml.h"

// runs every split of the allocated graph in order, each graph handed to a backend through `compute` (NULL: the
// backend computes it)
static inline enum ggml_status sched_driver_run_splits(ggml_backend_sched_t sched, ggml_backend_sched_compute_callback compute, void * user_data) {
    const int n_splits = ggml_backend_sched_get_n_splits(sched);
    for (int split_id = 0; split_id < n_splits; split_id++) {
        const ggml_backend_t backend = ggml_backend_sched_get_split_backend(sched, split_id);
        ggml_backend_sched_split_begin(sched, split_id);
        if (ggml_backend_sched_split_copy_inputs(sched, split_id, GGML_BACKEND_SCHED_INPUT_OTHER)) {
            ggml_backend_synchronize(backend);
        }
        ggml_backend_sched_split_prefetch(sched, split_id);
        ggml_backend_sched_split_copy_inputs(sched, split_id, GGML_BACKEND_SCHED_INPUT_HOST_WEIGHT);
        const enum ggml_status status = ggml_backend_sched_split_compute(sched, split_id, compute, user_data);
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
