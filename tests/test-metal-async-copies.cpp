// Asynchronous copies to and from a Metal backend that nobody waits for do not pile up in device memory: the buffer a
// copy holds is released once the copy has completed, by the copies after it.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-metal.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

static const size_t copy_bytes = 4u*1024*1024;
static const int    n_copies   = 48;

static size_t used_bytes(ggml_backend_dev_t dev) {
    size_t free  = 0;
    size_t total = 0;
    ggml_backend_dev_memory(dev, &free, &total);
    return total - free;
}

int main() {
    ggml_backend_t backend = ggml_backend_metal_init();
    if (backend == nullptr) {
        printf("no Metal device, skipped\n");
        return 0;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);

    ggml_init_params params = { ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, copy_bytes);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

    std::vector<char> data(copy_bytes);

    const size_t base = used_bytes(dev);
    size_t peak = base;

    // an event waits for the copy without synchronizing the backend, which would release every buffer
    ggml_backend_event_t copied = ggml_backend_event_new(dev);
    GGML_ASSERT(copied != nullptr);

    for (int i = 0; i < n_copies; ++i) {
        std::fill(data.begin(), data.end(), (char) i);
        ggml_backend_tensor_set_async(backend, t, data.data(), 0, copy_bytes);
        ggml_backend_event_record(copied, backend);
        ggml_backend_event_synchronize(copied);
        peak = std::max(peak, used_bytes(dev));
    }

    std::vector<char> result(copy_bytes);
    ggml_backend_tensor_get_async(backend, t, result.data(), 0, copy_bytes);
    ggml_backend_synchronize(backend);

    const bool ok_values = std::all_of(result.begin(), result.end(), [](char c) { return c == (char) (n_copies - 1); });
    const bool ok_memory = peak - base < n_copies*copy_bytes/4;

    printf("%d copies of %zu bytes: peak growth %zu bytes, %s\n", n_copies, copy_bytes, peak - base, ok_memory ? "ok" : "FAIL");
    printf("last copy read back: %s\n", ok_values ? "ok" : "FAIL");

    ggml_backend_event_free(copied);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);

    return ok_values && ok_memory ? 0 : 1;
}
