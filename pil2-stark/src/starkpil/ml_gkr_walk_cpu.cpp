#include "ml_gkr_walk.hpp"
#include <cstdlib>

#ifndef __USE_CUDA__
// CPU-only library: no device, so the caller keeps the host walk.
extern "C" {
void* ml_gkr_gpu_new(const uint64_t*, const uint64_t*, uint64_t, uint32_t) { return nullptr; }
void ml_gkr_gpu_output(void*, uint64_t*) { abort(); }
void ml_gkr_gpu_layer(void*, uint32_t, const uint64_t*, const uint64_t*) { abort(); }
void ml_gkr_gpu_round(void*, uint32_t, const uint64_t*, uint64_t*) { abort(); }
void ml_gkr_gpu_final(void*, const uint64_t*, uint64_t*) { abort(); }
void ml_gkr_gpu_free(void*) {}
}
#endif
