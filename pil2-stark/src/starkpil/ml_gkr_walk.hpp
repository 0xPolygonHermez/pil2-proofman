#ifndef ML_GKR_WALK_HPP
#define ML_GKR_WALK_HPP
#include <cstdint>

// GPU LogUp-GKR tree + walk for the multilinear prover (ml_gkr_walk.cu). Extension elements are
// three u64 limbs; outputs may be partially reduced. ml_gkr_gpu_new returns NULL without a GPU.
extern "C" {
void* ml_gkr_gpu_new(const uint64_t* in_p, const uint64_t* in_q, uint64_t n_in, uint32_t n_vars);
void ml_gkr_gpu_output(void* h, uint64_t* out);
void ml_gkr_gpu_layer(void* h, uint32_t j, const uint64_t* point, const uint64_t* lambda);
void ml_gkr_gpu_round(void* h, uint32_t k, const uint64_t* chal, uint64_t* out);
void ml_gkr_gpu_final(void* h, const uint64_t* chal, uint64_t* out);
void ml_gkr_gpu_free(void* h);
}
#endif
