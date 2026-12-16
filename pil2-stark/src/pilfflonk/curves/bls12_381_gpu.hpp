#ifndef PILFFLONK_CURVES_BLS12_381_GPU_HPP
#define PILFFLONK_CURVES_BLS12_381_GPU_HPP

// BLS12-381's GPU MSM and NTTs (bls12_381/gpu, sppark's), under the names pilfflonk calls them by
// (pilfflonk_kernels.hpp). Host side: compiled with g++, without the CUDA headers.
#include <cstddef>
#include <cstdint>

#include "../../bn128/src/msm/msm_window.hpp"

extern "C" {
void msm_bls12_381_gpu_dev_ptr(void *out, const void *d_points, const void *d_scalars, size_t npoints, bool mont,
                               size_t window_points);
void ntt_bls12_381_gpu_dev_ptr(void *d_data, uint32_t lg_n);
void intt_bls12_381_gpu_dev_ptr(void *d_data, uint32_t lg_n);
uint32_t ntt_bls12_381_gpu_max_lg_n();
}

// With msm_window_points' window, whose temporaries spparkMsmBytes budgets (measured on BN254).
inline void curve_msm_gpu_dev_ptr(void *out, const void *d_points, const void *d_scalars, size_t npoints, bool mont) {
    msm_bls12_381_gpu_dev_ptr(out, d_points, d_scalars, npoints, mont, msm_window_points(npoints));
}
inline void curve_ntt_gpu_dev_ptr(void *d_data, uint32_t lg_n) { ntt_bls12_381_gpu_dev_ptr(d_data, lg_n); }
inline void curve_intt_gpu_dev_ptr(void *d_data, uint32_t lg_n) { intt_bls12_381_gpu_dev_ptr(d_data, lg_n); }
inline uint32_t curve_ntt_gpu_max_lg_n() { return ntt_bls12_381_gpu_max_lg_n(); }

#endif
