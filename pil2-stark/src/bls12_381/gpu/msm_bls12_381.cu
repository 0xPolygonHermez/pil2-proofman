// BLS12-381's MSM on the GPU, sppark's Pippenger, on points and scalars already on the device:
// pilfflonk's curve_msm_gpu_dev_ptr (pilfflonk/curves/bls12_381_gpu.hpp).
#include <cuda.h>

#ifndef FEATURE_BLS12_381
#define FEATURE_BLS12_381
#endif

#include <ff/bls12-381.hpp>
#include <ec/jacobian_t.hpp>
#include <ec/xyzz_t.hpp>

typedef jacobian_t<fp_t> point_t;
typedef xyzz_t<fp_t> bucket_t;
typedef bucket_t::affine_t affine_t;
typedef fr_t scalar_t;

#include <msm/pippenger.cuh>

#ifndef __CUDA_ARCH__

// out: the Jacobian sum, in ffiasm's layout (Montgomery, R = 2^384); infinity if sppark fails. msm_t is
// built for `window_points` (msm_window_points), which picks sppark's window.
extern "C" void msm_bls12_381_gpu_dev_ptr(void *out, const void *d_points, const void *d_scalars, size_t npoints,
                                          bool mont, size_t window_points) {
    point_t *host_out = reinterpret_cast<point_t *>(out);
    dev_ptr_t<affine_t> points(const_cast<affine_t *>(reinterpret_cast<const affine_t *>(d_points)), npoints);
    dev_ptr_t<scalar_t> scalars(const_cast<scalar_t *>(reinterpret_cast<const scalar_t *>(d_scalars)), npoints);
    try {
        msm_t<bucket_t, point_t, affine_t, scalar_t> msm{nullptr, window_points};
        if (msm.invoke(*host_out, points, npoints, scalars, mont).code != 0) {
            host_out->inf();
        }
    } catch (const cuda_error &) {
        host_out->inf();
    }
}

#endif
