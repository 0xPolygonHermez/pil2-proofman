#ifndef PILFFLONK_CUDA_CUH
#define PILFFLONK_CUDA_CUH

// What the kernels of pilfflonk's GPU path (pilfflonk_*.cu) share: the curve's scalars on the
// device (its curves/<curve>.cuh, pilfflonk_curve_select.hpp), in sppark's Montgomery arithmetic,
// which keeps every result fully reduced, as ffiasm does; and the grid of an elementwise launch, blocks of THREADS threads, at most MAX_BLOCKS of them
// along x, over which a kernel strides. For the .cu files only: each has these definitions to
// itself, in an unnamed namespace.
#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

#include "pilfflonk_curve_select.hpp"

#include PILFFLONK_CURVE_DEVICE
#include "cuda_utils.cuh"

namespace {

using Fr = PilFflonkCurveGpu::Fr;
using Element = Fr::Element;

constexpr uint32_t THREADS = 256;
// The most blocks of a launch along x: a kernel strides over what they do not cover.
constexpr uint64_t MAX_BLOCKS = uint64_t(1) << 20;

uint32_t blocksFor(uint64_t n) { return static_cast<uint32_t>(std::min((n + THREADS - 1) / THREADS, MAX_BLOCKS)); }

__device__ __forceinline__ uint64_t firstIndex() { return uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; }

__device__ __forceinline__ uint64_t stride() { return uint64_t(gridDim.x) * blockDim.x; }

__device__ __forceinline__ bool isZero(const Element &a) {
    uint32_t bits = 0;
    for (int limb = 0; limb < int(sizeof(Element) / sizeof(uint32_t)); ++limb) {
        bits |= a[limb];
    }
    return bits == 0;
}

} // namespace

#endif
