#ifndef PILFFLONK_KERNELS_HPP
#define PILFFLONK_KERNELS_HPP

#include <cstddef>
#include <cstdint>

// The kernels of pilfflonk's GPU path (pilfflonk_kernels.cu, pilfflonk_field_kernels.cu), the CUDA
// runtime calls its host side needs (pilfflonk_device.cu), and the curve's MSM and NTTs, all with C linkage: the files
// that call them are compiled with g++, without the CUDA headers.
//
// Every pointer but a host one named so is device memory. An element is a scalar of the curve
// (FR_BYTES), in Montgomery form unless said otherwise, as its device type (curves/<curve>.cuh)
// and ffiasm keep it; a polynomial is its coefficients in increasing degree. Indices are 64-bit.
// The kernels run on the legacy default stream, in order with each other, and return before they
// finish. Nothing is launched for an empty range. A CUDA failure aborts the process (CHECKCUDAERR).
extern "C" {

// The witness of nRows rows of nCols canonical scalars, row after row (an Instance's stage1), into
// its columns: columns[positions[c]·nRows + row] is raw[row·nCols + c] in Montgomery form.
void pilfflonk_gpu_transpose_witness(void *columns, const void *raw, const uint64_t *positions, uint64_t nRows,
                                     uint64_t nCols);

// The fflonk packing f(X) = Σ_{j<k} p_j(X^k)·X^j of k polynomials of `length` coefficients each,
// p_j at base + offsets[j] (offsets in elements), shifted for the MSM:
// out[i] = f_i + h^(i+1) for i < n, f_i = p_{i mod k}[⌊i/k⌋] if ⌊i/k⌋ < length and 0 otherwise.
// hBlocks[b] = h^(256·b) for b <= n/256 and hPowers[t] = h^t for t < 256 are the tables of
// pilfflonk_gpu_power_tables_async with base h and block size 256. With base null, out[i] is
// h^(i+1) alone, and offsets, k and length are not read.
void pilfflonk_gpu_pack_shift(void *out, uint64_t n, const void *base, const uint64_t *offsets, uint64_t k,
                              uint64_t length, const void *hBlocks, const void *hPowers);

// The blinding p'(X) = p(X) + (X^n − 1)·b(X) of nPolys polynomials, p_t at base + offsets[t] with
// n + nFactors coefficients, and b's nFactors coefficients at factors + t·nFactors: for i < nFactors
// in order, p_t[n + i] += b_i and then p_t[i] −= b_i, as rapidsnark's Polynomial::blindCoefficients.
void pilfflonk_gpu_blind(void *base, const uint64_t *offsets, uint64_t nPolys, uint64_t n, const void *factors,
                         uint64_t nFactors);

// The blinding of the boundaries between Q's nPieces pieces (pilfflonk/docs/protocol.md#q-pieces), as
// Instance::commitQ does it on the host: piece t at base + t·slot, and for each boundary t <
// nPieces − 1 its factors b0, b1 at factors + 2t, b0·X^qStride + b1·X^(qStride+1) into piece t (its
// coefficients qStride and qStride + 1 become b0 and b1) and b0 + b1·X out of piece t + 1 (its
// coefficients 0 and 1 less b0 and b1). 2 <= qStride, qStride + 2 <= slot, and every piece has two
// coefficients.
void pilfflonk_gpu_blind_q_boundaries(void *base, uint64_t slot, uint64_t qStride, uint64_t nPieces,
                                      const void *factors);

// counts[t] = 1 + the index of the highest coefficient of p_t that is not zero, or 0 if every one
// is, for the nPolys polynomials of `length` coefficients, p_t at base + offsets[t]: the degree
// rapidsnark's Polynomial::fixDegree finds is max(counts[t], 1) − 1.
void pilfflonk_gpu_count_coefficients(uint64_t *counts, const void *base, const uint64_t *offsets, uint64_t nPolys,
                                      uint64_t length);

// *sum, on the device: a checksum of the n 64-bit words at `words` (imageSum), on `stream`.
void pilfflonk_gpu_image_sum(uint64_t *sum, const void *words, uint64_t n, void *stream);

// The current device's free and total memory, in bytes (cudaMemGetInfo), and its number of
// multiprocessors.
void pilfflonk_gpu_memory(uint64_t *freeBytes, uint64_t *totalBytes);
uint32_t pilfflonk_gpu_multiprocessors();

// The calling thread's current device (cudaGetDevice), and the devices CUDA sees (cudaGetDeviceCount).
int pilfflonk_gpu_current_device();
int pilfflonk_gpu_device_count();

// Events without timing, to order a non-blocking stream with the default one (a null stream).
void *pilfflonk_gpu_event_create();
void pilfflonk_gpu_event_destroy(void *event);
void pilfflonk_gpu_event_record(void *event, void *stream);
void pilfflonk_gpu_event_sync(void *event);
void pilfflonk_gpu_stream_wait_event(void *stream, void *event);

// An asynchronous copy to the host on `stream`, into host memory that is pinned or registered.
void pilfflonk_gpu_memcpy_d2h_async(void *hostDst, const void *src, size_t bytes, void *stream);

// Zeros `bytes` bytes at dst, on the default stream.
void pilfflonk_gpu_memset_zero(void *dst, size_t bytes);

// The CUDA runtime's helpers (pilfflonk_device.cu), the field kernels (pilfflonk_field_kernels.cu), the
// curve's MSM and NTTs on device data (curves/<curve>_gpu.hpp, below), and sppark's probe for a usable
// GPU (external/sppark/util/all_gpus.cpp).
void pilfflonk_cuda_malloc(void **dBuffer, uint64_t gpuBytes);
void pilfflonk_cuda_free(void *dBuffer);
void pilfflonk_cuda_malloc_pinned(void **pinnedBuffer, size_t pinnedSize);
void pilfflonk_cuda_free_pinned(void *pinnedBuffer);
void *pilfflonk_cuda_stream_create();
void pilfflonk_cuda_stream_destroy(void *stream);
void pilfflonk_cuda_stream_sync(void *stream);
void pilfflonk_cuda_memcpy_h2d(void *dst, const void *src, size_t bytes);
void pilfflonk_cuda_memcpy_h2d_async(void *dst, const void *src, size_t bytes, void *stream);
void pilfflonk_cuda_memcpy_d2h(void *dst, const void *src, size_t bytes);
void pilfflonk_cuda_memcpy_d2d(void *dst, const void *src, size_t bytes);
void pilfflonk_cuda_device_sync();
void pilfflonk_cuda_set_device(int gpuId);
void pilfflonk_gpu_power_tables_async(void *dBases, void *dTid, const void *omega4xPtr, uint32_t blockSize,
                                      uint32_t numBlocks, void *stream);
void pilfflonk_gpu_prefix_scan_multiply(void *dData, uint64_t N, void *dWork);
void pilfflonk_gpu_div_zerofier(void *dCoefs, uint64_t length, const void *invBetaPtr, const void *y0Ptr,
                                void *dPairWork);
bool cuda_available();

} // extern "C"

// The curve's GPU MSM and NTTs: curve_msm_gpu_dev_ptr, curve_ntt_gpu_dev_ptr,
// curve_intt_gpu_dev_ptr and their largest lg_n, curve_ntt_gpu_max_lg_n (pilfflonk_curve_select.hpp).
#include "pilfflonk_curve_select.hpp"
#include PILFFLONK_CURVE_GPU_HOST

#endif
