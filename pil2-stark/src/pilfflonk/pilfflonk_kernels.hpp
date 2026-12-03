#ifndef PILFFLONK_KERNELS_HPP
#define PILFFLONK_KERNELS_HPP

#include <cstddef>
#include <cstdint>

// The kernels of pilfflonk's GPU path (pilfflonk_kernels.cu), the CUDA runtime calls its host side
// needs besides the PLONK GPU prover's helpers (rapidsnark/plonk_prover.cu), and the GPU entry
// points of pil2-stark it calls (those helpers, the MSM and the NTTs), all with C linkage: the files
// that call them are compiled with g++, without the CUDA headers.
//
// Every pointer but a host one named so is device memory. An element is a BN128 scalar of 32
// bytes, in Montgomery form unless said otherwise, as BN128GPUScalarField (bn128/src/ffigpu/fr.cuh)
// and ffiasm keep it; a polynomial is its coefficients in increasing degree. Indices are 64-bit.
// The kernels run on the legacy default stream, in order with each other and with the PLONK
// helpers', and return before they finish. Nothing is launched for an empty range. A CUDA failure
// aborts the process (CHECKCUDAERR), as in the PLONK GPU prover.
extern "C" {

// The witness of nRows rows of nCols canonical scalars, row after row (an Instance's stage1), into
// its columns: columns[positions[c]·nRows + row] is raw[row·nCols + c] in Montgomery form.
void pilfflonk_gpu_transpose_witness(void *columns, const void *raw, const uint64_t *positions, uint64_t nRows,
                                     uint64_t nCols);

// The fflonk packing f(X) = Σ_{j<k} p_j(X^k)·X^j of k polynomials of `length` coefficients each,
// p_j at base + offsets[j] (offsets in elements), shifted for the MSM:
// out[i] = f_i + h^(i+1) for i < n, f_i = p_{i mod k}[⌊i/k⌋] if ⌊i/k⌋ < length and 0 otherwise.
// hBlocks[b] = h^(256·b) for b <= n/256 and hPowers[t] = h^t for t < 256 are the tables of
// gpu_plonk_precompute_omega_tables_async with base h and block size 256. With base null, out[i] is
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

// The GPU entry points of pil2-stark pilfflonk's host side calls, as plonk_prover_gpu.c.cuh does,
// declared as they are defined: the PLONK GPU prover's helpers (rapidsnark/plonk_prover.cu), the MSM
// and the NTTs on device data (bn128/src/msm/msm_bn128.cu, bn128/src/ntt/ntt_bn128.cu), and
// sppark's probe for a usable GPU (external/sppark/util/all_gpus.cpp).
void gpu_plonk_cuda_malloc(void **dBuffer, uint64_t gpuBytes);
void gpu_plonk_cuda_free(void *dBuffer);
void gpu_plonk_cuda_malloc_pinned_buffer(void **pinnedBuffer, size_t pinnedSize);
void gpu_plonk_free_pinned_buffer(void *pinnedBuffer);
void *gpu_plonk_create_cuda_stream_nonblocking();
void gpu_plonk_destroy_cuda_stream(void *stream);
void gpu_plonk_sync_cuda_stream(void *stream);
void gpu_plonk_memcpy_h2d(void *dst, const void *src, size_t bytes);
void gpu_plonk_memcpy_h2d_async(void *dst, const void *src, size_t bytes, void *stream);
void gpu_plonk_memcpy_d2h(void *dst, const void *src, size_t bytes);
void gpu_plonk_memcpy_d2d(void *dst, const void *src, size_t bytes);
void gpu_plonk_cuda_device_sync();
void gpu_plonk_set_device(int gpuId);
void gpu_plonk_precompute_omega_tables_async(void *dBases, void *dTid, const void *omega4xPtr, uint32_t blockSize,
                                             uint32_t numBlocks, void *stream);
void gpu_plonk_prefix_scan_multiply(void *dData, uint64_t N, void *dWork);
void gpu_plonk_compute_div_zerofier(void *dCoefs, uint64_t length, const void *invBetaPtr, const void *y0Ptr,
                                    void *dPairWork);
void msm_bn128_gpu_dev_ptr_window(void *out, const void *d_points, const void *d_scalars, size_t npoints, bool mont,
                                  size_t window_points);
void ntt_bn128_gpu_dev_ptr(void *d_data, uint32_t lg_n);
void intt_bn128_gpu_dev_ptr(void *d_data, uint32_t lg_n);
bool cuda_available();

} // extern "C"

#endif
