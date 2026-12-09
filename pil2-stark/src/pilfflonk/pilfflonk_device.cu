// The CUDA runtime as pilfflonk's host side calls it (pilfflonk_kernels.hpp): memory, copies, streams
// and the device. A failure aborts the process (CHECKCUDAERR).
#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "cuda_utils.cuh"
#include "pilfflonk_kernels.hpp"

extern "C" void pilfflonk_cuda_memcpy_h2d(void *dst, const void *src, size_t bytes) {
    CHECKCUDAERR(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
}

extern "C" void pilfflonk_cuda_memcpy_d2h(void *dst, const void *src, size_t bytes) {
    CHECKCUDAERR(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}

extern "C" void pilfflonk_cuda_memcpy_d2d(void *dst, const void *src, size_t bytes) {
    CHECKCUDAERR(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice));
}

extern "C" void pilfflonk_cuda_memcpy_h2d_async(void *dst, const void *src, size_t bytes, void *stream) {
    CHECKCUDAERR(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream)));
}

extern "C" void pilfflonk_cuda_malloc(void **dBuffer, uint64_t bytes) { CHECKCUDAERR(cudaMalloc(dBuffer, bytes)); }

extern "C" void pilfflonk_cuda_free(void *dBuffer) {
    if (dBuffer != nullptr) {
        cudaFree(dBuffer);
    }
}

extern "C" void pilfflonk_cuda_malloc_pinned(void **buffer, size_t bytes) { CHECKCUDAERR(cudaMallocHost(buffer, bytes)); }

extern "C" void pilfflonk_cuda_free_pinned(void *buffer) {
    if (buffer != nullptr) {
        cudaFreeHost(buffer);
    }
}

extern "C" void pilfflonk_cuda_device_sync() { cudaDeviceSynchronize(); }

extern "C" void pilfflonk_cuda_set_device(int device) { CHECKCUDAERR(cudaSetDevice(device)); }

extern "C" void *pilfflonk_cuda_stream_create() {
    cudaStream_t stream;
    CHECKCUDAERR(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    return stream;
}

extern "C" void pilfflonk_cuda_stream_destroy(void *stream) {
    CHECKCUDAERR(cudaStreamDestroy(static_cast<cudaStream_t>(stream)));
}

extern "C" void pilfflonk_cuda_stream_sync(void *stream) {
    CHECKCUDAERR(cudaStreamSynchronize(static_cast<cudaStream_t>(stream)));
}
