// BLS12-381's NTTs on the GPU, sppark's, in place on the device, natural order in and out:
// pilfflonk's curve_(i)ntt_gpu_dev_ptr (pilfflonk/curves/bls12_381_gpu.hpp). sppark's roots are
// 7^((r-1)/2^k), pilfflonk's ROOT_GENERATOR on this curve.
#include <cuda.h>

#ifndef FEATURE_BLS12_381
#define FEATURE_BLS12_381
#endif

#include <ff/bls12-381.hpp>
#include <ntt/ntt.cuh>

#ifndef __CUDA_ARCH__

namespace {

void transform(void *d_data, uint32_t lg_n, NTT::Direction direction) {
    auto &gpu = select_gpu(-1);
    stream_t &stream = gpu;
    NTT::Base_dev_ptr(stream, reinterpret_cast<fr_t *>(d_data), lg_n, NTT::InputOutputOrder::NN, direction,
                      NTT::Type::standard);
    CUDA_OK(cudaStreamSynchronize(stream));
}

} // namespace

extern "C" void ntt_bls12_381_gpu_dev_ptr(void *d_data, uint32_t lg_n) {
    transform(d_data, lg_n, NTT::Direction::forward);
}

extern "C" void intt_bls12_381_gpu_dev_ptr(void *d_data, uint32_t lg_n) {
    transform(d_data, lg_n, NTT::Direction::inverse);
}

// The largest lg_n of the two above: sppark's NTT domain as compiled (ntt/parameters.cuh).
extern "C" uint32_t ntt_bls12_381_gpu_max_lg_n() { return MAX_LG_DOMAIN_SIZE; }

#endif
