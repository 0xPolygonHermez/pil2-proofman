#include "transcriptGL.cuh"
#include "starks_api_internal.hpp"
#include "blake3_core.hpp"
#include "sha256_core.hpp"
#include "keccak_core.hpp"
#include "stream_transcript.hpp"
#include "goldilocks_tooling.cuh"

// Mirrors the CPU transcript: both are the StreamTranscript of the family's hasher, from the shared
// cores. Absorbing `.fe` raw matches the CPU's toU64: the hasher reduces every word.

template <class T>
__global__ void _streamReset(T* t)
{
    t->init();
}

template <class T>
__global__ void _streamAdd(Goldilocks::Element* input, uint64_t size, T* t)
{
    t->absorb(reinterpret_cast<const uint64_t*>(input), size);
}

template <class T>
__global__ void _streamAdd2(Goldilocks::Element* input1, uint64_t size1,
                            Goldilocks::Element* input2, uint64_t size2, T* t)
{
    t->absorb(reinterpret_cast<const uint64_t*>(input1), size1);
    t->absorb(reinterpret_cast<const uint64_t*>(input2), size2);
}

template <class T>
__global__ void _streamGetField(uint64_t* output, T* t)
{
    for (int i = 0; i < 3; i++) output[i] = t->next();
}

template <class T>
__global__ void _streamGetState(Goldilocks::Element* output, uint64_t nOutputs, T* t)
{
    if (nOutputs > T::XOF_WORDS) __trap();   // one XOF block; the CPU errors here too
    t->state((uint64_t *)output, nOutputs);   // digest so far; does NOT consume
}

template <class T>
__global__ void _streamGetPermutationFields(uint64_t n, uint64_t nBits, Goldilocks::Element* fields, T* t)
{
    const uint64_t NFields = (n * nBits + 62) / 63;
    for (uint64_t i = 0; i < NFields; i++) fields[i].fe = t->next();
}

// Calls fn with a typed pointer to the active family's device transcript.
template <class Fn>
static void withStreamGPU(void* trx, Fn&& fn)
{
    switch (get_hash_family()) {
        case HashFamily::Blake3: fn((StreamTranscript<blake3core::Hasher>*)trx); return;
        case HashFamily::Sha256: fn((StreamTranscript<bytehash::Hasher<sha256core::Core>>*)trx); return;
        case HashFamily::Keccak256: fn((StreamTranscript<bytehash::Hasher<keccakcore::Core>>*)trx); return;
        default: unsupportedHashFamily("TranscriptGL_GPU");
    }
}

// Query i is bits [i·nBits, (i+1)·nBits) of the 63-bit field stream, LSB first (TranscriptGL::getPermutations).
__global__ void _permutationBits(uint64_t* res, uint64_t n, uint64_t nBits, const Goldilocks::Element* fields)
{
    const uint64_t i = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    if (i >= n) return;
    const gl64_t* fields_ = (const gl64_t*)fields;
    uint64_t a = 0, bit = i * nBits;
    for (uint64_t j = 0; j < nBits; j++, bit++)
        if ((uint64_t(fields_[bit / 63]) >> (bit % 63)) & 1) a |= 1ULL << j;
    res[i] = a;
}

TranscriptGL_GPU::TranscriptGL_GPU(cudaStream_t stream)
{
    size_t bytes = 0;
    withStreamGPU(nullptr, [&](auto* t) { bytes = sizeof(*t); });
    CHECKCUDAERR(cudaMalloc(&trx, bytes));
    reset(stream);
}

void TranscriptGL_GPU::reset(cudaStream_t stream)
{
    withStreamGPU(trx, [&](auto* t) { _streamReset<<<1, 1, 0, stream>>>(t); });   // init is a device function
}

void TranscriptGL_GPU::put(Goldilocks::Element *input, uint64_t size, cudaStream_t stream)
{
    withStreamGPU(trx, [&](auto* t) { _streamAdd<<<1, 1, 0, stream>>>(input, size, t); });
}

void TranscriptGL_GPU::put2(Goldilocks::Element *input1, uint64_t size1, Goldilocks::Element *input2, uint64_t size2, cudaStream_t stream)
{
    withStreamGPU(trx, [&](auto* t) { _streamAdd2<<<1, 1, 0, stream>>>(input1, size1, input2, size2, t); });
}

void TranscriptGL_GPU::getField(uint64_t* output, cudaStream_t stream)
{
    withStreamGPU(trx, [&](auto* t) { _streamGetField<<<1, 1, 0, stream>>>(output, t); });
}

void TranscriptGL_GPU::getState(Goldilocks::Element* output, cudaStream_t stream)
{
    getState(output, HASH_SIZE, stream);
}

void TranscriptGL_GPU::getState(Goldilocks::Element* output, uint64_t nOutputs, cudaStream_t stream)
{
    withStreamGPU(trx, [&](auto* t) { _streamGetState<<<1, 1, 0, stream>>>(output, nOutputs, t); });
}

void TranscriptGL_GPU::getPermutations(uint64_t *res, uint64_t n, uint64_t nBits, Goldilocks::Element* perm_scratch, cudaStream_t stream)
{
    withStreamGPU(trx, [&](auto* t) { _streamGetPermutationFields<<<1, 1, 0, stream>>>(n, nBits, perm_scratch, t); });
    // The squeeze is sequential; the bit extraction is one thread per query.
    if (n > 0) _permutationBits<<<(uint32_t)((n + 255) / 256), 256, 0, stream>>>(res, n, nBits, perm_scratch);
}
