#include "transcriptGL.cuh"
#include "starks_api_internal.hpp"
#include "blake3_core.hpp"
#include "goldilocks_tooling.cuh"

// ─── blake3 transcript ───────────────────────────────────────────────────────
// Mirrors the CPU branch; both wrap blake3core::Hasher from the shared core.
// Absorbing `.fe` raw matches the CPU's toU64: both are a single conditional
// subtract, and fill_block applies to_canonical to every word anyway.

__device__ static void b3Absorb(Blake3TrxStateGPU* b3, const Goldilocks::Element* in, uint64_t n)
{
    // Element wraps a single u64, so absorbing the array directly is what
    // Blake3Goldilocks::linearHash already does.
    b3->h.absorb(reinterpret_cast<const uint64_t*>(in), (uint32_t)n);
    b3->valid = 0;   // the stream changed; old XOF material is stale
    b3->offset = 0;
    b3->ob = 0;
}

__device__ static Goldilocks::Element b3GetFields1(Blake3TrxStateGPU* b3)
{
    // A refill advances only the output-block counter; the root is unchanged.
    if (!b3->valid)
    {
        b3->ob = 0;
        b3->h.finalize_xof(b3->ob, b3->xof);
        b3->offset = 0;
        b3->valid = 1;
    }
    else if (b3->offset == 8)
    {
        b3->ob += 1;
        b3->h.finalize_xof(b3->ob, b3->xof);
        b3->offset = 0;
    }
    Goldilocks::Element res;
    res.fe = b3->xof[b3->offset];
    b3->offset += 1;
    return res;
}

__global__ void _b3Reset(Blake3TrxStateGPU* b3)
{
    b3->h.init();
    b3->offset = 0;
    b3->ob = 0;
    b3->valid = 0;
}

__global__ void _b3Add(Goldilocks::Element* input, uint64_t size, Blake3TrxStateGPU* b3)
{
    b3Absorb(b3, input, size);
}

__global__ void _b3Add2(Goldilocks::Element* input1, uint64_t size1,
                        Goldilocks::Element* input2, uint64_t size2, Blake3TrxStateGPU* b3)
{
    b3Absorb(b3, input1, size1);
    b3Absorb(b3, input2, size2);
}

__global__ void _b3GetField(uint64_t* output, Blake3TrxStateGPU* b3)
{
    for (int i = 0; i < 3; i++) output[i] = b3GetFields1(b3).fe;
}

__global__ void _b3GetState(Goldilocks::Element* output, uint64_t nOutputs, Blake3TrxStateGPU* b3)
{
    if (nOutputs > 8) __trap();   // one XOF block is 8 words; the CPU errors here too
    uint64_t xof[8];
    b3->h.finalize_xof(0, xof);   // digest so far; does NOT consume
    for (uint64_t i = 0; i < nOutputs; i++) output[i].fe = xof[i];
}

__global__ void _b3GetPermutationFields(uint64_t n, uint64_t nBits, Goldilocks::Element* fields, Blake3TrxStateGPU* b3)
{
    const uint64_t NFields = (n * nBits + 62) / 63;
    for (uint64_t i = 0; i < NFields; i++) fields[i] = b3GetFields1(b3);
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
    CHECKCUDAERR(cudaMalloc((void**)&b3, sizeof(Blake3TrxStateGPU)));
    reset(stream);
}

void TranscriptGL_GPU::put(Goldilocks::Element *input, uint64_t size, cudaStream_t stream)
{
    _b3Add<<<1, 1, 0, stream>>>(input, size, b3);
}

void TranscriptGL_GPU::put2(Goldilocks::Element *input1, uint64_t size1, Goldilocks::Element *input2, uint64_t size2, cudaStream_t stream)
{
    _b3Add2<<<1, 1, 0, stream>>>(input1, size1, input2, size2, b3);
}

void TranscriptGL_GPU::getField(uint64_t* output, cudaStream_t stream)
{
    _b3GetField<<<1, 1, 0, stream>>>(output, b3);
}

void TranscriptGL_GPU::getState(Goldilocks::Element* output, cudaStream_t stream)
{
    _b3GetState<<<1, 1, 0, stream>>>(output, HASH_SIZE, b3);
}

void TranscriptGL_GPU::getState(Goldilocks::Element* output, uint64_t nOutputs, cudaStream_t stream)
{
    _b3GetState<<<1, 1, 0, stream>>>(output, nOutputs, b3);
}

void TranscriptGL_GPU::getPermutations(uint64_t *res, uint64_t n, uint64_t nBits, Goldilocks::Element* perm_scratch, cudaStream_t stream)
{
    _b3GetPermutationFields<<<1, 1, 0, stream>>>(n, nBits, perm_scratch, b3);
    // The squeeze is sequential; the bit extraction is one thread per query.
    if (n > 0) _permutationBits<<<(uint32_t)((n + 255) / 256), 256, 0, stream>>>(res, n, nBits, perm_scratch);
}
