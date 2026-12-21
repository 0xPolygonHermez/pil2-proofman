
#ifndef TRANSCRIPT_GPU_CLASS
#define TRANSCRIPT_GPU_CLASS

#include "goldilocks_base_field.hpp"
#include "goldilocks_cubic_extension.hpp"
#include "blake3_goldilocks.hpp"  // HASH_SIZE
#include "zklog.hpp"
#include "cuda_utils.cuh"
#include "cuda_utils.hpp"
#include "blake3_core.hpp"

// The BLAKE3 transcript. Its work is scalar, so every kernel is <<<1,1>>>.
struct Blake3TrxStateGPU
{
    blake3core::Hasher h;
    uint64_t xof[8];
    uint32_t offset;   // words consumed from xof
    uint32_t ob;       // which output block xof holds
    uint32_t valid;
};

__global__ void _b3Reset(Blake3TrxStateGPU* b3);
__global__ void _b3Add(Goldilocks::Element* input, uint64_t size, Blake3TrxStateGPU* b3);
__global__ void _b3Add2(Goldilocks::Element* input1, uint64_t size1,
                        Goldilocks::Element* input2, uint64_t size2, Blake3TrxStateGPU* b3);
__global__ void _b3GetField(uint64_t* output, Blake3TrxStateGPU* b3);
__global__ void _b3GetState(Goldilocks::Element* output, uint64_t nOutputs, Blake3TrxStateGPU* b3);
__global__ void _b3GetPermutationFields(uint64_t n, uint64_t nBits, Goldilocks::Element* fields, Blake3TrxStateGPU* b3);

class TranscriptGL_GPU
{
public:
    Blake3TrxStateGPU *b3;

    explicit TranscriptGL_GPU(cudaStream_t stream);
    ~TranscriptGL_GPU() { CHECKCUDAERR(cudaFree(b3)); }

    void reset(cudaStream_t stream) {
        _b3Reset<<<1, 1, 0, stream>>>(b3);   // Hasher::init is a device function
    };

    void put(Goldilocks::Element *input, uint64_t size, cudaStream_t stream);
    void put2(Goldilocks::Element *input1, uint64_t size1, Goldilocks::Element *input2, uint64_t size2, cudaStream_t stream);
    void getField(uint64_t *output, cudaStream_t stream);
    void getState(Goldilocks::Element* output, cudaStream_t stream);
    void getState(Goldilocks::Element* output, uint64_t nOutputs, cudaStream_t stream);
    void getPermutations(uint64_t *res, uint64_t n, uint64_t nBits, Goldilocks::Element* perm_scratch, cudaStream_t stream);
};

#endif