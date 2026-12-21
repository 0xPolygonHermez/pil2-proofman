
#ifndef TRANSCRIPT_GPU_CLASS
#define TRANSCRIPT_GPU_CLASS

#include "goldilocks_base_field.hpp"
#include "goldilocks_cubic_extension.hpp"
#include "blake3_goldilocks.hpp"  // HASH_SIZE
#include "zklog.hpp"
#include "cuda_utils.cuh"
#include "cuda_utils.hpp"
#include "blake3_core.hpp"

// The transcript of the active hash family. Its work is scalar, so every kernel is <<<1,1>>>.
class TranscriptGL_GPU
{
public:
    void *trx;   // device StreamTranscript of the family's hasher

    explicit TranscriptGL_GPU(cudaStream_t stream);
    ~TranscriptGL_GPU() { CHECKCUDAERR(cudaFree(trx)); }

    void reset(cudaStream_t stream);

    void put(Goldilocks::Element *input, uint64_t size, cudaStream_t stream);
    void put2(Goldilocks::Element *input1, uint64_t size1, Goldilocks::Element *input2, uint64_t size2, cudaStream_t stream);
    void getField(uint64_t *output, cudaStream_t stream);
    void getState(Goldilocks::Element* output, cudaStream_t stream);
    void getState(Goldilocks::Element* output, uint64_t nOutputs, cudaStream_t stream);
    void getPermutations(uint64_t *res, uint64_t n, uint64_t nBits, Goldilocks::Element* perm_scratch, cudaStream_t stream);
};

#endif