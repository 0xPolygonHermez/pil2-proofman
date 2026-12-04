
#ifndef TRANSCRIPT_GPU_CLASS
#define TRANSCRIPT_GPU_CLASS

#include "goldilocks_base_field.hpp"
#include "goldilocks_cubic_extension.hpp"
#include "poseidon2_goldilocks.hpp"
#include "zklog.hpp"
#include "cuda_utils.cuh"
#include "cuda_utils.hpp"
#include "blake3_core.hpp"
#include "hash_family.hpp"
#include <memory>

// blake3 is not a sponge, so it uses none of the state/pending/out buffers and
// gets its own kernels rather than a branch inside the Poseidon ones. Its work
// is scalar, so `parallel` makes no difference and every kernel is <<<1,1>>>.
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

__device__ void _updateState(Goldilocks::Element* state, Goldilocks::Element* pending, Goldilocks::Element* out, uint* pending_cursor, uint* out_cursor, uint32_t arity);
__device__ Goldilocks::Element _getFields1(Goldilocks::Element* state, Goldilocks::Element* pending, Goldilocks::Element* out, uint* pending_cursor, uint* out_cursor, uint32_t arity);
__global__ void _add(Goldilocks::Element* input, uint64_t size, Goldilocks::Element* state, Goldilocks::Element* pending, Goldilocks::Element* out, uint* pending_cursor, uint* out_cursor, uint32_t arity);
__global__ void _getField(uint64_t* output, Goldilocks::Element* state, Goldilocks::Element* pending, Goldilocks::Element* out, uint* pending_cursor, uint* out_cursor, uint32_t arity);
__global__ void __getState(Goldilocks::Element* output, uint64_t nOutputs, Goldilocks::Element* state, Goldilocks::Element* pending, Goldilocks::Element* out, uint* pending_cursor, uint* out_cursor, uint32_t arity);
__global__ void __getPermutationFields(uint64_t n, uint64_t nBits, Goldilocks::Element* fields, Goldilocks::Element* state, Goldilocks::Element* pending, Goldilocks::Element* out, uint* pending_cursor, uint* out_cursor, uint32_t arity, uint8_t hashFamily);

// One commitment hash's Fiat-Shamir construction on the device. TranscriptGL_GPU picks it once,
// at construction; every call only launches its kernels on `stream`.
class TranscriptBackendGPU
{
public:
    virtual ~TranscriptBackendGPU() = default;
    virtual void reset(cudaStream_t stream) = 0;
    virtual void put(Goldilocks::Element *input, uint64_t size, cudaStream_t stream) = 0;
    virtual void put2(Goldilocks::Element *input1, uint64_t size1, Goldilocks::Element *input2, uint64_t size2, cudaStream_t stream) = 0;
    virtual void getField(uint64_t *output, cudaStream_t stream) = 0;
    virtual void getState(Goldilocks::Element *output, uint64_t nOutputs, cudaStream_t stream) = 0;
    // Squeezes the words getPermutations draws its query bits from into `fields`.
    virtual void permutationFields(uint64_t n, uint64_t nBits, Goldilocks::Element *fields, cudaStream_t stream) = 0;
};

// Poseidon1/Poseidon2: the sponge, one warp (`parallel`) or one thread per call.
class SpongeTranscriptGPU : public TranscriptBackendGPU
{
    uint8_t family;
    uint32_t arity;
    uint32_t pendingSize, outSize;
    bool parallel;
    Goldilocks::Element *state, *pending, *out;
    uint *pending_cursor, *out_cursor;

public:
    SpongeTranscriptGPU(HashFamily family, uint32_t arity, bool parallel);
    ~SpongeTranscriptGPU() override;
    void reset(cudaStream_t stream) override;
    void put(Goldilocks::Element *input, uint64_t size, cudaStream_t stream) override;
    void put2(Goldilocks::Element *input1, uint64_t size1, Goldilocks::Element *input2, uint64_t size2, cudaStream_t stream) override;
    void getField(uint64_t *output, cudaStream_t stream) override;
    void getState(Goldilocks::Element *output, uint64_t nOutputs, cudaStream_t stream) override;
    void permutationFields(uint64_t n, uint64_t nBits, Goldilocks::Element *fields, cudaStream_t stream) override;
};

// blake3: scalar work, so every kernel is <<<1,1>>> whatever `parallel` says.
class Blake3TranscriptGPU : public TranscriptBackendGPU
{
    Blake3TrxStateGPU *b3;

public:
    Blake3TranscriptGPU();
    ~Blake3TranscriptGPU() override;
    void reset(cudaStream_t stream) override;
    void put(Goldilocks::Element *input, uint64_t size, cudaStream_t stream) override;
    void put2(Goldilocks::Element *input1, uint64_t size1, Goldilocks::Element *input2, uint64_t size2, cudaStream_t stream) override;
    void getField(uint64_t *output, cudaStream_t stream) override;
    void getState(Goldilocks::Element *output, uint64_t nOutputs, cudaStream_t stream) override;
    void permutationFields(uint64_t n, uint64_t nBits, Goldilocks::Element *fields, cudaStream_t stream) override;
};

class TranscriptGL_GPU
{
    std::unique_ptr<TranscriptBackendGPU> backend;

public:
    TranscriptGL_GPU(uint64_t arity, cudaStream_t stream, bool parallel = true);

    void reset(cudaStream_t stream) { backend->reset(stream); }
    void put(Goldilocks::Element *input, uint64_t size, cudaStream_t stream) { backend->put(input, size, stream); }
    void put2(Goldilocks::Element *input1, uint64_t size1, Goldilocks::Element *input2, uint64_t size2, cudaStream_t stream) {
        backend->put2(input1, size1, input2, size2, stream);
    }
    void getField(uint64_t *output, cudaStream_t stream) { backend->getField(output, stream); }
    void getState(Goldilocks::Element* output, cudaStream_t stream) { backend->getState(output, HASH_SIZE, stream); }
    void getState(Goldilocks::Element* output, uint64_t nOutputs, cudaStream_t stream) { backend->getState(output, nOutputs, stream); }
    void getPermutations(uint64_t *res, uint64_t n, uint64_t nBits, Goldilocks::Element* perm_scratch, cudaStream_t stream);
    static void init_const(uint32_t* gpu_ids, uint32_t num_gpu_ids, uint32_t arity_init);
};

#endif