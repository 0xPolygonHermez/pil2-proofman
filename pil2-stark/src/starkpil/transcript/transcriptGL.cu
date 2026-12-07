#include "transcriptGL.cuh"
#include "starks_api_internal.hpp"
#include "poseidon_goldilocks.cuh"
#include "poseidon2_goldilocks.cuh"
#include "blake3_core.hpp"
#include "goldilocks_tooling.cuh"

#include "math.h"


static int initialized = 0;

// Transcript constants — sized for max supported width. Both families' symbols
// are defined unconditionally
__device__ __constant__ uint64_t POSEIDON1_GPU_C[150];
__device__ __constant__ uint64_t POSEIDON1_GPU_S[683];
__device__ __constant__ uint64_t POSEIDON1_GPU_M[256];
__device__ __constant__ uint64_t POSEIDON1_GPU_P[256];
__device__ __constant__ gl64_t POSEIDON2_GPU_C[150];
__device__ __constant__ gl64_t POSEIDON2_GPU_D[16];

#define TRX_PENDING_SIZE(a) ((uint32_t)(4 * ((a) - 1)))
#define TRX_OUT_SIZE(a)     ((uint32_t)(4 * (a)))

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

__device__ void _updateState(Goldilocks::Element* state, Goldilocks::Element* pending, Goldilocks::Element* out, uint* pending_cursor, uint* out_cursor, uint32_t arity, uint8_t hashFamily)
{
    uint32_t transcriptStateSize = HASH_SIZE;
    uint32_t transcriptPendingSize = TRX_PENDING_SIZE(arity);
    uint32_t transcriptOutSize     = TRX_OUT_SIZE(arity);

    while(*pending_cursor < transcriptPendingSize) {
        pending[*pending_cursor].fe = 0;
        (*pending_cursor) += 1;
    }
    Goldilocks::Element inputs[16]; //max possible size
    for (int i = 0; i < transcriptPendingSize; i++)
    {
        inputs[i] = pending[i];
    }
    for (int i = 0; i < transcriptStateSize; i++)
    {
        inputs[i + transcriptPendingSize] = state[i];
    }
    // blake3 dispatches to its own kernels from the host; arriving here would
    // silently restore the old sponge-shaped construction. __trap rather than
    // assert so the guard survives NDEBUG.
    if (hashFamily == static_cast<uint8_t>(HashFamily::Blake3)) __trap();
    if (hashFamily == static_cast<uint8_t>(HashFamily::Poseidon1)) {
        switch(arity) {
            case 2:
                poseidon1PermuteReg<PoseidonGoldilocks<8>::SPONGE_WIDTH,
                                    PoseidonGoldilocks<8>::HALF_N_FULL_ROUNDS,
                                    PoseidonGoldilocks<8>::N_PARTIAL_ROUNDS>(
                    (gl64_t*)out, (gl64_t*)inputs,
                    (const gl64_t*)POSEIDON1_GPU_C, (const gl64_t*)POSEIDON1_GPU_S,
                    (const gl64_t*)POSEIDON1_GPU_M, (const gl64_t*)POSEIDON1_GPU_P);
                break;
            case 3:
                poseidon1PermuteReg<PoseidonGoldilocks<12>::SPONGE_WIDTH,
                                    PoseidonGoldilocks<12>::HALF_N_FULL_ROUNDS,
                                    PoseidonGoldilocks<12>::N_PARTIAL_ROUNDS>(
                    (gl64_t*)out, (gl64_t*)inputs,
                    (const gl64_t*)POSEIDON1_GPU_C, (const gl64_t*)POSEIDON1_GPU_S,
                    (const gl64_t*)POSEIDON1_GPU_M, (const gl64_t*)POSEIDON1_GPU_P);
                break;
            case 4:
                poseidon1PermuteReg<PoseidonGoldilocks<16>::SPONGE_WIDTH,
                                    PoseidonGoldilocks<16>::HALF_N_FULL_ROUNDS,
                                    PoseidonGoldilocks<16>::N_PARTIAL_ROUNDS>(
                    (gl64_t*)out, (gl64_t*)inputs,
                    (const gl64_t*)POSEIDON1_GPU_C, (const gl64_t*)POSEIDON1_GPU_S,
                    (const gl64_t*)POSEIDON1_GPU_M, (const gl64_t*)POSEIDON1_GPU_P);
                break;
            default:
                assert(false && "Poseidon1 supports arity 2, 3 or 4");
                return;
        }
    } else {
        switch(arity){
            case 2:
                poseidon2PermuteReg<Poseidon2Goldilocks<8>::RATE, Poseidon2Goldilocks<8>::CAPACITY, Poseidon2Goldilocks<8>::SPONGE_WIDTH, Poseidon2Goldilocks<8>::N_FULL_ROUNDS_TOTAL, Poseidon2Goldilocks<8>::N_PARTIAL_ROUNDS>((gl64_t*)out, (gl64_t*)inputs, POSEIDON2_GPU_C, POSEIDON2_GPU_D);
                break;
            case 3:
                poseidon2PermuteReg<Poseidon2Goldilocks<12>::RATE, Poseidon2Goldilocks<12>::CAPACITY, Poseidon2Goldilocks<12>::SPONGE_WIDTH, Poseidon2Goldilocks<12>::N_FULL_ROUNDS_TOTAL, Poseidon2Goldilocks<12>::N_PARTIAL_ROUNDS>((gl64_t*)out, (gl64_t*)inputs, POSEIDON2_GPU_C, POSEIDON2_GPU_D);
                break;
            case 4:
                poseidon2PermuteReg<Poseidon2Goldilocks<16>::RATE, Poseidon2Goldilocks<16>::CAPACITY, Poseidon2Goldilocks<16>::SPONGE_WIDTH, Poseidon2Goldilocks<16>::N_FULL_ROUNDS_TOTAL, Poseidon2Goldilocks<16>::N_PARTIAL_ROUNDS>((gl64_t*)out, (gl64_t*)inputs, POSEIDON2_GPU_C, POSEIDON2_GPU_D);
                break;
            default:
                assert(false && "Poseidon2 supports arity 2, 3 or 4");
                return;
        }
    }

    *out_cursor = transcriptOutSize;
    for (int i = 0; i < transcriptPendingSize; i++)
    {
        pending[i].fe = 0;
    }
    *pending_cursor = 0;
    for (int i = 0; i < transcriptOutSize; i++)
    {
        state[i] = out[i];
    }
}

__device__ Goldilocks::Element _getFields1(Goldilocks::Element* state, Goldilocks::Element* pending, Goldilocks::Element* out, uint* pending_cursor, uint* out_cursor, uint32_t arity, uint8_t hashFamily){

    uint32_t transcriptOutSize = TRX_OUT_SIZE(arity);

    if (*out_cursor == 0)
    {
        _updateState(state, pending, out, pending_cursor, out_cursor, arity, hashFamily);
    }
    Goldilocks::Element res = out[(transcriptOutSize - *out_cursor) % transcriptOutSize];
    *out_cursor=*out_cursor - 1;
    return res;
}

__global__ void _add(Goldilocks::Element* input, uint64_t size,  Goldilocks::Element* state, Goldilocks::Element* pending, Goldilocks::Element* out, uint* pending_cursor, uint* out_cursor, uint32_t arity, uint8_t hashFamily)
{
    uint32_t transcriptPendingSize = TRX_PENDING_SIZE(arity);
    for (uint64_t i = 0; i < size; i++)
    {
        pending[*pending_cursor] = input[i];
        (*pending_cursor) += 1;
        *out_cursor = 0;
        if (*pending_cursor == transcriptPendingSize)
        {
            _updateState(state, pending, out, pending_cursor, out_cursor, arity, hashFamily);
        }
    }
}

__global__ void _add2(Goldilocks::Element* input1, uint64_t size1, Goldilocks::Element* input2, uint64_t size2, Goldilocks::Element* state, Goldilocks::Element* pending, Goldilocks::Element* out, uint* pending_cursor, uint* out_cursor, uint32_t arity, uint8_t hashFamily)
{
    uint32_t transcriptPendingSize = TRX_PENDING_SIZE(arity);
    for (uint64_t i = 0; i < size1; i++)
    {
        pending[*pending_cursor] = input1[i];
        (*pending_cursor) += 1;
        *out_cursor = 0;
        if (*pending_cursor == transcriptPendingSize)
        {
            _updateState(state, pending, out, pending_cursor, out_cursor, arity, hashFamily);
        }
    }
    for (uint64_t i = 0; i < size2; i++)
    {
        pending[*pending_cursor] = input2[i];
        (*pending_cursor) += 1;
        *out_cursor = 0;
        if (*pending_cursor == transcriptPendingSize)
        {
            _updateState(state, pending, out, pending_cursor, out_cursor, arity, hashFamily);
        }
    }
}

__global__ void _getField(uint64_t* output, Goldilocks::Element* state, Goldilocks::Element* pending, Goldilocks::Element* out, uint* pending_cursor, uint* out_cursor, uint32_t arity, uint8_t hashFamily)
{
    for (int i = 0; i < 3; i++)
    {
        Goldilocks::Element val = _getFields1(state, pending, out, pending_cursor, out_cursor, arity, hashFamily);
        output[i] = val.fe;
    }
}

__global__ void __getState(Goldilocks::Element* output, uint64_t nOutputs, Goldilocks::Element* state, Goldilocks::Element* pending, Goldilocks::Element* out, uint* pending_cursor, uint* out_cursor, uint32_t arity, uint8_t hashFamily)
{
    if (*pending_cursor > 0)
    {
        _updateState(state, pending, out, pending_cursor, out_cursor, arity, hashFamily);
    }
    for (uint64_t i = 0; i < nOutputs; i++)
    {
        output[i] = state[i];
    }
}

__global__ void __getPermutationFields(uint64_t n, uint64_t nBits, Goldilocks::Element* fields, Goldilocks::Element* state, Goldilocks::Element* pending, Goldilocks::Element* out, uint* pending_cursor, uint* out_cursor, uint32_t arity, uint8_t hashFamily){

    uint64_t totalBits = n * nBits;

    uint64_t NFields = (totalBits + 62) / 63;

    for (uint64_t i = 0; i < NFields; i++)
    {
        fields[i] = _getFields1(state, pending, out, pending_cursor, out_cursor, arity, hashFamily);
    }
}


__device__ void _updateStateWarp(Goldilocks::Element* state, Goldilocks::Element* pending, Goldilocks::Element* out, uint* pending_cursor, uint* out_cursor, uint32_t arity, uint8_t hashFamily)
{
    const uint32_t lane = threadIdx.x;
    const uint32_t transcriptPendingSize = TRX_PENDING_SIZE(arity);
    const uint32_t transcriptOutSize     = TRX_OUT_SIZE(arity);  // = SPONGE_WIDTH
    const uint32_t W = transcriptOutSize;

    assert(W < 32 && "transcript warp permute: SPONGE_WIDTH must fit in one warp");

    if (lane == 0) {
        while (*pending_cursor < transcriptPendingSize) {
            pending[*pending_cursor].fe = 0;
            (*pending_cursor) += 1;
        }
    }
    __syncwarp();

    if (hashFamily == static_cast<uint8_t>(HashFamily::Blake3)) __trap();   // see _updateState
    {
    // Each active lane keeps its sponge element [pending | state] in a register.
    gl64_t v;
    if (lane < transcriptPendingSize)
        v = ((gl64_t*)pending)[lane];
    else if (lane < W)
        v = ((gl64_t*)state)[lane - transcriptPendingSize];

    if (lane < W) {
        const uint32_t mask = (1u << W) - 1u;   // active lanes 0..W-1
        if (hashFamily == static_cast<uint8_t>(HashFamily::Poseidon1)) {
            switch(arity) {
                case 2:
                    v = poseidon1PermuteWarpReg<PoseidonGoldilocks<8>::SPONGE_WIDTH,
                                                PoseidonGoldilocks<8>::HALF_N_FULL_ROUNDS,
                                                PoseidonGoldilocks<8>::N_PARTIAL_ROUNDS>(
                        v, lane, mask, (const gl64_t*)POSEIDON1_GPU_C, (const gl64_t*)POSEIDON1_GPU_S,
                        (const gl64_t*)POSEIDON1_GPU_M, (const gl64_t*)POSEIDON1_GPU_P);
                    break;
                case 3:
                    v = poseidon1PermuteWarpReg<PoseidonGoldilocks<12>::SPONGE_WIDTH,
                                                PoseidonGoldilocks<12>::HALF_N_FULL_ROUNDS,
                                                PoseidonGoldilocks<12>::N_PARTIAL_ROUNDS>(
                        v, lane, mask, (const gl64_t*)POSEIDON1_GPU_C, (const gl64_t*)POSEIDON1_GPU_S,
                        (const gl64_t*)POSEIDON1_GPU_M, (const gl64_t*)POSEIDON1_GPU_P);
                    break;
                case 4:
                    v = poseidon1PermuteWarpReg<PoseidonGoldilocks<16>::SPONGE_WIDTH,
                                                PoseidonGoldilocks<16>::HALF_N_FULL_ROUNDS,
                                                PoseidonGoldilocks<16>::N_PARTIAL_ROUNDS>(
                        v, lane, mask, (const gl64_t*)POSEIDON1_GPU_C, (const gl64_t*)POSEIDON1_GPU_S,
                        (const gl64_t*)POSEIDON1_GPU_M, (const gl64_t*)POSEIDON1_GPU_P);
                    break;
                default:
                    assert(false && "Poseidon1 supports arity 2, 3 or 4");
                    break;
            }
        } else {
            switch(arity){
                case 2:
                    v = poseidon2PermuteWarpReg<Poseidon2Goldilocks<8>::RATE, Poseidon2Goldilocks<8>::CAPACITY, Poseidon2Goldilocks<8>::SPONGE_WIDTH, Poseidon2Goldilocks<8>::N_FULL_ROUNDS_TOTAL, Poseidon2Goldilocks<8>::N_PARTIAL_ROUNDS>(v, mask, POSEIDON2_GPU_C, POSEIDON2_GPU_D);
                    break;
                case 3:
                    v = poseidon2PermuteWarpReg<Poseidon2Goldilocks<12>::RATE, Poseidon2Goldilocks<12>::CAPACITY, Poseidon2Goldilocks<12>::SPONGE_WIDTH, Poseidon2Goldilocks<12>::N_FULL_ROUNDS_TOTAL, Poseidon2Goldilocks<12>::N_PARTIAL_ROUNDS>(v, mask, POSEIDON2_GPU_C, POSEIDON2_GPU_D);
                    break;
                case 4:
                    v = poseidon2PermuteWarpReg<Poseidon2Goldilocks<16>::RATE, Poseidon2Goldilocks<16>::CAPACITY, Poseidon2Goldilocks<16>::SPONGE_WIDTH, Poseidon2Goldilocks<16>::N_FULL_ROUNDS_TOTAL, Poseidon2Goldilocks<16>::N_PARTIAL_ROUNDS>(v, mask, POSEIDON2_GPU_C, POSEIDON2_GPU_D);
                    break;
                default:
                    assert(false && "Poseidon2 supports arity 2, 3 or 4");
                    break;
            }
        }
        // v now holds this lane's permutation output; write back state and out.
        ((gl64_t*)out)[lane]   = v;
        ((gl64_t*)state)[lane] = v;
    }
    }

    if (lane == 0) {
        for (uint32_t i = 0; i < transcriptPendingSize; i++)
            pending[i].fe = 0;
        *pending_cursor = 0;
        *out_cursor = transcriptOutSize;
    }
    __syncwarp();
}

__global__ void _addWarp(Goldilocks::Element* input, uint64_t size, Goldilocks::Element* state, Goldilocks::Element* pending, Goldilocks::Element* out, uint* pending_cursor, uint* out_cursor, uint32_t arity, uint8_t hashFamily)
{
    const uint32_t lane = threadIdx.x;
    const uint32_t transcriptPendingSize = TRX_PENDING_SIZE(arity);
    for (uint64_t i = 0; i < size; i++)
    {
        int full = 0;
        if (lane == 0) {
            pending[*pending_cursor] = input[i];
            (*pending_cursor) += 1;
            *out_cursor = 0;
            full = (*pending_cursor == transcriptPendingSize);
        }
        full = __shfl_sync(0xffffffff, full, 0);
        if (full)
            _updateStateWarp(state, pending, out, pending_cursor, out_cursor, arity, hashFamily);
    }
}

__global__ void _add2Warp(Goldilocks::Element* input1, uint64_t size1, Goldilocks::Element* input2, uint64_t size2, Goldilocks::Element* state, Goldilocks::Element* pending, Goldilocks::Element* out, uint* pending_cursor, uint* out_cursor, uint32_t arity, uint8_t hashFamily)
{
    const uint32_t lane = threadIdx.x;
    const uint32_t transcriptPendingSize = TRX_PENDING_SIZE(arity);
    for (uint64_t i = 0; i < size1; i++)
    {
        int full = 0;
        if (lane == 0) {
            pending[*pending_cursor] = input1[i];
            (*pending_cursor) += 1;
            *out_cursor = 0;
            full = (*pending_cursor == transcriptPendingSize);
        }
        full = __shfl_sync(0xffffffff, full, 0);
        if (full)
            _updateStateWarp(state, pending, out, pending_cursor, out_cursor, arity, hashFamily);
    }
    for (uint64_t i = 0; i < size2; i++)
    {
        int full = 0;
        if (lane == 0) {
            pending[*pending_cursor] = input2[i];
            (*pending_cursor) += 1;
            *out_cursor = 0;
            full = (*pending_cursor == transcriptPendingSize);
        }
        full = __shfl_sync(0xffffffff, full, 0);
        if (full)
            _updateStateWarp(state, pending, out, pending_cursor, out_cursor, arity, hashFamily);
    }
}

__global__ void _getFieldWarp(uint64_t* output, Goldilocks::Element* state, Goldilocks::Element* pending, Goldilocks::Element* out, uint* pending_cursor, uint* out_cursor, uint32_t arity, uint8_t hashFamily)
{
    const uint32_t lane = threadIdx.x;
    const uint32_t transcriptOutSize = TRX_OUT_SIZE(arity);
    for (int i = 0; i < 3; i++)
    {
        int need = 0;
        if (lane == 0) need = (*out_cursor == 0);
        need = __shfl_sync(0xffffffff, need, 0);
        if (need)
            _updateStateWarp(state, pending, out, pending_cursor, out_cursor, arity, hashFamily);
        if (lane == 0) {
            Goldilocks::Element res = out[(transcriptOutSize - *out_cursor) % transcriptOutSize];
            *out_cursor = *out_cursor - 1;
            output[i] = res.fe;
        }
        __syncwarp();
    }
}

__global__ void __getStateWarp(Goldilocks::Element* output, uint64_t nOutputs, Goldilocks::Element* state, Goldilocks::Element* pending, Goldilocks::Element* out, uint* pending_cursor, uint* out_cursor, uint32_t arity, uint8_t hashFamily)
{
    const uint32_t lane = threadIdx.x;
    int need = 0;
    if (lane == 0) need = (*pending_cursor > 0);
    need = __shfl_sync(0xffffffff, need, 0);
    if (need)
        _updateStateWarp(state, pending, out, pending_cursor, out_cursor, arity, hashFamily);
    if (lane == 0) {
        for (uint64_t i = 0; i < nOutputs; i++)
            output[i] = state[i];
    }
}

__global__ void __getPermutationFieldsWarp(uint64_t n, uint64_t nBits, Goldilocks::Element* fields, Goldilocks::Element* state, Goldilocks::Element* pending, Goldilocks::Element* out, uint* pending_cursor, uint* out_cursor, uint32_t arity, uint8_t hashFamily)
{
    const uint32_t lane = threadIdx.x;
    const uint32_t transcriptOutSize = TRX_OUT_SIZE(arity);

    uint64_t totalBits = n * nBits;
    uint64_t NFields = (totalBits + 62) / 63;

    for (uint64_t i = 0; i < NFields; i++)
    {
        int need = 0;
        if (lane == 0) need = (*out_cursor == 0);
        need = __shfl_sync(0xffffffff, need, 0);
        if (need)
            _updateStateWarp(state, pending, out, pending_cursor, out_cursor, arity, hashFamily);
        if (lane == 0) {
            fields[i] = out[(transcriptOutSize - *out_cursor) % transcriptOutSize];
            *out_cursor = *out_cursor - 1;
        }
        __syncwarp();
    }
}


// ─── Poseidon sponge ─────────────────────────────────────────────────────────

SpongeTranscriptGPU::SpongeTranscriptGPU(HashFamily family, uint32_t arity, bool parallel)
    : family(static_cast<uint8_t>(family)), arity(arity), pendingSize(TRX_PENDING_SIZE(arity)), outSize(TRX_OUT_SIZE(arity)),
      parallel(parallel)
{
    CHECKCUDAERR(cudaMalloc((void**)&state, outSize * sizeof(Goldilocks::Element)));
    CHECKCUDAERR(cudaMalloc((void**)&pending, pendingSize * sizeof(Goldilocks::Element)));
    CHECKCUDAERR(cudaMalloc((void**)&out, outSize * sizeof(Goldilocks::Element)));
    CHECKCUDAERR(cudaMalloc((void**)&pending_cursor, sizeof(uint)));
    CHECKCUDAERR(cudaMalloc((void**)&out_cursor, sizeof(uint)));
}

SpongeTranscriptGPU::~SpongeTranscriptGPU()
{
    CHECKCUDAERR(cudaFree(state));
    CHECKCUDAERR(cudaFree(pending));
    CHECKCUDAERR(cudaFree(out));
    CHECKCUDAERR(cudaFree(pending_cursor));
    CHECKCUDAERR(cudaFree(out_cursor));
}

void SpongeTranscriptGPU::reset(cudaStream_t stream)
{
    cudaMemsetAsync(state, 0, outSize * sizeof(Goldilocks::Element), stream);
    cudaMemsetAsync(pending, 0, pendingSize * sizeof(Goldilocks::Element), stream);
    cudaMemsetAsync(out, 0, outSize * sizeof(Goldilocks::Element), stream);
    cudaMemsetAsync(pending_cursor, 0, sizeof(uint), stream);
    cudaMemsetAsync(out_cursor, 0, sizeof(uint), stream);
}

void SpongeTranscriptGPU::put(Goldilocks::Element *input, uint64_t size, cudaStream_t stream)
{
    if (parallel)
        _addWarp<<<1, 32, 0, stream>>>(input, size, state, pending, out, pending_cursor, out_cursor, arity, family);
    else
        _add<<<1, 1, 0, stream>>>(input, size, state, pending, out, pending_cursor, out_cursor, arity, family);
}

void SpongeTranscriptGPU::put2(Goldilocks::Element *input1, uint64_t size1, Goldilocks::Element *input2, uint64_t size2, cudaStream_t stream)
{
    if (parallel)
        _add2Warp<<<1, 32, 0, stream>>>(input1, size1, input2, size2, state, pending, out, pending_cursor, out_cursor, arity, family);
    else
        _add2<<<1, 1, 0, stream>>>(input1, size1, input2, size2, state, pending, out, pending_cursor, out_cursor, arity, family);
}

void SpongeTranscriptGPU::getField(uint64_t *output, cudaStream_t stream)
{
    if (parallel)
        _getFieldWarp<<<1, 32, 0, stream>>>(output, state, pending, out, pending_cursor, out_cursor, arity, family);
    else
        _getField<<<1, 1, 0, stream>>>(output, state, pending, out, pending_cursor, out_cursor, arity, family);
}

void SpongeTranscriptGPU::getState(Goldilocks::Element *output, uint64_t nOutputs, cudaStream_t stream)
{
    if (parallel)
        __getStateWarp<<<1, 32, 0, stream>>>(output, nOutputs, state, pending, out, pending_cursor, out_cursor, arity, family);
    else
        __getState<<<1, 1, 0, stream>>>(output, nOutputs, state, pending, out, pending_cursor, out_cursor, arity, family);
}

void SpongeTranscriptGPU::permutationFields(uint64_t n, uint64_t nBits, Goldilocks::Element *fields, cudaStream_t stream)
{
    if (parallel)
        __getPermutationFieldsWarp<<<1, 32, 0, stream>>>(n, nBits, fields, state, pending, out, pending_cursor, out_cursor, arity, family);
    else
        __getPermutationFields<<<1, 1, 0, stream>>>(n, nBits, fields, state, pending, out, pending_cursor, out_cursor, arity, family);
}

// ─── blake3 ──────────────────────────────────────────────────────────────────

Blake3TranscriptGPU::Blake3TranscriptGPU() { CHECKCUDAERR(cudaMalloc((void**)&b3, sizeof(Blake3TrxStateGPU))); }
Blake3TranscriptGPU::~Blake3TranscriptGPU() { CHECKCUDAERR(cudaFree(b3)); }
void Blake3TranscriptGPU::reset(cudaStream_t stream) { _b3Reset<<<1, 1, 0, stream>>>(b3); }  // Hasher::init is a device function
void Blake3TranscriptGPU::put(Goldilocks::Element *input, uint64_t size, cudaStream_t stream) { _b3Add<<<1, 1, 0, stream>>>(input, size, b3); }
void Blake3TranscriptGPU::put2(Goldilocks::Element *input1, uint64_t size1, Goldilocks::Element *input2, uint64_t size2, cudaStream_t stream) {
    _b3Add2<<<1, 1, 0, stream>>>(input1, size1, input2, size2, b3);
}
void Blake3TranscriptGPU::getField(uint64_t *output, cudaStream_t stream) { _b3GetField<<<1, 1, 0, stream>>>(output, b3); }
void Blake3TranscriptGPU::getState(Goldilocks::Element *output, uint64_t nOutputs, cudaStream_t stream) {
    _b3GetState<<<1, 1, 0, stream>>>(output, nOutputs, b3);
}
void Blake3TranscriptGPU::permutationFields(uint64_t n, uint64_t nBits, Goldilocks::Element *fields, cudaStream_t stream) {
    _b3GetPermutationFields<<<1, 1, 0, stream>>>(n, nBits, fields, b3);
}

// ─── TranscriptGL_GPU ────────────────────────────────────────────────────────

TranscriptGL_GPU::TranscriptGL_GPU(uint64_t arity, cudaStream_t stream, bool parallel)
{
    const HashFamily h = get_hash_family();
    switch (h) {
        case HashFamily::Poseidon1:
        case HashFamily::Poseidon2: backend = std::make_unique<SpongeTranscriptGPU>(h, (uint32_t)arity, parallel); break;
        case HashFamily::Blake3:    backend = std::make_unique<Blake3TranscriptGPU>(); break;
        default: zklog.error(std::string("TranscriptGL_GPU: no transcript for ") + toString(h)); exitProcess(); exit(-1);
    }
    reset(stream);
}

void TranscriptGL_GPU::init_const(uint32_t* gpu_ids, uint32_t num_gpu_ids, uint32_t arity_init)
{
    if (initialized) return;

    int deviceId;
    CHECKCUDAERR(cudaGetDevice(&deviceId));
    for (uint32_t i = 0; i < num_gpu_ids; i++) {
        CHECKCUDAERR(cudaSetDevice(gpu_ids[i]));
        if (arity_init == 2) {
            CHECKCUDAERR(cudaMemcpyToSymbol(POSEIDON1_GPU_C, PoseidonGoldilocksConstants::C8,  86  * sizeof(uint64_t), 0, cudaMemcpyHostToDevice));
            CHECKCUDAERR(cudaMemcpyToSymbol(POSEIDON1_GPU_M, PoseidonGoldilocksConstants::M8,  64  * sizeof(uint64_t), 0, cudaMemcpyHostToDevice));
            CHECKCUDAERR(cudaMemcpyToSymbol(POSEIDON1_GPU_P, PoseidonGoldilocksConstants::P8,  64  * sizeof(uint64_t), 0, cudaMemcpyHostToDevice));
            CHECKCUDAERR(cudaMemcpyToSymbol(POSEIDON1_GPU_S, PoseidonGoldilocksConstants::S8,  330 * sizeof(uint64_t), 0, cudaMemcpyHostToDevice));
            CHECKCUDAERR(cudaMemcpyToSymbol(POSEIDON2_GPU_C, Poseidon2GoldilocksConstants::C8,  (8 * Poseidon2GoldilocksConstants::ROUNDS_F + Poseidon2GoldilocksConstants::ROUNDS_P_8) * sizeof(uint64_t), 0, cudaMemcpyHostToDevice));
            CHECKCUDAERR(cudaMemcpyToSymbol(POSEIDON2_GPU_D, Poseidon2GoldilocksConstants::D8,  8 * sizeof(uint64_t), 0, cudaMemcpyHostToDevice));
        } else if (arity_init == 3) {
            CHECKCUDAERR(cudaMemcpyToSymbol(POSEIDON1_GPU_C, PoseidonGoldilocksConstants::C12, 118 * sizeof(uint64_t), 0, cudaMemcpyHostToDevice));
            CHECKCUDAERR(cudaMemcpyToSymbol(POSEIDON1_GPU_M, PoseidonGoldilocksConstants::M12, 144 * sizeof(uint64_t), 0, cudaMemcpyHostToDevice));
            CHECKCUDAERR(cudaMemcpyToSymbol(POSEIDON1_GPU_P, PoseidonGoldilocksConstants::P12, 144 * sizeof(uint64_t), 0, cudaMemcpyHostToDevice));
            CHECKCUDAERR(cudaMemcpyToSymbol(POSEIDON1_GPU_S, PoseidonGoldilocksConstants::S12, 507 * sizeof(uint64_t), 0, cudaMemcpyHostToDevice));
            CHECKCUDAERR(cudaMemcpyToSymbol(POSEIDON2_GPU_C, Poseidon2GoldilocksConstants::C12, (12 * Poseidon2GoldilocksConstants::ROUNDS_F + Poseidon2GoldilocksConstants::ROUNDS_P_12) * sizeof(uint64_t), 0, cudaMemcpyHostToDevice));
            CHECKCUDAERR(cudaMemcpyToSymbol(POSEIDON2_GPU_D, Poseidon2GoldilocksConstants::D12, 12 * sizeof(uint64_t), 0, cudaMemcpyHostToDevice));
        } else if (arity_init == 4) {
            CHECKCUDAERR(cudaMemcpyToSymbol(POSEIDON1_GPU_C, PoseidonGoldilocksConstants::C16, 150 * sizeof(uint64_t), 0, cudaMemcpyHostToDevice));
            CHECKCUDAERR(cudaMemcpyToSymbol(POSEIDON1_GPU_M, PoseidonGoldilocksConstants::M16, 256 * sizeof(uint64_t), 0, cudaMemcpyHostToDevice));
            CHECKCUDAERR(cudaMemcpyToSymbol(POSEIDON1_GPU_P, PoseidonGoldilocksConstants::P16, 256 * sizeof(uint64_t), 0, cudaMemcpyHostToDevice));
            CHECKCUDAERR(cudaMemcpyToSymbol(POSEIDON1_GPU_S, PoseidonGoldilocksConstants::S16, 683 * sizeof(uint64_t), 0, cudaMemcpyHostToDevice));
            CHECKCUDAERR(cudaMemcpyToSymbol(POSEIDON2_GPU_C, Poseidon2GoldilocksConstants::C16, (16 * Poseidon2GoldilocksConstants::ROUNDS_F + Poseidon2GoldilocksConstants::ROUNDS_P_16) * sizeof(uint64_t), 0, cudaMemcpyHostToDevice));
            CHECKCUDAERR(cudaMemcpyToSymbol(POSEIDON2_GPU_D, Poseidon2GoldilocksConstants::D16, 16 * sizeof(uint64_t), 0, cudaMemcpyHostToDevice));
        } else {
            zklog.error("TranscriptGL_GPU::init_const: supports arity 2, 3 or 4");
            exitProcess();
            exit(-1);
        }
    }
    initialized = 1;
    cudaSetDevice(deviceId);
}

void TranscriptGL_GPU::getPermutations(uint64_t *res, uint64_t n, uint64_t nBits, Goldilocks::Element* perm_scratch, cudaStream_t stream)
{
    backend->permutationFields(n, nBits, perm_scratch, stream);
    // The squeeze is sequential; the bit extraction is one thread per query.
    if (n > 0) _permutationBits<<<(uint32_t)((n + 255) / 256), 256, 0, stream>>>(res, n, nBits, perm_scratch);
}
