#ifndef HASH_GOLDILOCKS_CUH
#define HASH_GOLDILOCKS_CUH

// ---------------------------------------------------------------------------
// HashGoldilocksGPU<C> -- GPU hashing over Goldilocks for a core C
// (hash_core.hpp), with the interface Blake3GoldilocksGPU gives the GPU
// prover. Built on the same core as HashGoldilocks<C> (CPU),
// so the two are bit-identical. One thread hashes one row or one node.
// ---------------------------------------------------------------------------

#include <cstdint>
#include <stdexcept>
#include <string>
#include <cuda_runtime.h>
#include "sha256_core.hpp"
#include "keccak_core.hpp"
#include "goldilocks_trace_layout.cuh"   // Layout, getBufferOffset
#include "cuda_utils.cuh"                // CHECKCUDAERR
#include "grinding_gpu.cuh"

// Word `col` of one trace row, read through the trace's layout.
struct HcRowWords
{
    const uint64_t *in;
    uint64_t row, nRows;
    uint32_t nCols;
    Layout layout;
    __device__ __forceinline__ uint64_t operator()(uint32_t col) const
    {
        return in[getBufferOffset(row, col, nRows, nCols, layout)];
    }
};

template <class C>
__global__ void hc_linearHashKernel(uint64_t *__restrict__ out, const uint64_t *__restrict__ in,
                                    uint32_t num_cols, uint32_t num_rows, Layout layout, uint64_t ld)
{
    const uint64_t row = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= num_rows) return;
    uint64_t dig[4];
    hashcore::hash_words<C>(HcRowWords{in, row, ld, num_cols, layout}, num_cols, dig);
    uint64_t *o = out + row * 4ull;
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = dig[i];
}

// Internal node: its ARITY child digests are contiguous in `cursor`. ARITY is a template parameter
// so the node's length is a constant: its blocks, and a padding when the core has one, are
// resolved at compile time.
template <class C, uint32_t ARITY>
__global__ void hc_merkleNodeKernel(uint64_t *cursor, uint64_t nextN, uint64_t nextIndex, uint64_t pending)
{
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= nextN) return;
    uint64_t dig[4];
    hashcore::hash_node<C>(&cursor[nextIndex + tid * (ARITY * 4ull)], ARITY * 4u, dig);
    uint64_t *o = &cursor[nextIndex + (pending + tid) * 4ull];
#pragma unroll
    for (int i = 0; i < 4; ++i) o[i] = dig[i];
}

// Launches the node kernel compiled for `arity`: 2, 3 or 4.
template <class C>
inline void hcLaunchMerkleNode(uint32_t arity, uint32_t blks, uint32_t tpb, cudaStream_t stream, uint64_t *cursor,
                               uint64_t nextN, uint64_t nextIndex, uint64_t pending)
{
    switch (arity)
    {
        case 2: hc_merkleNodeKernel<C, 2><<<blks, tpb, 0, stream>>>(cursor, nextN, nextIndex, pending); break;
        case 3: hc_merkleNodeKernel<C, 3><<<blks, tpb, 0, stream>>>(cursor, nextN, nextIndex, pending); break;
        case 4: hc_merkleNodeKernel<C, 4><<<blks, tpb, 0, stream>>>(cursor, nextN, nextIndex, pending); break;
        default: throw std::runtime_error("HashGoldilocksGPU merkle node: unsupported arity " + std::to_string(arity));
    }
}

// log2 of a tree arity, 2 or 4: the subtree kernels index by shifts.
constexpr uint32_t hcLog2Arity(uint32_t arity) { return arity == 4 ? 2 : 1; }

// Level 1 of the ARITY^K-leaf subtree holding query j: hashes rows ARITY*i .. ARITY*i + ARITY-1 into
// node (s << LG*(K-1)) + i, LG = log2(ARITY).
template <class C, uint32_t ARITY>
__global__ void hc_subtreeLevel1Kernel(uint64_t *d_tree, const uint64_t *d_trace, uint32_t nCols, uint64_t nRows,
                                       Layout layout, const uint64_t *d_queries, uint64_t nQueries, uint32_t K)
{
    constexpr uint32_t LG = hcLog2Arity(ARITY);
    const uint64_t t = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t sh = LG * (K - 1);
    const uint64_t per = 1ull << sh;
    if (t >= nQueries * per) return;
    const uint64_t s = d_queries[t >> sh] >> (LG * K), i = t & (per - 1);
    const uint64_t r0 = (s << (LG * K)) + ARITY * i;
    uint64_t kids[ARITY * 4], dig[4];
#pragma unroll
    for (uint32_t c = 0; c < ARITY; ++c)
        hashcore::hash_words<C>(HcRowWords{d_trace, r0 + c, nRows, nCols, layout}, nCols, kids + 4 * c);
    hashcore::hash_node<C>(kids, ARITY * 4u, dig);
    uint64_t *o = d_tree + ((s << sh) + i) * 4ull;
#pragma unroll
    for (int w = 0; w < 4; ++w) o[w] = dig[w];
}

// Level l (2 <= l < K) of that subtree, from level l-1.
template <class C, uint32_t ARITY>
__global__ void hc_subtreeLevelKernel(uint64_t *d_tree, uint64_t childOff, uint64_t levelOff,
                                      const uint64_t *d_queries, uint64_t nQueries, uint32_t K, uint32_t l)
{
    constexpr uint32_t LG = hcLog2Arity(ARITY);
    const uint64_t t = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t sh = LG * (K - l);
    const uint64_t per = 1ull << sh;
    if (t >= nQueries * per) return;
    const uint64_t s = d_queries[t >> sh] >> (LG * K), i = t & (per - 1);
    uint64_t dig[4];
    hashcore::hash_node<C>(&d_tree[childOff + ((s << (sh + LG)) + ARITY * i) * 4ull], ARITY * 4u, dig);
    uint64_t *o = d_tree + levelOff + ((s << sh) + i) * 4ull;
#pragma unroll
    for (int w = 0; w < 4; ++w) o[w] = dig[w];
}

// Grinding hash: the first word of xof8([c0, c1, c2, nonce, 0, 0, 0, 0]).
template <class C>
struct HcGrindHash
{
    static constexpr uint32_t ROUNDS = 4;
    uint64_t c0, c1, c2;
    __device__ explicit HcGrindHash(const uint64_t *in) : c0(in[0]), c1(in[1]), c2(in[2]) {}
    __device__ uint64_t operator()(uint64_t n) const
    {
        const uint64_t in8[8] = {c0, c1, c2, n, 0, 0, 0, 0};
        uint64_t dig[4];
        hashcore::hash_node<C>(in8, 8, dig);
        return dig[0];
    }
};

template <class C>
class HashGoldilocksGPU
{
public:
    static constexpr uint32_t CAPACITY = 4;
    static constexpr uint32_t ARITY = C::ARITY;
    static_assert(ARITY == 2 || ARITY == 4, "the subtree rebuild shifts by log2(ARITY)");
    static constexpr uint32_t TPB = 128;   // threads per block of every launch

    // ld: height of the layout d_trace lives in, to hash a row sub-range (0 = num_rows).
    static void linearHash(uint64_t *d_hash_output, uint64_t *d_trace, uint64_t num_cols, uint64_t num_rows,
                           Layout layout, cudaStream_t stream, uint64_t ld = 0)
    {
        if (num_rows == 0) return;
        const uint32_t tpb = (num_rows < TPB) ? (uint32_t)num_rows : TPB;
        const uint32_t blks = (uint32_t)((num_rows + TPB - 1) / TPB);
        hc_linearHashKernel<C><<<blks, tpb, 0, stream>>>(d_hash_output, d_trace, (uint32_t)num_cols,
                                                        (uint32_t)num_rows, layout, ld ? ld : num_rows);
        CHECKCUDAERR(cudaGetLastError());
    }

    static void merkletree(uint32_t arity, uint64_t *d_tree, uint64_t *d_input, uint64_t num_cols,
                           uint64_t num_rows, Layout layout, cudaStream_t stream)
    {
        if (num_rows == 0) return;
        linearHash(d_tree, d_input, num_cols, num_rows, layout, stream);
        reduceLevels(arity, d_tree, num_rows, stream);
    }

    // `pending` digests (a multiple of arity) at d_nodes -> their parents, written right after them.
    static void reduceOneLevel(uint32_t arity, uint64_t *d_nodes, uint64_t pending, cudaStream_t stream)
    {
        const uint64_t nextN = pending / arity;
        if (nextN == 0) return;
        const uint32_t tpb = (nextN < TPB) ? (uint32_t)nextN : TPB;
        const uint32_t blks = (uint32_t)((nextN + TPB - 1) / TPB);
        hcLaunchMerkleNode<C>(arity, blks, tpb, stream, d_nodes, nextN, 0, pending);
        CHECKCUDAERR(cudaGetLastError());
    }

    // Every level above the `pending` digests at the start of d_tree. Returns the index of the root.
    static uint64_t reduceLevels(uint32_t arity, uint64_t *d_tree, uint64_t pending, cudaStream_t stream)
    {
        uint64_t nextIndex = 0;
        while (pending > 1)
        {
            const uint64_t extraZeros = (arity - (pending % arity)) % arity;
            if (extraZeros > 0)
                CHECKCUDAERR(cudaMemsetAsync(d_tree + nextIndex + pending * CAPACITY, 0,
                                             extraZeros * CAPACITY * sizeof(uint64_t), stream));
            reduceOneLevel(arity, d_tree + nextIndex, pending + extraZeros, stream);
            nextIndex += (pending + extraZeros) * CAPACITY;
            pending = (pending + (arity - 1)) / arity;
        }
        return nextIndex;
    }

    static void merkletreeReduce(uint64_t *d_root, uint64_t *d_input, uint64_t num_elements, uint64_t arity,
                                 cudaStream_t stream)
    {
        uint64_t numNodes = num_elements;
        uint64_t nodesLevel = num_elements;
        while (nodesLevel > 1)
        {
            numNodes += (arity - (nodesLevel % arity)) % arity;
            nodesLevel = (nodesLevel + (arity - 1)) / arity;
            numNodes += nodesLevel;
        }

        uint64_t *d_tree;
        CHECKCUDAERR(cudaMalloc((void **)&d_tree, numNodes * CAPACITY * sizeof(uint64_t)));
        CHECKCUDAERR(cudaMemcpyAsync(d_tree, d_input, num_elements * CAPACITY * sizeof(uint64_t),
                                     cudaMemcpyDeviceToDevice, stream));
        const uint64_t rootIndex = reduceLevels((uint32_t)arity, d_tree, num_elements, stream);
        CHECKCUDAERR(cudaMemcpyAsync(d_root, d_tree + rootIndex, CAPACITY * sizeof(uint64_t),
                                     cudaMemcpyDeviceToDevice, stream));
        CHECKCUDAERR(cudaStreamSynchronize(stream));
        CHECKCUDAERR(cudaFree(d_tree));
    }

    static void grinding(uint64_t *d_nonce, uint64_t *d_nonceBlock, const uint64_t *d_in, const uint32_t n_bits,
                         cudaStream_t stream)
    {
        grindMin<HcGrindHash<C>>(d_nonce, d_nonceBlock, d_in, n_bits, stream);
    }

    // No-leaf-level tree whose levels >= upperLevel are already in place: rebuilds levels below that
    // only in the subtrees the queries open. Levels count in this family's arity.
    static void rebuildQueriedSubtreesNoLeaves(uint64_t *d_tree, const uint64_t *d_trace, uint64_t num_cols,
                                               uint64_t num_rows, Layout layout, const uint64_t *d_queries,
                                               uint64_t n_queries, uint32_t upperLevel, cudaStream_t stream)
    {
        constexpr uint32_t LG = hcLog2Arity(ARITY);
        const uint32_t K = upperLevel;
        if (n_queries == 0 || K < 2 || (num_rows >> (LG * K)) == 0) return;
        uint64_t n = n_queries << (LG * (K - 1));
        hc_subtreeLevel1Kernel<C, ARITY><<<(uint32_t)((n + TPB - 1) / TPB), TPB, 0, stream>>>(
            d_tree, d_trace, (uint32_t)num_cols, num_rows, layout, d_queries, n_queries, K);
        CHECKCUDAERR(cudaGetLastError());
        uint64_t childOff = 0;
        for (uint32_t l = 2; l < K; ++l)
        {
            const uint64_t levelOff = childOff + (num_rows >> (LG * (l - 1))) * CAPACITY;
            n = n_queries << (LG * (K - l));
            hc_subtreeLevelKernel<C, ARITY><<<(uint32_t)((n + TPB - 1) / TPB), TPB, 0, stream>>>(
                d_tree, childOff, levelOff, d_queries, n_queries, K, l);
            CHECKCUDAERR(cudaGetLastError());
            childOff = levelOff;
        }
    }
};

// The same two on the GPU, bit-identical to Sha256Goldilocks and Keccak256Goldilocks.
using Sha256GoldilocksGPU = HashGoldilocksGPU<sha256core::Core>;
using Keccak256GoldilocksGPU = HashGoldilocksGPU<keccakcore::Core>;

#endif  // HASH_GOLDILOCKS_CUH
