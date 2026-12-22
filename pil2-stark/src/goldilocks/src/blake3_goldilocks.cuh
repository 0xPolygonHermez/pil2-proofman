#ifndef BLAKE3_GOLDILOCKS_CUH
#define BLAKE3_GOLDILOCKS_CUH

// ---------------------------------------------------------------------------
// Blake3GoldilocksGPU -- GPU BLAKE3 hashing over Goldilocks, exposing the merkle
// tree / reduce / grinding entry points used by the GPU prover. Forced arity 2.
// Built on the shared blake3_core so it is bit-identical to Blake3Goldilocks (CPU).
// ---------------------------------------------------------------------------

#include <cstdint>
#include <cuda_runtime.h>
#include "blake3_core.hpp"
#include "goldilocks_trace_layout.cuh"  // Layout enum

#include "grinding_launch.hpp"

class Blake3GoldilocksGPU
{
public:
    static constexpr uint32_t CAPACITY = 4;
    static constexpr uint32_t ARITY    = 2;

    static void merkletree(uint32_t arity, uint64_t *d_tree, uint64_t *d_input,
                           uint64_t num_cols, uint64_t num_rows,
                           Layout layout, cudaStream_t stream);

    // ld: height of the layout d_trace lives in, to hash a row sub-range (0 = num_rows).
    static void linearHash(uint64_t *d_hash_output, uint64_t *d_trace,
                           uint64_t num_cols, uint64_t num_rows,
                           Layout layout, cudaStream_t stream, uint64_t ld = 0);

    static void reduceOneLevel(uint32_t arity, uint64_t *d_nodes, uint64_t pending, cudaStream_t stream);

    // Returns the index of the root.
    static uint64_t reduceLevels(uint32_t arity, uint64_t *d_tree, uint64_t pending, cudaStream_t stream);

    static void merkletreeReduce(uint64_t *d_root, uint64_t *d_input,
                                 uint64_t num_elements, uint64_t arity,
                                 cudaStream_t stream);

    static void grinding(uint64_t *d_nonce, uint64_t *d_nonceBlock,
                         const uint64_t *d_in, const uint32_t n_bits,
                         cudaStream_t stream);

    // No-leaf-level tree whose levels >= upperLevel are already in place: rebuilds levels below that
    // only in the subtrees the queries open.
    static void rebuildQueriedSubtreesNoLeaves(uint64_t *d_tree, const uint64_t *d_trace, uint64_t num_cols,
                                               uint64_t num_rows, Layout layout, const uint64_t *d_queries,
                                               uint64_t n_queries, uint32_t upperLevel, cudaStream_t stream);
};

#endif  // BLAKE3_GOLDILOCKS_CUH
