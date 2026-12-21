// The byte-hash families on the GPU (bytehash_goldilocks.cuh) against the CPU classes
// (bytehash_goldilocks.hpp), which test_bytehash_cpu.cpp anchors to the reference hashes: leaves
// in both layouts, whole trees and the grinding nonce, bit for bit.
#include <gtest/gtest.h>
#include <vector>
#include "bytehash_goldilocks.hpp"
#include "bytehash_goldilocks.cuh"
#include "cuda_utils.cuh"

namespace {

// Any u64 is a valid representative on the device (values may sit in [p, 2^64)).
std::vector<uint64_t> randomWords(uint64_t n, uint64_t seed)
{
    std::vector<uint64_t> v(n);
    uint64_t x = seed;
    for (auto &e : v)
    {
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        e = x;
    }
    return v;
}

uint64_t treeElements(uint64_t nLeaves, uint64_t arity)
{
    uint64_t total = 0, pending = nLeaves;
    while (pending > 1)
    {
        total += (pending + (arity - pending % arity) % arity) * 4;
        pending = (pending + arity - 1) / arity;
    }
    return total + 4;
}

template <class C>
void checkTree(uint64_t nRows, uint64_t nCols, uint32_t arity)
{
    using Cpu = ByteHashGoldilocks<C>;
    using Gpu = ByteHashGoldilocksGPU<C>;
    cudaStream_t s;
    CHECKCUDAERR(cudaStreamCreate(&s));

    const std::vector<uint64_t> rowMajor = randomWords(nRows * nCols, 0x243F6A8885A308D3ull + nRows * 131 + nCols);
    std::vector<uint64_t> colMajor(nRows * nCols);
    for (uint64_t r = 0; r < nRows; ++r)
        for (uint64_t c = 0; c < nCols; ++c) colMajor[c * nRows + r] = rowMajor[r * nCols + c];

    const uint64_t elems = treeElements(nRows, arity);
    std::vector<Goldilocks::Element> ref(elems);
    Cpu::merkletree(ref.data(), (Goldilocks::Element *)rowMajor.data(), nCols, nRows, arity);

    uint64_t *d_in, *d_tree;
    CHECKCUDAERR(cudaMalloc(&d_in, nRows * nCols * 8));
    CHECKCUDAERR(cudaMalloc(&d_tree, elems * 8));
    std::vector<uint64_t> got(elems);
    for (Layout layout : {Layout::RowMajor, Layout::ColMajor})
    {
        const std::vector<uint64_t> &src = (layout == Layout::RowMajor) ? rowMajor : colMajor;
        CHECKCUDAERR(cudaMemcpy(d_in, src.data(), src.size() * 8, cudaMemcpyHostToDevice));
        CHECKCUDAERR(cudaMemset(d_tree, 0xA5, elems * 8));
        Gpu::merkletree(arity, d_tree, d_in, nCols, nRows, layout, s);
        CHECKCUDAERR(cudaStreamSynchronize(s));
        CHECKCUDAERR(cudaMemcpy(got.data(), d_tree, elems * 8, cudaMemcpyDeviceToHost));
        for (uint64_t i = 0; i < elems; ++i)
            ASSERT_EQ(got[i], ref[i].fe) << "rows=" << nRows << " cols=" << nCols << " arity=" << arity
                                         << " layout=" << (int)layout << " elem=" << i;
    }

    // The root of a level of digests alone (the FRI trees' last levels).
    uint64_t *d_root;
    CHECKCUDAERR(cudaMalloc(&d_root, 4 * 8));
    Gpu::merkletreeReduce(d_root, d_tree, nRows, arity, s);
    uint64_t root[4];
    CHECKCUDAERR(cudaMemcpy(root, d_root, 4 * 8, cudaMemcpyDeviceToHost));
    for (int i = 0; i < 4; ++i) ASSERT_EQ(root[i], ref[elems - 4 + i].fe);

    CHECKCUDAERR(cudaFree(d_in));
    CHECKCUDAERR(cudaFree(d_tree));
    CHECKCUDAERR(cudaFree(d_root));
    CHECKCUDAERR(cudaStreamDestroy(s));
}

template <class C>
void checkGrinding(uint32_t n_bits)
{
    cudaStream_t s;
    CHECKCUDAERR(cudaStreamCreate(&s));
    const uint64_t in[3] = {0x1234567ull, bytehash::GL_P - 1, 42};
    uint64_t want = 0;
    ByteHashGoldilocks<C>::grinding(want, in, n_bits);

    uint64_t *d_buf;   // [in0, in1, in2, nonce, counter]
    CHECKCUDAERR(cudaMalloc(&d_buf, 5 * 8));
    CHECKCUDAERR(cudaMemcpy(d_buf, in, 3 * 8, cudaMemcpyHostToDevice));
    ByteHashGoldilocksGPU<C>::grinding(d_buf + 3, d_buf + 4, d_buf, n_bits, s);
    CHECKCUDAERR(cudaStreamSynchronize(s));
    uint64_t got = 0;
    CHECKCUDAERR(cudaMemcpy(&got, d_buf + 3, 8, cudaMemcpyDeviceToHost));
    ASSERT_EQ(got, want) << "n_bits=" << n_bits;
    CHECKCUDAERR(cudaFree(d_buf));
    CHECKCUDAERR(cudaStreamDestroy(s));
}

}  // namespace

// Widths around the 8-word block: one short block, the padding in its own block (7, 15), exact
// blocks (8, 16) and many blocks; row counts with odd levels.
TEST(ByteHashGpu, Sha256TreesMatchTheCpu)
{
    for (uint64_t nCols : {1ull, 6ull, 7ull, 8ull, 9ull, 15ull, 16ull, 17ull, 38ull, 245ull})
        for (uint64_t nRows : {1ull, 2ull, 1000ull, 4096ull}) checkTree<sha256core::Core>(nRows, nCols, 2);
}

TEST(ByteHashGpu, Sha256GrindingMatchesTheCpu)
{
    for (uint32_t n_bits : {0u, 1u, 12u, 20u}) checkGrinding<sha256core::Core>(n_bits);
}

// Widths around the 17-word rate: the padding byte and the final bit in one lane (16), a full
// block with the padding alone in the next (17, 34), and many blocks.
TEST(ByteHashGpu, Keccak256TreesMatchTheCpu)
{
    for (uint64_t nCols : {1ull, 8ull, 16ull, 17ull, 18ull, 33ull, 34ull, 35ull, 38ull, 245ull})
        for (uint64_t nRows : {1ull, 2ull, 1000ull, 4096ull})
            for (uint32_t arity : {2u, 4u}) checkTree<keccakcore::Core>(nRows, nCols, arity);
}

TEST(ByteHashGpu, Keccak256GrindingMatchesTheCpu)
{
    for (uint32_t n_bits : {0u, 1u, 12u, 20u}) checkGrinding<keccakcore::Core>(n_bits);
}
