#ifndef HASH_GOLDILOCKS_HPP
#define HASH_GOLDILOCKS_HPP

// ---------------------------------------------------------------------------
// HashGoldilocks<C> -- CPU hashing over Goldilocks for a core C
// (hash_core.hpp), with the interface Blake3Goldilocks gives MerkleTreeGL,
// the transcript and grinding. Built on the same core as
// HashGoldilocksGPU<C>, so the two are bit-identical.
// ---------------------------------------------------------------------------

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <omp.h>
#include "goldilocks_base_field.hpp"
#include "sha256_core.hpp"
#include "keccak_core.hpp"

template <class C>
class HashGoldilocks
{
public:
    static constexpr uint32_t CAPACITY = 4;
    static constexpr uint32_t ARITY = C::ARITY;

    static void linearHash(Goldilocks::Element *output, Goldilocks::Element *input, uint64_t size)
    {
        uint64_t dig[4];
        hashcore::hash_le64<C>(reinterpret_cast<const uint64_t *>(input), (uint32_t)size, dig);
        for (int i = 0; i < 4; ++i) output[i].fe = dig[i];
    }

    // A tree node from the `size` words of its children (hashcore::hash_node).
    static void merkleNode(Goldilocks::Element *output, Goldilocks::Element *input, uint64_t size)
    {
        uint64_t dig[4];
        hashcore::hash_node<C>(reinterpret_cast<const uint64_t *>(input), (uint32_t)size, dig);
        for (int i = 0; i < 4; ++i) output[i].fe = dig[i];
    }

    static void xof8(Goldilocks::Element (&output)[8], const Goldilocks::Element (&input)[8])
    {
        uint64_t out8[8];
        hashcore::xof8<C>(reinterpret_cast<const uint64_t *>(&input[0]), out8);
        for (int i = 0; i < 8; ++i) output[i].fe = out8[i];
    }

    static void merkletree(Goldilocks::Element *tree, Goldilocks::Element *input, uint64_t num_cols,
                           uint64_t num_rows, uint64_t arity, int num_threads = 0, uint64_t dim = 1)
    {
        if (num_rows == 0) return;
        if (num_threads == 0) num_threads = omp_get_max_threads();

#pragma omp parallel for num_threads(num_threads)
        for (uint64_t i = 0; i < num_rows; i++)
            linearHash(&tree[i * CAPACITY], &input[i * num_cols * dim], num_cols * dim);

        reduce(tree, num_rows, arity, num_threads);
    }

    static void merkletreeReduce(Goldilocks::Element *root, Goldilocks::Element *input, uint64_t num_elements,
                                 uint64_t arity)
    {
        uint64_t numNodes = num_elements;
        uint64_t nodesLevel = num_elements;
        while (nodesLevel > 1)
        {
            uint64_t extraZeros = (arity - (nodesLevel % arity)) % arity;
            numNodes += extraZeros;
            nodesLevel = (nodesLevel + (arity - 1)) / arity;
            numNodes += nodesLevel;
        }

        Goldilocks::Element *cursor = new Goldilocks::Element[numNodes * CAPACITY];
        std::memcpy(cursor, input, num_elements * CAPACITY * sizeof(Goldilocks::Element));
        const uint64_t rootIndex = reduce(cursor, num_elements, arity, 1);
        std::memcpy(root, &cursor[rootIndex], CAPACITY * sizeof(Goldilocks::Element));
        delete[] cursor;
    }

    // The minimal nonce for which the first word of xof8([c0, c1, c2, nonce, 0, 0, 0, 0]) has
    // n_bits leading zero bits.
    static void grinding(uint64_t &nonce, const uint64_t *in, const uint32_t n_bits)
    {
        if (n_bits == 0) { nonce = 0; return; } // every nonce passes (and 1 << 64 below is UB)
        constexpr uint64_t security = 128;
        const uint64_t level = uint64_t(1) << (64 - n_bits);
        const double eps = std::ldexp(1.0, -int(n_bits));
        const double total = -double(security) * std::log(2.0) / std::log1p(-eps);
        const uint64_t N = (uint64_t)std::ceil(total);

        std::atomic<uint64_t> found{UINT64_MAX};

#pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            const int nthr = omp_get_num_threads();
            constexpr uint64_t POLL_MASK = 15;
            uint64_t local_found = UINT64_MAX;
            uint64_t poll = 0;

            uint64_t state[8] = {in[0], in[1], in[2], 0, 0, 0, 0, 0};
            uint64_t out[4];

            for (uint64_t i = tid; i < N; i += nthr)
            {
                if ((poll++ & POLL_MASK) == 0) local_found = found.load(std::memory_order_relaxed);
                if (i >= local_found) break;

                state[3] = i;
                hashcore::hash_node<C>(state, 8, out);
                if (out[0] < level)
                {
                    // Threads walk disjoint residues upwards, so each one's first hit is its minimum.
                    uint64_t seen = found.load(std::memory_order_relaxed);
                    while (i < seen && !found.compare_exchange_weak(seen, i, std::memory_order_relaxed)) {}
                    break;
                }
            }
        }

        nonce = found.load();
        if (nonce == UINT64_MAX) throw std::runtime_error("HashGoldilocks::grinding: could not find a valid nonce");
    }

private:
    // Every level above the `pending` digests at the start of cursor, each written after the
    // (zero-padded) level below it. Returns the index of the root.
    static uint64_t reduce(Goldilocks::Element *cursor, uint64_t pending, uint64_t arity, int num_threads)
    {
        uint64_t nextIndex = 0;
        while (pending > 1)
        {
            const uint64_t extraZeros = (arity - (pending % arity)) % arity;
            if (extraZeros > 0)
                std::memset(&cursor[nextIndex + pending * CAPACITY], 0,
                            extraZeros * CAPACITY * sizeof(Goldilocks::Element));
            const uint64_t nextN = (pending + (arity - 1)) / arity;

#pragma omp parallel for num_threads(num_threads)
            for (uint64_t i = 0; i < nextN; i++)
                merkleNode(&cursor[nextIndex + (pending + extraZeros + i) * CAPACITY],
                           &cursor[nextIndex + i * (arity * CAPACITY)], arity * CAPACITY);

            nextIndex += (pending + extraZeros) * CAPACITY;
            pending = nextN;
        }
        return nextIndex;
    }
};

// The hashes built from a core: SHA-256 (FIPS 180-4) and Keccak-256 (Ethereum's, padding 0x01).
using Sha256Goldilocks = HashGoldilocks<sha256core::Core>;
using Keccak256Goldilocks = HashGoldilocks<keccakcore::Core>;

#endif  // HASH_GOLDILOCKS_HPP
