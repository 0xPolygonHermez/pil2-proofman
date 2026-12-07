#ifndef MERKLE_HASH_CPU_HPP
#define MERKLE_HASH_CPU_HPP

#include <cstdint>
#include <cstring>
#include "goldilocks_base_field.hpp"
#include "hash_family.hpp"
#include "poseidon_goldilocks.hpp"
#include "poseidon2_goldilocks.hpp"
#include "blake3_goldilocks.hpp"
#include "zklog.hpp"
#include "exit_process.hpp"

// The CPU Merkle hashes of each commitment hash behind one interface, so MerkleTreeGL names none.
// `compress` digests a node's children (`n` = arity * 4 elements), `leaf` a row of the source.

template <class P, class Mode, Mode Scalar>
struct PoseidonMerkleCPU {
    static void leaf(Goldilocks::Element *out, Goldilocks::Element *in, uint64_t n) {
        P::linearHash(out, in, n, Scalar);
    }
    static void compress(Goldilocks::Element (&out)[4], const Goldilocks::Element *in, uint64_t n) {
        Goldilocks::Element state[P::SPONGE_WIDTH];
        for (uint64_t i = 0; i < P::SPONGE_WIDTH; ++i) state[i] = Goldilocks::zero();
        std::memcpy(state, in, n * sizeof(Goldilocks::Element));
        P::permuteTrunc(out, state, Scalar);
    }
    static void merkletree(Goldilocks::Element *nodes, Goldilocks::Element *source, uint64_t width, uint64_t height, uint64_t arity) {
        P::merkletree(nodes, source, width, height, arity);
    }
    static void merkletreeReduce(Goldilocks::Element *root, Goldilocks::Element *level, uint64_t n, uint64_t arity) {
        P::merkletreeReduce(root, level, n, arity);
    }
};

struct Blake3MerkleCPU {
    static void leaf(Goldilocks::Element *out, Goldilocks::Element *in, uint64_t n) {
        Blake3Goldilocks::linearHash(out, in, n);
    }
    static void compress(Goldilocks::Element (&out)[4], const Goldilocks::Element *in, uint64_t n) {
        Blake3Goldilocks::linearHash(out, const_cast<Goldilocks::Element *>(in), n);
    }
    static void merkletree(Goldilocks::Element *nodes, Goldilocks::Element *source, uint64_t width, uint64_t height, uint64_t arity) {
        Blake3Goldilocks::merkletree(nodes, source, width, height, arity);
    }
    static void merkletreeReduce(Goldilocks::Element *root, Goldilocks::Element *level, uint64_t n, uint64_t arity) {
        Blake3Goldilocks::merkletreeReduce(root, level, n, arity);
    }
};

template <uint32_t W> using Poseidon1MerkleCPU = PoseidonMerkleCPU<PoseidonGoldilocks<W>, PoseidonMode, PoseidonMode::Scalar>;
template <uint32_t W> using Poseidon2MerkleCPU = PoseidonMerkleCPU<Poseidon2Goldilocks<W>, Poseidon2Mode, Poseidon2Mode::Scalar>;

// Calls fn with a null pointer to the active commitment hash's Merkle class for this arity.
template <class Fn>
inline void withCpuMerkleHash(uint64_t arity, const char *where, Fn &&fn) {
    const HashFamily h = get_hash_family();
    if (h == HashFamily::Blake3) { fn((Blake3MerkleCPU *)nullptr); return; }
    if (h == HashFamily::Poseidon1 || h == HashFamily::Poseidon2) {
        const bool p1 = h == HashFamily::Poseidon1;
        switch (arity) {
        case 2: p1 ? fn((Poseidon1MerkleCPU<8> *)nullptr) : fn((Poseidon2MerkleCPU<8> *)nullptr); return;
        case 3: p1 ? fn((Poseidon1MerkleCPU<12> *)nullptr) : fn((Poseidon2MerkleCPU<12> *)nullptr); return;
        case 4: p1 ? fn((Poseidon1MerkleCPU<16> *)nullptr) : fn((Poseidon2MerkleCPU<16> *)nullptr); return;
        default: break;
        }
    }
    zklog.error(std::string(where) + ": no " + toString(h) + " Merkle tree of arity " + std::to_string(arity));
    exitProcess();
    exit(-1);
}

#endif
