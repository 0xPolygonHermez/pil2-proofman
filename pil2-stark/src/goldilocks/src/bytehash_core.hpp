#ifndef BYTEHASH_CORE_HPP
#define BYTEHASH_CORE_HPP

// ---------------------------------------------------------------------------
// bytehash_core.hpp -- what every byte-oriented hash family (SHA-256, Keccak-256)
// shares, compiled by BOTH g++ and nvcc so the CPU and GPU provers and the
// verifier are bit-identical by construction (the role blake3_core.hpp plays
// for BLAKE3).
//
// Conventions, the ones of blake3_core.hpp:
//   * A message is a sequence of Goldilocks elements, each reduced to [0, p) and
//     written as 8 little-endian bytes. The hash is not invariant under +p, so
//     every word is canonicalized on the way in.
//   * A digest is the hash's 32 bytes read as 4 little-endian u64, each reduced
//     to [0, p) with one conditional subtract.
//   * XOF of a message: block 0 is its digest, block j >= 1 is the digest of
//     (digest words || j). Neither hash has a native XOF over a 32-byte output.
//
// A core C provides:
//   RATE                       words absorbed per compression
//   State, init(State&)
//   absorb(State&, blk[RATE])  one full block of canonical words
//   finalize(State&, blk[RATE], ntail, total, out[4])
//                              the last ntail < RATE words (zeros after them),
//                              padding for a message of `total` words, and the
//                              raw digest words
//   STATE_WORDS, pack(State, w[]), unpack(State&, w[])
//                              the state as words, to carry it between launches
//   NODE_PADDED                whether a Merkle node is the padded hash of its children. A core
//                              where it is false also provides digest(State, out[4]): the raw
//                              digest words of a state
// ---------------------------------------------------------------------------

#include <cstdint>

#if defined(__CUDACC__)
#define BH_HD __host__ __device__ __forceinline__
#define BH_UNROLL _Pragma("unroll")
#else
#define BH_HD inline
#define BH_UNROLL
#endif

namespace bytehash {

static constexpr uint64_t GL_P = 0xFFFFFFFF00000001ULL;
static constexpr uint32_t DIGEST_U64 = 4;

// p > 2^63, so one conditional subtract maps any u64 into [0, p).
BH_HD uint64_t to_canonical(uint64_t x) { return (x >= GL_P) ? (x - GL_P) : x; }

// Word i of a contiguous message.
struct PtrWords
{
    const uint64_t *p;
    BH_HD uint64_t operator()(uint32_t i) const { return p[i]; }
};

// Digest of the n words get(0..n).
template <class C, class Get>
BH_HD void hash_words(uint32_t n, const Get &get, uint64_t out[4])
{
    typename C::State st;
    C::init(st);
    uint64_t blk[C::RATE];
    uint32_t idx = 0;
    while (n - idx >= C::RATE)
    {
        BH_UNROLL
        for (uint32_t i = 0; i < C::RATE; ++i) blk[i] = to_canonical(get(idx + i));
        C::absorb(st, blk);
        idx += C::RATE;
    }
    const uint32_t ntail = n - idx;
    BH_UNROLL
    for (uint32_t i = 0; i < C::RATE; ++i) blk[i] = (i < ntail) ? to_canonical(get(idx + i)) : 0ull;
    C::finalize(st, blk, ntail, (uint64_t)n, out);
    BH_UNROLL
    for (uint32_t i = 0; i < DIGEST_U64; ++i) out[i] = to_canonical(out[i]);
}

template <class C>
BH_HD void hash_le64(const uint64_t *in, uint32_t n, uint64_t out[4])
{
    hash_words<C>(n, PtrWords{in}, out);
}

// Digest of a Merkle node, from the n words of its children. The tree fixes n, so no padding has
// to tell two lengths apart: a core with NODE_PADDED false compresses the words alone, in
// zero-filled blocks, and the node is the state they leave.
template <class C>
BH_HD void hash_node(const uint64_t *in, uint32_t n, uint64_t out[4])
{
    if constexpr (C::NODE_PADDED)
    {
        hash_le64<C>(in, n, out);
    }
    else
    {
        typename C::State st;
        C::init(st);
        uint64_t blk[C::RATE];
        for (uint32_t idx = 0; idx < n; idx += C::RATE)
        {
            BH_UNROLL
            for (uint32_t i = 0; i < C::RATE; ++i) blk[i] = (idx + i < n) ? to_canonical(in[idx + i]) : 0ull;
            C::absorb(st, blk);
        }
        C::digest(st, out);
        BH_UNROLL
        for (uint32_t i = 0; i < DIGEST_U64; ++i) out[i] = to_canonical(out[i]);
    }
}

// XOF block `ob` of the message whose digest is d.
template <class C>
BH_HD void xof_block(const uint64_t d[4], uint64_t ob, uint64_t out[4])
{
    if (ob == 0)
    {
        BH_UNROLL
        for (uint32_t i = 0; i < DIGEST_U64; ++i) out[i] = d[i];
        return;
    }
    const uint64_t m[5] = {d[0], d[1], d[2], d[3], ob};
    hash_words<C>(5, PtrWords{m}, out);
}

// Width-8 "permutation" (grinding): the first two XOF blocks of the 8 input words.
template <class C>
BH_HD void permute8(const uint64_t in[8], uint64_t out[8])
{
    hash_le64<C>(in, 8, out);
    xof_block<C>(out, 1, out + 4);
}

// Incremental hash for the Fiat-Shamir transcript. finalize_xof is const: the
// transcript keeps absorbing after each challenge.
template <class C>
struct Hasher
{
    static constexpr uint32_t XOF_WORDS = DIGEST_U64;

    typename C::State st;
    uint64_t buf[C::RATE];
    uint32_t buf_len;
    uint64_t total;

    BH_HD void init()
    {
        C::init(st);
        buf_len = 0;
        total = 0;
    }

    BH_HD void absorb(const uint64_t *in, uint32_t n)
    {
        for (uint32_t i = 0; i < n; ++i)
        {
            buf[buf_len++] = to_canonical(in[i]);
            ++total;
            if (buf_len == C::RATE)
            {
                C::absorb(st, buf);
                buf_len = 0;
            }
        }
    }

    BH_HD void digest(uint64_t out[4]) const
    {
        typename C::State s = st;
        uint64_t blk[C::RATE];
        BH_UNROLL
        for (uint32_t i = 0; i < C::RATE; ++i) blk[i] = (i < buf_len) ? buf[i] : 0ull;
        C::finalize(s, blk, buf_len, total, out);
        BH_UNROLL
        for (uint32_t i = 0; i < DIGEST_U64; ++i) out[i] = to_canonical(out[i]);
    }

    BH_HD void finalize_xof(uint32_t ob, uint64_t out[4]) const
    {
        uint64_t d[4];
        digest(d);
        xof_block<C>(d, (uint64_t)ob, out);
    }
};

}  // namespace bytehash

#endif  // BYTEHASH_CORE_HPP
