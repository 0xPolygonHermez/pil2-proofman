#ifndef HASH_CORE_HPP
#define HASH_CORE_HPP

// ---------------------------------------------------------------------------
// hash_core.hpp -- a hash built from a core (SHA-256, Keccak-256): a state, a
// function that folds one fixed-size block into it and a padding rule. From such
// a core this builds what blake3_core.hpp gives for BLAKE3, under the same names:
// hash_le64, xof8, Hasher. Compiled by BOTH g++ and nvcc so the CPU and GPU
// provers and the verifier are bit-identical by construction. BLAKE3 keeps its
// own core: its compression takes per-block parameters, an input over one chunk
// hashes as a tree and its output is extendable, none of which a core here has.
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
//   ARITY                      children of a Merkle node
//   NODE_PADDED                whether a Merkle node, and grinding's 8 words, is the padded hash
//                              of its words. A core where it is false also provides
//                              digest(State, out[4]): the raw digest words of a state
// ---------------------------------------------------------------------------

#include <cstdint>

#if defined(__CUDACC__)
#define HC_HD __host__ __device__ __forceinline__
#define HC_UNROLL _Pragma("unroll")
#else
#define HC_HD inline
#define HC_UNROLL
#endif

namespace hashcore {

static constexpr uint64_t GL_P = 0xFFFFFFFF00000001ULL;
static constexpr uint32_t DIGEST_U64 = 4;

// p > 2^63, so one conditional subtract maps any u64 into [0, p).
HC_HD uint64_t to_canonical(uint64_t x) { return (x >= GL_P) ? (x - GL_P) : x; }

// Word i of a contiguous message.
struct PtrWords
{
    const uint64_t *p;
    HC_HD uint64_t operator()(uint32_t i) const { return p[i]; }
};

// Digest of the n words get(0..n).
template <class C, class Get>
HC_HD void hash_words(const Get &get, uint32_t n, uint64_t out[4])
{
    typename C::State st;
    C::init(st);
    uint64_t blk[C::RATE];
    uint32_t idx = 0;
    while (n - idx >= C::RATE)
    {
        HC_UNROLL
        for (uint32_t i = 0; i < C::RATE; ++i) blk[i] = to_canonical(get(idx + i));
        C::absorb(st, blk);
        idx += C::RATE;
    }
    const uint32_t ntail = n - idx;
    HC_UNROLL
    for (uint32_t i = 0; i < C::RATE; ++i) blk[i] = (i < ntail) ? to_canonical(get(idx + i)) : 0ull;
    C::finalize(st, blk, ntail, (uint64_t)n, out);
    HC_UNROLL
    for (uint32_t i = 0; i < DIGEST_U64; ++i) out[i] = to_canonical(out[i]);
}

template <class C>
HC_HD void hash_le64(const uint64_t *in, uint32_t n, uint64_t out[4])
{
    hash_words<C>(PtrWords{in}, n, out);
}

// Digest of a Merkle node, from the n words of its children. The tree fixes n, so no padding has
// to tell two lengths apart: a core with NODE_PADDED false compresses the words alone, in
// zero-filled blocks, and the node is the state they leave.
template <class C>
HC_HD void hash_node(const uint64_t *in, uint32_t n, uint64_t out[4])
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
            HC_UNROLL
            for (uint32_t i = 0; i < C::RATE; ++i) blk[i] = (idx + i < n) ? to_canonical(in[idx + i]) : 0ull;
            C::absorb(st, blk);
        }
        C::digest(st, out);
        HC_UNROLL
        for (uint32_t i = 0; i < DIGEST_U64; ++i) out[i] = to_canonical(out[i]);
    }
}

// XOF block `ob` of the message whose digest is d.
template <class C>
HC_HD void xof_block(const uint64_t d[4], uint64_t ob, uint64_t out[4])
{
    if (ob == 0)
    {
        HC_UNROLL
        for (uint32_t i = 0; i < DIGEST_U64; ++i) out[i] = d[i];
        return;
    }
    const uint64_t m[5] = {d[0], d[1], d[2], d[3], ob};
    hash_words<C>(PtrWords{m}, 5, out);
}

// Grinding, 8 words in and 8 out: the words hashed as a node, so a core whose block they fill
// pays no padding block for them, then XOF block 1 of that digest.
template <class C>
HC_HD void xof8(const uint64_t in[8], uint64_t out[8])
{
    hash_node<C>(in, 8, out);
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

    HC_HD void init()
    {
        C::init(st);
        buf_len = 0;
        total = 0;
    }

    HC_HD void absorb(const uint64_t *in, uint32_t n)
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

    HC_HD void digest(uint64_t out[4]) const
    {
        typename C::State s = st;
        uint64_t blk[C::RATE];
        HC_UNROLL
        for (uint32_t i = 0; i < C::RATE; ++i) blk[i] = (i < buf_len) ? buf[i] : 0ull;
        C::finalize(s, blk, buf_len, total, out);
        HC_UNROLL
        for (uint32_t i = 0; i < DIGEST_U64; ++i) out[i] = to_canonical(out[i]);
    }

    HC_HD void finalize_xof(uint32_t ob, uint64_t out[4]) const
    {
        uint64_t d[4];
        digest(d);
        xof_block<C>(d, (uint64_t)ob, out);
    }
};

}  // namespace hashcore

#endif  // HASH_CORE_HPP
