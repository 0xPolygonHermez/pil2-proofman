#ifndef SHA256_CORE_HPP
#define SHA256_CORE_HPP

// ---------------------------------------------------------------------------
// sha256_core.hpp -- SHA-256 (FIPS 180-4) as a core for hash_core.hpp (the
// conventions are there), shared by the CPU and GPU provers.
//
// A block is 64 bytes = 8 Goldilocks words. SHA-256 reads its message as
// big-endian 32-bit words, so each little-endian u64 becomes two byte-swapped
// halves. The 64 rounds are written out with literal constants and schedule
// indices: on the device the state and the schedule stay in registers.
// ---------------------------------------------------------------------------

#include <cstdint>
#include "hash_core.hpp"

namespace sha256core {

HC_HD uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

HC_HD uint32_t bswap(uint32_t x)
{
    return (x >> 24) | ((x >> 8) & 0x0000FF00u) | ((x << 8) & 0x00FF0000u) | (x << 24);
}

#define SHA256_S0(x) (rotr((x), 7) ^ rotr((x), 18) ^ ((x) >> 3))
#define SHA256_S1(x) (rotr((x), 17) ^ rotr((x), 19) ^ ((x) >> 10))
#define SHA256_RND(a, b, c, d, e, f, g, h, wk)                                                      \
    {                                                                                               \
        const uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + (g ^ (e & (f ^ g))) + (wk); \
        const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) | (c & (a | b)));   \
        d += t1;                                                                                    \
        h = t1 + t2;                                                                                \
    }
#define SHA256_R0(a, b, c, d, e, f, g, h, i, k) SHA256_RND(a, b, c, d, e, f, g, h, (k) + w[i])
#define SHA256_R1(a, b, c, d, e, f, g, h, i, k)                                                     \
    {                                                                                               \
        w[(i) & 15] += SHA256_S1(w[((i) - 2) & 15]) + w[((i) - 7) & 15] + SHA256_S0(w[((i) - 15) & 15]); \
        SHA256_RND(a, b, c, d, e, f, g, h, (k) + w[(i) & 15])                                       \
    }

struct Core
{
    static constexpr uint32_t RATE = 8;
    // Children of a Merkle node: two digests are one block.
    static constexpr uint32_t ARITY = 2;
    // A node is that block compressed alone, and so are grinding's 8 words. True makes both the
    // padded hash: two compressions.
    static constexpr bool NODE_PADDED = false;

    struct State
    {
        uint32_t h[8];
    };

    // The state as words, for a caller that carries it between kernel launches.
    static constexpr uint32_t STATE_WORDS = 4;
    HC_HD static void pack(const State &st, uint64_t w[STATE_WORDS])
    {
        HC_UNROLL
        for (uint32_t i = 0; i < STATE_WORDS; ++i) w[i] = (uint64_t)st.h[2 * i] | ((uint64_t)st.h[2 * i + 1] << 32);
    }
    HC_HD static void unpack(State &st, const uint64_t w[STATE_WORDS])
    {
        HC_UNROLL
        for (uint32_t i = 0; i < STATE_WORDS; ++i)
        {
            st.h[2 * i] = (uint32_t)w[i];
            st.h[2 * i + 1] = (uint32_t)(w[i] >> 32);
        }
    }

    HC_HD static void init(State &st)
    {
        st.h[0] = 0x6A09E667u; st.h[1] = 0xBB67AE85u; st.h[2] = 0x3C6EF372u; st.h[3] = 0xA54FF53Au;
        st.h[4] = 0x510E527Fu; st.h[5] = 0x9B05688Cu; st.h[6] = 0x1F83D9ABu; st.h[7] = 0x5BE0CD19u;
    }

    // One compression. w is the block as 16 big-endian words; it is overwritten by the schedule.
    HC_HD static void compress(uint32_t hs[8], uint32_t w[16])
    {
        uint32_t a = hs[0], b = hs[1], c = hs[2], d = hs[3], e = hs[4], f = hs[5], g = hs[6], h = hs[7];
        SHA256_R0(a, b, c, d, e, f, g, h,  0, 0x428A2F98u);
        SHA256_R0(h, a, b, c, d, e, f, g,  1, 0x71374491u);
        SHA256_R0(g, h, a, b, c, d, e, f,  2, 0xB5C0FBCFu);
        SHA256_R0(f, g, h, a, b, c, d, e,  3, 0xE9B5DBA5u);
        SHA256_R0(e, f, g, h, a, b, c, d,  4, 0x3956C25Bu);
        SHA256_R0(d, e, f, g, h, a, b, c,  5, 0x59F111F1u);
        SHA256_R0(c, d, e, f, g, h, a, b,  6, 0x923F82A4u);
        SHA256_R0(b, c, d, e, f, g, h, a,  7, 0xAB1C5ED5u);
        SHA256_R0(a, b, c, d, e, f, g, h,  8, 0xD807AA98u);
        SHA256_R0(h, a, b, c, d, e, f, g,  9, 0x12835B01u);
        SHA256_R0(g, h, a, b, c, d, e, f, 10, 0x243185BEu);
        SHA256_R0(f, g, h, a, b, c, d, e, 11, 0x550C7DC3u);
        SHA256_R0(e, f, g, h, a, b, c, d, 12, 0x72BE5D74u);
        SHA256_R0(d, e, f, g, h, a, b, c, 13, 0x80DEB1FEu);
        SHA256_R0(c, d, e, f, g, h, a, b, 14, 0x9BDC06A7u);
        SHA256_R0(b, c, d, e, f, g, h, a, 15, 0xC19BF174u);
        SHA256_R1(a, b, c, d, e, f, g, h, 16, 0xE49B69C1u);
        SHA256_R1(h, a, b, c, d, e, f, g, 17, 0xEFBE4786u);
        SHA256_R1(g, h, a, b, c, d, e, f, 18, 0x0FC19DC6u);
        SHA256_R1(f, g, h, a, b, c, d, e, 19, 0x240CA1CCu);
        SHA256_R1(e, f, g, h, a, b, c, d, 20, 0x2DE92C6Fu);
        SHA256_R1(d, e, f, g, h, a, b, c, 21, 0x4A7484AAu);
        SHA256_R1(c, d, e, f, g, h, a, b, 22, 0x5CB0A9DCu);
        SHA256_R1(b, c, d, e, f, g, h, a, 23, 0x76F988DAu);
        SHA256_R1(a, b, c, d, e, f, g, h, 24, 0x983E5152u);
        SHA256_R1(h, a, b, c, d, e, f, g, 25, 0xA831C66Du);
        SHA256_R1(g, h, a, b, c, d, e, f, 26, 0xB00327C8u);
        SHA256_R1(f, g, h, a, b, c, d, e, 27, 0xBF597FC7u);
        SHA256_R1(e, f, g, h, a, b, c, d, 28, 0xC6E00BF3u);
        SHA256_R1(d, e, f, g, h, a, b, c, 29, 0xD5A79147u);
        SHA256_R1(c, d, e, f, g, h, a, b, 30, 0x06CA6351u);
        SHA256_R1(b, c, d, e, f, g, h, a, 31, 0x14292967u);
        SHA256_R1(a, b, c, d, e, f, g, h, 32, 0x27B70A85u);
        SHA256_R1(h, a, b, c, d, e, f, g, 33, 0x2E1B2138u);
        SHA256_R1(g, h, a, b, c, d, e, f, 34, 0x4D2C6DFCu);
        SHA256_R1(f, g, h, a, b, c, d, e, 35, 0x53380D13u);
        SHA256_R1(e, f, g, h, a, b, c, d, 36, 0x650A7354u);
        SHA256_R1(d, e, f, g, h, a, b, c, 37, 0x766A0ABBu);
        SHA256_R1(c, d, e, f, g, h, a, b, 38, 0x81C2C92Eu);
        SHA256_R1(b, c, d, e, f, g, h, a, 39, 0x92722C85u);
        SHA256_R1(a, b, c, d, e, f, g, h, 40, 0xA2BFE8A1u);
        SHA256_R1(h, a, b, c, d, e, f, g, 41, 0xA81A664Bu);
        SHA256_R1(g, h, a, b, c, d, e, f, 42, 0xC24B8B70u);
        SHA256_R1(f, g, h, a, b, c, d, e, 43, 0xC76C51A3u);
        SHA256_R1(e, f, g, h, a, b, c, d, 44, 0xD192E819u);
        SHA256_R1(d, e, f, g, h, a, b, c, 45, 0xD6990624u);
        SHA256_R1(c, d, e, f, g, h, a, b, 46, 0xF40E3585u);
        SHA256_R1(b, c, d, e, f, g, h, a, 47, 0x106AA070u);
        SHA256_R1(a, b, c, d, e, f, g, h, 48, 0x19A4C116u);
        SHA256_R1(h, a, b, c, d, e, f, g, 49, 0x1E376C08u);
        SHA256_R1(g, h, a, b, c, d, e, f, 50, 0x2748774Cu);
        SHA256_R1(f, g, h, a, b, c, d, e, 51, 0x34B0BCB5u);
        SHA256_R1(e, f, g, h, a, b, c, d, 52, 0x391C0CB3u);
        SHA256_R1(d, e, f, g, h, a, b, c, 53, 0x4ED8AA4Au);
        SHA256_R1(c, d, e, f, g, h, a, b, 54, 0x5B9CCA4Fu);
        SHA256_R1(b, c, d, e, f, g, h, a, 55, 0x682E6FF3u);
        SHA256_R1(a, b, c, d, e, f, g, h, 56, 0x748F82EEu);
        SHA256_R1(h, a, b, c, d, e, f, g, 57, 0x78A5636Fu);
        SHA256_R1(g, h, a, b, c, d, e, f, 58, 0x84C87814u);
        SHA256_R1(f, g, h, a, b, c, d, e, 59, 0x8CC70208u);
        SHA256_R1(e, f, g, h, a, b, c, d, 60, 0x90BEFFFAu);
        SHA256_R1(d, e, f, g, h, a, b, c, 61, 0xA4506CEBu);
        SHA256_R1(c, d, e, f, g, h, a, b, 62, 0xBEF9A3F7u);
        SHA256_R1(b, c, d, e, f, g, h, a, 63, 0xC67178F2u);
        hs[0] += a; hs[1] += b; hs[2] += c; hs[3] += d; hs[4] += e; hs[5] += f; hs[6] += g; hs[7] += h;
    }

    HC_HD static void absorb(State &st, const uint64_t blk[RATE])
    {
        uint32_t w[16];
        HC_UNROLL
        for (uint32_t k = 0; k < RATE; ++k)
        {
            w[2 * k] = bswap((uint32_t)blk[k]);
            w[2 * k + 1] = bswap((uint32_t)(blk[k] >> 32));
        }
        compress(st.h, w);
    }

    // The state as the digest's 32 bytes, read as 4 little-endian u64.
    HC_HD static void digest(const State &st, uint64_t out[4])
    {
        HC_UNROLL
        for (uint32_t j = 0; j < 4; ++j)
            out[j] = (uint64_t)bswap(st.h[2 * j]) | ((uint64_t)bswap(st.h[2 * j + 1]) << 32);
    }

    // Padding: 0x80 right after the message, zeros, then the bit length as a big-endian u64 in
    // the last 8 bytes of a block. With 7 tail words there is no room left for the length.
    HC_HD static void finalize(State &st, const uint64_t blk[RATE], uint32_t ntail, uint64_t total, uint64_t out[4])
    {
        uint32_t w[16];
        HC_UNROLL
        for (uint32_t k = 0; k < RATE; ++k)
        {
            w[2 * k] = (k < ntail) ? bswap((uint32_t)blk[k]) : ((k == ntail) ? 0x80000000u : 0u);
            w[2 * k + 1] = (k < ntail) ? bswap((uint32_t)(blk[k] >> 32)) : 0u;
        }
        if (ntail == RATE - 1)
        {
            compress(st.h, w);
            HC_UNROLL
            for (uint32_t i = 0; i < 16; ++i) w[i] = 0u;
        }
        const uint64_t bits = total * 64ull;
        w[14] = (uint32_t)(bits >> 32);
        w[15] = (uint32_t)bits;
        compress(st.h, w);
        digest(st, out);
    }
};

#undef SHA256_S0
#undef SHA256_S1
#undef SHA256_RND
#undef SHA256_R0
#undef SHA256_R1

}  // namespace sha256core

#endif  // SHA256_CORE_HPP
