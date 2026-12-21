#ifndef KECCAK_CORE_HPP
#define KECCAK_CORE_HPP

// ---------------------------------------------------------------------------
// keccak_core.hpp -- Keccak-256 as a bytehash core, shared by the CPU and GPU
// provers. See bytehash_core.hpp for the conventions.
//
// Keccak-f[1600] sponge, rate 1088 bits = 17 Goldilocks words, capacity 512,
// pad10*1 with the original Keccak domain byte 0x01: Ethereum's keccak256, not
// SHA3-256 (0x06). Lanes are little-endian u64, so a word is a lane.
//
// Every state index is a literal: on the device the 25 lanes stay in registers
// (a runtime index would spill the state), and the padding position is applied
// with predicated XORs.
// ---------------------------------------------------------------------------

#include <cstdint>
#include "bytehash_core.hpp"

namespace keccakcore {

// 0 < n < 64. On the device, two funnel shifts on the 32-bit halves instead of emulated 64-bit shifts.
BH_HD uint64_t rotl(uint64_t x, int n)
{
#ifdef __CUDA_ARCH__
    const uint32_t lo = (uint32_t)x, hi = (uint32_t)(x >> 32);
    uint32_t nlo, nhi;
    if (n < 32)       { nhi = __funnelshift_l(lo, hi, n);      nlo = __funnelshift_l(hi, lo, n); }
    else if (n == 32) { nhi = lo;                              nlo = hi; }
    else              { nhi = __funnelshift_l(hi, lo, n - 32); nlo = __funnelshift_l(lo, hi, n - 32); }
    return ((uint64_t)nhi << 32) | nlo;
#else
    return (x << n) | (x >> (64 - n));
#endif
}

struct Core
{
    static constexpr uint32_t RATE = 17;
    // Children of a Merkle node: four digests are 16 words, one rate block with its padding.
    static constexpr uint32_t TREE_ARITY = 4;
    static constexpr bool NODE_PADDED = true;

    struct State
    {
        uint64_t a[25];
    };

    // The state as words, for a caller that carries it between kernel launches.
    static constexpr uint32_t STATE_WORDS = 25;
    BH_HD static void pack(const State &st, uint64_t w[STATE_WORDS])
    {
        BH_UNROLL
        for (uint32_t i = 0; i < STATE_WORDS; ++i) w[i] = st.a[i];
    }
    BH_HD static void unpack(State &st, const uint64_t w[STATE_WORDS])
    {
        BH_UNROLL
        for (uint32_t i = 0; i < STATE_WORDS; ++i) st.a[i] = w[i];
    }

    BH_HD static void init(State &st)
    {
        BH_UNROLL
        for (uint32_t i = 0; i < 25; ++i) st.a[i] = 0ull;
    }

    // theta, rho + pi, chi, iota. Lane (x, y) is a[x + 5y].
    BH_HD static void round(uint64_t a[25], uint64_t rc)
    {
        const uint64_t c0 = a[0] ^ a[5] ^ a[10] ^ a[15] ^ a[20];
        const uint64_t c1 = a[1] ^ a[6] ^ a[11] ^ a[16] ^ a[21];
        const uint64_t c2 = a[2] ^ a[7] ^ a[12] ^ a[17] ^ a[22];
        const uint64_t c3 = a[3] ^ a[8] ^ a[13] ^ a[18] ^ a[23];
        const uint64_t c4 = a[4] ^ a[9] ^ a[14] ^ a[19] ^ a[24];
        const uint64_t d0 = c4 ^ rotl(c1, 1);
        const uint64_t d1 = c0 ^ rotl(c2, 1);
        const uint64_t d2 = c1 ^ rotl(c3, 1);
        const uint64_t d3 = c2 ^ rotl(c4, 1);
        const uint64_t d4 = c3 ^ rotl(c0, 1);
        const uint64_t b0 = a[0] ^ d0;
        const uint64_t b10 = rotl(a[1] ^ d1, 1);
        const uint64_t b20 = rotl(a[2] ^ d2, 62);
        const uint64_t b5 = rotl(a[3] ^ d3, 28);
        const uint64_t b15 = rotl(a[4] ^ d4, 27);
        const uint64_t b16 = rotl(a[5] ^ d0, 36);
        const uint64_t b1 = rotl(a[6] ^ d1, 44);
        const uint64_t b11 = rotl(a[7] ^ d2, 6);
        const uint64_t b21 = rotl(a[8] ^ d3, 55);
        const uint64_t b6 = rotl(a[9] ^ d4, 20);
        const uint64_t b7 = rotl(a[10] ^ d0, 3);
        const uint64_t b17 = rotl(a[11] ^ d1, 10);
        const uint64_t b2 = rotl(a[12] ^ d2, 43);
        const uint64_t b12 = rotl(a[13] ^ d3, 25);
        const uint64_t b22 = rotl(a[14] ^ d4, 39);
        const uint64_t b23 = rotl(a[15] ^ d0, 41);
        const uint64_t b8 = rotl(a[16] ^ d1, 45);
        const uint64_t b18 = rotl(a[17] ^ d2, 15);
        const uint64_t b3 = rotl(a[18] ^ d3, 21);
        const uint64_t b13 = rotl(a[19] ^ d4, 8);
        const uint64_t b14 = rotl(a[20] ^ d0, 18);
        const uint64_t b24 = rotl(a[21] ^ d1, 2);
        const uint64_t b9 = rotl(a[22] ^ d2, 61);
        const uint64_t b19 = rotl(a[23] ^ d3, 56);
        const uint64_t b4 = rotl(a[24] ^ d4, 14);
        a[0] = b0 ^ (~b1 & b2);
        a[1] = b1 ^ (~b2 & b3);
        a[2] = b2 ^ (~b3 & b4);
        a[3] = b3 ^ (~b4 & b0);
        a[4] = b4 ^ (~b0 & b1);
        a[5] = b5 ^ (~b6 & b7);
        a[6] = b6 ^ (~b7 & b8);
        a[7] = b7 ^ (~b8 & b9);
        a[8] = b8 ^ (~b9 & b5);
        a[9] = b9 ^ (~b5 & b6);
        a[10] = b10 ^ (~b11 & b12);
        a[11] = b11 ^ (~b12 & b13);
        a[12] = b12 ^ (~b13 & b14);
        a[13] = b13 ^ (~b14 & b10);
        a[14] = b14 ^ (~b10 & b11);
        a[15] = b15 ^ (~b16 & b17);
        a[16] = b16 ^ (~b17 & b18);
        a[17] = b17 ^ (~b18 & b19);
        a[18] = b18 ^ (~b19 & b15);
        a[19] = b19 ^ (~b15 & b16);
        a[20] = b20 ^ (~b21 & b22);
        a[21] = b21 ^ (~b22 & b23);
        a[22] = b22 ^ (~b23 & b24);
        a[23] = b23 ^ (~b24 & b20);
        a[24] = b24 ^ (~b20 & b21);
        a[0] ^= rc;
    }

    BH_HD static void f1600(uint64_t a[25])
    {
        round(a, 0x0000000000000001ULL);
        round(a, 0x0000000000008082ULL);
        round(a, 0x800000000000808AULL);
        round(a, 0x8000000080008000ULL);
        round(a, 0x000000000000808BULL);
        round(a, 0x0000000080000001ULL);
        round(a, 0x8000000080008081ULL);
        round(a, 0x8000000000008009ULL);
        round(a, 0x000000000000008AULL);
        round(a, 0x0000000000000088ULL);
        round(a, 0x0000000080008009ULL);
        round(a, 0x000000008000000AULL);
        round(a, 0x000000008000808BULL);
        round(a, 0x800000000000008BULL);
        round(a, 0x8000000000008089ULL);
        round(a, 0x8000000000008003ULL);
        round(a, 0x8000000000008002ULL);
        round(a, 0x8000000000000080ULL);
        round(a, 0x000000000000800AULL);
        round(a, 0x800000008000000AULL);
        round(a, 0x8000000080008081ULL);
        round(a, 0x8000000000008080ULL);
        round(a, 0x0000000080000001ULL);
        round(a, 0x8000000080008008ULL);
    }

    BH_HD static void absorb(State &st, const uint64_t blk[RATE])
    {
        BH_UNROLL
        for (uint32_t i = 0; i < RATE; ++i) st.a[i] ^= blk[i];
        f1600(st.a);
    }

    BH_HD static void finalize(State &st, const uint64_t blk[RATE], uint32_t ntail, uint64_t, uint64_t out[4])
    {
        BH_UNROLL
        for (uint32_t i = 0; i < RATE; ++i) st.a[i] ^= blk[i] ^ ((i == ntail) ? 0x01ull : 0ull);
        st.a[RATE - 1] ^= 0x8000000000000000ull;
        f1600(st.a);
        BH_UNROLL
        for (uint32_t i = 0; i < 4; ++i) out[i] = st.a[i];
    }
};

}  // namespace keccakcore

#endif  // KECCAK_CORE_HPP
