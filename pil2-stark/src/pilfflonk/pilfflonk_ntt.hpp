#ifndef PILFFLONK_NTT_HPP
#define PILFFLONK_NTT_HPP

#include <cstdint>
#include <memory>
#include "pilfflonk_carry.hpp"

#include "pilfflonk_fr.hpp"

namespace PilFflonk {

// r, little-endian limbs.
constexpr int FR_N64 = Curve::RawFr::N64;
inline constexpr const uint64_t (&FR_LIMBS)[FR_N64] = Curve::FR_RAW_MODULUS;

// Inline a ± b mod r for a, b < r: the values of ffiasm's Fr_rawAdd and Fr_rawSub, branchless.

inline void frAdd(FrElement &out, const FrElement &a, const FrElement &b) {
    unsigned long long s[FR_N64], d[FR_N64];
    unsigned char c = 0;
    for (int i = 0; i < FR_N64; ++i) {
        c = _addcarry_u64(c, a.v[i], b.v[i], &s[i]); // r < 2^(64·FR_N64 − 1): no carry out
    }
    unsigned char br = 0;
    for (int i = 0; i < FR_N64; ++i) {
        br = _subborrow_u64(br, s[i], FR_LIMBS[i], &d[i]);
    }
    const uint64_t keep = -uint64_t(br);
    for (int i = 0; i < FR_N64; ++i) {
        out.v[i] = (s[i] & keep) | (d[i] & ~keep);
    }
}

inline void frSub(FrElement &out, const FrElement &a, const FrElement &b) {
    unsigned long long d[FR_N64], e[FR_N64];
    unsigned char br = 0;
    for (int i = 0; i < FR_N64; ++i) {
        br = _subborrow_u64(br, a.v[i], b.v[i], &d[i]);
    }
    const uint64_t mask = -uint64_t(br);
    unsigned char c = 0;
    for (int i = 0; i < FR_N64; ++i) {
        c = _addcarry_u64(c, d[i], FR_LIMBS[i] & mask, &e[i]);
    }
    for (int i = 0; i < FR_N64; ++i) {
        out.v[i] = e[i];
    }
}

// A cache-blocked radix-2 NTT over Fr with pilfflonk's roots (ω_n = g^((r−1)/n) for
// g = Curve::ROOT_GENERATOR, Montgomery form), for sizes up to 2^maxBits: on BN254, the transforms
// of ffiasm's FFT, bit for bit. Its functions only read it, and may run concurrently.
class Ntt {
public:
    explicit Ntt(uint64_t maxBits);

    // a, 2^k <= 2^maxBits elements in bit-reversed order, into natural order: a'[i] = Σ_j
    // a[BR(j)]·ω^(±i·j), ω = ω_{2^k}, ω^−1 if `inverse` (without the 1/2^k). On all of OpenMP's
    // threads if `parallel`, on the calling one otherwise.
    void fromBitReversed(FrElement *a, uint64_t k, bool inverse, bool parallel) const;

    // a[i] <-> a[BR(i)] for the 2^k elements of a, in place.
    static void bitReverse(FrElement *a, uint64_t k, bool parallel);

    // i with its k low bits reversed (i < 2^k).
    static uint64_t reverse(uint64_t i, uint64_t k) { return k == 0 ? 0 : reverse64(i) >> (64 - k); }

private:
    static uint64_t reverse64(uint64_t x) {
        x = ((x >> 1) & 0x5555555555555555ULL) | ((x & 0x5555555555555555ULL) << 1);
        x = ((x >> 2) & 0x3333333333333333ULL) | ((x & 0x3333333333333333ULL) << 2);
        x = ((x >> 4) & 0x0F0F0F0F0F0F0F0FULL) | ((x & 0x0F0F0F0F0F0F0F0FULL) << 4);
        return __builtin_bswap64(x);
    }

    uint64_t bits;
    // twiddles[m + j] = ω_{2m}^j for each power of two m < 2^bits and j < m.
    std::unique_ptr<FrElement[]> twiddles;
};

} // namespace PilFflonk

#endif
