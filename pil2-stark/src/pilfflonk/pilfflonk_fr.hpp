#ifndef PILFFLONK_FR_HPP
#define PILFFLONK_FR_HPP

#include <cstddef>
#include <cstdint>

#include "pilfflonk_curve.hpp"

namespace PilFflonk {

using FrElement = Curve::Engine::FrElement;

// A scalar crosses the C API as FR_BYTES bytes: a canonical (< r) little-endian integer.
constexpr size_t FR_BYTES = Curve::FR_BYTES;

// A coordinate of a G1 point crosses the C API as FQ_BYTES bytes: a canonical (< q) little-endian integer.
constexpr size_t FQ_BYTES = Curve::FQ_BYTES;

// r, the scalar field modulus, little-endian.
inline constexpr const uint8_t (&FR_MODULUS_LE)[FR_BYTES] = Curve::FR_MODULUS_LE;

// The 2-adicity of the scalar field, r - 1 = 2^MAX_NBITS_EXT · odd: no domain of roots of unity, and
// so no FFT, has more than 2^MAX_NBITS_EXT points (pilfflonk/docs/protocol.md#notation).
constexpr uint64_t MAX_NBITS_EXT = Curve::TWO_ADICITY;

// Whether `bytes`, read as a 256-bit little-endian integer, is below the scalar field modulus r.
// Throws std::runtime_error where ffiasm has no assembly backend (its modulus is then a mock).
bool isCanonicalFr(const uint8_t bytes[FR_BYTES]);

// Whether `bytes`, read as a 256-bit little-endian integer, is below the base field modulus q.
// Throws std::runtime_error where ffiasm has no assembly backend (its modulus is then a mock).
bool isCanonicalFq(const uint8_t bytes[FQ_BYTES]);

// The index of the first of the n scalars of FR_BYTES bytes at `bytes` that is not below r, or n if
// every one is. Checks them in parallel. Throws std::runtime_error, before it reads any, where
// ffiasm has no assembly backend.
uint64_t firstNonCanonicalFr(const uint8_t *bytes, uint64_t n);

// base^exponent, in Montgomery form, by ffiasm's square-and-multiply.
FrElement power(const FrElement &base, uint64_t exponent);

// out[i] = 1/values[i] for i < n, with one inversion per thread (Montgomery's trick on each
// thread's chunk, which keeps its prefix products in out: out and values must not overlap). Returns
// false, leaving out unspecified, if some value is 0. Allocates nothing: nothing in its parallel
// region can throw.
bool batchInverse(FrElement *out, const FrElement *values, uint64_t n);

// Whether n divides r − 1, the order of the multiplicative group of Fr: whether Fr has a primitive
// n-th root of unity.
bool dividesRMinusOne(uint64_t n);

// g^((r − 1)/n) for g = Curve::ROOT_GENERATOR, a primitive n-th root of unity, for n dividing r − 1:
// w_k for n = k and ω_{kN} for n = kN (pilfflonk/docs/protocol.md#roots). On BN254 g is the
// generator ffiasm's FFT and ffjavascript raise, so ω_N is the generator of H they use; on BLS12-381
// they raise 5, not g. Throws std::invalid_argument unless n divides r − 1.
FrElement rootOfUnityOfOrder(uint64_t n);

// ω_{2^nBits}: the root of unity of order 2^nBits, g^((r − 1)/2^nBits)
// (pilfflonk/docs/protocol.md#notation). Throws std::invalid_argument for nBits > MAX_NBITS_EXT.
FrElement rootOfUnity(uint64_t nBits);

} // namespace PilFflonk

#endif
