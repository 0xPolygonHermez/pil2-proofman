#ifndef PILFFLONK_CURVES_BN254_HPP
#define PILFFLONK_CURVES_BN254_HPP

// BN254 (alt_bn128, "BN128" in this code base): everything of the curve pilfflonk's host side reads,
// through pilfflonk_curve.hpp. A new curve provides the same names in a file of its own.
#include <cstdint>

#include "alt_bn128.hpp"

namespace PilFflonk {
namespace Curve {

// ffiasm's engine and fields of the curve.
namespace Ns = AltBn128;
using RawFr = ::RawFr;
using RawFq = ::RawFq;

// The curve's name in messages.
constexpr const char *NAME = "BN128";
// globalInfo.json's "field" of a pilfflonk key over this curve.
constexpr const char *FIELD_NAME = "bn128";

// The bits of r.
constexpr uint64_t FR_BITS = 254;

// r - 1 = 2^TWO_ADICITY · odd.
constexpr uint64_t TWO_ADICITY = 28;

// The roots of unity of every order n dividing r - 1:
// ω_n = ROOT_GENERATOR^((r - 1)/n), in decimal: a generator of Fr*, so ω_{kN}^k = ω_N for every k.
// 5, the smallest quadratic non-residue, whose 2-adic roots ffiasm's FFT and ffjavascript use.
constexpr const char *ROOT_GENERATOR = "5";

// The curve equations, in messages: G1 over Fq, and G2's twist over Fq2.
constexpr const char *G1_EQUATION = "y^2 = x^3 + 3";
constexpr const char *G2_EQUATION = "y^2 = x^3 + 3/(9+u)";

// Whether every point of the curve over Fq is in G1: then a point of G1 needs no subgroup check.
constexpr bool G1_COFACTOR_ONE = true;

// r, the scalar field modulus, little-endian bytes: 0x30644e72…43e1f593f0000001.
inline constexpr uint8_t FR_MODULUS_LE[32] = {0x01, 0x00, 0x00, 0xf0, 0x93, 0xf5, 0xe1, 0x43, 0x91, 0x70, 0xb9,
                                              0x79, 0x48, 0xe8, 0x33, 0x28, 0x5d, 0x58, 0x81, 0x81, 0xb6, 0x45,
                                              0x50, 0xb8, 0x29, 0xa0, 0x31, 0xe1, 0x72, 0x4e, 0x64, 0x30};

// r and q as little-endian 64-bit limbs, for the inline arithmetic of the hot loops.
inline constexpr uint64_t FR_RAW_MODULUS[4] = {0x43e1f593f0000001ULL, 0x2833e84879b97091ULL, 0xb85045b68181585dULL,
                                               0x30644e72e131a029ULL};
inline constexpr uint64_t FQ_RAW_MODULUS[4] = {0x3c208c16d87cfd47ULL, 0x97816a916871ca8dULL, 0xb85045b68181585dULL,
                                               0x30644e72e131a029ULL};

// The moduli in ffiasm's raw form, little-endian 64-bit limbs: a mock without __USE_ASSEMBLY__.
inline const uint64_t *frRawModulus() { return Fr_rawq; }
inline const uint64_t *fqRawModulus() { return Fq_rawq; }

// Montgomery products and squares of raw elements, by ffiasm's assembly.
inline void frRawMul(uint64_t *r, const uint64_t *a, const uint64_t *b) { Fr_rawMMul(r, a, b); }
inline void fqRawMul(uint64_t *r, const uint64_t *a, const uint64_t *b) { Fq_rawMMul(r, a, b); }
inline void fqRawSquare(uint64_t *r, const uint64_t *a) { Fq_rawMSquare(r, a); }

} // namespace Curve
} // namespace PilFflonk

#endif
