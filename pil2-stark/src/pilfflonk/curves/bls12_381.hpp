#ifndef PILFFLONK_CURVES_BLS12_381_HPP
#define PILFFLONK_CURVES_BLS12_381_HPP

// BLS12-381: everything of the curve pilfflonk's host side reads, through pilfflonk_curve.hpp, as
// curves/bn254.hpp has it for BN254. Its fields are ffiasm's (bls12_381/ffiasm), which need the
// assembly backend.
#include <cstdint>

#include "bls12381_engine.hpp"

#ifndef __USE_ASSEMBLY__
#error "pilfflonk over BLS12-381 needs ffiasm's assembly backend"
#endif

namespace PilFflonk {
namespace Curve {

// ffiasm's engine and fields of the curve.
namespace Ns = Bls12_381;
using RawFr = ::RawBls12381Fr;
using RawFq = ::RawBls12381Fq;

// The curve's name in messages.
constexpr const char *NAME = "BLS12-381";
// globalInfo.json's "field" of a pilfflonk key over this curve: snarkjs's name of the curve.
constexpr const char *FIELD_NAME = "bls12381";

// The bits of r.
constexpr uint64_t FR_BITS = 255;

// r - 1 = 2^TWO_ADICITY · odd.
constexpr uint64_t TWO_ADICITY = 32;

// The roots of unity of every order n dividing r - 1:
// ω_n = ROOT_GENERATOR^((r - 1)/n), in decimal: a generator of Fr*, so ω_{kN}^k = ω_N for every k.
// 7, sppark's (ntt/parameters/bls12_381.h): 5 is a cube mod r (5^((r-1)/3) = 1).
constexpr const char *ROOT_GENERATOR = "7";

// The curve equations, in messages: G1 over Fq, and G2's twist over Fq2.
constexpr const char *G1_EQUATION = "y^2 = x^3 + 4";
constexpr const char *G2_EQUATION = "y^2 = x^3 + 4(1+u)";

// G1 is the order-r subgroup of the curve, whose cofactor is not 1: a point needs the r-torsion check.
constexpr bool G1_COFACTOR_ONE = false;

// r, the scalar field modulus, little-endian bytes: 0x73eda753…ffffffff00000001.
inline constexpr uint8_t FR_MODULUS_LE[32] = {0x01, 0x00, 0x00, 0x00, 0xff, 0xff, 0xff, 0xff, 0xfe, 0x5b, 0xfe, 0xff, 0x02, 0xa4, 0xbd, 0x53, 0x05, 0xd8, 0xa1, 0x09, 0x08, 0xd8, 0x39, 0x33, 0x48, 0x7d, 0x9d, 0x29, 0x53, 0xa7, 0xed, 0x73};

// r and q as little-endian 64-bit limbs, for the inline arithmetic of the hot loops.
inline constexpr uint64_t FR_RAW_MODULUS[4] = {0xffffffff00000001ULL, 0x53bda402fffe5bfeULL, 0x3339d80809a1d805ULL, 0x73eda753299d7d48ULL};
inline constexpr uint64_t FQ_RAW_MODULUS[6] = {0xb9feffffffffaaabULL, 0x1eabfffeb153ffffULL, 0x6730d2a0f6b0f624ULL, 0x64774b84f38512bfULL, 0x4b1ba7b6434bacd7ULL, 0x1a0111ea397fe69aULL};

// The moduli in ffiasm's raw form, little-endian 64-bit limbs.
inline const uint64_t *frRawModulus() { return Bls12381Fr_rawq; }
inline const uint64_t *fqRawModulus() { return Bls12381Fq_rawq; }

// Montgomery products and squares of raw elements, by ffiasm's assembly.
inline void frRawMul(uint64_t *r, const uint64_t *a, const uint64_t *b) { Bls12381Fr_rawMMul(r, a, b); }
inline void fqRawMul(uint64_t *r, const uint64_t *a, const uint64_t *b) { Bls12381Fq_rawMMul(r, a, b); }
inline void fqRawSquare(uint64_t *r, const uint64_t *a) { Bls12381Fq_rawMSquare(r, a); }

} // namespace Curve
} // namespace PilFflonk

#endif
