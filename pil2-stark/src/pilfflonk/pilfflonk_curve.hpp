#ifndef PILFFLONK_CURVE_HPP
#define PILFFLONK_CURVE_HPP

// The pairing curve pilfflonk is built for (pilfflonk_curve_select.hpp), as its host side reads it:
// the curve's own file in curves/ and what follows from it. Nothing else in pilfflonk names a curve.
#include <cstddef>
#include <cstdint>

#include "pilfflonk_curve_select.hpp"

#include PILFFLONK_CURVE_HOST

namespace PilFflonk {
namespace Curve {

using Engine = Ns::Engine;

// Bytes of a scalar and of a base field coordinate across the C API and in the files: a canonical
// little-endian integer.
constexpr size_t FR_BYTES = RawFr::N64 * sizeof(uint64_t);
constexpr size_t FQ_BYTES = RawFq::N64 * sizeof(uint64_t);

static_assert(sizeof(FR_MODULUS_LE) == FR_BYTES, "r fills a scalar");
static_assert(sizeof(FR_RAW_MODULUS) == FR_BYTES && sizeof(FQ_RAW_MODULUS) == FQ_BYTES, "the moduli fill their limbs");

} // namespace Curve
} // namespace PilFflonk

#endif
