//! The pairing curve pilfflonk is built for: the one the C++ library is compiled for
//! (pil2-stark/src/pilfflonk/pilfflonk_curve_select.hpp): BLS12-381, or BN254 with the `bn254`
//! feature (tests only: BN254 is not a product curve). Nothing else in this crate names a curve: it
//! reads the curve from here.
//!
//! Each curve is one file of this module, with the same items as `bls12_381.rs`. Its scalar and
//! coordinate sizes are the C API's, in proofman-starks-lib-c, which the C++ build matches.

#[cfg(feature = "bn254")]
mod bn254;
#[cfg(feature = "bn254")]
pub use bn254::*;

#[cfg(not(feature = "bn254"))]
mod bls12_381;
#[cfg(not(feature = "bn254"))]
pub use bls12_381::*;

/// Bytes of a scalar and of a coordinate, canonical and little-endian at the C API.
pub const FR_BYTES: usize = proofman_starks_lib_c::PILFFLONK_FR_BYTES;
pub const FQ_BYTES: usize = proofman_starks_lib_c::PILFFLONK_FQ_BYTES;

// Cargo unifies features: lib-c's `bn254` without this crate's would pair two curves.
const _: () = {
    let (a, b) = (ID.as_bytes(), proofman_starks_lib_c::PILFFLONK_CURVE.as_bytes());
    assert!(a.len() == b.len(), "proofman-pilfflonk and proofman-starks-lib-c are built for different curves");
    let mut i = 0;
    while i < a.len() {
        assert!(a[i] == b[i], "proofman-pilfflonk and proofman-starks-lib-c are built for different curves");
        i += 1;
    }
};
