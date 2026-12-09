//! The pilfflonk witness library (pilfflonk/docs/README.md#witness) of the Fibonacci fixture,
//! `../fibonacci.pil`: it computes the witness over the curve's `Fr`, in the rows `pil_helpers`
//! generates for the fixture's pilout over that field, and exports it with `pilfflonk_witness_library!`.
//!
//! `src/<curve>/pil_helpers` is generated, and versioned: a pilout over `Fr` needs a compiler that honours
//! `prime` (`PIL2C_EXEC`), so it cannot be regenerated on every build, as the STARK's test libraries
//! do in their `build.rs`. `tests/fibonacci_lib.rs` checks it is what pil-helpers writes. From the
//! repository root:
//!
//! ```text
//! PIL2C_EXEC=<pil2-compiler>/src/pil.js cargo run --bin proofman-setup -- compile-pil \
//!     -p pilfflonk/tests/fixtures/fibonacci/fibonacci.pil -I ./pil2-components/lib/std/pil \
//!     --field <bn128|bls12381> -o <out>/fibonacci.pilout
//! cargo run --bin proofman-cli pil-helpers --pilout <out>/fibonacci.pilout \
//!     --path pilfflonk/tests/fixtures/fibonacci/rs/src/<bn254|bls12_381> -o
//! ```
//!
//! The pilout's name, and so the name of `FibonacciPublics`, is the stem of its file.

mod fibonacci_lib;
#[allow(unused_imports)]
#[cfg_attr(feature = "bn254", path = "bn254/pil_helpers/mod.rs")]
#[cfg_attr(not(feature = "bn254"), path = "bls12_381/pil_helpers/mod.rs")]
mod pil_helpers;

pub use fibonacci_lib::*;
pub use pil_helpers::*;
