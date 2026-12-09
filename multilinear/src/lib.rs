//! Multilinear STARK for one AIR instance: zerocheck (with univariate skip) and
//! LogUp-GKR, reduced to one opening of the batched column `Φ`, proven
//! with the WHIR polynomial commitment scheme over Goldilocks and its cubic
//! extension, for the Poseidon1, Poseidon2 and blake3 families.
//!
//! `README.md` is a tour of the code; `SPEC.md` pins the proof format and the
//! transcript other provers and verifiers must follow.

mod encoding;
mod eq;
mod error;
mod evaluator;
mod hypercube;
mod ir;
mod logup_gkr;
mod merkle;
mod par;
mod pcs;
mod prover;
mod sumcheck;
mod transcript;
mod verifier;
mod zerocheck;

pub use encoding::*;
pub use eq::*;
pub use error::*;
pub use evaluator::*;
pub use hypercube::*;
pub use ir::*;
pub use logup_gkr::*;
pub use merkle::*;
pub use pcs::*;
pub use prover::*;
pub use sumcheck::*;
pub use transcript::*;
pub use verifier::*;
pub use zerocheck::*;
