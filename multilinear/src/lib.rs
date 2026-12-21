//! Multilinear STARK for one AIR instance: zerocheck (with univariate skip) and
//! LogUp-GKR, reduced to one opening of a committed batched column `Φ`, proven
//! with the WHIR polynomial commitment scheme over Goldilocks and its cubic
//! extension, hashed with blake3.
//!
//! `README.md` is a tour of the code; `SPEC.md` pins the proof format and the
//! transcript other provers and verifiers must follow.

mod constraints;
mod encoding;
mod eq;
mod flat;
mod error;
mod evaluator;
mod hypercube;
mod ir;
mod logup_gkr;
mod merkle;
mod par;
mod pcs;
mod prover;
mod reduction;
mod sumcheck;
mod transcript;
mod verifier;
mod vk;
mod zerocheck;

pub use constraints::*;
pub use encoding::*;
pub use eq::*;
pub use flat::*;
pub use error::*;
pub use evaluator::*;
pub use hypercube::*;
pub use ir::*;
pub use logup_gkr::*;
pub use merkle::*;
pub use pcs::*;
pub use prover::*;
pub use reduction::REDUCTION_STREAM_ROUNDS;
pub use sumcheck::*;
pub use transcript::*;
pub use verifier::*;
pub use vk::*;
pub use zerocheck::*;
