//! The multilinear verifier: zerocheck with univariate skip and LogUp-GKR, reduced to one WHIR opening.

mod constraints;
mod eq;
mod error;
mod kernels;
mod shape;
mod sumcheck;
mod transcript;
mod vk;

pub use constraints::*;
pub use eq::*;
pub use error::*;
pub use kernels::*;
pub use shape::*;
pub use sumcheck::*;
pub use transcript::*;
pub use vk::*;

use proofman_fields::{CubicExtensionField, Field, Goldilocks};

/// The challenge field: the cubic extension of Goldilocks.
pub type Ext = CubicExtensionField<Goldilocks>;

/// The extension's generator `u`: an extension column over base slots `(c0, c1, c2)` is `c0 + c1·u + c2·u²`.
#[inline]
pub fn ext_u() -> Ext {
    Ext::from_array(&[Goldilocks::ZERO, Goldilocks::ONE, Goldilocks::ZERO])
}
