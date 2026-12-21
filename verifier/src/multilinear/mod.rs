//! The multilinear verifier: zerocheck with univariate skip and LogUp-GKR, reduced to one WHIR opening.

mod eq;
mod error;
mod kernels;
mod key;
mod sumcheck;
mod transcript;

pub use eq::*;
pub use error::*;
pub use kernels::*;
pub use key::*;
pub use sumcheck::*;
pub use transcript::*;

use proofman_fields::{CubicExtensionField, Goldilocks};

/// The challenge field: the cubic extension of Goldilocks.
pub type Ext = CubicExtensionField<Goldilocks>;
