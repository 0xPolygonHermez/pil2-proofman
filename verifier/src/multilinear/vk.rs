//! The verifying key of a multilinear AIR, as univariate's: the shape is the starkinfo's, the constraints, claims,
//! corners, degree and bus are the setup's constraint DAG (`<AIR>.mlverifier.json`), and only the WHIR parameters
//! are the key's own (`params`).

use alloc::vec::Vec;

use super::{kernels, Boundary, KernelSpec, MlBusKey, MlConstraints, MlError, MlShape};

#[derive(Debug, Clone, PartialEq)]
pub struct MlVerifierKey {
    pub shape: MlShape,
    /// The opened `(column, kernel)` pairs, in the proof's claim order (the multilinear evMap).
    pub claims: Vec<(usize, usize)>,
    /// Degree bound of the zerocheck round polynomials.
    pub degree: usize,
    pub constraints: MlConstraints,
}

impl core::ops::Deref for MlVerifierKey {
    type Target = MlShape;
    fn deref(&self) -> &MlShape {
        &self.shape
    }
}

impl core::ops::DerefMut for MlVerifierKey {
    fn deref_mut(&mut self) -> &mut MlShape {
        &mut self.shape
    }
}

impl MlVerifierKey {
    /// The key of the AIR `constraints` constrains, its columns laid out as `shape`.
    pub fn new(shape: MlShape, constraints: MlConstraints) -> Result<Self, MlError> {
        let claims = constraints.claims(&key_kernels(&shape, &constraints), &shape)?;
        let degree = constraints.degree();
        Ok(Self { shape, claims, degree, constraints })
    }

    /// The opening kernels, in claim-kernel order: the rotations, then a corner per boundary in use.
    pub fn kernels(&self) -> Vec<KernelSpec> {
        key_kernels(&self.shape, &self.constraints)
    }

    /// The LogUp-GKR bus, if the AIR has one.
    pub fn bus(&self) -> Option<MlBusKey> {
        self.constraints.layout().bus
    }
}

fn key_kernels(shape: &MlShape, c: &MlConstraints) -> Vec<KernelSpec> {
    kernels(shape, c.has_boundary(Boundary::FirstRow), c.has_boundary(Boundary::LastRow))
}
