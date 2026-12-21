//! The verifying key of a multilinear AIR, as univariate's: the shape is the starkinfo's, the constraints, claims,
//! corners, degree and bus are the setup's constraint DAG (`<AIR>.mlverifier.json`), and only the WHIR parameters
//! are the key's own (`params`).

use alloc::format;
use alloc::vec::Vec;

use constraint_dag::{ColRef, LowerTables};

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
        // The transcript draws stage-2 challenges only; any other would read 0.
        if let Some(k) = constraints.challenges().find(|&k| shape.challenge_stages.get(k) != Some(&2)) {
            return Err(MlError::Malformed(format!("constraint reads challenge {k}, not a stage-2 one")));
        }
        let claims = constraints.claims(&key_kernels(&shape, &constraints), &shape)?;
        let degree = constraints.degree();
        Ok(Self { shape, claims, degree, constraints })
    }

    /// The key of `shape` and its `mlverifier` value `v` (constraint DAG and root layout) resolved against `tables`;
    /// `ev_cols[k]` is the first global slot and slot count of `tables.ev_map[k]`, `None` for one the proof does not
    /// open.
    pub fn from_resolved(
        shape: MlShape,
        v: &serde_json::Value,
        tables: LowerTables,
        ev_cols: &[Option<(usize, u8)>],
    ) -> Result<Self, MlError> {
        let ev = tables.ev_map.clone();
        let col = |r: &ColRef| ev.iter().position(|e| e == r).and_then(|k| *ev_cols.get(k)?);
        Self::new(shape, MlConstraints::from_value(v, tables, col)?)
    }

    /// [`Self::from_resolved`] of the JSON a generated verifier embeds.
    pub fn from_embedded(
        shape: &str,
        constraints: &str,
        tables: LowerTables,
        ev_cols: &[Option<(usize, u8)>],
    ) -> Result<Self, MlError> {
        let bad = |e: serde_json::Error| MlError::Malformed(format!("embedded key: {e}"));
        let v = serde_json::from_str(constraints).map_err(bad)?;
        Self::from_resolved(serde_json::from_str(shape).map_err(bad)?, &v, tables, ev_cols)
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
