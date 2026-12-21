//! A multilinear proof and how its transcript is seeded.

use alloc::vec::Vec;

use proofman_fields::Goldilocks;
use serde::{Deserialize, Serialize};

use super::{BusProof, Ext, WhirOpeningProof};

/// A multilinear STARK proof for one AIR instance.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MlProof {
    /// Airgroup identifier.
    pub airgroup_id: u32,
    /// AIR identifier.
    pub air_id: u32,
    /// Number of bits in the hypercube (number of rows = 2^n_bits).
    pub n_bits: u32,
    /// Merkle roots of the witness stage commitments, in stage order.
    pub stage_roots: Vec<[Goldilocks; 4]>,
    /// Merkle root of the fixed-column commitment.
    pub const_root: [Goldilocks; 4],
    /// Merkle roots of the custom (fixed) commitments, in `AirIr::custom_commits` order.
    pub custom_roots: Vec<[Goldilocks; 4]>,
    /// Zerocheck round polynomials (evaluations at `0..=max_degree+1`).
    pub zerocheck_round_polys: Vec<Vec<Ext>>,
    /// The LogUp-GKR bus phase (present iff the AIR was compiled with a bus).
    pub bus: Option<BusProof>,
    /// Claimed weighted-sum openings, one per verifying-key claim.
    pub claims: Vec<Ext>,
    /// Opening-reduction round polynomials.
    pub reduction_round_polys: Vec<Vec<Ext>>,
    /// Every committed column's value at the reduction point `u`, in global column order.
    pub column_evals: Vec<Ext>,
    /// Proof-of-work nonce before the batching challenge `δ` (0 at 0 bits).
    pub batching_nonce: u64,
    /// Merkle root of the committed batched column `Φ = Σ_j δ^j f_j`.
    pub phi_root: [Goldilocks; 4],
    pub opening: WhirOpeningProof,
    pub publics: Vec<Goldilocks>,
    /// Air values (per-instance prover messages), in global order.
    pub air_values: Vec<Ext>,
    /// Proof values (proof-level prover messages, shared by every instance),
    /// in global order.
    pub proof_values: Vec<Ext>,
    /// Airgroup values (enter cross-instance global constraints), in global order.
    pub airgroup_values: Vec<Ext>,
}

/// How an instance transcript starts (`SPEC.md` §5).
#[derive(Debug, Clone, Copy)]
pub enum MlSeed {
    /// Inside a proof, as the univariate `genProof`: the global challenge, which
    /// already binds rootC, root1, the publics and the stage-1 air and proof values.
    Global(Ext),
    /// A proof on its own: those are absorbed instead.
    SelfContained,
}
