//! What a generated univariate verifier bakes in: the STARK geometry and its low-degree test.

use alloc::vec::Vec;

use super::deep::FriEvalGroup;
use super::layout::{LowDegreeLayout, ProofLayout};
use super::stir::StirParams;

/// FRI's parameters.
#[derive(Clone, Debug)]
pub struct FriInfo {
    pub arity: u64,
    pub n_queries: u64,
    /// log₂ of each FRI domain, f₀'s first.
    pub steps: Vec<u64>,
    pub last_level_verification: u64,
    pub pow_bits: u64,
}

/// The low-degree test of the DEEP polynomial f₀.
#[derive(Clone, Debug)]
pub enum LdtInfo {
    Fri(FriInfo),
    Stir(StirParams),
}

impl LdtInfo {
    pub fn arity(&self) -> u64 {
        match self {
            LdtInfo::Fri(f) => f.arity,
            LdtInfo::Stir(s) => s.arity,
        }
    }

    pub fn last_level_verification(&self) -> u64 {
        match self {
            LdtInfo::Fri(f) => f.last_level_verification,
            LdtInfo::Stir(s) => s.last_level_verification,
        }
    }

    /// Queries into f₀, which open every stage tree at the same rows.
    pub fn n_queries(&self) -> u64 {
        match self {
            LdtInfo::Fri(f) => f.n_queries,
            LdtInfo::Stir(s) => s.num_queries.first().copied().unwrap_or(0),
        }
    }
}

/// A custom commit: its columns, and the publics its root is.
#[derive(Clone, Debug)]
pub struct CustomCommitInfo {
    pub n_cols: u64,
    pub public_values: [u32; 4],
}

/// The constants a generated verifier bakes in.
#[derive(Clone, Debug)]
pub struct VerifierInfo {
    pub n_stages: u32,
    pub n_constants: u64,
    pub n_evals: u64,
    pub n_bits: u64,
    pub n_bits_ext: u64,
    /// `challengesMap`'s stages, in order: the transcript draws them so.
    pub challenge_stages: Vec<u32>,
    /// Stage of each airgroup and air value; the proof carries them first, 3 words each.
    pub airgroup_values_stage: Vec<u32>,
    pub air_values_stage: Vec<u32>,
    pub custom_commits: Vec<CustomCommitInfo>,
    /// What a basic proof absorbs after its stage-2 challenges.
    pub circuit_type: Option<u64>,
    /// `challengesMap` positions of xi (the DEEP point) and of vf1, vf2 (the DEEP batching challenges).
    pub xi_idx: u64,
    pub vf1_idx: u64,
    pub vf2_idx: u64,
    pub n_challenges_total: u64,
    pub num_vals: Vec<u64>,
    pub opening_points: Vec<i64>,
    pub q_deg: u64,
    pub q_index: u64,
    pub fri_ev_groups: Vec<FriEvalGroup>,
    pub ldt: LdtInfo,
}

impl VerifierInfo {
    pub fn proof_layout(&self) -> ProofLayout {
        ProofLayout {
            n_stages: self.n_stages,
            n_constants: self.n_constants,
            n_evals: self.n_evals,
            n_bits_ext: self.n_bits_ext,
            num_vals: self.num_vals.clone(),
            n_values: (self.airgroup_values_stage.len() + self.air_values_stage.len()) as u64,
            custom_widths: self.custom_commits.iter().map(|c| c.n_cols).collect(),
            arity: self.ldt.arity(),
            last_level_verification: self.ldt.last_level_verification(),
            ldt: match &self.ldt {
                // A generated verifier's proof carries f_M's values (no finalPolCoefs).
                LdtInfo::Fri(f) => LowDegreeLayout::Fri {
                    steps: f.steps.clone(),
                    n_queries: f.n_queries,
                    final_pol_bits: f.steps.last().copied().unwrap_or(0),
                },
                LdtInfo::Stir(s) => LowDegreeLayout::Stir(s.clone()),
            },
        }
    }

    /// Challenges drawn at `stage`.
    pub(crate) fn n_challenges_at(&self, stage: u32) -> usize {
        self.challenge_stages.iter().filter(|&&s| s == stage).count()
    }
}

/// The flat proof's size in bytes, publics excluded.
pub fn expected_proof_size_bytes(info: &VerifierInfo) -> usize {
    info.proof_layout().flat_proof_words() * 8
}
