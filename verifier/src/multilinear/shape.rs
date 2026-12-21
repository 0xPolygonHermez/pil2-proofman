//! What the prover and the verifier both know of an AIR: hash family, PCS parameters and shape.

use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use serde::{Deserialize, Serialize};

use super::MlError;

/// Hash family for the transcript, Merkle trees and grinding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MlHashFamily {
    Blake3,
}

impl MlHashFamily {
    /// The `fields` hash-family id string (for `new_transcript`).
    pub fn id(&self) -> &'static str {
        match self {
            MlHashFamily::Blake3 => "blake3",
        }
    }

    /// Parse from `pctx.global_info.hash`.
    pub fn from_id(id: &str) -> Result<Self, MlError> {
        match id {
            "blake3" | "Blake3" => Ok(MlHashFamily::Blake3),
            other => Err(MlError::Unsupported(format!("hash family '{other}'"))),
        }
    }

    /// Merkle-tree arity: the node hash takes `arity` 4-cell digests (blake3: one block).
    pub fn arity(&self) -> u64 {
        match self {
            MlHashFamily::Blake3 => 2,
        }
    }
}

/// Proof-of-work bits per WHIR phase, as the setup's solver prescribes them.
/// Missing entries are 0 (no grinding).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MlGrinding {
    /// Before the column-batching challenge `δ`.
    pub batching: u32,
    /// `[block][round]`, before each WHIR sumcheck challenge.
    pub folding: Vec<Vec<u32>>,
    /// `[block]`, before each OOD point.
    pub ood: Vec<u32>,
    /// `[block]`, before each block's query positions.
    pub queries: Vec<u32>,
}

impl MlGrinding {
    pub fn folding(&self, block: usize, round: usize) -> u32 {
        self.folding.get(block).and_then(|b| b.get(round)).copied().unwrap_or(0)
    }
    pub fn ood(&self, block: usize) -> u32 {
        self.ood.get(block).copied().unwrap_or(0)
    }
    pub fn queries(&self, block: usize) -> u32 {
        self.queries.get(block).copied().unwrap_or(0)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MlParams {
    /// Log2 of the RS blowup factor (rate = 2^-log_blowup).
    pub log_blowup: usize,
    /// Number of query repetitions (uniform fallback; see `whir_query_schedule`).
    pub n_queries: usize,
    /// Per-block WHIR query counts (length = number of fold rounds). WHIR's
    /// rate improves every block, so later blocks need far fewer queries;
    /// this carries the soundness-driven schedule pinned by the setup.
    /// Empty ⇒ uniform `n_queries` per block.
    pub whir_query_schedule: Vec<usize>,
    /// Per-block WHIR folding factors, in bits — the multilinear analogue of
    /// the univariate stark_struct steps; blocks need not fold uniformly.
    /// Empty ⇒ uniform `DEFAULT_FOLDING_FACTOR` per block.
    pub whir_fold_schedule: Vec<usize>,
    /// Log2 of the length of the final in-clear polynomial (number of
    /// variables left unfolded); clamped so that at least one fold happens.
    pub log_final_poly_len: usize,
    /// Proof-of-work bits per phase.
    pub grinding: MlGrinding,
    /// Merkle levels each proof carries outright (`lastLevelVerification`); paths stop below them.
    pub last_level_verification: usize,
    /// Univariate-skip length `ℓ`: the zerocheck collapses its first `ℓ`
    /// rounds into one univariate round over a size-`2^ℓ` subgroup.
    /// `0` disables the skip. Must be `≤ n_bits`.
    pub univariate_skip_bits: usize,
    /// The security target (bits) the setup derived this parameter set for —
    /// informational (the schedule above is what enforces it).
    pub target_security_bits: usize,
    /// Out-of-domain samples per non-final WHIR block. The runtime protocol
    /// implements exactly 1; pinned here so the setup's security accounting
    /// and the prover cannot silently disagree.
    pub n_ood_samples: usize,
    /// Hash family for the transcript, Merkle trees and grinding.
    pub hash: MlHashFamily,
}

impl Default for MlParams {
    // Default parameters for testing-only
    fn default() -> Self {
        Self {
            log_blowup: 2,
            n_queries: 50,
            whir_query_schedule: vec![],
            whir_fold_schedule: vec![],
            log_final_poly_len: 4,
            grinding: MlGrinding::default(),
            last_level_verification: 0,
            univariate_skip_bits: 0,
            target_security_bits: 128,
            n_ood_samples: 1,
            hash: MlHashFamily::Blake3,
        }
    }
}

impl MlParams {
    /// Log2 of the level-0 evaluation domain for `n_vars`-variate columns.
    pub fn n0_bits(&self, n_vars: usize) -> usize {
        n_vars + self.log_blowup
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Boundary {
    /// Must vanish at every row (proven by the zerocheck).
    EveryRow,
    /// Must vanish at row 0 (reduces to corner evaluation claims).
    FirstRow,
    /// Must vanish at row 2^n − 1.
    LastRow,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MlCustomCommit {
    pub name: String,
    /// Stage-0 base columns of this commit.
    pub n_cols: u32,
    /// The publics carrying this commit's root, one per root word (as univariate).
    pub publics: [u32; 4],
}

/// What the prover and the verifier both know of an AIR: its identity, shape, values and PCS parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MlShape {
    pub airgroup_id: u32,
    pub air_id: u32,
    /// The air's `circuitType`, absorbed after the stage-2 challenges (`SPEC.md` §5).
    pub circuit_type: u64,
    /// log2 of the number of rows.
    pub n_bits: u32,
    /// Committed witness *base* columns per stage (index 0 = stage 1);
    /// an extension-valued column counts as 3.
    pub cols_per_stage: Vec<u32>,
    pub n_const_cols: u32,
    /// Custom (fixed) commitments, e.g. ROMs: committed separately from the
    /// const columns, with their own Merkle roots carried in the proof.
    pub custom_commits: Vec<MlCustomCommit>,
    pub n_publics: u32,
    /// Stage of each challenge, in global challenge order. Only stage 2 is
    /// derived; later stages belong to the univariate protocol.
    pub challenge_stages: Vec<u8>,
    /// Stage of each air value, in global order.
    pub airvalue_stages: Vec<u8>,
    /// Stage of each airgroup value, in global order.
    pub airgroupvalue_stages: Vec<u8>,
    /// Stage of each proof value, in global order.
    pub proofvalue_stages: Vec<u8>,
    /// Distinct row offsets referenced by any constraint or bus term (always
    /// contains 0).
    pub opening_offsets: Vec<i32>,
    pub params: MlParams,
}

impl MlShape {
    pub fn n_stages(&self) -> usize {
        self.cols_per_stage.len()
    }

    pub fn total_witness_cols(&self) -> usize {
        self.cols_per_stage.iter().map(|&c| c as usize).sum()
    }

    /// Total number of committed columns (witness + const + custom).
    pub fn total_cols(&self) -> usize {
        self.total_witness_cols()
            + self.n_const_cols as usize
            + self.custom_commits.iter().map(|c| c.n_cols as usize).sum::<usize>()
    }

    /// Index of `offset` in `opening_offsets`.
    pub fn offset_index(&self, offset: i32) -> Option<usize> {
        self.opening_offsets.iter().position(|&s| s == offset)
    }
}
