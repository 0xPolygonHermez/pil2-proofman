//! Infrastructure shared by the PCS schemes: parameters, hash family,
//! Merkle helpers, and the RS codeword folding primitives.

use crate::encoding::domain_point;
use crate::error::MlError;
use crate::hypercube::Ext;
use proofman_fields::{Field, Goldilocks};

/// Hash family for the transcript, Merkle trees and grinding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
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

/// Verify a Merkle opening of leaf `idx` in a tree of `num_leaves` leaves:
/// against `root` when `llv = 0`, else against the proof's `last_level`
/// (whose reduction to the root the caller checks once per tree). The path
/// and last-level shapes are checked here, so malformed input fails cleanly.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_mt_leaf(
    hash: MlHashFamily,
    root: &[Goldilocks; 4],
    last_level: &[Goldilocks],
    path: &[Vec<Goldilocks>],
    idx: u64,
    leaf: &[Goldilocks],
    num_leaves: u64,
    llv: usize,
) -> bool {
    use proofman_fields::{verify_mt, Blake3_8};
    let arity = hash.arity();
    let n_levels = proofman_fields::merkle_path_levels(num_leaves, arity, llv as u64);
    let sib = (arity as usize - 1) * 4;
    if idx >= num_leaves || path.len() != n_levels || path.iter().any(|l| l.len() != sib) {
        return false;
    }
    if last_level.len() as u64 != proofman_fields::last_level_nodes(num_leaves, arity, llv as u64) * 4 {
        return false;
    }
    let path = &path.concat();
    let llv = if last_level.is_empty() { 0 } else { llv as u64 };
    match hash {
        MlHashFamily::Blake3 => {
            verify_mt::<Goldilocks, Blake3_8, Blake3_8>(root, last_level, path, idx, leaf, arity, llv)
        }
    }
}

/// Whether a tree's stored last level has the right size and reduces to `root`.
pub(crate) fn check_last_level(
    hash: MlHashFamily,
    root: &[Goldilocks; 4],
    last_level: &[Goldilocks],
    num_leaves: u64,
    llv: usize,
) -> bool {
    use proofman_fields::{last_level_nodes, partial_merkle_tree, Blake3_8};
    let arity = hash.arity();
    let n = last_level_nodes(num_leaves, arity, llv as u64);
    if n == 0 {
        return last_level.is_empty();
    }
    last_level.len() as u64 == n * 4
        && match hash {
            MlHashFamily::Blake3 => partial_merkle_tree::<Goldilocks, Blake3_8>(last_level, n, arity) == *root,
        }
}

/// Proof-of-work bits per WHIR phase, as the setup's solver prescribes them.
/// Missing entries are 0 (no grinding).
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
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

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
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
    /// Empty ⇒ uniform [`DEFAULT_FOLDING_FACTOR`](super::whir::DEFAULT_FOLDING_FACTOR) per block.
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

/// Fold an RS codeword one level: `out(x²) = (1-r)·(f(x)+f(-x))/2 + r·(f(x)-f(-x))/(2x)`,
/// the Basefold/FRI folding identity (fold = partial evaluation of the MLE).
pub fn fold_codeword(vals: &[Ext], n0_bits: usize, level: usize, r: Ext) -> Vec<Ext> {
    let n = vals.len();
    debug_assert_eq!(n, 1usize << (n0_bits - level));
    let half = n / 2;
    let bits = n0_bits - level;

    let two_inv = Goldilocks::ONE_HALF;
    let w_inv = Goldilocks::new(Goldilocks::W_INV[bits]);
    let shift_inv = Goldilocks::new(Goldilocks::SHIFT_INV).exp_power_of_2(level);
    let one_minus_r = Ext::ONE - r;

    let mut out = Vec::with_capacity(half);
    let mut x_inv = shift_inv;
    for j in 0..half {
        let a = vals[j];
        let b = vals[j + half];
        let sum = (a + b) * two_inv;
        let diff = (a - b) * (two_inv * x_inv);
        out.push(one_minus_r * sum + r * diff);
        x_inv *= w_inv;
    }
    out
}

/// Compute the batched MLE table `Σ_j coeff_j · f_j` over the raw columns.
/// Rows are independent, so the accumulation runs chunked in parallel.
pub fn combine_columns(columns: &[&[Goldilocks]], coeffs: &[Ext]) -> Vec<Ext> {
    let n = columns[0].len();
    let chunks = crate::par::map_chunks(n, |start, end| {
        let mut out = vec![Ext::ZERO; end - start];
        for (col, &c) in columns.iter().zip(coeffs.iter()) {
            for (o, &v) in out.iter_mut().zip(col[start..end].iter()) {
                *o += c * v;
            }
        }
        out
    });
    chunks.concat()
}

/// Fold a single `(f(x), f(-x))` pair at domain position `j` of `level`.
#[inline]
pub(crate) fn fold_pair(a: Ext, b: Ext, n0_bits: usize, level: usize, j: u64, r: Ext) -> Ext {
    let two_inv = Goldilocks::TWO.inverse();
    let x_inv = domain_point(n0_bits, level, j).inverse();
    (Ext::ONE - r) * ((a + b) * two_inv) + r * ((a - b) * (two_inv * x_inv))
}
