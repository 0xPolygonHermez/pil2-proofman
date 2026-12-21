//! WHIR: the fold and query schedules and the opening's messages.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use proofman_fields::Goldilocks;
use serde::{Deserialize, Serialize};

use super::{Ext, MlError, MlParams};

/// Variables folded per block when `whir_fold_schedule` is empty.
pub const DEFAULT_FOLDING_FACTOR: usize = 4;

/// Number of fold blocks `R`: fold `k` variables per block until at most
/// `log_final_poly_len` remain, with `1 ≤ R` and `R·k ≤ n`.
/// Public so setup and soundness tooling mirror the exact prover schedule.
pub fn num_fold_rounds(n: usize, k: usize, log_final_poly_len: usize) -> usize {
    assert!(k >= 1 && k <= n, "folding factor {k} out of range for {n} vars");
    let target = n.saturating_sub(log_final_poly_len);
    let mut r = target.div_ceil(k).max(1);
    while r * k > n {
        r -= 1;
    }
    r.max(1)
}

/// Per-block fold schedule (in bits) for an `n`-variate opening — the
/// multilinear analogue of the univariate stark_struct steps. The pinned
/// `whir_fold_schedule` when non-empty (validated against `n`), else uniform
/// [`DEFAULT_FOLDING_FACTOR`] blocks via [`num_fold_rounds`].
/// Public so setup and soundness tooling mirror the exact prover schedule.
pub fn fold_schedule(params: &MlParams, n: usize) -> Result<Vec<usize>, MlError> {
    if params.whir_fold_schedule.is_empty() {
        let k = DEFAULT_FOLDING_FACTOR.min(n.max(1));
        return Ok(vec![k; num_fold_rounds(n, k, params.log_final_poly_len)]);
    }
    let schedule = params.whir_fold_schedule.clone();
    let total: usize = schedule.iter().sum();
    if schedule.contains(&0) || total > n {
        return Err(MlError::Malformed(format!("invalid whir_fold_schedule {schedule:?} for {n} vars")));
    }
    Ok(schedule)
}

/// One query opening of the oracle `f_{i-1}` that block `i` reads.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum WhirOracleOpening {
    /// Block 1, query index `x` over the full domain: the stage rows at `x`, and
    /// the `Φ` fold fiber holding `x` (leaf `x mod 2^{D−k₁}`), whose entry at `x`
    /// must equal the δ-combination of those rows.
    First {
        rows: Vec<Vec<Goldilocks>>,
        row_paths: Vec<Vec<Vec<Goldilocks>>>,
        phi_leaf: Vec<Ext>,
        phi_path: Vec<Vec<Goldilocks>>,
    },
    /// Block `i ≥ 2` reads the re-encoded oracle `f_{i-1}`: one `2^k` ext fiber + path.
    Fold { leaf: Vec<Ext>, path: Vec<Vec<Goldilocks>> },
}

/// One fold block of the WHIR opening.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WhirBlock {
    /// `k` degree-2 sumcheck round polynomials as `[g(1), g(2)]` (Tweak 1).
    pub round_polys: Vec<[Ext; 2]>,
    /// Proof-of-work nonce before each round challenge (0 when that round grinds 0 bits).
    pub folding_nonces: Vec<u64>,
    /// Merkle root of the re-encoded oracle `f_i`; `None` on the last block.
    pub fold_root: Option<[Goldilocks; 4]>,
    /// `f_i`'s tree `llv` levels below the root; empty on the last block or when `llv = 0`.
    pub fold_last_level: Vec<Goldilocks>,
    /// Proof-of-work nonce before the OOD point (0 on the last block or at 0 bits).
    pub ood_nonce: u64,
    /// OOD answer `y_0 = ĝ_i(z_0)`; `None` on the last block (no commit).
    pub ood_answer: Option<Ext>,
    /// Proof-of-work nonce of this block's query positions (0 at 0 bits).
    pub pow_nonce: u64,
    /// `tᵢ` query openings against `f_{i-1}`.
    pub query_openings: Vec<WhirOracleOpening>,
}

/// Per-block query counts: the schedule pinned in `params`, or uniform
/// `n_queries` when no schedule is set.
pub fn block_query_counts(params: &MlParams, n_rounds: usize) -> Result<Vec<usize>, MlError> {
    if params.whir_query_schedule.is_empty() {
        Ok(vec![params.n_queries; n_rounds])
    } else if params.whir_query_schedule.len() != n_rounds {
        Err(MlError::Malformed(format!(
            "whir_query_schedule has {} entries, expected {n_rounds} fold rounds",
            params.whir_query_schedule.len()
        )))
    } else if params.whir_query_schedule.contains(&0) {
        // A zero-query block would silently skip its proximity test.
        Err(MlError::Malformed("whir_query_schedule contains a zero-query block".into()))
    } else {
        Ok(params.whir_query_schedule.clone())
    }
}

/// A WHIR opening proof.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WhirOpeningProof {
    /// Each stage tree's level `llv` below its root (empty when `llv = 0`), in matrix order.
    pub stage_last_levels: Vec<Vec<Goldilocks>>,
    /// The `Φ` tree's level `llv` below its root.
    pub phi_last_level: Vec<Goldilocks>,
    pub blocks: Vec<WhirBlock>,
    /// `n − R·k` tail sumcheck rounds on the in-clear final polynomial.
    pub tail_round_polys: Vec<[Ext; 2]>,
    /// The remaining polynomial after all folds, in clear (`2^{n − R·k}` values).
    pub final_poly: Vec<Ext>,
}
