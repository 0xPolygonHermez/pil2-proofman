//! WHIR: the fold and query schedules and the opening's messages.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use proofman_fields::{Field, Goldilocks};
use serde::{Deserialize, Serialize};

use super::{eq_eval, mle_eval, pow_eval, verifier_sumcheck_round, Ext, MlError, MlHashFamily, MlParams, MlTranscript};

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

/// The `j`-th point of the level-`level` folding domain: `shift^(2^level) · w^j`
/// where `w` generates the group of size `2^bits` (`bits` = current domain bits).
pub fn domain_point(n0_bits: usize, level: usize, j: u64) -> Goldilocks {
    let bits = n0_bits - level;
    let shift = Goldilocks::new(Goldilocks::SHIFT).exp_power_of_2(level);
    let w = Goldilocks::new(Goldilocks::W[bits]);
    shift * w.exp_u64(j)
}

/// Verify a Merkle opening of leaf `idx` in a tree of `num_leaves` leaves:
/// against `root` when `llv = 0`, else against the proof's `last_level`
/// (whose reduction to the root the caller checks once per tree). The path
/// and last-level shapes are checked here, so malformed input fails cleanly.
#[allow(clippy::too_many_arguments)]
pub fn verify_mt_leaf(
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
pub fn check_last_level(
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

/// Fold a single query's `2^k` fold-fiber values down to one value, mirroring
/// `k` global fold steps at levels `0..k` of a domain of `dom_bits` bits. `leaf`
/// is ordered `[value @ (base_pos + t·stride) for t in 0..2^k]`, `stride =
/// 2^(dom_bits − k)`. Returns `g^uni(domain_point(dom_bits, k, base_pos))`.
pub fn fold_leaf_query(leaf: &[Ext], dom_bits: usize, base_pos: u64, rs: &[Ext]) -> Ext {
    let k = rs.len();
    debug_assert_eq!(leaf.len(), 1usize << k);
    let stride = 1u64 << (dom_bits - k);
    let half = Goldilocks::ONE_HALF;
    let mut cur = leaf.to_vec();
    for (lvl, &r) in rs.iter().enumerate() {
        let h = cur.len() / 2;
        for t in 0..h {
            // (a, b) = (f(x), f(−x)) → (1 − r)·even(x²) + r·odd(x²).
            let x_inv = domain_point(dom_bits, lvl, base_pos + t as u64 * stride).inverse();
            let (a, b) = (cur[t], cur[t + h]);
            cur[t] = (Ext::ONE - r) * ((a + b) * half) + r * ((a - b) * (half * x_inv));
        }
        cur.truncate(h);
    }
    cur[0]
}

#[allow(clippy::too_many_arguments)]
/// Verify the WHIR opening of `Φ̃(point) = σ`; the sumcheck point on success.
pub fn whir_verify(
    params: &MlParams,
    transcript: &mut MlTranscript,
    n: usize,
    sigma: Ext,
    proof: &WhirOpeningProof,
    phi_root: &[Goldilocks; 4],
    stage_roots: &[[Goldilocks; 4]],
    stage_n_cols: &[usize],
    column_coeffs: &[Ext],
    point: &[Ext],
) -> Result<Vec<Ext>, MlError> {
    let n0_bits = params.n0_bits(n);
    let total_cols: usize = stage_n_cols.iter().sum();
    let ks = fold_schedule(params, n)?;
    let n_rounds = ks.len();
    let fold_vars: usize = ks.iter().sum();
    let schedule = block_query_counts(params, n_rounds)?;
    let (hash, llv) = (params.hash, params.last_level_verification);

    // Structural checks.
    if proof.blocks.len() != n_rounds {
        return Err(MlError::Malformed(format!("expected {n_rounds} blocks")));
    }
    if proof.tail_round_polys.len() != n - fold_vars {
        return Err(MlError::Malformed("wrong tail length".into()));
    }
    if proof.final_poly.len() != 1usize << (n - fold_vars) {
        return Err(MlError::Malformed("final polynomial has wrong length".into()));
    }
    if column_coeffs.len() != total_cols || stage_roots.len() != stage_n_cols.len() {
        return Err(MlError::Malformed("column coefficient count mismatch".into()));
    }
    if proof.stage_last_levels.len() != stage_roots.len() {
        return Err(MlError::Malformed("stage last-level count mismatch".into()));
    }

    // Stored last levels must reduce to their roots (once per tree).
    let row_leaves = 1u64 << n0_bits;
    let phi_leaves = 1u64 << (n0_bits - ks[0]);
    for (m, (root, ll)) in stage_roots.iter().zip(proof.stage_last_levels.iter()).enumerate() {
        if !check_last_level(hash, root, ll, row_leaves, llv) {
            return Err(MlError::MerklePath(format!("stage {m}: last level does not reduce to the root")));
        }
    }
    if !check_last_level(hash, phi_root, &proof.phi_last_level, phi_leaves, llv) {
        return Err(MlError::MerklePath("Φ: last level does not reduce to the root".into()));
    }

    // Accumulated weight `W = Σ coeff·kernel(rs[offset..])`, seeded with eq(u).
    enum Kind {
        Eq(Vec<Ext>),
        Pow(Ext),
    }
    struct Term {
        offset: usize,
        coeff: Ext,
        kind: Kind,
    }
    let mut weight: Vec<Term> = vec![Term { offset: 0, coeff: Ext::ONE, kind: Kind::Eq(point.to_vec()) }];

    let mut claim = sigma;
    let mut rs: Vec<Ext> = Vec::with_capacity(n);
    // f_{i-1}'s root and last level for i ≥ 2 (the previous block's), and its domain bits.
    let mut prev_fold: Option<([Goldilocks; 4], &[Goldilocks])> = None;
    let mut prev_dom_bits = n0_bits;

    // Variables folded so far: Σ_{j<i} k_j entering block i.
    let mut folded = 0usize;
    for i in 1..=n_rounds {
        let k = ks[i - 1];
        let group = 1usize << k;
        let block = &proof.blocks[i - 1];
        if block.round_polys.len() != k || block.folding_nonces.len() != k {
            return Err(MlError::Malformed(format!("block {i}: expected {k} round polys and nonces")));
        }

        // (1) k sumcheck rounds.
        let mut alphas = Vec::with_capacity(k);
        for (r, ev) in block.round_polys.iter().enumerate() {
            transcript.absorb_exts(ev);
            if !transcript.verify_grind(block.folding_nonces[r], params.grinding.folding(i - 1, r)) {
                return Err(MlError::FinalCheck(format!("block {i} round {r}: proof-of-work check failed")));
            }
            let a = transcript.challenge();
            claim = verifier_sumcheck_round(claim, &ev[..], a, rs.len())?;
            rs.push(a);
            alphas.push(a);
        }
        folded += k;
        let m_i = n - folded;

        // (2) commit / final.
        let mut z0: Option<Vec<Ext>> = None;
        if i < n_rounds {
            let root = block.fold_root.ok_or_else(|| MlError::Malformed(format!("block {i}: missing fold root")))?;
            transcript.absorb_root(&root);
            let leaves = 1u64 << (n0_bits - i - ks[i]);
            if !check_last_level(hash, &root, &block.fold_last_level, leaves, llv) {
                return Err(MlError::MerklePath(format!("block {i}: last level does not reduce to the root")));
            }
            if !transcript.verify_grind(block.ood_nonce, params.grinding.ood(i - 1)) {
                return Err(MlError::FinalCheck(format!("block {i}: OOD proof-of-work check failed")));
            }
            let z = transcript.challenges(m_i);
            let y0 = block.ood_answer.ok_or_else(|| MlError::Malformed(format!("block {i}: missing OOD answer")))?;
            transcript.absorb_ext(&y0);
            z0 = Some(z);
        } else {
            if block.fold_root.is_some()
                || block.ood_answer.is_some()
                || block.ood_nonce != 0
                || !block.fold_last_level.is_empty()
            {
                return Err(MlError::Malformed("last block must not commit / OOD".into()));
            }
            transcript.absorb_exts(&proof.final_poly);
        }

        // (3) Ground query positions, then γ — mirrors the prover's transcript order.
        let t = schedule[i - 1];
        let fiber_bits = prev_dom_bits - k;
        let q_bits = if i == 1 { prev_dom_bits } else { fiber_bits };
        let indices = transcript
            .verify_grind_queries(block.pow_nonce, params.grinding.queries(i - 1), t as u64, q_bits as u64)
            .ok_or_else(|| MlError::FinalCheck(format!("block {i}: proof-of-work check failed")))?;
        let gamma = transcript.challenge();
        if block.query_openings.len() != indices.len() {
            return Err(MlError::Malformed(format!("block {i}: query count mismatch")));
        }
        let fiber_mask = (1u64 << fiber_bits) - 1;

        // OOD term (γ^1).
        let mut gpow = gamma;
        if let (Some(z), Some(y0)) = (&z0, block.ood_answer) {
            claim += gpow * y0;
            weight.push(Term { offset: folded, coeff: gpow, kind: Kind::Eq(z.clone()) });
        }

        for (&x, opening) in indices.iter().zip(block.query_openings.iter()) {
            let p = x & fiber_mask;
            let fiber = match (opening, &prev_fold) {
                (WhirOracleOpening::First { rows, row_paths, phi_leaf, phi_path }, None) => {
                    if rows.len() != stage_roots.len() || row_paths.len() != stage_roots.len() {
                        return Err(MlError::Malformed(format!("block {i}: stage opening count mismatch")));
                    }
                    if phi_leaf.len() != group {
                        return Err(MlError::Malformed(format!("block {i}: Φ leaf length")));
                    }
                    let mut combo = Ext::ZERO;
                    let mut col_idx = 0;
                    for (m, ((row, path), &n_cols)) in
                        rows.iter().zip(row_paths.iter()).zip(stage_n_cols.iter()).enumerate()
                    {
                        if row.len() != n_cols {
                            return Err(MlError::Malformed(format!("block {i}: stage {m} row length")));
                        }
                        let ll = &proof.stage_last_levels[m];
                        if !verify_mt_leaf(hash, &stage_roots[m], ll, path, x, row, row_leaves, llv) {
                            return Err(MlError::MerklePath(format!("block {i}, stage {m}, pos {x}")));
                        }
                        for (c, v) in row.iter().enumerate() {
                            combo += column_coeffs[col_idx + c] * *v;
                        }
                        col_idx += n_cols;
                    }
                    let flat: Vec<Goldilocks> = phi_leaf.iter().flat_map(|v| v.value).collect();
                    if !verify_mt_leaf(hash, phi_root, &proof.phi_last_level, phi_path, p, &flat, phi_leaves, llv) {
                        return Err(MlError::MerklePath(format!("block {i}, Φ, pos {p}")));
                    }
                    if phi_leaf[(x >> fiber_bits) as usize] != combo {
                        return Err(MlError::FinalCheck(format!("block {i}: Φ disagrees with the stage rows at {x}")));
                    }
                    phi_leaf.clone()
                }
                (WhirOracleOpening::Fold { leaf, path }, Some((root, ll))) => {
                    if leaf.len() != group {
                        return Err(MlError::Malformed(format!("block {i}: fold leaf length")));
                    }
                    let flat: Vec<Goldilocks> = leaf.iter().flat_map(|v| v.value).collect();
                    if !verify_mt_leaf(hash, root, ll, path, p, &flat, 1u64 << fiber_bits, llv) {
                        return Err(MlError::MerklePath(format!("block {i}, fold oracle, pos {p}")));
                    }
                    leaf.clone()
                }
                _ => return Err(MlError::Malformed(format!("block {i}: wrong opening kind"))),
            };
            let y_j = fold_leaf_query(&fiber, prev_dom_bits, p, &alphas);
            gpow *= gamma;
            claim += gpow * y_j;
            let zj = Ext::from_base(domain_point(prev_dom_bits, k, p));
            weight.push(Term { offset: folded, coeff: gpow, kind: Kind::Pow(zj) });
        }

        prev_fold = block.fold_root.map(|r| (r, block.fold_last_level.as_slice()));
        if i < n_rounds {
            prev_dom_bits = n0_bits - i;
        }
    }

    // Tail sumcheck rounds.
    for ev in &proof.tail_round_polys {
        transcript.absorb_exts(ev);
        let a = transcript.challenge();
        claim = verifier_sumcheck_round(claim, &ev[..], a, rs.len())?;
        rs.push(a);
    }

    // Final identity: claim == Φ̃(rs) · W(rs).
    let phi_final = mle_eval(&proof.final_poly, &rs[fold_vars..]);
    let mut w_final = Ext::ZERO;
    for term in &weight {
        let suffix = &rs[term.offset..];
        let kv = match &term.kind {
            Kind::Eq(z) => eq_eval(z, suffix),
            Kind::Pow(z) => pow_eval(*z, suffix),
        };
        w_final += term.coeff * kv;
    }
    if claim != phi_final * w_final {
        return Err(MlError::FinalCheck("sumcheck claim != Φ̃(rs)·W(rs)".into()));
    }

    Ok(rs)
}
