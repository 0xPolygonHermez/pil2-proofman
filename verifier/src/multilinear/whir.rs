//! WHIR: the fold and query schedules and the opening's messages.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use proofman_fields::{Field, Goldilocks};
use serde::{Deserialize, Serialize};

use super::{
    check_grinds, eq_eval, mle_eval, pow_eval, verifier_sumcheck_round, Ext, MlError, MlHashFamily, MlParams,
    WhirChallenges,
};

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

/// Bits of the domain block `b` (from 0) queries: the `n0` rows, then each fold's codeword, halved once per block.
pub fn block_domain_bits(n0_bits: usize, b: usize) -> usize {
    n0_bits - b
}

/// Bits of block `b`'s fibers (its oracle's leaves): its domain over the `2^ks[b]` points a leaf packs.
pub fn block_fiber_bits(n0_bits: usize, ks: &[usize], b: usize) -> usize {
    block_domain_bits(n0_bits, b) - ks[b]
}

/// Bits of block `b`'s query indices: block 1 draws over all `n0` points (Φ is checked against the rows only at
/// the point drawn, so that entry must be uniform), the others over their fibers.
pub fn block_query_bits(n0_bits: usize, ks: &[usize], b: usize) -> usize {
    if b == 0 {
        n0_bits
    } else {
        block_fiber_bits(n0_bits, ks, b)
    }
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

/// Check the WHIR opening of `Φ̃(point) = σ` against its replayed challenges; the sumcheck point on success.
/// `stage_roots` and `stage_n_cols` are the committed matrices', in opening order.
#[allow(clippy::too_many_arguments)]
pub fn whir_check(
    params: &MlParams,
    n: usize,
    sigma: Ext,
    proof: &WhirOpeningProof,
    phi_root: &[Goldilocks; 4],
    stage_roots: &[[Goldilocks; 4]],
    stage_n_cols: &[usize],
    column_coeffs: &[Ext],
    point: &[Ext],
    ch: &WhirChallenges,
) -> Result<Vec<Ext>, MlError> {
    let (hash, llv) = (params.hash, params.last_level_verification);
    check_grinds(&ch.grinds, hash)?;
    let n0_bits = params.n0_bits(n);
    let ks = fold_schedule(params, n)?;
    let n_rounds = ks.len();
    let fold_vars: usize = ks.iter().sum();

    // Stored last levels must reduce to their roots (once per tree).
    let row_leaves = 1u64 << n0_bits;
    let phi_leaves = 1u64 << block_fiber_bits(n0_bits, &ks, 0);
    for (m, (root, ll)) in stage_roots.iter().zip(&proof.stage_last_levels).enumerate() {
        if !check_last_level(hash, root, ll, row_leaves, llv) {
            return Err(MlError::MerklePath(format!("stage {m}: last level does not reduce to the root")));
        }
    }
    if !check_last_level(hash, phi_root, &proof.phi_last_level, phi_leaves, llv) {
        return Err(MlError::MerklePath("Φ: last level does not reduce to the root".into()));
    }

    // Accumulated weight `W = Σ coeff·kernel(rs[offset..])`, seeded with eq(point).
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
    // f_{i-1}'s root and last level for i ≥ 2 (the previous block's).
    let mut prev_fold: Option<([Goldilocks; 4], &[Goldilocks])> = None;
    let mut folded = 0usize;
    for (b, ((&k, block), round)) in ks.iter().zip(&proof.blocks).zip(&ch.blocks).enumerate() {
        let i = b + 1;
        let dom_bits = block_domain_bits(n0_bits, b);
        for (ev, &a) in block.round_polys.iter().zip(&round.alphas) {
            claim = verifier_sumcheck_round(claim, &ev[..], a, rs.len())?;
            rs.push(a);
        }
        folded += k;

        if i < n_rounds {
            let (Some(root), Some(z), Some(y0)) = (block.fold_root, &round.ood_point, block.ood_answer) else {
                return Err(MlError::Malformed(format!("block {i}: missing fold root or OOD answer")));
            };
            if !check_last_level(hash, &root, &block.fold_last_level, 1u64 << block_fiber_bits(n0_bits, &ks, i), llv) {
                return Err(MlError::MerklePath(format!("block {i}: last level does not reduce to the root")));
            }
            // OOD term (γ^1).
            claim += round.gamma * y0;
            weight.push(Term { offset: folded, coeff: round.gamma, kind: Kind::Eq(z.clone()) });
        }

        let fiber_bits = block_fiber_bits(n0_bits, &ks, b);
        let fiber_mask = (1u64 << fiber_bits) - 1;
        let mut gpow = round.gamma;
        for (&x, opening) in round.queries.iter().zip(&block.query_openings) {
            let p = x & fiber_mask;
            let fiber = match (opening, &prev_fold) {
                (WhirOracleOpening::First { rows, row_paths, phi_leaf, phi_path }, None) => {
                    let mut combo = Ext::ZERO;
                    let mut col_idx = 0;
                    for (m, ((row, path), &n_cols)) in rows.iter().zip(row_paths).zip(stage_n_cols).enumerate() {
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
                    phi_leaf
                }
                (WhirOracleOpening::Fold { leaf, path }, Some((root, ll))) => {
                    let flat: Vec<Goldilocks> = leaf.iter().flat_map(|v| v.value).collect();
                    if !verify_mt_leaf(hash, root, ll, path, p, &flat, 1u64 << fiber_bits, llv) {
                        return Err(MlError::MerklePath(format!("block {i}, fold oracle, pos {p}")));
                    }
                    leaf
                }
                _ => return Err(MlError::Malformed(format!("block {i}: wrong opening kind"))),
            };
            let y_j = fold_leaf_query(fiber, dom_bits, p, &round.alphas);
            gpow *= round.gamma;
            claim += gpow * y_j;
            let zj = Ext::from_base(domain_point(dom_bits, k, p));
            weight.push(Term { offset: folded, coeff: gpow, kind: Kind::Pow(zj) });
        }

        prev_fold = block.fold_root.map(|r| (r, block.fold_last_level.as_slice()));
    }

    // Tail sumcheck rounds.
    for (ev, &a) in proof.tail_round_polys.iter().zip(&ch.tail) {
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
