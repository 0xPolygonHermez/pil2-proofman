//! Infrastructure shared by the PCS schemes: parameters, hash family,
//! Merkle helpers, and the RS codeword folding primitives.

use crate::encoding::domain_point;
use crate::hypercube::Ext;
use proofman_fields::{Field, Goldilocks};
pub use proofman_verifier::multilinear::{MlGrinding, MlHashFamily, MlParams};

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
