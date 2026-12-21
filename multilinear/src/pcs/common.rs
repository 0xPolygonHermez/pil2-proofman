//! Infrastructure shared by the PCS schemes: parameters, hash family,
//! Merkle helpers, and the RS codeword folding primitives.

use crate::hypercube::Ext;
use proofman_fields::{Field, Goldilocks};
pub use proofman_verifier::multilinear::{MlGrinding, MlHashFamily, MlParams};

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
