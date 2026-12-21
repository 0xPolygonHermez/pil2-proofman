//! The verifier's side of a sumcheck round and the interpolations it uses.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use proofman_fields::{Field, Goldilocks, PrimeField64};

use super::{Ext, MlError};

/// Verifier side of one generic sumcheck round
pub fn verifier_sumcheck_round(claim: Ext, round_evals: &[Ext], r: Ext, round: usize) -> Result<Ext, MlError> {
    if round_evals.is_empty() {
        return Err(MlError::Malformed(format!("round {round}: round polynomial too short")));
    }

    // The prover sends the round polynomial `gᵢ`` evaluated at `1, …, d`.
    // Compute the "missing" evaluation at `0` by the sumcheck relation
    //  gᵢ₋₁(rᵢ₋₁) = gᵢ(0) + gᵢ(1) ==> gᵢ(0) = gᵢ₋₁(rᵢ₋₁) − gᵢ(1)
    let g0 = claim - round_evals[0];

    // Compute the next claim `gᵢ(rᵢ)` by Lagrange interpolation at `r`.
    Ok(interpolate_at(&[g0].iter().chain(round_evals.iter()).copied().collect::<Vec<_>>(), r))
}

/// One Gruen round: `sent = [g(1), …, g(d)]` with `claim = (1 − r)·g(0) + r·g(1)`; returns `g(ch)`.
pub fn gruen_round(claim: Ext, sent: &[Ext], r: Ext, ch: Ext) -> Ext {
    let g0 = (claim - r * sent[0]) * (Ext::ONE - r).inverse();
    interpolate_at(&[g0].iter().chain(sent).copied().collect::<Vec<_>>(), ch)
}

/// Evaluate at `x` the univariate polynomial of degree `≤ d` given by its evaluations at
/// the integer nodes `0, 1, …, d` (Lagrange interpolation).
pub fn interpolate_at(evals: &[Ext], x: Ext) -> Ext {
    let d = evals.len() - 1;

    // prefix[i] = Π_{j<i} (x − j), suffix[i] = Π_{j>i} (x − j)
    let mut prefix = vec![Ext::ONE; d + 2];
    for j in 0..=d {
        prefix[j + 1] = prefix[j] * (x - Goldilocks::from_u64(j as u64));
    }
    let mut suffix = vec![Ext::ONE; d + 2];
    for j in (0..=d).rev() {
        suffix[j] = suffix[j + 1] * (x - Goldilocks::from_u64(j as u64));
    }

    // den_i = Π_{j≠i} (i − j) = (−1)^(d−i) · i! · (d−i)!
    let mut result = Ext::ZERO;
    for i in 0..=d {
        let mut den = Goldilocks::ONE;
        for j in 1..=i {
            den *= Goldilocks::from_u64(j as u64);
        }
        for j in 1..=(d - i) {
            den *= Goldilocks::from_u64(j as u64);
        }
        if (d - i) % 2 == 1 {
            den = -den;
        }
        result += evals[i] * prefix[i] * suffix[i + 1] * den.inverse();
    }
    result
}

/// Evaluate at `x` the polynomial of degree `< nodes.len()` interpolating the
/// points `(nodes[i], values[i])`, via direct Lagrange. Nodes must be distinct;
/// `x` may coincide with a node (returns that value, no division by zero).
/// `O(n²)`; used to resample the univariate-skip round polynomial from cheap
/// evaluation nodes onto the canonical `0..deg` grid.
pub fn lagrange_eval(nodes: &[Ext], values: &[Ext], x: Ext) -> Ext {
    let n = nodes.len();
    let mut acc = Ext::ZERO;
    for i in 0..n {
        let mut num = values[i];
        let mut den = Ext::ONE;
        for (j, &nj) in nodes.iter().enumerate() {
            if i == j {
                continue;
            }
            num *= x - nj;
            den *= nodes[i] - nj;
        }
        acc += num * den.inverse();
    }
    acc
}
