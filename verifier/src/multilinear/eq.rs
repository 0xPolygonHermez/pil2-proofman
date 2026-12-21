//! The equality kernel `eq`, the rotation kernel `rot_s` and the univariate-skip kernel, evaluated at a point.

use alloc::vec;
use alloc::vec::Vec;

use proofman_fields::{Field, Goldilocks};

use super::Ext;

/// The Boolean point of the hypercube corresponding to row index `row`.
pub fn boolean_point(row: u64, n: usize) -> Vec<Ext> {
    (0..n).map(|j| if (row >> j) & 1 == 1 { Ext::ONE } else { Ext::ZERO }).collect()
}

/// Elements of the multiplicative subgroup `D ⊂ F*` of order `2^ell`, as base
/// field: `D = { ω^0, …, ω^{2^ell − 1} }` with `ω = W[ell]` a primitive
/// `2^ell`-th root of unity. Used by the univariate-skip (hyperprism `D × H^n`)
/// zerocheck; see `docs/multilinear-univariate-skip.md`.
pub fn d_subgroup(ell: usize) -> Vec<Goldilocks> {
    let omega = Goldilocks::new(Goldilocks::W[ell]);
    let mut d = Vec::with_capacity(1 << ell);
    let mut cur = Goldilocks::ONE;
    for _ in 0..(1usize << ell) {
        d.push(cur);
        cur *= omega;
    }
    d
}

#[inline]
fn pow_2exp(mut z: Ext, ell: usize) -> Ext {
    for _ in 0..ell {
        z = z * z;
    }
    z
}

/// Lagrange basis of `D` evaluated at `z`: returns `[L_d(z)]_{d∈D}` with
/// `L_d(z) = d·(z^N − 1) / (N·(z − d))`, `N = 2^ell`. If `z ∈ D` (i.e.
/// `z^N = 1`), returns the corresponding unit vector. `Σ_d f(d)·L_d(z)` is the
/// unique degree-`<N` interpolant of `f: D → F` evaluated at `z`.
pub fn lagrange_d(ell: usize, z: Ext) -> Vec<Ext> {
    let n = 1usize << ell;
    let d = d_subgroup(ell);
    let num = pow_2exp(z, ell) - Ext::ONE; // z^N − 1
    if num.is_zero() {
        // z is a 2^ell-th root of unity — which for Goldilocks all lie in D — so
        // the interpolation is the unit vector at that point.
        let mut e = vec![Ext::ZERO; n];
        let pos = d.iter().position(|&di| z == Ext::from_base(di)).expect("root of unity must be in D");
        e[pos] = Ext::ONE;
        return e;
    }
    let n_inv = Goldilocks::new(n as u64).inverse();
    let factor = num * n_inv; // (z^N − 1)/N
    d.iter().map(|&di| factor * (z - di).inverse() * di).collect()
}

/// MLE of the shifted skip kernel `b ↦ K_0((b − s) mod 2^m)` at `z`
/// (`z.len() = ell + lambda_x.len()`). Decomposes the shift into the P-block
/// (Lagrange in `γ`, hypercube `eq` over `z_P`) and the carry into the X-block
/// (the hypercube rotation kernel over `z_X`) — the multilinear-P-basis analog
/// of SWIRL 2.5.1. `s = 0` gives the plain kernel `K_0`; `ell = 0` degenerates
/// to the pure-hypercube [`rot_kernel_eval`].
pub fn skip_kernel_eval(ell: usize, s: i64, gamma: Ext, lambda_x: &[Ext], z: &[Ext]) -> Ext {
    debug_assert_eq!(z.len(), ell + lambda_x.len());
    let np = 1usize << ell;
    let m = ell + lambda_x.len();
    let lag = lagrange_d(ell, gamma);
    let eq_zp = eq_table(&z[..ell]);
    let z_x = &z[ell..];

    let s_mod = s.rem_euclid(1i64 << m) as usize;
    let s_p = s_mod & (np - 1);
    let s_x = (s_mod >> ell) as i64;
    // The X-block shift is `s_x` (no P-carry) or `s_x + 1` (P-block overflows).
    let rot0 = rot_kernel_eval(s_x, lambda_x, z_x);
    let rot1 = rot_kernel_eval(s_x + 1, lambda_x, z_x);

    let mut acc = Ext::ZERO;
    for (p, &lp) in lag.iter().enumerate() {
        let full = p + s_p;
        let low_new = full & (np - 1);
        let rot = if full >> ell == 0 { rot0 } else { rot1 };
        acc += lp * eq_zp[low_new] * rot;
    }
    acc
}

/// Evaluates the equality kernel on points `a` and `b`: `eq(a,b)`.
pub fn eq_eval(a: &[Ext], b: &[Ext]) -> Ext {
    debug_assert_eq!(a.len(), b.len());

    // eq(a, b) = Π_j (a_j·b_j + (1−a_j)(1−b_j))
    let one = Ext::ONE;
    let mut acc = one;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc *= x * y + (one - x) * (one - y);
    }
    acc
}

/// Multilinear evaluation of `pow_evals(z, rs.len())` at `rs`:
/// `Π_d ((1 − rs_d) + rs_d·z^{2^d})`.
pub fn pow_eval(z: Ext, rs: &[Ext]) -> Ext {
    let mut acc = Ext::ONE;
    let mut zp = z;
    for &r in rs {
        acc *= (Ext::ONE - r) + r * zp;
        zp = zp * zp;
    }
    acc
}

/// Evaluate the MLE of the rotation kernel `y ↦ eq((y − s) mod 2^n, lambda)`
/// at an arbitrary point `z`.
///
/// Works for arbitrary offsets, positive or negative; `s = 0` degenerates to
/// `eq(y, lambda)`.
pub fn rot_kernel_eval(s: i64, lambda: &[Ext], z: &[Ext]) -> Ext {
    // Writing x = y − s, the output eq((y − s) mod 2^n, lambda) equals
    //      Σ_x eq(x, lambda) · eq((x + s) mod 2^n, z).
    // The sum factorizes bit-by-bit through the carry chain of x + s: process the
    // bits LSB→MSB keeping one accumulator per carry state (y_j = x_j ⊕ s_j ⊕ c,
    // c' = maj(x_j, s_j, c)); the wrap-around (mod 2^n) discards the final carry,
    // so both end states are summed.

    let n = lambda.len();
    debug_assert_eq!(z.len(), n);
    let s_mod = (s.rem_euclid(1i64 << n)) as u64;
    let one = Ext::ONE;

    // acc[c] = partial sum over the low bits, for carry `c` into the next bit.
    let mut acc = [one, Ext::ZERO];
    for j in 0..n {
        let sj = (s_mod >> j) & 1;
        let mut next = [Ext::ZERO, Ext::ZERO];
        for (c, &a) in acc.iter().enumerate() {
            if a.is_zero() {
                continue;
            }
            for xj in 0..2u64 {
                let yj = xj ^ sj ^ (c as u64);
                let carry_out = ((xj & sj) | ((c as u64) & (xj ^ sj))) as usize;
                let wx = if xj == 1 { lambda[j] } else { one - lambda[j] };
                let wy = if yj == 1 { z[j] } else { one - z[j] };
                next[carry_out] += a * wx * wy;
            }
        }
        acc = next;
    }
    acc[0] + acc[1]
}

/// `t[i] = eq(bits(i), point)`, sequential (the prover's `eq_evals` is the parallel one).
pub(crate) fn eq_table(point: &[Ext]) -> Vec<Ext> {
    let mut t = vec![Ext::ZERO; 1 << point.len()];
    t[0] = Ext::ONE;
    for (j, &r) in point.iter().enumerate() {
        let (lo, hi) = t.split_at_mut(1 << j);
        for (v, h) in lo.iter_mut().zip(hi.iter_mut()) {
            *h = *v * r;
            *v -= *h;
        }
    }
    t
}

/// Evaluate the first variable of a multilinear given in evaluations
/// form at `r`, halving it in place.
///
/// The evaluation-side counterpart of `fold_coeffs`.
pub fn fold_mle(evals: &mut Vec<Ext>, r: Ext) {
    debug_assert!(evals.len().is_power_of_two() && evals.len() >= 2);
    let half = evals.len() / 2;
    for i in 0..half {
        let e0 = evals[2 * i];
        let e1 = evals[2 * i + 1];
        evals[i] = e0 + (e1 - e0) * r; // (1 - r) * e0 + r * e1
    }
    evals.truncate(half);
}

/// Evaluate a multilinear given in evaluations form at `point`.
pub fn mle_eval(evals: &[Ext], point: &[Ext]) -> Ext {
    assert_eq!(evals.len(), 1usize << point.len());
    let mut t = evals.to_vec();
    for &r in point {
        fold_mle(&mut t, r);
    }
    t[0]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lagrange_d_is_delta_on_subgroup() {
        for ell in 0..=3 {
            let d = d_subgroup(ell);
            assert_eq!(d.len(), 1 << ell);
            // Each element has order dividing 2^ell (so d^{2^ell} = 1).
            for &di in &d {
                assert_eq!(pow_2exp(Ext::from_base(di), ell), Ext::ONE);
            }
            // L_{d_i}(d_j) = δ_{ij}.
            for (i, &di) in d.iter().enumerate() {
                let l = lagrange_d(ell, Ext::from_base(di));
                for (j, &v) in l.iter().enumerate() {
                    assert_eq!(v, if i == j { Ext::ONE } else { Ext::ZERO }, "ell={ell} i={i} j={j}");
                }
            }
        }
    }
}
