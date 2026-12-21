//! The equality kernel `eq` and the rotation kernel `rot_s`.
//!
//! `eq(x, y) = Π_j (x_j·y_j + (1−x_j)(1−y_j))` is the Lagrange kernel of the
//! hypercube.
//!
//! The rotation kernel handles "arbitrary offset" accesses, the
//! shifted column `w^{(s)}(b) = w((b + s) mod 2^n)` satisfies
//!
//! `w̃^{(s)}(λ) = Σ_y w((y + s) mod 2^n) · eq(y, λ) = Σ_y w(y) · K_s(y)`,
//!
//! with `K_s(y) = eq((y − s) mod 2^n, λ)`,
//! so a shifted-column evaluation claim is a weighted-sum claim on the *base*
//! column with the `eq(·, λ)` table cyclically rotated.

use crate::hypercube::Ext;
pub use proofman_verifier::multilinear::{d_subgroup, eq_eval, lagrange_d, pow_eval, rot_kernel_eval, skip_kernel_eval};

/// Prover-side table of the plain univariate-skip kernel over `{0,1}^m`
/// (`m = ell + lambda_x.len()`): `K_0(b) = L_{b_P}(γ)·eq(b_X, λ_X)`, where the
/// low `ell` bits `b_P` index the subgroup `D` (Lagrange in `γ`) and the high
/// bits `b_X` the hypercube (eq in `λ_X`). Shifted reads use
/// [`rotate_table`]`(K_0, s)`. Option B (multilinear commitment) univariate skip;
/// see `docs/multilinear-univariate-skip.md`.
pub fn skip_kernel_table(ell: usize, gamma: Ext, lambda_x: &[Ext]) -> Vec<Ext> {
    let lag = lagrange_d(ell, gamma);
    let eqx = eq_evals(lambda_x);
    let mut t = Vec::with_capacity((1 << ell) * eqx.len());
    for &ex in &eqx {
        for &lp in &lag {
            t.push(lp * ex);
        }
    }
    t
}

/// Tensor expansion of the equality kernel: returns `t[i] = eq(bits(i), point)`
/// for all `i ∈ [0, 2^n)`.
pub fn eq_evals(point: &[Ext]) -> Vec<Ext> {
    let n = point.len();
    let mut t = vec![Ext::ZERO; 1 << n];
    t[0] = Ext::ONE;
    for (j, &r) in point.iter().enumerate() {
        let len = 1 << j;
        // Doubling step over disjoint halves (`hi = lo·r`, `lo -= hi`); the
        // large late stages run chunked in parallel.
        let (lo, rest) = t.split_at_mut(len);
        let hi = &mut rest[..len];
        crate::par::zip2_for_each_mut(lo, hi, |v, h| {
            *h = *v * r;
            *v -= *h;
        });
    }
    t
}

/// Tensor expansion of the **power (monomial) kernel** at a field point `z`:
/// `pow(z)[b] = Π_d (z^{2^d})^{b_d} = z^{index(b)}` for `b ∈ {0,1}^m`, where
/// `index(b) = Σ_d b_d·2^d` (variable `X_1` = least-significant bit).
///
/// This is the kernel for an in-domain query on a value-to-coefficient
/// codeword: `Σ_b g(b)·pow(z)[b] = Σ_i g[i]·z^i = ĝ^uni(z)`, the univariate
/// evaluation the fold produces (unlike [`eq_evals`], which gives the
/// *multilinear* evaluation used for out-of-domain points).
#[cfg(test)]
pub fn pow_evals(z: Ext, m: usize) -> Vec<Ext> {
    let mut t = vec![Ext::ZERO; 1 << m];
    t[0] = Ext::ONE;
    let mut zp = z; // z^{2^d}
    for d in 0..m {
        let len = 1 << d;
        let (lo, rest) = t.split_at_mut(len);
        let hi = &mut rest[..len];
        crate::par::zip2_for_each_mut(lo, hi, |v, h| *h = *v * zp);
        zp = zp * zp;
    }
    t
}

/// Cyclically rotate a kernel table by offset `s`.
pub fn rotate_table<T: Copy>(table: &[T], s: i64) -> Vec<T> {
    let n = table.len();
    debug_assert!(n.is_power_of_two());

    // out[y] = table[(y − s) mod len]
    let sh = s.rem_euclid(n as i64) as usize;
    (0..n).map(|y| table[(y + n - sh) & (n - 1)]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hypercube::{mle_eval, boolean_point};
    use proofman_fields::{Goldilocks, PrimeField64};
    use rand::{rng, RngExt};

    fn random_ext() -> Ext {
        let mut r = rng();
        Ext::from_array(&[
            Goldilocks::new(r.random::<u64>() % Goldilocks::ORDER_U64),
            Goldilocks::new(r.random::<u64>() % Goldilocks::ORDER_U64),
            Goldilocks::new(r.random::<u64>() % Goldilocks::ORDER_U64),
        ])
    }

    /// The power kernel must reproduce the univariate evaluation
    /// `Σ_i val[i]·z^i`, and its MLE closed form must match the tensor's MLE.
    /// This is the soundness anchor for in-domain query constraints.
    #[test]
    fn pow_kernel_is_univariate_eval() {
        for m in 1..=6usize {
            let val: Vec<Ext> = (0..(1 << m)).map(|_| random_ext()).collect();
            let z = random_ext();

            // Σ_b val[b]·pow(z)[b] == Σ_i val[i]·z^i (Horner).
            let table = pow_evals(z, m);
            let via_kernel: Ext = val.iter().zip(table.iter()).map(|(&v, &p)| v * p).sum();
            let mut horner = Ext::ZERO;
            for &c in val.iter().rev() {
                horner = horner * z + c;
            }
            assert_eq!(via_kernel, horner, "m={m}");

            // pow_eval closed form == MLE of the tensor.
            let rs: Vec<Ext> = (0..m).map(|_| random_ext()).collect();
            assert_eq!(pow_eval(z, &rs), mle_eval(&table, &rs), "m={m} mle");
        }
    }

    fn random_base_col(n: usize) -> Vec<Goldilocks> {
        let mut r = rng();
        (0..(1 << n)).map(|_| Goldilocks::new(r.random::<u64>() % Goldilocks::ORDER_U64)).collect()
    }

    #[test]
    fn eq_evals_matches_eq_eval() {
        let n = 4;
        let point: Vec<Ext> = (0..n).map(|_| random_ext()).collect();
        let table = eq_evals(&point);
        for (idx, &t) in table.iter().enumerate() {
            let b = boolean_point(idx as u64, n);
            assert_eq!(t, eq_eval(&b, &point));
        }
    }

    #[test]
    fn rotated_eq_table_evaluates_shifted_column() {
        // Σ_y w(y)·rot_s_table[y] must equal w̃^{(s)}(λ) = MLE of the shifted column.
        let n = 4;
        let len = 1usize << n;
        let col = random_base_col(n);
        let lambda: Vec<Ext> = (0..n).map(|_| random_ext()).collect();

        for s in [1i64, 2, 3, -1, 5, 0] {
            let kernel = rotate_table(&eq_evals(&lambda), s);
            let claimed: Ext = col.iter().zip(kernel.iter()).map(|(&w, &k)| k * w).sum();

            let shifted: Vec<Goldilocks> =
                (0..len).map(|i| col[(i as i64 + s).rem_euclid(len as i64) as usize]).collect();
            assert_eq!(claimed, mle_eval(&Ext::from_base_batch(&shifted), &lambda), "offset {s}");
        }
    }

    #[test]
    fn rot_kernel_eval_matches_table_mle() {
        // The O(n) carry DP must agree with brute-force MLE of the rotated table.
        let n = 4;
        let lambda: Vec<Ext> = (0..n).map(|_| random_ext()).collect();
        let z: Vec<Ext> = (0..n).map(|_| random_ext()).collect();

        for s in [0i64, 1, 2, 7, -3, 15] {
            let table = rotate_table(&eq_evals(&lambda), s);
            assert_eq!(rot_kernel_eval(s, &lambda, &z), mle_eval(&table, &z), "offset {s}");
        }
    }

    #[test]
    fn rot_kernel_zero_offset_is_eq() {
        let n = 5;
        let lambda: Vec<Ext> = (0..n).map(|_| random_ext()).collect();
        let z: Vec<Ext> = (0..n).map(|_| random_ext()).collect();
        assert_eq!(rot_kernel_eval(0, &lambda, &z), eq_eval(&lambda, &z));
    }

    // --- Univariate-skip (hyperprism D × H^n) kernels ---

    // --- Option-B (multilinear-commitment) univariate-skip kernel ---

    /// `skip_kernel_eval` must equal the MLE of the rotated `skip_kernel_table`
    /// (the ground-truth definition), across skip lengths, suffix sizes, and
    /// offsets — including offsets that carry out of the P-block into the X-block.
    #[test]
    fn skip_kernel_eval_matches_table_mle() {
        for ell in 0..=3usize {
            for nx in 0..=3usize {
                let m = ell + nx;
                let gamma = random_ext();
                let lambda_x: Vec<Ext> = (0..nx).map(|_| random_ext()).collect();
                let z: Vec<Ext> = (0..m).map(|_| random_ext()).collect();
                let k0 = skip_kernel_table(ell, gamma, &lambda_x);
                assert_eq!(k0.len(), 1 << m);
                for s in [0i64, 1, 2, 3, 5, -1, (1 << m) + 1] {
                    let ks = rotate_table(&k0, s);
                    let brute = mle_eval(&ks, &z);
                    assert_eq!(skip_kernel_eval(ell, s, gamma, &lambda_x, &z), brute, "ell={ell} nx={nx} s={s}");
                }
            }
        }
    }

    /// `ell = 0` reduces to the pure-hypercube rotation kernel (current behaviour).
    #[test]
    fn skip_kernel_eval_ell0_is_hypercube_rot() {
        let nx = 4;
        let gamma = random_ext();
        let lambda_x: Vec<Ext> = (0..nx).map(|_| random_ext()).collect();
        let z: Vec<Ext> = (0..nx).map(|_| random_ext()).collect();
        for s in [0i64, 1, 3] {
            assert_eq!(skip_kernel_eval(0, s, gamma, &lambda_x, &z), rot_kernel_eval(s, &lambda_x, &z));
        }
    }
}
