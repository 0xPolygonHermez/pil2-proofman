//! The DEEP polynomial at a query point: FRI's first layer and STIR's f₀ alike.

use alloc::vec;
use alloc::vec::Vec;

use proofman_fields::{cubic_mul_acc, CubicExtensionField, DotAcc, Field, Goldilocks};

/// One opened column that the FRI polynomial reads at a query point.
#[derive(Debug, Clone)]
pub struct FriEvalRef {
    /// 0 for constants, `stage` for a witness column, `n_stages + 1 + commit_id` for a custom one
    /// (only the circom generator meets those: this verifier's `vals` hold const, stages and Q).
    pub bucket: u16,
    pub offset: u16,
    pub dim: u8,
    /// vf2's exponent: the polynomial's first appearance in the evaluation map.
    pub col: u16,
}

impl FriEvalRef {
    pub const fn new(bucket: u16, offset: u16, dim: u8, col: u16) -> Self {
        Self { bucket, offset, dim, col }
    }
}

/// The columns opened at one opening point, in evaluation-map order.
#[derive(Debug, Clone)]
pub struct FriEvalGroup {
    pub opening: u16,
    pub refs: Vec<FriEvalRef>,
}

/// `1 / (x_q - xi * w^o)` for every query `q` and opening point `o`, one row per query. The
/// `xi * w^o` terms do not depend on the query, and the whole table shares one inversion
/// (Montgomery's trick). `None` if any denominator is zero.
pub(crate) fn deep_denominators_inv(
    queries: &[u64],
    opening_points: &[i64],
    xi: CubicExtensionField<Goldilocks>,
    n_bits: u64,
    n_bits_ext: u64,
) -> Option<Vec<Vec<CubicExtensionField<Goldilocks>>>> {
    let w_ext = Goldilocks::new(Goldilocks::W[n_bits_ext as usize]);
    let w_bits = Goldilocks::new(Goldilocks::W[n_bits as usize]);
    let xi_wi: Vec<CubicExtensionField<Goldilocks>> = opening_points
        .iter()
        // w has order 2^n_bits, so its exponents work mod 2^n_bits: a negative o needs no inversion.
        .map(|&o| xi * w_bits.exp_u64(o as u64 & ((1u64 << n_bits) - 1)))
        .collect();

    let n_open = opening_points.len();
    if n_open == 0 {
        return Some(vec![Vec::new(); queries.len()]);
    }
    let mut den = Vec::with_capacity(queries.len() * n_open);
    for &q in queries {
        let x = Goldilocks::new(Goldilocks::SHIFT) * w_ext.exp_u64(q);
        den.extend(xi_wi.iter().map(|&s| CubicExtensionField { value: [x, Goldilocks::ZERO, Goldilocks::ZERO] } - s));
    }

    // prefix[i] = den[0] * ... * den[i-1]
    let mut prefix = Vec::with_capacity(den.len());
    let mut acc = CubicExtensionField::<Goldilocks>::one();
    for &d in &den {
        prefix.push(acc);
        acc *= d;
    }
    if acc.is_zero() {
        return None;
    }
    let mut inv = acc.inverse();
    for i in (0..den.len()).rev() {
        let d = den[i];
        den[i] = inv * prefix[i];
        inv *= d;
    }
    Some(den.chunks(n_open).map(|c| c.to_vec()).collect())
}

/// The query-independent half of the DEEP polynomial at one query point (FRI's first-layer value and STIR's f_0
/// alike), built once per proof: terms weighted by vf2^col, scaled by `xdivxsub`, Horner on vf1 across openings.
pub(crate) struct DeepQueryConsts {
    vf1: CubicExtensionField<Goldilocks>,
    vf2_pow: Vec<CubicExtensionField<Goldilocks>>,
    /// Per group, `sum(eval * vf2^col)`: the evals are the same at every query.
    group_evals: Vec<CubicExtensionField<Goldilocks>>,
}

impl DeepQueryConsts {
    pub(crate) fn new(
        fri_ev_groups: &[FriEvalGroup],
        (vf1_idx, vf2_idx): (u64, u64),
        challenges: &[CubicExtensionField<Goldilocks>],
        evals: &[CubicExtensionField<Goldilocks>],
    ) -> Self {
        let vf1 = challenges[vf1_idx as usize];
        let vf2 = challenges[vf2_idx as usize];

        let n_cols = fri_ev_groups.iter().flat_map(|g| g.refs.iter()).map(|e| e.col as usize + 1).max().unwrap_or(0);
        let mut vf2_pow = Vec::with_capacity(n_cols);
        let mut p = CubicExtensionField::<Goldilocks>::one();
        for _ in 0..n_cols {
            vf2_pow.push(p);
            p *= vf2;
        }

        // ev_map is sorted by opening point, so the groups walk `evals` in order.
        let mut eval_idx = 0;
        let group_evals = fri_ev_groups
            .iter()
            .map(|group| {
                let mut acc = CubicExtensionField::<Goldilocks>::zero();
                for e in &group.refs {
                    acc += evals[eval_idx] * vf2_pow[e.col as usize];
                    eval_idx += 1;
                }
                acc
            })
            .collect();

        Self { vf1, vf2_pow, group_evals }
    }

    /// `sum((col - eval) * vf2^col)` split as `sum(col * vf2^col) - group_evals`, so a base-field
    /// column costs a base-by-extension product instead of a full extension one.
    pub(crate) fn eval(
        &self,
        fri_ev_groups: &[FriEvalGroup],
        vals: &[Vec<Goldilocks>],
        xdivxsub: &[CubicExtensionField<Goldilocks>],
    ) -> CubicExtensionField<Goldilocks> {
        let mut fri = CubicExtensionField::<Goldilocks>::zero();
        for (g, group) in fri_ev_groups.iter().enumerate() {
            // One reduction per coordinate per group, not per term.
            let mut acc = [DotAcc::default(); 3];
            for e in &group.refs {
                let leaf = &vals[e.bucket as usize];
                let off = e.offset as usize;
                let p = self.vf2_pow[e.col as usize].value;
                if e.dim == 1 {
                    for (acc, p) in acc.iter_mut().zip(p) {
                        acc.add(leaf[off], p);
                    }
                } else {
                    cubic_mul_acc(&mut acc, &[leaf[off], leaf[off + 1], leaf[off + 2]], &p);
                }
            }
            let acc = CubicExtensionField { value: [acc[0].finish(), acc[1].finish(), acc[2].finish()] };
            let scaled = (acc - self.group_evals[g]) * xdivxsub[group.opening as usize];
            fri = if g == 0 { scaled } else { fri * self.vf1 + scaled };
        }
        fri
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The DEEP polynomial at one query point, from scratch.
    fn deep_query_eval(
        groups: &[FriEvalGroup],
        challenges: &[CubicExtensionField<Goldilocks>],
        evals: &[CubicExtensionField<Goldilocks>],
        vals: &[Vec<Goldilocks>],
        xdivxsub: &[CubicExtensionField<Goldilocks>],
    ) -> CubicExtensionField<Goldilocks> {
        DeepQueryConsts::new(groups, (4, 5), challenges, evals).eval(groups, vals, xdivxsub)
    }

    fn gl(x: u64) -> CubicExtensionField<Goldilocks> {
        CubicExtensionField { value: [Goldilocks::new(x), Goldilocks::ZERO, Goldilocks::ZERO] }
    }

    fn r(bucket: u16, offset: u16, dim: u8, col: u16) -> FriEvalRef {
        FriEvalRef { bucket, offset, dim, col }
    }

    // challenges[4] = vf1, challenges[5] = vf2.
    fn challenges(vf1: u64, vf2: u64) -> Vec<CubicExtensionField<Goldilocks>> {
        vec![gl(0), gl(0), gl(0), gl(0), gl(vf1), gl(vf2)]
    }

    /// A single opened column contributes `(col - eval) * xDivXSubXi`.
    #[test]
    fn scales_a_single_opened_column_by_its_opening_weight() {
        let i = vec![FriEvalGroup { opening: 0, refs: vec![r(1, 2, 1, 0)] }];
        let vals = vec![vec![], vec![Goldilocks::ZERO, Goldilocks::ZERO, Goldilocks::new(7)]];

        let got = deep_query_eval(&i, &challenges(10, 2), &[gl(3)], &vals, &[gl(5)]);

        assert_eq!(got, gl((7 - 3) * 5));
    }

    /// Each column is weighted by vf2 to the power of its global index.
    #[test]
    fn weights_columns_by_vf2_to_their_index() {
        let i = vec![FriEvalGroup { opening: 0, refs: vec![r(1, 0, 1, 0), r(1, 1, 1, 1)] }];
        let vals = vec![vec![], vec![Goldilocks::new(7), Goldilocks::new(9)]];

        let got = deep_query_eval(&i, &challenges(10, 2), &[gl(3), gl(4)], &vals, &[gl(1)]);

        // (7-3)*2^0 + (9-4)*2^1
        assert_eq!(got, gl(14));
    }

    /// A column keeps its vf2 power at every opening.
    #[test]
    fn a_column_keeps_its_vf2_power_across_openings() {
        let i = vec![
            FriEvalGroup { opening: 0, refs: vec![r(1, 0, 1, 0), r(1, 1, 1, 1)] },
            FriEvalGroup { opening: 1, refs: vec![r(1, 1, 1, 1)] },
        ];
        let vals = vec![vec![], vec![Goldilocks::new(7), Goldilocks::new(9)]];

        let got = deep_query_eval(&i, &challenges(10, 2), &[gl(3), gl(4), gl(6)], &vals, &[gl(1), gl(1)]);

        // group0 = 4 + 5*2 = 14, group1 = (9-6)*2 = 6, fri = 14*10 + 6
        assert_eq!(got, gl(146));
    }

    /// Distinct opening points combine in a Horner chain on vf1.
    #[test]
    fn combines_opening_points_on_vf1() {
        let i = vec![
            FriEvalGroup { opening: 0, refs: vec![r(1, 0, 1, 0)] },
            FriEvalGroup { opening: 1, refs: vec![r(1, 1, 1, 1)] },
        ];
        let vals = vec![vec![], vec![Goldilocks::new(7), Goldilocks::new(9)]];

        let got = deep_query_eval(&i, &challenges(10, 2), &[gl(3), gl(4)], &vals, &[gl(1), gl(1)]);

        // group0 = 4, group1 = 5*2 (col 1), fri = 4*10 + 10
        assert_eq!(got, gl(50));
    }

    /// An extension-field column reads three consecutive slots of its leaf.
    #[test]
    fn reads_three_slots_for_an_extension_column() {
        let i = vec![FriEvalGroup { opening: 0, refs: vec![r(1, 0, 3, 0)] }];
        let vals = vec![vec![], vec![Goldilocks::new(1), Goldilocks::new(2), Goldilocks::new(3)]];
        let eval = CubicExtensionField { value: [Goldilocks::new(1), Goldilocks::new(1), Goldilocks::new(1)] };

        let got = deep_query_eval(&i, &challenges(10, 2), &[eval], &vals, &[gl(1)]);

        assert_eq!(got, CubicExtensionField { value: [Goldilocks::ZERO, Goldilocks::new(1), Goldilocks::new(2)] });
    }

    /// Empty opening points are skipped, so the index is recorded, not positional.
    #[test]
    fn uses_the_recorded_opening_index_not_the_group_position() {
        let i = vec![FriEvalGroup { opening: 2, refs: vec![r(1, 0, 1, 0)] }];
        let vals = vec![vec![], vec![Goldilocks::new(7)]];

        let got = deep_query_eval(&i, &challenges(10, 2), &[gl(3)], &vals, &[gl(0), gl(0), gl(5)]);

        assert_eq!(got, gl((7 - 3) * 5));
    }
}
