//! Prover side of the sparse opening reduction: `Σ_b Σ_g K_g(b)·Φ_g(b) = Σ_k γ^k·claim_k`, one
//! group `g` per kernel with `Φ_g = Σ γ^k·w_j` over that kernel's claims. The first rounds stream
//! from the trace; then the bound `(Φ_g, K_g)` are materialized as one row-major table.

use proofman_fields::Goldilocks;

use crate::eq::eq_evals;
use crate::hypercube::Ext;
use crate::transcript::MlTranscript;
use crate::zerocheck::KernelSpec;

/// Rounds streamed from the trace before the per-kernel tables are materialized (2^-4 of full size).
pub const REDUCTION_STREAM_ROUNDS: usize = 4;

pub(crate) struct SparseReduction<'a> {
    cols: &'a [&'a [Goldilocks]],
    /// `Rot` kernels are `k0` shifted; `Point` kernels are unit vectors.
    k0: &'a [Ext],
    /// Columns any claim reads.
    used: Vec<usize>,
    /// Per group: its kernel and `(column, γ^k)` terms.
    groups: Vec<(KernelSpec, Vec<(usize, Ext)>)>,
}

impl<'a> SparseReduction<'a> {
    /// `pairs` in [`claim_pairs`](crate::zerocheck::claim_pairs) (kernel-major) order, `coeffs[k]`
    /// weighting pair `k`.
    pub(crate) fn new(
        cols: &'a [&'a [Goldilocks]],
        k0: &'a [Ext],
        kernels: &[KernelSpec],
        pairs: &[(usize, usize)],
        coeffs: &[Ext],
    ) -> Self {
        let mut used: Vec<usize> = pairs.iter().map(|&(col, _)| col).collect();
        used.sort_unstable();
        used.dedup();
        let mut groups: Vec<(KernelSpec, Vec<(usize, Ext)>)> = Vec::new();
        for (&(col, k), &c) in pairs.iter().zip(coeffs) {
            match groups.last_mut() {
                Some((spec, terms)) if *spec == kernels[k] => terms.push((col, c)),
                _ => groups.push((kernels[k], vec![(col, c)])),
            }
        }
        debug_assert!(groups.iter().enumerate().all(|(i, a)| groups[..i].iter().all(|b| b.0 != a.0)));
        Self { cols, k0, used, groups }
    }

    /// Row width of the bound table: `[Φ_0..Φ_g | K_0..K_g]`.
    fn width(&self) -> usize {
        2 * self.groups.len()
    }

    /// Row `c` of the table left after binding `eq`'s variables; `wb` is per-column scratch.
    fn row(&self, eq: &[Ext], c: usize, wb: &mut [Ext], out: &mut [Ext]) {
        let (mask, base) = (self.k0.len() - 1, c * eq.len());
        if eq.len() == 1 {
            return self.row_unbound(c, out);
        }
        for &col in &self.used {
            let vals = &self.cols[col][base..base + eq.len()];
            wb[col] = eq.iter().zip(vals).fold(Ext::ZERO, |acc, (&e, &v)| acc + e * v);
        }
        let (phi, kk) = out.split_at_mut(self.groups.len());
        for ((p, k), (spec, terms)) in phi.iter_mut().zip(kk).zip(&self.groups) {
            *p = terms.iter().fold(Ext::ZERO, |acc, &(col, coeff)| acc + coeff * wb[col]);
            *k = match *spec {
                KernelSpec::Rot(s) => {
                    let start = (base as i64 - s as i64) as usize;
                    eq.iter().enumerate().fold(Ext::ZERO, |acc, (x, &e)| acc + e * self.k0[(start + x) & mask])
                }
                KernelSpec::Point(row) => match (row as usize).checked_sub(base) {
                    Some(x) if x < eq.len() => eq[x],
                    _ => Ext::ZERO,
                },
            };
        }
    }

    /// [`Self::row`] before any bind (`eq = [1]`): `Φ_g` straight from the base values.
    fn row_unbound(&self, c: usize, out: &mut [Ext]) {
        let mask = self.k0.len() - 1;
        let (phi, kk) = out.split_at_mut(self.groups.len());
        for ((p, k), (spec, terms)) in phi.iter_mut().zip(kk).zip(&self.groups) {
            *p = terms.iter().fold(Ext::ZERO, |acc, &(col, coeff)| acc + coeff * self.cols[col][c]);
            *k = match *spec {
                KernelSpec::Rot(s) => self.k0[(c as i64 - s as i64) as usize & mask],
                KernelSpec::Point(row) if row as usize == c => Ext::ONE,
                KernelSpec::Point(_) => Ext::ZERO,
            };
        }
    }

    /// Round evaluations `g(0), g(1), g(2)` streamed from the trace.
    fn stream_evals(&self, eq: &[Ext]) -> [Ext; 3] {
        let half = self.k0.len() / eq.len() / 2;
        sum3(crate::par::map_chunks_grain(half, 16, |start, end| {
            let mut wb = vec![Ext::ZERO; self.cols.len()];
            let (mut r0, mut r1) = (vec![Ext::ZERO; self.width()], vec![Ext::ZERO; self.width()]);
            let mut acc = [Ext::ZERO; 3];
            for c in start..end {
                self.row(eq, 2 * c, &mut wb, &mut r0);
                self.row(eq, 2 * c + 1, &mut wb, &mut r1);
                add_pair_evals(&mut acc, &r0, &r1);
            }
            acc
        }))
    }

    /// The bound table after binding `eq`'s variables, row-major.
    fn materialize(&self, eq: &[Ext]) -> Vec<Ext> {
        let w = self.width();
        let mut table = vec![Ext::ZERO; self.k0.len() / eq.len() * w];
        crate::par::for_each_chunk_aligned_mut(&mut table, w, |start, chunk| {
            let mut wb = vec![Ext::ZERO; self.cols.len()];
            for (i, row) in chunk.chunks_exact_mut(w).enumerate() {
                self.row(eq, start / w + i, &mut wb, row);
            }
        });
        table
    }

    /// Run the `n` degree-2 rounds (LSB first, `g(0)` omitted); returns the sent polys and `u`.
    pub(crate) fn prove(&self, transcript: &mut MlTranscript, stream_rounds: usize) -> (Vec<Vec<Ext>>, Vec<Ext>) {
        let n = self.k0.len().trailing_zeros() as usize;
        let w = self.width();
        let mut table: Option<Vec<Ext>> = None;
        let mut polys = Vec::with_capacity(n);
        let mut u = Vec::with_capacity(n);
        for r in 0..n {
            if r == stream_rounds {
                table = Some(self.materialize(&eq_evals(&u)));
            }
            let evals = match &table {
                None => self.stream_evals(&eq_evals(&u)),
                Some(t) => table_evals(t, w),
            };
            let sent = evals[1..].to_vec();
            transcript.absorb_exts(&sent);
            polys.push(sent);
            let ch = transcript.challenge();
            u.push(ch);
            if let Some(t) = &mut table {
                *t = fold_rows(t, w, ch);
            }
        }
        (polys, u)
    }
}

/// Add one row pair's `Σ_g K_g·Φ_g` at `X = 0, 1, 2` (the `X = 2` values by linearity).
fn add_pair_evals(acc: &mut [Ext; 3], r0: &[Ext], r1: &[Ext]) {
    let g = r0.len() / 2;
    for t in 0..g {
        let (p0, p1, k0, k1) = (r0[t], r1[t], r0[g + t], r1[g + t]);
        acc[0] += k0 * p0;
        acc[1] += k1 * p1;
        acc[2] += (k1.double() - k0) * (p1.double() - p0);
    }
}

fn sum3(partials: Vec<[Ext; 3]>) -> [Ext; 3] {
    partials.into_iter().fold([Ext::ZERO; 3], |a, p| [a[0] + p[0], a[1] + p[1], a[2] + p[2]])
}

fn table_evals(t: &[Ext], w: usize) -> [Ext; 3] {
    sum3(crate::par::map_chunks(t.len() / w / 2, |start, end| {
        let mut acc = [Ext::ZERO; 3];
        for pair in t[2 * start * w..2 * end * w].chunks_exact(2 * w) {
            add_pair_evals(&mut acc, &pair[..w], &pair[w..]);
        }
        acc
    }))
}

/// Bind the lowest variable of a row-major table of width `w`.
fn fold_rows(t: &[Ext], w: usize, r: Ext) -> Vec<Ext> {
    let mut out = vec![Ext::ZERO; t.len() / 2];
    crate::par::for_each_chunk_aligned_mut(&mut out, w, |start, chunk| {
        for (i, o) in chunk.iter_mut().enumerate() {
            let (c, k) = ((start + i) / w, (start + i) % w);
            let (a, b) = (t[2 * c * w + k], t[(2 * c + 1) * w + k]);
            *o = a + r * (b - a);
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eq::rotate_table;
    use crate::hypercube::mle_eval;
    use crate::pcs::MlHashFamily;
    use crate::sumcheck::verifier_sumcheck_round;
    use proofman_fields::PrimeField64;
    use rand::{rng, RngExt};

    fn base(r: &mut impl RngExt) -> Goldilocks {
        Goldilocks::new(r.random::<u64>() % Goldilocks::ORDER_U64)
    }

    fn ext(r: &mut impl RngExt) -> Ext {
        Ext::from_array(&[base(r), base(r), base(r)])
    }

    /// Every streaming depth sends the same proof, and it reduces the claims to the columns at `u`.
    #[test]
    fn sparse_reduction_matches_dense_reference() {
        let mut r = rng();
        let n = 6;
        let rows = 1usize << n;
        let cols: Vec<Vec<Goldilocks>> = (0..5).map(|_| (0..rows).map(|_| base(&mut r)).collect()).collect();
        let col_refs: Vec<&[Goldilocks]> = cols.iter().map(|c| c.as_slice()).collect();
        let k0: Vec<Ext> = (0..rows).map(|_| ext(&mut r)).collect();
        let kernels =
            [KernelSpec::Rot(0), KernelSpec::Rot(1), KernelSpec::Rot(-3), KernelSpec::Point(0), KernelSpec::Point(63)];
        let pairs = [(0, 0), (2, 0), (4, 0), (1, 1), (2, 1), (3, 2), (0, 3), (4, 3), (2, 4)];
        let coeffs: Vec<Ext> = (0..pairs.len()).map(|_| ext(&mut r)).collect();
        let table = |k: usize| -> Vec<Ext> {
            match kernels[k] {
                KernelSpec::Rot(s) => rotate_table(&k0, s as i64),
                KernelSpec::Point(row) => {
                    (0..rows).map(|b| if b as u64 == row { Ext::ONE } else { Ext::ZERO }).collect()
                }
            }
        };
        let claims: Vec<Ext> = pairs
            .iter()
            .map(|&(c, k)| table(k).iter().zip(&cols[c]).fold(Ext::ZERO, |acc, (&t, &v)| acc + t * v))
            .collect();

        let red = SparseReduction::new(&col_refs, &k0, &kernels, &pairs, &coeffs);
        let run = |stream| red.prove(&mut MlTranscript::new(MlHashFamily::Blake3), stream);
        let (polys, u) = run(0);
        for stream in 1..=n + 1 {
            assert_eq!(run(stream), (polys.clone(), u.clone()), "stream_rounds = {stream}");
        }

        let mut claim: Ext = coeffs.iter().zip(&claims).map(|(&c, &v)| c * v).sum();
        for (t, (evals, &ch)) in polys.iter().zip(&u).enumerate() {
            claim = verifier_sumcheck_round(claim, evals, ch, t).unwrap();
        }
        let expected: Ext = pairs
            .iter()
            .zip(&coeffs)
            .map(|(&(c, k), &w)| {
                let col: Vec<Ext> = cols[c].iter().map(|&v| Ext::from_base(v)).collect();
                w * mle_eval(&table(k), &u) * mle_eval(&col, &u)
            })
            .sum();
        assert_eq!(claim, expected);
    }
}
