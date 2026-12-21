//! Exact security check of a multilinear key: WHIR's phases, as `pcs::whir` models them, and the PIOP around
//! it, re-derived from the schedule the verifier runs (`MlParams`) and rounded against the prover.
//!
//! Every proof-of-work nonce is absorbed before the challenge it protects (`multilinear::replay`), so each
//! phase's grinding is credited to the whole phase.

use proofman_verifier::multilinear::{block_query_counts, fold_schedule, MlParams};

use super::exact::{goldilocks_cubic_field_size, with_grinding, ExactRegime, Rational};
use super::{gate, regime_of, summarize, SecurityError, SecurityReport};

/// The degree WHIR's folding bound is stated for (`d = max(d*, 3)`); the rounds the verifier checks are quadratic.
const WHIR_DEGREE: i64 = 3;
/// Degree of a tail sumcheck round polynomial (Φ̃ times the weight, both multilinear).
const TAIL_DEGREE: i64 = 2;

/// The bits of every phase of the WHIR opening of an `n`-variate Φ batching `batch` columns, `(label, bits)`.
fn whir_phases(
    p: &MlParams,
    n: usize,
    batch: u64,
    regime: &ExactRegime,
) -> Result<Vec<(String, Rational)>, SecurityError> {
    let sched = |e| SecurityError::Schedule(format!("{e}"));
    let ks = fold_schedule(p, n).map_err(sched)?;
    let ts = block_query_counts(p, ks.len()).map_err(sched)?;
    if p.n_ood_samples != 1 {
        return Err(SecurityError::Schedule(format!("{} OOD samples; the prover draws one", p.n_ood_samples)));
    }
    if p.log_blowup == 0 || batch == 0 {
        return Err(SecurityError::Schedule(format!("blowup 2^{} with {batch} columns", p.log_blowup)));
    }
    // Block i's oracle: 2^{m_i} coefficients at rate 2^-μ_i; each fold by k halves the domain once.
    let (mut m, mut mu) = (vec![n as u32], vec![p.log_blowup as u32]);
    for &k in &ks {
        m.push(m.last().unwrap() - k as u32);
        mu.push(mu.last().unwrap() + k as u32 - 1);
    }
    for (i, &mu) in mu[..ks.len()].iter().enumerate() {
        if !regime.admits(mu) {
            return Err(SecurityError::Gap(format!("block {i}, rate 2^-{mu}")));
        }
    }
    let q = goldilocks_cubic_field_size();
    let (g, w) = (&p.grinding, 1u64);
    let list = |i: usize| Rational::int(regime.list_size(mu[i]));
    let mut out = Vec::new();
    let mut push = |label: String, e: Rational, g: u32| out.push((label, with_grinding(e, g).security_bits()));
    if batch > 1 {
        // MCA of Φ's columns, and Σ δ^c (û_c(u) − v_c) vanishing by chance (degree batch − 1 in δ).
        let e = regime.error_powers(mu[0], 1 << n, batch, &q) + Rational::int(batch - 1) / q.clone();
        push("batching".into(), e, g.batching);
    }
    for (i, &k) in ks.iter().enumerate() {
        if i > 0 {
            // OOD: (ℓ²/2)·(2^{m_i}/|F|)^w.
            let e = list(i) * list(i) / Rational::int(2) * (Rational::pow2(m[i] as i64) / q.clone()).pow(w);
            push(format!("ood(i={i})"), e, g.ood(i - 1));
            // Shift: (1 − δ_{i−1})^{t_{i−1}} + ℓ·(t_{i−1} + w)/|F|; the combination γ follows the nonce.
            let t = ts[i - 1] as u64;
            let e = regime.one_minus_delta(mu[i - 1]).pow(t) + list(i) * Rational::int(t + w) / q.clone();
            push(format!("shift(i={i})"), e, g.queries(i - 1));
        }
        for s in 1..=k {
            // d·ℓ/|F| + the powers error of folding two halves at the round's code.
            let e = Rational::int(WHIR_DEGREE) * list(i) / q.clone()
                + regime.error_powers(mu[i], 1 << (m[i] - s as u32), 2, &q);
            push(format!("fold(i={i},s={s})"), e, g.folding(i, s - 1));
        }
    }
    let last = ks.len() - 1;
    let e = regime.one_minus_delta(mu[last]).pow(ts[last] as u64);
    push("final".into(), e, g.queries(last));
    let tail = n - ks.iter().sum::<usize>();
    if tail > 0 {
        out.push(("tail".into(), (Rational::int(TAIL_DEGREE * tail as i64) / q).security_bits()));
    }
    Ok(out)
}

/// The report of a multilinear key: WHIR under the JBR gap `proximity_gap` (the solver's), and the PIOP, whose
/// Schwartz–Zippel degrees over the cubic extension sum to `piop_degree`. No gating.
pub fn report_ml(
    p: &MlParams,
    n: usize,
    batch: u64,
    proximity_gap: f64,
    piop_degree: u64,
) -> Result<SecurityReport, SecurityError> {
    let regime = regime_of("JBR", proximity_gap, p.log_blowup as u32)?;
    let mut phases = whir_phases(p, n, batch, &regime)?;
    let piop = Rational::int(piop_degree) / goldilocks_cubic_field_size();
    phases.push(("piop".to_string(), piop.security_bits()));
    summarize(format!("WHIR/{}", regime.name()), phases)
}

/// [`report_ml`], which must reach [`super::TARGET_BITS`].
pub fn check_ml(
    p: &MlParams,
    n: usize,
    batch: u64,
    proximity_gap: f64,
    piop_degree: u64,
) -> Result<SecurityReport, SecurityError> {
    gate(report_ml(p, n, batch, proximity_gap, piop_degree)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::security::goldilocks_safe_extension_field_size;
    use crate::types::security::pcs::{Batching, Whir, WhirConfig};
    use crate::types::security::regimes::DecodingRegime;
    use proofman_verifier::multilinear::MlGrinding;

    /// The f64 solver on an `n`-variate Φ of `batch` columns, and the params the setup pins from it.
    fn solved(n: usize, log_blowup: usize, ks: &[usize], batch: u64) -> (Whir, MlParams) {
        let whir = Whir::new(WhirConfig {
            field_size: goldilocks_safe_extension_field_size(),
            trace_length: 1 << n,
            rate: 1.0 / (1u64 << log_blowup) as f64,
            batching: Batching::Powers,
            batch_size: batch,
            log_folding_factors: ks.iter().map(|&k| k as u32).collect(),
            constraint_degree: 3,
            max_grinding_bits_query: 20,
            use_max_grinding_bits_query: true,
            tree_arity: 4,
            hash_size_bits: 256,
            base_field_bits: 64,
            target_security_bits: 128,
            regime: DecodingRegime::Jbr,
        });
        let s = whir.security_params();
        let params = MlParams {
            log_blowup,
            n_queries: s.num_queries[0] as usize,
            whir_query_schedule: s.num_queries.iter().map(|&t| t as usize).collect(),
            whir_fold_schedule: ks.to_vec(),
            log_final_poly_len: n - ks.iter().sum::<usize>(),
            grinding: MlGrinding {
                batching: s.grinding_bits_batching,
                folding: s.grinding_bits_folding.clone(),
                ood: s.grinding_bits_ood.clone(),
                queries: s.grinding_bits_queries.clone(),
            },
            ..Default::default()
        };
        (whir, params)
    }

    const CASES: [(usize, usize, &[usize], u64); 3] =
        [(22, 1, &[3, 4, 4, 4], 61), (20, 2, &[2, 4, 4, 4], 200), (16, 1, &[4, 4, 4], 1)];

    /// Each phase is the f64 model's within a bit (it floors), never above it by more than rounding; the solved
    /// schedules pass.
    #[test]
    fn phases_are_the_models_in_exact_arithmetic() {
        for (n, blowup, ks, batch) in CASES {
            let (whir, p) = solved(n, blowup, ks, batch);
            let regime = regime_of("JBR", whir.proximity_gap(), blowup as u32).unwrap();
            let exact = whir_phases(&p, n, batch, &regime).unwrap();
            let model = whir.security_levels();
            for (label, f64_bits) in &model {
                let (_, bits) = exact.iter().find(|(l, _)| l == label).unwrap_or_else(|| panic!("{label} missing"));
                let diff = bits.to_f64() - *f64_bits as f64;
                assert!((-0.01..1.0).contains(&diff), "n={n} {label}: exact {bits}, f64 {f64_bits}");
            }
            assert_eq!(exact.len(), model.len() + usize::from(n > ks.iter().sum()), "only the tail is new");
            check_ml(&p, n, batch, whir.proximity_gap(), 1000).unwrap();
        }
    }

    /// One query fewer in the last block, a PIOP of degree 2^64, or a bit less query grinding falls under the target.
    #[test]
    fn a_weaker_schedule_is_refused() {
        let (n, blowup, ks, batch) = CASES[0];
        let (whir, p) = solved(n, blowup, ks, batch);
        let gap = whir.proximity_gap();
        let mut weak = p.clone();
        *weak.whir_query_schedule.last_mut().unwrap() -= 1;
        let below = |r: Result<SecurityReport, SecurityError>| matches!(r, Err(SecurityError::BelowTarget { .. }));
        let r = check_ml(&weak, n, batch, gap, 1000);
        assert!(r.as_ref().is_err_and(|e| e.to_string().contains("final")) && below(r));
        // 2^64/p^3 is just above 2^-128.
        assert!(below(check_ml(&p, n, batch, gap, u64::MAX)));
        // Block 0's query grinding protects shift(i=1), solved with a 0.014-bit margin.
        let mut less = p;
        less.grinding.queries[0] -= 1;
        let r = check_ml(&less, n, batch, gap, 1000);
        assert!(r.as_ref().is_err_and(|e| e.to_string().contains("shift(i=1)")) && below(r));
    }

    /// A gap the rate does not admit, and a schedule the verifier would refuse, are errors.
    #[test]
    fn inadmissible_gap_or_schedule_is_refused() {
        let (n, blowup, ks, batch) = CASES[0];
        let (_, p) = solved(n, blowup, ks, batch);
        assert!(matches!(report_ml(&p, n, batch, 0.5, 1000), Err(SecurityError::Gap(_))));
        let mut bad = p.clone();
        bad.whir_query_schedule.push(1);
        assert!(matches!(report_ml(&bad, n, batch, 0.004, 1000), Err(SecurityError::Schedule(_))));
        let mut two_ood = p;
        two_ood.n_ood_samples = 2;
        assert!(matches!(report_ml(&two_ood, n, batch, 0.004, 1000), Err(SecurityError::Schedule(_))));
    }
}
