//! The LogUp-GKR bus: the fraction tree's shape and the walk's messages.

use alloc::format;
use alloc::vec::Vec;
use core::ops::Mul;

use serde::{Deserialize, Serialize};

use super::{eq::eq_table, gruen_round, Ext, GkrChallenges, MlError};

/// Row/term layout of the fraction-tree input: `index = row + t·2^n_bits` over
/// `M = terms.len().next_power_of_two()` terms — term bits in the high
/// variables, so the padded terms (`0/1`) are a virtual tail the prover never stores.
pub fn bus_layout(n_terms: usize) -> (usize, usize) {
    let cap = n_terms.next_power_of_two();
    (cap, cap.trailing_zeros() as usize)
}

/// The walk's steps `(j, a)`: step `(j, a)` reduces a depth-`j` claim to depth `j + a`,
/// merging `2^a` children per node. 4-ary throughout; an odd `n_vars` starts with one
/// binary step.
pub fn gkr_steps(n_vars: usize) -> Vec<(usize, usize)> {
    let mut steps = Vec::with_capacity(n_vars.div_ceil(2));
    let mut j = n_vars % 2;
    if j == 1 {
        steps.push((0, 1));
    }
    while j < n_vars {
        steps.push((j, 2));
        j += 2;
    }
    steps
}

/// Prover messages of the GKR walk over a [`FractionTree`], one entry per [`gkr_steps`] step.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FractionalSumcheckProof {
    /// The output fraction.
    pub p_out: Ext,
    pub q_out: Ext,
    /// `layer_round_polys[i][round] = [h(1), …, h(2^a)]` — Gruen round messages of
    /// step `i = (j, a)` (`j` rounds).
    pub layer_round_polys: Vec<Vec<Vec<Ext>>>,
    /// `layer_claims[i] = [p(0,ρ), …, p(2^a−1,ρ), q(0,ρ), …, q(2^a−1,ρ)]` of the
    /// depth-`j+a` tables at the bound point `ρ` (child `s` of node `x` at `x·2^a + s`).
    pub layer_claims: Vec<Vec<Ext>>,
}

/// The claims the walk terminates in: MLE evaluations of the input
/// numerator/denominator tables at `point`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputClaims {
    pub point: Vec<Ext>,
    pub p: Ext,
    pub q: Ext,
}

/// Prover messages of the bus phase, carried in the proof. The input-layer
/// reduction runs inside the zerocheck sumcheck (`SPEC.md`).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BusProof {
    /// The GKR walk over the fraction tree.
    pub fractional: FractionalSumcheckProof,
}

/// The merged children `p + λ·q` of one node: `2` or `4` children, `p` base or extension.
pub fn layer_f<T: Copy>(p: &[T], q: &[Ext], lambda: Ext) -> Ext
where
    Ext: Mul<T, Output = Ext> + Mul<Ext, Output = Ext>,
{
    match p.len() {
        2 => q[1] * p[0] + q[0] * p[1] + lambda * (q[0] * q[1]),
        _ => {
            let (n01, n23) = (q[1] * p[0] + q[0] * p[1], q[3] * p[2] + q[2] * p[3]);
            let (q01, q23) = (q[0] * q[1], q[2] * q[3]);
            n01 * q23 + n23 * q01 + lambda * (q01 * q23)
        }
    }
}

/// `(p(μ), q(μ))` from the split values: `Σ_s eq(bits(s), μ)·(p_s, q_s)`.
pub fn split_claims(vals: &[Ext], mus: &[Ext]) -> (Ext, Ext) {
    let w = vals.len() / 2;
    let e = eq_table(mus);
    (0..w).fold((Ext::ZERO, Ext::ZERO), |(p, q), s| (p + e[s] * vals[s], q + e[s] * vals[w + s]))
}

/// Check the GKR walk of a fractional sumcheck against its replayed challenges, returning the input-layer
/// evaluation claims the caller must discharge. Rejects a zero output denominator.
pub fn check_fractional_sum(proof: &FractionalSumcheckProof, ch: &GkrChallenges) -> Result<InputClaims, MlError> {
    if proof.q_out.is_zero() {
        return Err(MlError::Malformed("fractional sumcheck: zero output denominator".into()));
    }
    let (mut claim_p, mut claim_q) = (proof.p_out, proof.q_out);
    for (step, ((st, rounds), vals)) in
        ch.steps.iter().zip(&proof.layer_round_polys).zip(&proof.layer_claims).enumerate()
    {
        let mut claim = claim_p + st.lambda * claim_q;
        for ((sent, &r), &rho) in rounds.iter().zip(&st.point).zip(&st.rho) {
            claim = gruen_round(claim, sent, r, rho);
        }
        // The eq factor is absorbed by the Gruen rounds: the claim is the batched merge on the split values.
        let w = vals.len() / 2;
        if claim != layer_f(&vals[..w], &vals[w..], st.lambda) {
            return Err(MlError::FinalCheck(format!(
                "fractional sumcheck step {step}: claim inconsistent with split values"
            )));
        }
        (claim_p, claim_q) = split_claims(vals, &st.mus);
    }
    Ok(InputClaims { point: ch.point.clone(), p: claim_p, q: claim_q })
}

/// What the GKR walk hands to the fused sumcheck: its point and the input-layer claim
/// `Σ_x eq(u_row, x)·Σ_t c_t·(Num_t(x) + μ·Den_t(x)) = target`.
pub struct BusInput {
    pub u_row: Vec<Ext>,
    pub mu: Ext,
    /// `c_t = eq(bits(t), u_term)` for `t < terms.len()`.
    pub term_weights: Vec<Ext>,
    /// `p̂(u) + μ·q̂(u) − μ·pad`, with `pad` the padded terms' (`0/1`) contribution.
    pub target: Ext,
}

impl BusInput {
    pub fn new(n_terms: usize, claims: InputClaims, mu: Ext) -> Self {
        let (cap, nu) = bus_layout(n_terms);
        let (u_row, u_term) = claims.point.split_at(claims.point.len() - nu);
        let c = eq_table(u_term);
        let pad: Ext = c[n_terms..cap].iter().copied().sum();
        Self {
            u_row: u_row.to_vec(),
            mu,
            term_weights: c[..n_terms].to_vec(),
            target: claims.p + mu * claims.q - mu * pad,
        }
    }
}

/// Check the bus phase, returning the input-layer claim for the fused zerocheck.
pub fn check_bus_phase(n_terms: usize, proof: &BusProof, ch: &GkrChallenges) -> Result<BusInput, MlError> {
    Ok(BusInput::new(n_terms, check_fractional_sum(&proof.fractional, ch)?, ch.mu))
}
