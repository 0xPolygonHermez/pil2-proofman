//! The LogUp-GKR fractional sumcheck (Papini–Haböck, eprint 2023/1284).
//!
//! Given input fractions `(num(b), den(b))` indexed by the hypercube
//! `b ∈ {0,1}^K`, prove that
//!
//! `Σ_b num(b)/den(b) = p_out/q_out`
//!
//! via a layered binary tree of fraction additions
//!
//! `(p₁, q₁) ⊕ (p₂, q₂) = (p₁·q₂ + p₂·q₁, q₁·q₂)`.
//!
//! Depth-`d` nodes merge adjacent pairs of depth-`d+1` nodes, so the merged
//! variable is always `X₁` (the LSB, per the crate convention):
//! `p_d(y) = p_{d+1}(0,y)·q_{d+1}(1,y) + p_{d+1}(1,y)·q_{d+1}(0,y)` and
//! `q_d(y) = q_{d+1}(0,y)·q_{d+1}(1,y)`.
//!
//! The GKR walk starts from the output pair and reduces claims `p̃_d(r), q̃_d(r)`
//! to claims two layers down (4-ary steps; one binary step first when `K` is
//! odd, see [`gkr_steps`]): batch with a challenge `λ` and sumcheck
//!
//! `p̃_d(r) + λ·q̃_d(r) = Σ_{x∈{0,1}^d} eq(r,x)·[n₀₁·q₂₃ + n₂₃·q₀₁ + λ·q₀₁·q₂₃](x)`
//!
//! over the four children `(p_s, q_s)(x) = (p, q)_{d+2}(s, x)`, with
//! `n₀₁ = p₀q₁ + p₁q₀`, `q₀₁ = q₀q₁` (likewise `23`). The eq factor is handled
//! analytically: round messages carry only the degree-4 factor `h` (evaluations
//! at `1..4`; `h(0)` is recovered from the Gruen inter-round check
//! `(1−rᵢ)·h(0) + rᵢ·h(1) = claim`, exactly as the zerocheck). After the `d`
//! rounds bind `ρ`, the prover sends the eight split values `p_s(ρ), q_s(ρ)`;
//! fresh challenges `μ₁, μ₂` interpolate them into single claims at `(μ₁, μ₂, ρ)`.
//!
//! The walk terminates in MLE evaluation claims on the *input* tables at a
//! random point, which the caller discharges (for LogUp: an eq-weighted
//! sumcheck over the bus-term expressions, then the PCS opening).

use crate::eq::eq_evals;
use crate::error::MlError;
use crate::evaluator::{eval_operand_cone, LeafSource, Program, Val};
use crate::hypercube::Ext;
use crate::ir::{AirIr, BusIr, SrcKind};
use crate::par::map_range;
use crate::sumcheck::interpolate_at;
use crate::transcript::MlTranscript;
use proofman_fields::{Field, Goldilocks};
use serde::{Deserialize, Serialize};
use std::ops::{Add, Mul, Sub};

/// The walk's steps `(j, a)`: step `(j, a)` reduces a depth-`j` claim to depth `j + a`,
/// merging `2^a` children per node. 4-ary throughout; an odd `n_vars` starts with one
/// binary step. The GPU walk (`ml_gkr_walk.cu`) hardcodes the same schedule.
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

/// The layered fraction-addition circuit at the depths the walk visits.
///
/// Numerators of the input layer live in the base field (bus numerators are
/// `±sel` / `mul` values); denominators and every internal layer are extension
/// field (denominators contain the bus challenge `γ`).
///
/// Every table stores only a prefix; the entries past it are the neutral
/// fraction `0/1` (virtual padding), which merges into `0/1` again.
pub struct FractionTree {
    /// Input-layer numerators: a prefix of the `2^K` entries.
    pub input_p: Vec<Goldilocks>,
    /// Input-layer denominators: a prefix of the `2^K` entries.
    pub input_q: Vec<Ext>,
    /// `layers[d] = (p, q)`: a prefix of the `2^d` depth-`d` node values at every
    /// step start `d` of [`gkr_steps`] (empty elsewhere). Empty when `K = 0`.
    layers: Vec<(Vec<Ext>, Vec<Ext>)>,
    n_vars: usize,
}

impl FractionTree {
    /// Build the tree. Rejects a zero input denominator (the fraction sum
    /// would be undefined); internal denominators are products of the input
    /// ones, hence automatically nonzero.
    pub fn new(input_p: Vec<Goldilocks>, input_q: Vec<Ext>) -> Result<Self, MlError> {
        if input_p.is_empty() || !input_p.len().is_power_of_two() {
            return Err(MlError::Malformed("fraction tree input must be a nonempty power of two".into()));
        }
        let k = input_p.len().trailing_zeros() as usize;
        Self::new_padded(input_p, input_q, k)
    }

    /// Build the tree over `2^n_vars` inputs of which only the given prefix is
    /// stored; the rest are `0/1`.
    pub fn new_padded(input_p: Vec<Goldilocks>, input_q: Vec<Ext>, n_vars: usize) -> Result<Self, MlError> {
        if input_p.len() != input_q.len() || input_p.len() > 1usize << n_vars {
            return Err(MlError::Malformed("fraction tree input exceeds 2^n_vars".into()));
        }
        if crate::par::map_chunks(input_q.len(), |a, b| input_q[a..b].iter().any(|q| q.is_zero())).contains(&true) {
            return Err(MlError::Malformed("fraction tree: zero denominator in the input layer".into()));
        }

        let mut layers = vec![(Vec::new(), Vec::new()); n_vars];
        for &(j, a) in gkr_steps(n_vars).iter().rev() {
            let merged = match j + a == n_vars {
                true => merge_children(input_p.len(), a, |k| (Ext::from_base(input_p[k]), input_q[k])),
                false => {
                    let (lp, lq) = &layers[j + a];
                    merge_children(lp.len(), a, |k| (lp[k], lq[k]))
                }
            };
            layers[j] = merged;
        }
        Ok(Self { input_p, input_q, layers, n_vars })
    }

    /// Number of input variables `K` (`2^K` inputs, padding included).
    pub fn n_vars(&self) -> usize {
        self.n_vars
    }

    /// The output fraction `(p_out, q_out)`, with `Σ_b num(b)/den(b) = p_out/q_out`.
    pub fn output(&self) -> (Ext, Ext) {
        match self.layers.first() {
            Some((p, q)) if !p.is_empty() => (p[0], q[0]),
            Some(_) => (Ext::ZERO, Ext::ONE),
            None => match self.input_p.first() {
                Some(&p) => (Ext::from_base(p), self.input_q[0]),
                None => (Ext::ZERO, Ext::ONE),
            },
        }
    }
}

/// Merge each run of `2^a` children of a stored prefix of `n`; missing children are `0/1`.
fn merge_children(n: usize, a: usize, child: impl Fn(usize) -> (Ext, Ext) + Sync + Send) -> (Vec<Ext>, Vec<Ext>) {
    let w = 1usize << a;
    let nodes = n.div_ceil(w);
    let (mut ps, mut qs) = (vec![Ext::ZERO; nodes], vec![Ext::ZERO; nodes]);
    const CHUNK: usize = 1 << 12;
    crate::par::try_zip_chunks_mut(&mut ps, &mut qs, CHUNK, |c, pc, qc| {
        for (k, (po, qo)) in pc.iter_mut().zip(qc.iter_mut()).enumerate() {
            let i = c * CHUNK + k;
            let (mut p, mut q) = child(w * i);
            for k in w * i + 1..(w * i + w).min(n) {
                let (pk, qk) = child(k);
                p = p * qk + pk * q;
                q *= qk;
            }
            (*po, *qo) = (p, q);
        }
        Ok::<(), ()>(())
    })
    .unwrap();
    (ps, qs)
}

/// Prover messages of the GKR walk over a [`FractionTree`], one entry per [`gkr_steps`] step.
#[derive(Debug, Clone, Serialize, Deserialize)]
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

/// The merged children `p + λ·q` of one node: `2` or `4` children, `p` base or extension.
fn layer_f<T: Copy>(p: &[T], q: &[Ext], lambda: Ext) -> Ext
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
pub(crate) fn split_claims(vals: &[Ext], mus: &[Ext]) -> (Ext, Ext) {
    let w = vals.len() / 2;
    let e = eq_evals(mus);
    (0..w).fold((Ext::ZERO, Ext::ZERO), |(p, q), s| (p + e[s] * vals[s], q + e[s] * vals[w + s]))
}

/// The per-step sumcheck oracle over one tree layer, kept interleaved as the tree stores it
/// (child `s` of node `m` at `m·2^a + s`), with the eq factor handled analytically
/// (suffix tables + Gruen), as in `ZerocheckOracle`.
struct LayerOracle {
    p: PTable,
    q: Vec<Ext>,
    /// Children per node, `2^a`.
    w: usize,
    lambda: Ext,
    eq_suffix: Vec<Ext>,
    /// Node count counting the virtual `0/1` tail the stored prefix omits.
    logical: usize,
}

/// Pad a stored prefix to whole nodes of `w` children, an even node count (whole pairs)
/// and at least one node, for a layer of `logical` nodes.
fn pad_nodes<T: Copy>(t: &mut Vec<T>, w: usize, logical: usize, pad: T) {
    let n = t.len().div_ceil(w);
    let nodes = if logical <= 1 { 1 } else { (n + (n & 1)).min(logical) };
    t.resize(nodes * w, pad);
}

/// Bind the node index's low variable: node `i` ← `f(node 2i, node 2i+1)`, child by child.
fn fold_nodes<T: Copy + Send + Sync, R: Send>(t: &[T], w: usize, f: impl Fn(T, T) -> R + Sync + Send) -> Vec<R> {
    map_range(t.len() / 2, |k| {
        let (i, s) = (k / w, k % w);
        f(t[2 * i * w + s], t[(2 * i + 1) * w + s])
    })
}

/// Drop the eq factor's first variable: `e'[i] = e[2i] + e[2i+1]`.
fn fold_eq(eq_suffix: &mut Vec<Ext>) {
    let half = eq_suffix.len() / 2;
    for i in 0..half {
        eq_suffix[i] = eq_suffix[2 * i] + eq_suffix[2 * i + 1];
    }
    eq_suffix.truncate(half);
}

/// Numerators: base field for the input layer until the first `bind`
/// (folding by an extension challenge promotes them).
enum PTable {
    Base(Vec<Goldilocks>),
    Ext(Vec<Ext>),
}

/// `[h(1), …, h(w), stored eq mass]` over the stored node pairs.
fn round_sums<T>(p: &[T], q: &[Ext], w: usize, eq: &[Ext], lambda: Ext) -> [Ext; 5]
where
    T: Copy + Send + Sync + Add<Output = T> + Sub<Output = T>,
    Ext: Mul<T, Output = Ext> + Mul<Ext, Output = Ext>,
{
    let pairs = q.len() / (2 * w);
    let partials = crate::par::map_chunks_grain(pairs, 64, |start, end| {
        let mut h = [Ext::ZERO; 5];
        h[4] = eq[start..end].iter().copied().sum();
        for (i, &e) in eq.iter().enumerate().take(end).skip(start) {
            let (n0, n1) = (2 * i * w, (2 * i + 1) * w);
            // value at X + 1 = value at X + (v1 − v0), from X = 1
            let mut pv: [T; 4] = std::array::from_fn(|s| p[n1 + s.min(w - 1)]);
            let pd: [T; 4] = std::array::from_fn(|s| pv[s] - p[n0 + s.min(w - 1)]);
            let mut qv: [Ext; 4] = std::array::from_fn(|s| q[n1 + s.min(w - 1)]);
            let qd: [Ext; 4] = std::array::from_fn(|s| qv[s] - q[n0 + s.min(w - 1)]);
            for (x, hx) in h.iter_mut().enumerate().take(w) {
                if x > 0 {
                    for s in 0..w {
                        pv[s] = pv[s] + pd[s];
                        qv[s] += qd[s];
                    }
                }
                *hx += e * layer_f(&pv[..w], &qv[..w], lambda);
            }
        }
        h
    });
    let mut h = [Ext::ZERO; 5];
    for part in partials {
        for (hx, px) in h.iter_mut().zip(part.iter()) {
            *hx += *px;
        }
    }
    h
}

impl LayerOracle {
    /// Oracle for step `(r.len(), a)`: the claim at `r` on the depth-`r.len()` layer, over
    /// the depth-`r.len()+a` layer, which is taken out of `tree` (each depth is read once).
    fn new(tree: &mut FractionTree, r: &[Ext], a: usize, lambda: Ext) -> Self {
        let depth = r.len() + a;
        debug_assert!(depth <= tree.n_vars());
        let (w, logical) = (1usize << a, 1usize << r.len());
        let eq_suffix = if r.is_empty() { Vec::new() } else { eq_evals(&r[1..]) };

        let (p, mut q) = if depth == tree.n_vars() {
            let mut p = std::mem::take(&mut tree.input_p);
            pad_nodes(&mut p, w, logical, Goldilocks::ZERO);
            (PTable::Base(p), std::mem::take(&mut tree.input_q))
        } else {
            let (mut p, q) = std::mem::take(&mut tree.layers[depth]);
            pad_nodes(&mut p, w, logical, Ext::ZERO);
            (PTable::Ext(p), q)
        };
        pad_nodes(&mut q, w, logical, Ext::ONE);

        Self { p, q, w, lambda, eq_suffix, logical }
    }

    /// Evaluations `[h(1), …, h(2^a)]` of the degree-`2^a` non-eq factor of the
    /// current round polynomial (`h(0)` follows from the Gruen check).
    fn round_evals(&self) -> Vec<Ext> {
        let w = self.w;
        let h = match &self.p {
            PTable::Base(p) => round_sums(p, &self.q, w, &self.eq_suffix, self.lambda),
            PTable::Ext(p) => round_sums(p, &self.q, w, &self.eq_suffix, self.lambda),
        };
        // Virtual 0/1 pairs give λ·w at every X; their eq mass is 1 − stored mass.
        let tail = self.lambda * (Ext::ONE - h[4]);
        h[..w].iter().map(|&v| v + tail).collect()
    }

    fn bind(&mut self, r: Ext) {
        self.logical /= 2;
        let (w, logical) = (self.w, self.logical);
        // Out of place, one table at a time: the old table frees before the next fold.
        let mut p = match &self.p {
            // Folding base values by an extension challenge yields extension values.
            PTable::Base(t) => fold_nodes(t, w, |e0, e1| Ext::from_base(e0) + r * (e1 - e0)),
            PTable::Ext(t) => fold_nodes(t, w, |e0, e1| e0 + (e1 - e0) * r),
        };
        pad_nodes(&mut p, w, logical, Ext::ZERO);
        self.p = PTable::Ext(p);
        let mut q = fold_nodes(&self.q, w, |e0, e1| e0 + (e1 - e0) * r);
        pad_nodes(&mut q, w, logical, Ext::ONE);
        self.q = q;
        fold_eq(&mut self.eq_suffix);
    }

    /// The split values `[p(s,ρ)…, q(s,ρ)…]` once every round variable has been
    /// bound (one node left).
    fn final_values(&self) -> Vec<Ext> {
        debug_assert_eq!(self.q.len(), self.w);
        let p: Vec<Ext> = match &self.p {
            PTable::Base(t) => t.iter().map(|&v| Ext::from_base(v)).collect(),
            PTable::Ext(t) => t.clone(),
        };
        p.into_iter().chain(self.q.iter().copied()).collect()
    }
}

/// Run the GKR walk over `tree`, producing the proof and the input-layer
/// evaluation claims. Transcript order per step `(j, a)`: sample `λ`;
/// `j` Gruen rounds (absorb `[h(1), …, h(2^a)]`, sample the round challenge);
/// absorb the `2^(a+1)` split values; sample `μ_1..μ_a`. The output pair is
/// absorbed up front so every challenge binds it.
pub fn prove_fractional_sum(
    mut tree: FractionTree,
    transcript: &mut MlTranscript,
) -> (FractionalSumcheckProof, InputClaims) {
    let k = tree.n_vars();
    let (p_out, q_out) = tree.output();
    transcript.absorb_ext(&p_out);
    transcript.absorb_ext(&q_out);

    let steps = gkr_steps(k);
    let mut layer_round_polys = Vec::with_capacity(steps.len());
    let mut layer_claims = Vec::with_capacity(steps.len());
    let mut point: Vec<Ext> = Vec::new();
    let (mut claim_p, mut claim_q) = (p_out, q_out);

    for (j, a) in steps {
        let lambda = transcript.challenge();
        let mut oracle = LayerOracle::new(&mut tree, &point, a, lambda);

        let mut rounds = Vec::with_capacity(j);
        let mut rho = Vec::with_capacity(j);
        for _ in 0..j {
            let sent = oracle.round_evals();
            transcript.absorb_exts(&sent);
            let ch = transcript.challenge();
            oracle.bind(ch);
            rounds.push(sent);
            rho.push(ch);
        }

        let vals = oracle.final_values();
        transcript.absorb_exts(&vals);
        let mus: Vec<Ext> = (0..a).map(|_| transcript.challenge()).collect();
        (claim_p, claim_q) = split_claims(&vals, &mus);

        // The next claim point: the split variables are the low ones, so μ is prepended.
        point = mus.into_iter().chain(rho).collect();
        layer_round_polys.push(rounds);
        layer_claims.push(vals);
    }

    (
        FractionalSumcheckProof { p_out, q_out, layer_round_polys, layer_claims },
        InputClaims { point, p: claim_p, q: claim_q },
    )
}

/// Verify the GKR walk of a fractional sumcheck over `2^n_vars` input
/// fractions, returning the input-layer evaluation claims the caller must
/// discharge. Rejects a zero output denominator.
pub fn verify_fractional_sum(
    proof: &FractionalSumcheckProof,
    n_vars: usize,
    transcript: &mut MlTranscript,
) -> Result<InputClaims, MlError> {
    let steps = gkr_steps(n_vars);
    if proof.layer_round_polys.len() != steps.len() || proof.layer_claims.len() != steps.len() {
        return Err(MlError::Malformed(format!("fractional sumcheck: expected {} steps", steps.len())));
    }
    if proof.q_out.is_zero() {
        return Err(MlError::Malformed("fractional sumcheck: zero output denominator".into()));
    }

    transcript.absorb_ext(&proof.p_out);
    transcript.absorb_ext(&proof.q_out);

    let mut point: Vec<Ext> = Vec::new();
    let (mut claim_p, mut claim_q) = (proof.p_out, proof.q_out);

    for (step, &(j, a)) in steps.iter().enumerate() {
        let w = 1usize << a;
        let lambda = transcript.challenge();
        let mut claim = claim_p + lambda * claim_q;

        let rounds = &proof.layer_round_polys[step];
        if rounds.len() != j {
            return Err(MlError::Malformed(format!("fractional sumcheck step {step}: expected {j} rounds")));
        }
        let mut rho = Vec::with_capacity(j);
        for (i, sent) in rounds.iter().enumerate() {
            if sent.len() != w {
                return Err(MlError::Malformed(format!(
                    "fractional sumcheck step {step} round {i}: expected {w} evaluations"
                )));
            }
            transcript.absorb_exts(sent);
            let ch = transcript.challenge();
            // Gruen: sent[0] = h(1); recover h(0) = (claim − rᵢ·h(1)) / (1 − rᵢ).
            let ri = point[i];
            let h0 = (claim - ri * sent[0]) * (Ext::ONE - ri).inverse();
            let evals: Vec<Ext> = std::iter::once(h0).chain(sent.iter().copied()).collect();
            claim = interpolate_at(&evals, ch);
            rho.push(ch);
        }

        // Final check of the step sumcheck: the eq factor is absorbed by the
        // Gruen rounds, so the claim equals the batched merge on the split values.
        let vals = &proof.layer_claims[step];
        if vals.len() != 2 * w {
            return Err(MlError::Malformed(format!(
                "fractional sumcheck step {step}: expected {} split values",
                2 * w
            )));
        }
        if claim != layer_f(&vals[..w], &vals[w..], lambda) {
            return Err(MlError::FinalCheck(format!(
                "fractional sumcheck step {step}: claim inconsistent with split values"
            )));
        }

        transcript.absorb_exts(vals);
        let mus: Vec<Ext> = (0..a).map(|_| transcript.challenge()).collect();
        (claim_p, claim_q) = split_claims(vals, &mus);
        point = mus.into_iter().chain(rho).collect();
    }

    Ok(InputClaims { point, p: claim_p, q: claim_q })
}

// --- LogUp bus phase: the GKR walk applied to an AIR's `BusIr` ---

/// Prover messages of the bus phase, carried in the proof. The input-layer
/// reduction runs inside the zerocheck sumcheck (`SPEC.md`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BusProof {
    /// The GKR walk over the fraction tree.
    pub fractional: FractionalSumcheckProof,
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
    fn new(bus: &BusIr, claims: InputClaims, mu: Ext) -> Self {
        let (cap, nu) = bus_layout(bus);
        let (u_row, u_term) = claims.point.split_at(claims.point.len() - nu);
        let c = eq_evals(u_term);
        let pad: Ext = c[bus.terms.len()..cap].iter().copied().sum();
        Self {
            u_row: u_row.to_vec(),
            mu,
            term_weights: c[..bus.terms.len()].to_vec(),
            target: claims.p + mu * claims.q - mu * pad,
        }
    }

    /// The bus terms as sumcheck roots, scaled by `beta`.
    pub fn roots(&self, bus: &BusIr, beta: Ext) -> Vec<(crate::ir::Operand, Ext)> {
        let mut roots = Vec::with_capacity(2 * bus.terms.len());
        for (term, &c) in bus.terms.iter().zip(&self.term_weights) {
            roots.push((term.num, beta * c));
            roots.push((term.den, beta * self.mu * c));
        }
        roots
    }
}

/// Row/term layout of the fraction-tree input: `index = row + t·2^n_bits` over
/// `M = terms.len().next_power_of_two()` terms — term bits in the high
/// variables, so the padded terms (`0/1`) are a virtual tail the prover never stores.
fn bus_layout(bus: &BusIr) -> (usize, usize) {
    let cap = bus.terms.len().next_power_of_two();
    (cap, cap.trailing_zeros() as usize)
}

/// The bus input layer: leaf `row + t·2^n_bits` is term `t` at `row`,
/// evaluated over that term's instruction cone only.
struct BusLeaves<'a> {
    ir: &'a AirIr,
    terms: Vec<TermProgram<'a>>,
}

/// A bus term's `(num, den)` program and the `(column, offset)` each program leaf reads.
type TermProgram<'a> = (Program, Vec<(&'a [Goldilocks], i32)>);

impl<'a> BusLeaves<'a> {
    fn new(
        ir: &'a AirIr,
        bus: &BusIr,
        witness: &'a [Vec<Vec<Goldilocks>>],
        consts: &'a [Vec<Goldilocks>],
        customs: &'a [Vec<Vec<Goldilocks>>],
        scalars: &ScalarSource,
    ) -> Self {
        let column = |kind: SrcKind, c: u32| -> &'a [Goldilocks] {
            match kind {
                SrcKind::Witness { stage } => &witness[stage as usize - 1][c as usize],
                SrcKind::Const => &consts[c as usize],
                SrcKind::Custom { commit } => &customs[commit as usize][c as usize],
                _ => unreachable!("not a column leaf"),
            }
        };
        let terms = bus
            .terms
            .iter()
            .map(|t| {
                let mut leaves: Vec<(SrcKind, u32, i32)> = Vec::new();
                let roots = [(t.num, Ext::ONE), (t.den, Ext::ONE)];
                let prog = Program::compile(
                    ir,
                    &roots,
                    true,
                    |k, c, s| {
                        leaves.iter().position(|&l| l == (k, c, s)).unwrap_or_else(|| {
                            leaves.push((k, c, s));
                            leaves.len() - 1
                        })
                    },
                    scalars,
                );
                (prog, leaves.into_iter().map(|(k, c, s)| (column(k, c), s)).collect())
            })
            .collect();
        Self { ir, terms }
    }

    /// The real (non-padding) leaves, term-major.
    fn materialize(&self) -> Result<(Vec<Goldilocks>, Vec<Ext>), MlError> {
        let n_bits = self.ir.n_bits;
        let mask = (1i64 << n_bits) - 1;
        let n = self.terms.len() << n_bits;
        let mut p = vec![Goldilocks::ZERO; n];
        let mut q = vec![Ext::ZERO; n]; // every entry is written; zero-init is lazy
        const CHUNK: usize = 1 << 10;
        crate::par::try_zip_chunks_mut(&mut p, &mut q, CHUNK, |ci, pc, qc| {
            let mut cur = usize::MAX;
            let (mut vals, mut scratch) = (Vec::new(), None);
            let mut out = [Ext::ZERO; 2];
            for (k, (pk, qk)) in pc.iter_mut().zip(qc.iter_mut()).enumerate() {
                let idx = ci * CHUNK + k;
                let (t, row) = (idx >> n_bits, (idx as i64) & mask);
                let (prog, cols) = &self.terms[t];
                if t != cur {
                    (cur, vals, scratch) = (t, vec![Goldilocks::ZERO; cols.len()], Some(prog.scratch()));
                }
                for (v, &(c, s)) in vals.iter_mut().zip(cols) {
                    *v = c[((row + s as i64) & mask) as usize];
                }
                prog.eval_roots(&vals, scratch.as_mut().unwrap(), &mut out);
                // Numerators are `±sel`/`mul`: base-field values, possibly carried as a
                // base-embedded extension element (e.g. a selector reading an air value).
                let [num, den] = out;
                if !(num.value[1].is_zero() && num.value[2].is_zero()) {
                    return Err(MlError::Unsupported("bus term numerator must be a base-field value".into()));
                }
                if den.is_zero() {
                    return Err(MlError::Malformed("fraction tree: zero denominator in the input layer".into()));
                }
                (*pk, *qk) = (num.value[0], den);
            }
            Ok(())
        })?;
        Ok((p, q))
    }
}

/// Leaf source for the scalar ("direct") bus terms: scalars only — a column
/// reference in a scalar term is a setup bug.
struct ScalarSource<'a> {
    publics: &'a [Goldilocks],
    challenges: &'a [Ext],
    air_values: &'a [Ext],
    airgroup_values: &'a [Ext],
    proof_values: &'a [Ext],
}

impl LeafSource for ScalarSource<'_> {
    fn witness(&self, _stage: u8, _col: u32, _row_offset: i32) -> Val {
        unreachable!("scalar bus terms must not reference witness columns")
    }
    fn constant(&self, _col: u32, _row_offset: i32) -> Val {
        unreachable!("scalar bus terms must not reference fixed columns")
    }
    fn custom(&self, _commit: u8, _col: u32, _row_offset: i32) -> Val {
        unreachable!("scalar bus terms must not reference custom commits")
    }
    fn public(&self, idx: u32) -> Val {
        Val::B(self.publics[idx as usize])
    }
    fn challenge(&self, idx: u32) -> Val {
        Val::E(self.challenges[idx as usize])
    }
    fn air_value(&self, idx: u32) -> Val {
        Val::E(self.air_values[idx as usize])
    }
    fn airgroup_value(&self, idx: u32) -> Val {
        Val::E(self.airgroup_values[idx as usize])
    }
    fn proof_value(&self, idx: u32) -> Val {
        Val::E(self.proof_values[idx as usize])
    }
}

/// The scalar bus terms as one fraction `(num, den)`. Verifier-evaluable:
/// scalar terms read publics, challenges and air/airgroup values only (never
/// the result airgroup value itself).
pub fn eval_scalar_fraction(
    ir: &AirIr,
    bus: &BusIr,
    publics: &[Goldilocks],
    challenges: &[Ext],
    air_values: &[Ext],
    airgroup_values: &[Ext],
    proof_values: &[Ext],
) -> Result<(Ext, Ext), MlError> {
    let src = ScalarSource { publics, challenges, air_values, airgroup_values, proof_values };
    let mut temps: Vec<Val> = Vec::new();
    let (mut num, mut den) = (Ext::ZERO, Ext::ONE);
    for term in &bus.scalar_terms {
        let n_t = eval_operand_cone(ir, &src, &mut temps, &term.num).to_ext();
        let d_t = eval_operand_cone(ir, &src, &mut temps, &term.den).to_ext();
        if d_t.is_zero() {
            return Err(MlError::Malformed("scalar bus term has zero denominator".into()));
        }
        num = num * d_t + n_t * den;
        den *= d_t;
    }
    Ok((num, den))
}

/// Where the fraction tree lives: host tables, or the device (`ML_GKR_GPU=1`).
enum BusTree {
    Cpu(FractionTree),
    Gpu(crate::gkr_gpu::GpuFractionTree),
}

/// Prover-side bus context, built (transcript-free) before the PIOP phases so
/// the result airgroup value is fixed prior to any absorption that reads it.
pub struct BusProver {
    tree: BusTree,
    /// The instance's net bus contribution: `p_out/q_out` plus the scalar
    /// fraction — the value of the result airgroup value (`gsum_result`).
    pub result: Ext,
}

impl BusProver {
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        ir: &AirIr,
        bus: &BusIr,
        witness: &[Vec<Vec<Goldilocks>>],
        consts: &[Vec<Goldilocks>],
        customs: &[Vec<Vec<Goldilocks>>],
        publics: &[Goldilocks],
        challenges: &[Ext],
        air_values: &[Ext],
        airgroup_values: &[Ext],
        proof_values: &[Ext],
    ) -> Result<Self, MlError> {
        let scalars = ScalarSource { publics, challenges, air_values, airgroup_values, proof_values };
        let leaves = BusLeaves::new(ir, bus, witness, consts, customs, &scalars);
        let (p, q) = leaves.materialize()?;
        let n_vars = bus_layout(bus).1 + ir.n_bits as usize;
        tracing::debug!("bus fraction tree: {} stored leaves of 2^{}", p.len(), n_vars);
        let gpu = match crate::gkr_gpu::gkr_gpu_requested() {
            true => crate::gkr_gpu::GpuFractionTree::new(&p, &q, n_vars)?,
            false => None,
        };
        let tree = match gpu {
            Some(t) => BusTree::Gpu(t),
            None => BusTree::Cpu(FractionTree::new_padded(p, q, n_vars)?),
        };
        let (s_num, s_den) =
            eval_scalar_fraction(ir, bus, publics, challenges, air_values, airgroup_values, proof_values)?;
        let (p_out, q_out) = match &tree {
            BusTree::Cpu(t) => t.output(),
            BusTree::Gpu(t) => t.output(),
        };
        let result = p_out * q_out.inverse() + s_num * s_den.inverse();
        Ok(Self { tree, result })
    }

    /// Run the GKR walk and draw the input-layer batching `μ`; the input claim is
    /// discharged by the fused zerocheck at `u_row`.
    pub fn prove(self, ir: &AirIr, bus: &BusIr, transcript: &mut MlTranscript) -> (BusProof, BusInput) {
        let (fractional, input_claims) = match self.tree {
            BusTree::Cpu(t) => {
                debug_assert_eq!(t.n_vars(), bus_layout(bus).1 + ir.n_bits as usize);
                prove_fractional_sum(t, transcript)
            }
            BusTree::Gpu(t) => {
                debug_assert_eq!(t.n_vars(), bus_layout(bus).1 + ir.n_bits as usize);
                t.prove(transcript)
            }
        };
        let mu = transcript.challenge();
        (BusProof { fractional }, BusInput::new(bus, input_claims, mu))
    }
}

/// Replay the GKR walk, returning the input-layer claim for the fused zerocheck.
pub fn verify_bus_phase(
    bus: &BusIr,
    proof: &BusProof,
    n_bits: usize,
    transcript: &mut MlTranscript,
) -> Result<BusInput, MlError> {
    let input_claims = verify_fractional_sum(&proof.fractional, bus_layout(bus).1 + n_bits, transcript)?;
    let mu = transcript.challenge();
    Ok(BusInput::new(bus, input_claims, mu))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hypercube::{mle_eval, mle_eval_base};
    use proofman_fields::{Field, PrimeField64};
    use rand::{rng, RngExt};

    fn random_ext() -> Ext {
        let mut r = rng();
        Ext::from_array(&[
            Goldilocks::new(r.random::<u64>() % Goldilocks::ORDER_U64),
            Goldilocks::new(r.random::<u64>() % Goldilocks::ORDER_U64),
            Goldilocks::new(r.random::<u64>() % Goldilocks::ORDER_U64),
        ])
    }

    fn random_inputs(k: usize) -> (Vec<Goldilocks>, Vec<Ext>) {
        let mut r = rng();
        let p = (0..(1usize << k)).map(|_| Goldilocks::new(r.random::<u64>() % Goldilocks::ORDER_U64)).collect();
        let q = (0..(1usize << k))
            .map(|_| loop {
                let v = random_ext();
                if !v.is_zero() {
                    return v;
                }
            })
            .collect();
        (p, q)
    }

    /// `p_out/q_out` must equal the brute-force fraction sum via inversions.
    #[test]
    fn fraction_tree_matches_bruteforce() {
        for k in [1usize, 2, 5, 8] {
            let (p, q) = random_inputs(k);
            let tree = FractionTree::new(p.clone(), q.clone()).expect("build");
            let (p_out, q_out) = tree.output();
            let brute: Ext = p.iter().zip(q.iter()).map(|(&pi, &qi)| qi.inverse() * pi).sum();
            assert_eq!(p_out * q_out.inverse(), brute, "k={k}");
        }
    }

    /// Padding with the neutral fraction (0, 1) must not change the sum.
    #[test]
    fn neutral_padding_preserves_sum() {
        let k = 4;
        let (mut p, mut q) = random_inputs(k);
        let tree = FractionTree::new(p.clone(), q.clone()).expect("build");
        let (p_out, q_out) = tree.output();

        p.resize(1 << (k + 1), Goldilocks::ZERO);
        q.resize(1 << (k + 1), Ext::ONE);
        let padded = FractionTree::new(p, q).expect("build padded");
        let (pp, qq) = padded.output();

        // Equal as fractions: p_out/q_out == pp/qq.
        assert_eq!(p_out * qq, pp * q_out);
    }

    /// A stored prefix with a virtual 0/1 tail must prove exactly like the
    /// explicitly padded tree: same output, same proof, same input claims.
    #[test]
    fn virtual_padding_matches_explicit() {
        for (k, n) in [(3usize, 5usize), (5, 17), (6, 1), (6, 63), (7, 96), (1, 1)] {
            let (p, q) = random_inputs(k);
            let (p, q) = (p[..n].to_vec(), q[..n].to_vec());
            let mut pe = p.clone();
            let mut qe = q.clone();
            pe.resize(1 << k, Goldilocks::ZERO);
            qe.resize(1 << k, Ext::ONE);
            let virt = FractionTree::new_padded(p, q, k).expect("virtual");
            let expl = FractionTree::new(pe.clone(), qe.clone()).expect("explicit");
            assert_eq!(virt.output(), expl.output(), "k={k} n={n}");

            let fam = crate::MlHashFamily::Blake3;
            let (pv, cv) = prove_fractional_sum(virt, &mut MlTranscript::new(fam));
            let (px, cx) = prove_fractional_sum(expl, &mut MlTranscript::new(fam));
            assert_eq!(cv, cx, "claims k={k} n={n}");
            assert_eq!(pv.layer_claims, px.layer_claims, "split values k={k} n={n}");
            assert_eq!(pv.layer_round_polys, px.layer_round_polys, "rounds k={k} n={n}");
            assert_eq!(cv.p, mle_eval_base(&pe, &cv.point));
            assert_eq!(cv.q, mle_eval(&qe, &cv.point));
        }
    }

    #[test]
    fn zero_denominator_rejected() {
        let (p, mut q) = random_inputs(3);
        q[5] = Ext::ZERO;
        assert!(FractionTree::new(p, q).is_err());
    }

    /// Full prove→verify walk: same challenges on both sides, and the final
    /// claims must equal the true input-table MLEs at the returned point.
    #[test]
    fn gkr_roundtrip_matches_input_mles() {
        for k in [1usize, 2, 3, 4, 6, 9] {
            let (p, q) = random_inputs(k);
            let tree = FractionTree::new(p.clone(), q.clone()).expect("build");

            let mut tp = MlTranscript::new(crate::MlHashFamily::Blake3);
            let (proof, prover_claims) = prove_fractional_sum(tree, &mut tp);

            let mut tv = MlTranscript::new(crate::MlHashFamily::Blake3);
            let verifier_claims = verify_fractional_sum(&proof, k, &mut tv).expect("verify");
            assert_eq!(prover_claims, verifier_claims, "k={k}");

            assert_eq!(verifier_claims.point.len(), k);
            assert_eq!(verifier_claims.p, mle_eval_base(&p, &verifier_claims.point), "numerator claim k={k}");
            assert_eq!(verifier_claims.q, mle_eval(&q, &verifier_claims.point), "denominator claim k={k}");
        }
    }

    /// Tampering with any message class must either fail in-walk or surface
    /// as final claims inconsistent with the true input MLEs.
    #[test]
    fn tampered_walk_rejected() {
        let k = 5;
        let (p, q) = random_inputs(k);
        let tree = FractionTree::new(p.clone(), q.clone()).expect("build");
        let (proof, _) = prove_fractional_sum(tree, &mut MlTranscript::new(crate::MlHashFamily::Blake3));

        let rejected = |proof: &FractionalSumcheckProof| -> bool {
            match verify_fractional_sum(proof, k, &mut MlTranscript::new(crate::MlHashFamily::Blake3)) {
                Err(_) => true,
                Ok(claims) => claims.p != mle_eval_base(&p, &claims.point) || claims.q != mle_eval(&q, &claims.point),
            }
        };

        let mut t1 = proof.clone();
        t1.p_out += Ext::ONE;
        assert!(rejected(&t1), "tampered p_out");

        let mut t2 = proof.clone();
        t2.q_out += Ext::ONE;
        assert!(rejected(&t2), "tampered q_out");

        let last = gkr_steps(k).len() - 1;
        let mut t3 = proof.clone();
        t3.layer_round_polys[last][0][3] += Ext::ONE;
        assert!(rejected(&t3), "tampered round polynomial");

        let mut t4 = proof.clone();
        t4.layer_claims[1][6] += Ext::ONE;
        assert!(rejected(&t4), "tampered split value");

        let mut t5 = proof.clone();
        t5.layer_claims[last][3] += Ext::ONE;
        assert!(rejected(&t5), "tampered input-layer split value");
    }
}
