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
//! The GKR walk starts from the output pair and, per layer, reduces claims
//! `p̃_d(r), q̃_d(r)` to claims on the next layer: batch with a challenge `λ`
//! and sumcheck
//!
//! `p̃_d(r) + λ·q̃_d(r) = Σ_{x∈{0,1}^d} eq(r,x)·[p(0,x)·q(1,x) + p(1,x)·q(0,x) + λ·q(0,x)·q(1,x)]`
//!
//! (tables at depth `d+1`). The eq factor is handled analytically: round
//! messages carry only the degree-2 factor `h` (evaluations at `1, 2`; `h(0)`
//! is recovered from the Gruen inter-round check `(1−rᵢ)·h(0) + rᵢ·h(1) =
//! claim`, exactly as the zerocheck). After the `d` rounds bind `ρ`, the
//! prover sends the four split values `p(0,ρ), p(1,ρ), q(0,ρ), q(1,ρ)`; a
//! fresh challenge `μ` interpolates them into single claims at `(μ, ρ)`.
//!
//! The walk terminates in MLE evaluation claims on the *input* tables at a
//! random point, which the caller discharges (for LogUp: an eq-weighted
//! sumcheck over the bus-term expressions, then the PCS opening).

use crate::eq::eq_evals;
use crate::error::MlError;
use crate::evaluator::{cone_instrs, eval_instr_list, eval_operand_cone, operand_eval, LeafSource, RowSource, Val};
use crate::hypercube::Ext;
use crate::ir::{AirIr, BusIr};
use crate::par::map_range;
use crate::sumcheck::interpolate_at;
use crate::transcript::MlTranscript;
use proofman_fields::{Field, Goldilocks};
use serde::{Deserialize, Serialize};

/// The layered fraction-addition circuit, fully materialized.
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
    /// `layers[d] = (p, q)`: a prefix of the `2^d` depth-`d` node values,
    /// for `d = 0` (output) `..= K−1`. Empty when `K = 0`.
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
        if input_q.iter().any(|q| q.is_zero()) {
            return Err(MlError::Malformed("fraction tree: zero denominator in the input layer".into()));
        }

        if n_vars == 0 {
            return Ok(Self { input_p, input_q, layers: Vec::new(), n_vars });
        }
        // A missing right sibling is 0/1: the merge passes the left one through.
        let n = input_p.len();
        let p = map_range(n.div_ceil(2), |i| match 2 * i + 1 < n {
            true => input_q[2 * i + 1] * input_p[2 * i] + input_q[2 * i] * input_p[2 * i + 1],
            false => Ext::from_base(input_p[2 * i]),
        });
        let q = map_range(n.div_ceil(2), |i| match 2 * i + 1 < n {
            true => input_q[2 * i] * input_q[2 * i + 1],
            false => input_q[2 * i],
        });
        Ok(Self { input_p, input_q, layers: build_up((p, q), n_vars), n_vars })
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

/// The layers above a given depth-`n_vars−1` layer, root first (stored prefixes;
/// a missing right sibling is `0/1`).
fn build_up(first: (Vec<Ext>, Vec<Ext>), n_vars: usize) -> Vec<(Vec<Ext>, Vec<Ext>)> {
    let mut layers = Vec::with_capacity(n_vars);
    layers.push(first);
    for _ in 1..n_vars {
        let (lp, lq) = layers.last().unwrap();
        let n = lp.len();
        let p = map_range(n.div_ceil(2), |i| match 2 * i + 1 < n {
            true => lp[2 * i] * lq[2 * i + 1] + lp[2 * i + 1] * lq[2 * i],
            false => lp[2 * i],
        });
        let q = map_range(n.div_ceil(2), |i| match 2 * i + 1 < n {
            true => lq[2 * i] * lq[2 * i + 1],
            false => lq[2 * i],
        });
        layers.push((p, q));
    }
    layers.reverse();
    layers
}

/// Prover messages of the GKR walk over a [`FractionTree`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FractionalSumcheckProof {
    /// The output fraction.
    pub p_out: Ext,
    pub q_out: Ext,
    /// `layer_round_polys[j][round] = [h(1), h(2)]` — Gruen round messages of
    /// the depth-`j` → depth-`j+1` sumcheck (`j` rounds at layer `j`).
    pub layer_round_polys: Vec<Vec<Vec<Ext>>>,
    /// `layer_claims[j] = [p(0,ρ), p(1,ρ), q(0,ρ), q(1,ρ)]` of the
    /// depth-`j+1` tables at the bound point `ρ`.
    pub layer_claims: Vec<[Ext; 4]>,
}

/// The claims the walk terminates in: MLE evaluations of the input
/// numerator/denominator tables at `point`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputClaims {
    pub point: Vec<Ext>,
    pub p: Ext,
    pub q: Ext,
}

/// The per-layer sumcheck oracle over the split (even/odd = `X₁ = 0/1`)
/// tables of one tree layer, with the eq factor handled analytically
/// (suffix tables + Gruen), as in `ZerocheckOracle`.
struct LayerOracle {
    p: PTables,
    q0: Vec<Ext>,
    q1: Vec<Ext>,
    lambda: Ext,
    eq_suffix: Vec<Ext>,
    /// Table length counting the virtual `0/1` tail the stored prefix omits.
    logical: usize,
}

/// Stored length of a table with `n` real entries and `logical` total: even
/// (whole pairs) and at least one at the end, padded with `pad`.
fn pad_table<T: Copy>(t: &mut Vec<T>, logical: usize, pad: T) {
    let n = t.len();
    let target = if logical <= 1 { 1 } else { (n + (n & 1)).min(logical) };
    t.resize(target, pad);
}

/// Even/odd split of a stored prefix, each half padded for a `logical`-long table.
fn split_padded<T: Copy + Send + Sync>(src: &[T], logical: usize, pad: T) -> (Vec<T>, Vec<T>) {
    let n = src.len().div_ceil(2);
    let at = |k: usize| if k < src.len() { src[k] } else { pad };
    let mut even = map_range(n, |i| at(2 * i));
    let mut odd = map_range(n, |i| at(2 * i + 1));
    pad_table(&mut even, logical, pad);
    pad_table(&mut odd, logical, pad);
    (even, odd)
}

/// Drop the eq factor's first variable: `e'[i] = e[2i] + e[2i+1]`.
fn fold_eq(eq_suffix: &mut Vec<Ext>) {
    let half = eq_suffix.len() / 2;
    for i in 0..half {
        eq_suffix[i] = eq_suffix[2 * i] + eq_suffix[2 * i + 1];
    }
    eq_suffix.truncate(half);
}

/// `fold_mle` over an even-length stored prefix.
fn fold_pairs(t: &mut Vec<Ext>, r: Ext) {
    let half = t.len() / 2;
    for i in 0..half {
        let (e0, e1) = (t[2 * i], t[2 * i + 1]);
        t[i] = e0 + (e1 - e0) * r;
    }
    t.truncate(half);
}

/// Numerator split tables: base field for the input layer until the first
/// `bind` (folding by an extension challenge promotes them).
enum PTables {
    Base(Vec<Goldilocks>, Vec<Goldilocks>),
    Ext(Vec<Ext>, Vec<Ext>),
}

impl LayerOracle {
    /// Oracle for the claim at `r` (`r.len() = depth − 1`) on the depth-`r.len()`
    /// layer, over the depth-`r.len()+1` tables of `tree`.
    fn new(tree: &FractionTree, r: &[Ext], lambda: Ext) -> Self {
        let depth = r.len() + 1;
        debug_assert!(depth <= tree.n_vars());
        let half = 1usize << r.len();
        let eq_suffix = if r.is_empty() { Vec::new() } else { eq_evals(&r[1..]) };

        let (p, (q0, q1)) = if depth == tree.n_vars() {
            let (p0, p1) = split_padded(&tree.input_p, half, Goldilocks::ZERO);
            (PTables::Base(p0, p1), split_padded(&tree.input_q, half, Ext::ONE))
        } else {
            let (lp, lq) = &tree.layers[depth];
            let (p0, p1) = split_padded(lp, half, Ext::ZERO);
            (PTables::Ext(p0, p1), split_padded(lq, half, Ext::ONE))
        };

        Self { p, q0, q1, lambda, eq_suffix, logical: half }
    }

    /// Evaluations `[h(0), h(1), h(2)]` of the degree-2 non-eq factor of the
    /// current round polynomial.
    fn round_evals(&self) -> [Ext; 3] {
        let pairs = self.q0.len() / 2;
        // Parallel reduction over the stored pairs; each chunk keeps a private
        // `h` and its eq mass (h[3]). value at X = 2 by linearity: v(2) = 2·v(1) − v(0)
        let partials = crate::par::map_chunks(pairs, |start, end| {
            let mut h = [Ext::ZERO; 4];
            h[3] = self.eq_suffix[start..end].iter().copied().sum();
            match &self.p {
                PTables::Base(p0, p1) => {
                    for i in start..end {
                        let w = self.eq_suffix[i];
                        let (a0, a1) = (p0[2 * i], p0[2 * i + 1]);
                        let (b0, b1) = (p1[2 * i], p1[2 * i + 1]);
                        let (c0, c1) = (self.q0[2 * i], self.q0[2 * i + 1]);
                        let (d0, d1) = (self.q1[2 * i], self.q1[2 * i + 1]);
                        let (a2, b2) = (a1 + a1 - a0, b1 + b1 - b0);
                        let (c2, d2) = (c1 + c1 - c0, d1 + d1 - d0);
                        h[0] += w * (d0 * a0 + c0 * b0 + self.lambda * (c0 * d0));
                        h[1] += w * (d1 * a1 + c1 * b1 + self.lambda * (c1 * d1));
                        h[2] += w * (d2 * a2 + c2 * b2 + self.lambda * (c2 * d2));
                    }
                }
                PTables::Ext(p0, p1) => {
                    for i in start..end {
                        let w = self.eq_suffix[i];
                        let (a0, a1) = (p0[2 * i], p0[2 * i + 1]);
                        let (b0, b1) = (p1[2 * i], p1[2 * i + 1]);
                        let (c0, c1) = (self.q0[2 * i], self.q0[2 * i + 1]);
                        let (d0, d1) = (self.q1[2 * i], self.q1[2 * i + 1]);
                        let (a2, b2) = (a1 + a1 - a0, b1 + b1 - b0);
                        let (c2, d2) = (c1 + c1 - c0, d1 + d1 - d0);
                        h[0] += w * (a0 * d0 + b0 * c0 + self.lambda * (c0 * d0));
                        h[1] += w * (a1 * d1 + b1 * c1 + self.lambda * (c1 * d1));
                        h[2] += w * (a2 * d2 + b2 * c2 + self.lambda * (c2 * d2));
                    }
                }
            }
            h
        });
        let mut h = [Ext::ZERO; 4];
        for p in partials {
            for (hx, px) in h.iter_mut().zip(p.iter()) {
                *hx += *px;
            }
        }
        // Virtual 0/1 pairs give λ·w at every X; their eq mass is 1 − stored mass.
        let tail = self.lambda * (Ext::ONE - h[3]);
        [h[0] + tail, h[1] + tail, h[2] + tail]
    }

    fn bind(&mut self, r: Ext) {
        // The four tables fold in parallel; each fold streams sequentially.
        self.logical /= 2;
        let logical = self.logical;
        let Self { p, q0, q1, eq_suffix, .. } = self;
        crate::par::join(
            || match p {
                // First bind: folding base tables by an extension challenge yields
                // extension tables, so subsequent rounds run in `Ext`.
                PTables::Base(p0, p1) => {
                    let promote = |t: &[Goldilocks]| -> Vec<Ext> {
                        let half = t.len() / 2;
                        let mut v: Vec<Ext> =
                            (0..half).map(|i| Ext::from_base(t[2 * i]) + r * (t[2 * i + 1] - t[2 * i])).collect();
                        pad_table(&mut v, logical, Ext::ZERO);
                        v
                    };
                    let (e0, e1) = crate::par::join(|| promote(p0), || promote(p1));
                    *p = PTables::Ext(e0, e1);
                }
                PTables::Ext(p0, p1) => {
                    let fold = |t: &mut Vec<Ext>| {
                        fold_pairs(t, r);
                        pad_table(t, logical, Ext::ZERO);
                    };
                    crate::par::join(|| fold(p0), || fold(p1));
                }
            },
            || {
                let fold = |t: &mut Vec<Ext>| {
                    fold_pairs(t, r);
                    pad_table(t, logical, Ext::ONE);
                };
                crate::par::join(|| fold(q0), || fold(q1));
            },
        );
        fold_eq(eq_suffix);
    }

    /// The split values `[p(0,ρ), p(1,ρ), q(0,ρ), q(1,ρ)]` once every round
    /// variable has been bound (tables of length 1).
    fn final_values(&self) -> [Ext; 4] {
        debug_assert_eq!(self.q0.len(), 1);
        match &self.p {
            PTables::Base(p0, p1) => [Ext::from_base(p0[0]), Ext::from_base(p1[0]), self.q0[0], self.q1[0]],
            PTables::Ext(p0, p1) => [p0[0], p1[0], self.q0[0], self.q1[0]],
        }
    }
}

/// Run the GKR walk over `tree`, producing the proof and the input-layer
/// evaluation claims. Transcript order per layer `j = 0..K`: sample `λ`;
/// `j` Gruen rounds (absorb `[h(1), h(2)]`, sample the round challenge);
/// absorb the four split values; sample `μ`. The output pair is absorbed
/// up front so every challenge binds it.
pub fn prove_fractional_sum(
    tree: &FractionTree,
    transcript: &mut MlTranscript,
) -> (FractionalSumcheckProof, InputClaims) {
    let k = tree.n_vars();
    let (p_out, q_out) = tree.output();
    transcript.absorb_ext(&p_out);
    transcript.absorb_ext(&q_out);

    let mut layer_round_polys = Vec::with_capacity(k);
    let mut layer_claims = Vec::with_capacity(k);
    let mut point: Vec<Ext> = Vec::new();
    let (mut claim_p, mut claim_q) = (p_out, q_out);

    for j in 0..k {
        let lambda = transcript.challenge();
        let mut oracle = LayerOracle::new(tree, &point, lambda);

        let mut rounds = Vec::with_capacity(j);
        let mut rho = Vec::with_capacity(j);
        for _ in 0..j {
            let evals = oracle.round_evals();
            let sent = evals[1..].to_vec();
            transcript.absorb_exts(&sent);
            let ch = transcript.challenge();
            oracle.bind(ch);
            rounds.push(sent);
            rho.push(ch);
        }

        let vals = oracle.final_values();
        transcript.absorb_exts(&vals);
        let mu = transcript.challenge();
        let [p0, p1, q0, q1] = vals;
        claim_p = p0 + mu * (p1 - p0);
        claim_q = q0 + mu * (q1 - q0);

        // The next claim point: the split variable is X₁, so μ is prepended.
        let mut next = Vec::with_capacity(j + 1);
        next.push(mu);
        next.extend(rho);
        point = next;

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
    if proof.layer_round_polys.len() != n_vars || proof.layer_claims.len() != n_vars {
        return Err(MlError::Malformed(format!("fractional sumcheck: expected {n_vars} layers")));
    }
    if proof.q_out.is_zero() {
        return Err(MlError::Malformed("fractional sumcheck: zero output denominator".into()));
    }

    transcript.absorb_ext(&proof.p_out);
    transcript.absorb_ext(&proof.q_out);

    let mut point: Vec<Ext> = Vec::new();
    let (mut claim_p, mut claim_q) = (proof.p_out, proof.q_out);

    for j in 0..n_vars {
        let lambda = transcript.challenge();
        let mut claim = claim_p + lambda * claim_q;

        let rounds = &proof.layer_round_polys[j];
        if rounds.len() != j {
            return Err(MlError::Malformed(format!("fractional sumcheck layer {j}: expected {j} rounds")));
        }
        let mut rho = Vec::with_capacity(j);
        for (i, sent) in rounds.iter().enumerate() {
            if sent.len() != 2 {
                return Err(MlError::Malformed(format!(
                    "fractional sumcheck layer {j} round {i}: expected 2 evaluations"
                )));
            }
            transcript.absorb_exts(sent);
            let ch = transcript.challenge();
            // Gruen: sent[0] = h(1); recover h(0) = (claim − rᵢ·h(1)) / (1 − rᵢ).
            let ri = point[i];
            let h0 = (claim - ri * sent[0]) * (Ext::ONE - ri).inverse();
            claim = interpolate_at(&[h0, sent[0], sent[1]], ch);
            rho.push(ch);
        }

        // Final check of the layer sumcheck: the eq factor is absorbed by the
        // Gruen rounds, so the claim equals the batched merge on the split values.
        let [p0, p1, q0, q1] = proof.layer_claims[j];
        if claim != p0 * q1 + p1 * q0 + lambda * (q0 * q1) {
            return Err(MlError::FinalCheck(format!(
                "fractional sumcheck layer {j}: claim inconsistent with split values"
            )));
        }

        transcript.absorb_exts(&proof.layer_claims[j]);
        let mu = transcript.challenge();
        claim_p = p0 + mu * (p1 - p0);
        claim_q = q0 + mu * (q1 - q0);

        let mut next = Vec::with_capacity(j + 1);
        next.push(mu);
        next.extend(rho);
        point = next;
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
    bus: &'a BusIr,
    witness: &'a [Vec<Vec<Goldilocks>>],
    consts: &'a [Vec<Goldilocks>],
    customs: &'a [Vec<Vec<Goldilocks>>],
    publics: &'a [Goldilocks],
    challenges: &'a [Ext],
    air_values: &'a [Ext],
    airgroup_values: Vec<Ext>,
    proof_values: &'a [Ext],
    cones: Vec<Vec<usize>>,
}

impl BusLeaves<'_> {
    /// The real (non-padding) leaves, term-major.
    fn materialize(&self) -> Result<(Vec<Goldilocks>, Vec<Ext>), MlError> {
        let n = self.bus.terms.len() << self.ir.n_bits;
        let mut p = vec![Goldilocks::ZERO; n];
        let mut q = vec![Ext::ONE; n];
        const CHUNK: usize = 1 << 10;
        crate::par::try_zip_chunks_mut(&mut p, &mut q, CHUNK, |ci, pc, qc| {
            let mut temps = Vec::new();
            for (k, (pk, qk)) in pc.iter_mut().zip(qc.iter_mut()).enumerate() {
                (*pk, *qk) = self.leaf(ci * CHUNK + k, &mut temps)?;
            }
            Ok(())
        })?;
        Ok((p, q))
    }

    fn leaf(&self, idx: usize, temps: &mut Vec<Val>) -> Result<(Goldilocks, Ext), MlError> {
        let n_rows = 1usize << self.ir.n_bits;
        let (t, row) = (idx >> self.ir.n_bits, idx & (n_rows - 1));
        let src = RowSource {
            witness: self.witness,
            consts: self.consts,
            customs: self.customs,
            publics: self.publics,
            challenges: self.challenges,
            air_values: self.air_values,
            airgroup_values: &self.airgroup_values,
            proof_values: self.proof_values,
            row,
            n_rows,
        };
        eval_instr_list(self.ir, &src, temps, &self.cones[t]);
        let term = &self.bus.terms[t];
        // Numerators are `±sel`/`mul`: base-field values, possibly carried as a
        // base-embedded extension element (e.g. a selector reading an air value).
        let num = match operand_eval(self.ir, &src, temps, &term.num) {
            Val::B(x) => x,
            Val::E(e) if e.value[1].is_zero() && e.value[2].is_zero() => e.value[0],
            Val::E(_) => return Err(MlError::Unsupported("bus term numerator must be a base-field value".into())),
        };
        let den = operand_eval(self.ir, &src, temps, &term.den).to_ext();
        if den.is_zero() {
            return Err(MlError::Malformed("fraction tree: zero denominator in the input layer".into()));
        }
        Ok((num, den))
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

/// Prover-side bus context, built (transcript-free) before the PIOP phases so
/// the result airgroup value is fixed prior to any absorption that reads it.
pub struct BusProver {
    tree: FractionTree,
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
        let cones = bus.terms.iter().map(|t| cone_instrs(ir, [&t.num, &t.den])).collect();
        let leaves = BusLeaves {
            ir,
            bus,
            witness,
            consts,
            customs,
            publics,
            challenges,
            air_values,
            airgroup_values: airgroup_values.to_vec(),
            proof_values,
            cones,
        };
        let (p, q) = leaves.materialize()?;
        let tree = FractionTree::new_padded(p, q, bus_layout(bus).1 + ir.n_bits as usize)?;
        let (s_num, s_den) =
            eval_scalar_fraction(ir, bus, publics, challenges, air_values, airgroup_values, proof_values)?;
        let (p_out, q_out) = tree.output();
        let result = p_out * q_out.inverse() + s_num * s_den.inverse();
        Ok(Self { tree, result })
    }

    /// Run the GKR walk and draw the input-layer batching `μ`; the input claim is
    /// discharged by the fused zerocheck at `u_row`.
    pub fn prove(&self, ir: &AirIr, bus: &BusIr, transcript: &mut MlTranscript) -> (BusProof, BusInput) {
        debug_assert_eq!(self.tree.n_vars(), bus_layout(bus).1 + ir.n_bits as usize);
        let (fractional, input_claims) = prove_fractional_sum(&self.tree, transcript);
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
            let (pv, cv) = prove_fractional_sum(&virt, &mut MlTranscript::new(fam));
            let (px, cx) = prove_fractional_sum(&expl, &mut MlTranscript::new(fam));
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
        for k in [1usize, 2, 3, 6, 9] {
            let (p, q) = random_inputs(k);
            let tree = FractionTree::new(p.clone(), q.clone()).expect("build");

            let mut tp = MlTranscript::new(crate::MlHashFamily::Blake3);
            let (proof, prover_claims) = prove_fractional_sum(&tree, &mut tp);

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
        let (proof, _) = prove_fractional_sum(&tree, &mut MlTranscript::new(crate::MlHashFamily::Blake3));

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

        let mut t3 = proof.clone();
        t3.layer_round_polys[k - 1][0][0] += Ext::ONE;
        assert!(rejected(&t3), "tampered round polynomial");

        let mut t4 = proof.clone();
        t4.layer_claims[2][1] += Ext::ONE;
        assert!(rejected(&t4), "tampered split value");

        let mut t5 = proof.clone();
        t5.layer_claims[k - 1][3] += Ext::ONE;
        assert!(rejected(&t5), "tampered input-layer split value");
    }
}
