// STIR verification (Arnon, Chiesa, Fenzi, Yogev — ePrint 2024/390, Construction 5.2): the
// native-Rust twin of the C++ verifier in `pil2-stark/src/starkpil/stir/stir.hpp` plus the STARK
// glue of `stark_verify.hpp`.
//
// Split like the C++ side: `stir_verify` is the STIR argument alone — it replays the transcript
// from right after the challenges that defined f_0, re-derives every query index, and hands each
// round-1 claim about f_0 to a caller-supplied check. `stark_verify` (stark.rs) records those claims
// through `stir_f0_claims` and compares them against the recomputed DEEP polynomial, as it does
// FRI's first layer.
//
// Two deliberate mirrors of the C++ verifier:
//  - Âns_i is taken from the proof (`ansCoeffs`) and checked to interpolate G_i at one random
//    point ρ_i through the shake polynomial `shakeCoeffs` (step 2(f) in stir.hpp) — never
//    interpolated here. Both hints are absorbed, zero padding included, before ρ_i is squeezed.
//  - r_out is squeezed once; a proof whose r_out lands in L_i is rejected (the prover aborts
//    there), the same single-squeeze rule as the recursion circuit.

use alloc::vec;
use alloc::vec::Vec;

#[allow(unused)]
use num_traits::Float;

use proofman_fields::{verify_fold, verify_mt, CubicExtensionField, Field, Goldilocks, Hash, TranscriptLike};

use super::layout::{last_level_ok, last_level_words, merkle_proof_levels, sibling_words, Reader};
use super::replay::{stir_transcript, StirTranscript};

type E3 = CubicExtensionField<Goldilocks>;

fn e3_zero() -> E3 {
    CubicExtensionField { value: [Goldilocks::ZERO, Goldilocks::ZERO, Goldilocks::ZERO] }
}

fn e3_one() -> E3 {
    CubicExtensionField { value: [Goldilocks::ONE, Goldilocks::ZERO, Goldilocks::ZERO] }
}

/// Embed a base-field element into F = Goldilocks³.
fn embed(x: Goldilocks) -> E3 {
    CubicExtensionField { value: [x, Goldilocks::ZERO, Goldilocks::ZERO] }
}

/// Parameters of one STIR execution plus the commitment geometry it shares with the STARK —
/// the counterpart of the C++ `StirParams`.
#[derive(Clone, Debug)]
pub struct StirParams {
    /// kᵢ in bits: iteration i folds by 2^{kᵢ} (length M).
    pub folding_factors: Vec<u64>,
    /// log₂ dᵢ, the degree bound of fᵢ (length M+1; the last entry bounds the final polynomial).
    pub log_degrees: Vec<u64>,
    /// log₂|Lᵢ|, the evaluation domain of fᵢ (length M+1).
    pub log_domain_sizes: Vec<u64>,
    /// tᵢ: shift queries into fᵢ (length M).
    pub num_queries: Vec<u64>,
    /// Grinding bits on iteration i+1's query message (length M).
    pub grinding_bits_queries: Vec<u64>,
    pub arity: u64,
    pub last_level_verification: u64,
}

impl StirParams {
    /// M, the number of iterations.
    pub fn m(&self) -> usize {
        self.folding_factors.len()
    }

    /// The schedule invariants of Construction 5.2 — the checks of the C++ `Parameters::validate`,
    /// returning false instead of asserting (the schedule is codegen-time data, but the verifier
    /// must not misbehave on a corrupted build).
    pub fn validate(&self) -> bool {
        let m = self.m();
        if m < 1
            || self.log_degrees.len() != m + 1
            || self.log_domain_sizes.len() != m + 1
            || self.num_queries.len() != m
            || self.grinding_bits_queries.len() != m
        {
            v_error!("STIR parameters have inconsistent lengths");
            return false;
        }
        for i in 0..m {
            let k = self.folding_factors[i];
            if k < 1
                || self.log_degrees[i + 1] + k != self.log_degrees[i]
                || self.log_domain_sizes[i + 1] + 1 != self.log_domain_sizes[i]
                || self.log_degrees[i] >= self.log_domain_sizes[i]
                || self.log_degrees[i + 1] > self.log_domain_sizes[i] - k
            {
                v_error!("STIR schedule is invalid at iteration {}", i);
                return false;
            }
            // Remark 5.3: Lᵢ^{kᵢ} ∩ Lᵢ₊₁ = ∅, so Fill is never needed. The cosets
            // shift^{kᵢ}·⟨ω⟩ and shift·⟨ω⟩ meet iff shift^{kᵢ−1} lies in the larger subgroup.
            let shift = Goldilocks::new(Goldilocks::SHIFT);
            let ratio = shift.exp_u64((1u64 << k) - 1);
            let log_max = core::cmp::max(self.log_domain_sizes[i] - k, self.log_domain_sizes[i + 1]);
            if ratio.exp_power_of_2(log_max as usize) == Goldilocks::ONE {
                v_error!("STIR domains are not disjoint at iteration {} (Remark 5.3)", i);
                return false;
            }
            if self.grinding_bits_queries[i] >= 64 {
                v_error!("STIR grinding bits out of range at iteration {}", i);
                return false;
            }
        }
        self.log_degrees[m] <= self.log_domain_sizes[m]
    }
}

/// The parsed STIR section of a flat proof buffer, in `proof2pointer` order.
pub struct StirSection {
    /// Roots of T_0..T_{M−1}. Unlike FRI, the first one is a commitment of its own (to f_0).
    pub roots: Vec<[Goldilocks; 4]>,
    /// `cosets[i][q]`: the opened coset of T_i at query q, 2^{kᵢ} extension elements flat.
    pub cosets: Vec<Vec<Vec<Goldilocks>>>,
    /// `siblings[i][q]`: the Merkle path of that opening, levels flat (`sibling_words` each).
    pub siblings: Vec<Vec<Vec<Goldilocks>>>,
    /// `last_levels[i]`: the published bottom level of T_i (empty when lastLevelVerification = 0).
    pub last_levels: Vec<Vec<Goldilocks>>,
    /// β_{i,1}, i = 1..M−1 (s = 1).
    pub betas: Vec<E3>,
    /// p, as d_M coefficients.
    pub final_pol: Vec<E3>,
    /// One grinding nonce per query message.
    pub nonces: Vec<u64>,
    /// ans_coeffs[i−1]: the coefficients of Âns_i, i = 1..M−1, zero-padded to s + t_{i−1}.
    pub ans_coeffs: Vec<Vec<E3>>,
    /// shake_coeffs[i−1]: the coefficients of the shake polynomial Sh_i, same padding.
    pub shake_coeffs: Vec<Vec<E3>>,
}

/// Walk the STIR section out of `proof` starting at `*p`, which the caller has length-checked
/// against `stir_section_size_words`.
pub fn parse_stir_section(proof: &[u64], p: &mut usize, params: &StirParams) -> StirSection {
    let mut r = Reader::new(proof, *p);
    let section = read_stir_section(&mut r, params, true);
    *p = r.p;
    section
}

/// [`parse_stir_section`] from a [`Reader`]; without `with_siblings` the Merkle paths are stepped over, `siblings`
/// empty.
pub(crate) fn read_stir_section(r: &mut Reader, params: &StirParams, with_siblings: bool) -> StirSection {
    let m = params.m();
    let roots = r.roots(m);
    let (mut cosets, mut siblings, mut last_levels) = (Vec::new(), Vec::new(), Vec::new());
    for i in 0..m {
        let t = params.num_queries[i] as usize;
        cosets.push(r.blocks(t, (1usize << params.folding_factors[i]) * 3, true));
        let log_leaves = params.log_domain_sizes[i] - params.folding_factors[i];
        let n_levels = merkle_proof_levels(log_leaves, params.arity, params.last_level_verification);
        let path = r.blocks(t, n_levels * sibling_words(params.arity), with_siblings);
        if with_siblings {
            siblings.push(path);
        }
        last_levels.push(r.gl(last_level_words(params.arity, params.last_level_verification)));
    }
    let betas = r.e3s(m - 1);
    let final_pol = r.e3s(1 << params.log_degrees[m]);
    let nonces = (0..m).map(|_| r.word()).collect();
    // Âns, then Sh: per iteration i = 1 … M−1, s + t_{i−1} coefficients.
    let mut hints = || (1..m).map(|i| r.e3s(1 + params.num_queries[i - 1] as usize)).collect::<Vec<_>>();
    let ans_coeffs = hints();
    let shake_coeffs = hints();
    StirSection { roots, cosets, siblings, last_levels, betas, final_pol, nonces, ans_coeffs, shake_coeffs }
}

// ---------------------------------------------------------------------------------------------
// The polynomial arithmetic (`stir_math.hpp`)
// ---------------------------------------------------------------------------------------------

/// Horner at a base-field point: each step is three base products, not an extension product.
fn eval_pol_base(coeffs: &[E3], x: Goldilocks) -> E3 {
    let mut out = e3_zero();
    for c in coeffs.iter().rev() {
        out = out * x + *c;
    }
    out
}

/// The coefficients of ∏_{a∈points}(X − a), lowest degree first.
fn vanishing_poly(points: &[E3]) -> Vec<E3> {
    let mut v = vec![e3_one()];
    for a in points {
        // v ← v·(X − a): descending so v[m] is still the old value when it moves up.
        v.push(e3_zero());
        for m in (1..v.len()).rev() {
            v[m] = v[m - 1] - v[m] * *a;
        }
        v[0] = e3_zero() - v[0] * *a;
    }
    v
}

/// Horner evaluation of Σⱼ coeffs[j]·Xʲ at x ∈ F.
fn eval_pol_e3(coeffs: &[E3], x: E3) -> E3 {
    let mut out = e3_zero();
    for c in coeffs.iter().rev() {
        out = out * x + *c;
    }
    out
}

/// Σ_{j=0}^{e} yʲ, in closed form (1 − y^{e+1}) / (1 − y) unless y = 1.
fn geometric_sum(y: E3, e: u64) -> E3 {
    let one = e3_one();
    if y == one {
        return embed(Goldilocks::new(e + 1));
    }
    (one - y.pow(e + 1)) * (one - y).inverse()
}

/// The coefficients of Âns, the unique polynomial of degree < |S| with Âns(a) = Ans(a) for all
/// a ∈ S (Newton interpolation, O(|S|²)). The points are distinct: `QuotientContext::add` dedups.
#[cfg(test)]
fn interpolate(points: &[E3], values: &[E3]) -> Vec<E3> {
    let n = points.len();
    let mut coeffs = vec![e3_zero(); n];
    if n == 0 {
        return coeffs;
    }

    // Newton divided differences: c[j] = Ans[a_0, …, a_j].
    let mut c: Vec<E3> = values.to_vec();
    for level in 1..n {
        for j in (level..n).rev() {
            let num = c[j] - c[j - 1];
            let den = points[j] - points[j - level];
            c[j] = num * den.inverse();
        }
    }

    // Newton form → monomial coefficients, Horner-style from the top:
    //   Âns = c_0 + (X − a_0)(c_1 + (X − a_1)(c_2 + …))
    // Starting from P = c_{n−1}, repeat P ← P·(X − a_j) + c_j for j = n−2 down to 0.
    coeffs[0] = c[n - 1];
    for (deg, j) in (0..n - 1).rev().enumerate() {
        let a = points[j];
        // P·(X − a): descending m so coeffs[m] is still the old value when it is moved up.
        for m in (0..=deg).rev() {
            let lo = coeffs[m];
            coeffs[m + 1] += lo;
            coeffs[m] = e3_zero() - lo * a;
        }
        coeffs[0] += c[j];
    }
    coeffs
}

/// (G, Ans, r_comb) of one iteration: everything step 2(e) of Construction 5.2 needs in order to
/// turn a value of the committed gᵢ into the corresponding value of the virtual
///   fᵢ = DegCor(dᵢ, r_comb, Quotient(gᵢ, Gᵢ, Ansᵢ, Fillᵢ), dᵢ − |Gᵢ|).
struct QuotientContext {
    points: Vec<E3>,
    values: Vec<E3>,
    ans_coeffs: Vec<E3>,
    /// ∏_{a∈G}(X − a) expanded, set with Âns: `apply` then evaluates it per point in O(|G|) base
    /// products instead of multiplying |G| extension factors.
    vanishing: Vec<E3>,
    r_comb: E3,
}

impl QuotientContext {
    fn new() -> Self {
        QuotientContext {
            points: Vec::new(),
            values: Vec::new(),
            ans_coeffs: Vec::new(),
            vanishing: Vec::new(),
            r_comb: e3_zero(),
        }
    }

    fn size(&self) -> usize {
        self.points.len()
    }

    fn reset(&mut self, r_comb: E3) {
        self.points.clear();
        self.values.clear();
        self.ans_coeffs.clear();
        self.vanishing.clear();
        self.r_comb = r_comb;
    }

    /// G is a set: the shift queries are sampled with replacement, so a repeated point is
    /// dropped. Prover and verifier must apply the same rule.
    fn add(&mut self, pt: E3, val: E3) {
        if self.points.contains(&pt) {
            return;
        }
        self.points.push(pt);
        self.values.push(val);
    }

    #[cfg(test)]
    fn build(&mut self) {
        self.ans_coeffs = interpolate(&self.points, &self.values);
        self.vanishing = vanishing_poly(&self.points);
    }

    /// Âns from the prover's hint: its first |G| coefficients. The caller checks the padding
    /// beyond |G| and, through `check_shake`, that the hint interpolates G.
    fn set_ans(&mut self, coeffs: &[E3]) {
        self.ans_coeffs = coeffs[..self.size()].to_vec();
        self.vanishing = vanishing_poly(&self.points);
    }

    /// The shake check (stir_math.hpp `checkShake`): with the prover's Âns and Sh, at the random ρ
    ///   Sh(ρ) = Σ_{(a,y)∈G} (Âns(ρ) − y) / (ρ − a).
    /// Sh = Σ (Âns − y)/(X − a) is a polynomial exactly when Âns(a) = y on all of G; otherwise the
    /// right-hand side is a proper rational function no polynomial agrees with on more than
    /// |G| + deg Sh points. Fails rather than dividing by zero when ρ ∈ G.
    fn check_shake(&self, shake: &[E3], rho: E3) -> bool {
        let ans_rho = eval_pol_e3(&self.ans_coeffs, rho);
        let lhs = eval_pol_e3(shake, rho);
        let mut rhs = e3_zero();
        for (a, y) in self.points.iter().zip(&self.values) {
            let den = rho - *a;
            if den == e3_zero() {
                return false;
            }
            rhs += (ans_rho - *y) * den.inverse();
        }
        lhs == rhs
    }

    ///   fᵢ(x) = ( (gᵢ(x) − Âns(x)) / ∏_{a∈G}(x − a) ) · Σ_{j=0}^{|G|} (r_comb·x)ʲ.
    /// The denominator is non-zero because G ∩ L = ∅ for every domain this runs on: the
    /// out-of-domain samples are rejected if they land in Lᵢ and the shift queries live in
    /// Lᵢ₋₁^{kᵢ₋₁}, disjoint from Lᵢ by Remark 5.3 (checked in `validate`).
    fn apply(&self, gx: E3, x: Goldilocks) -> E3 {
        let ans = eval_pol_base(&self.ans_coeffs, x);
        let denom = eval_pol_base(&self.vanishing, x);
        // geometric_sum's own division folded into this one: a single inversion.
        let y = self.r_comb * x;
        let one = e3_one();
        if y == one {
            return (gx - ans) * denom.inverse() * geometric_sum(y, self.size() as u64);
        }
        (gx - ans) * (one - y.pow(self.size() as u64 + 1)) * (denom * (one - y)).inverse()
    }
}

/// The g-th point of Lᵢ = shift·⟨ω⟩ with |Lᵢ| = 2^{log_size} (shift = 7 for every Lᵢ).
fn domain_point(shift: Goldilocks, log_size: u64, g: u64) -> Goldilocks {
    shift * Goldilocks::new(Goldilocks::W[log_size as usize]).exp_u64(g)
}

/// Whether the extension element x lies in shift·⟨ω⟩ (only base-field elements can):
/// x ∈ shift·⟨ω_n⟩ ⇔ (x / shift)^{2ⁿ} = 1.
fn domain_contains(shift: Goldilocks, log_size: u64, x: E3) -> bool {
    if x.value[1] != Goldilocks::ZERO || x.value[2] != Goldilocks::ZERO {
        return false;
    }
    let y = x.value[0] * shift.inverse();
    y.exp_power_of_2(log_size as usize) == Goldilocks::ONE
}

// ---------------------------------------------------------------------------------------------
// The STIR argument (`STIR::verify`)
// ---------------------------------------------------------------------------------------------

/// Whether `nonce` grinds iteration i's query message (the prover's `sampleShiftQueries`).
fn check_query_grinding<GrindingHash: Hash<Goldilocks>>(params: &StirParams, i: usize, query: &E3, nonce: u64) -> bool {
    if !proofman_fields::grinding_ok::<Goldilocks, GrindingHash>(
        &query.value,
        Goldilocks::new(nonce),
        params.grinding_bits_queries[i - 1],
    ) {
        v_error!("Invalid grinding in STIR iteration {}", i);
        return false;
    }
    true
}

/// Read query q of iteration i out of T_{i−1} and recompute
///   Ansᵢ(r_shift) = Fold(fᵢ₋₁, kᵢ₋₁, r_foldᵢ₋₁)(r_shift).
///
/// The leaf holds the kᵢ₋₁ preimages of r_shift. For i = 1 (`prev_ctx` = None) those are values
/// of f_0 directly and the claim at the query's own member is handed to `check_f0`; for i ≥ 2
/// they are values of the committed gᵢ₋₁, and the virtual fᵢ₋₁ is obtained pointwise with
/// ctx[i−1] — this is where a prover that committed a gᵢ₋₁ disagreeing with Ansᵢ₋₁ produces a
/// non-low-degree fᵢ₋₁ and is caught downstream.
#[allow(clippy::too_many_arguments)]
fn fold_at_query<LeafHash, CompressionHash>(
    section: &StirSection,
    params: &StirParams,
    prev_ctx: Option<&QuotientContext>,
    i: usize,
    q: usize,
    raw: u64,
    r_fold: E3,
    check_f0: &mut dyn FnMut(usize, u64, E3) -> bool,
    proven: Option<&[u64]>,
) -> Option<E3>
where
    LeafHash: Hash<Goldilocks>,
    CompressionHash: Hash<Goldilocks>,
{
    let tree = i - 1;
    let log_k = params.folding_factors[tree];
    let log_l_prev = params.log_domain_sizes[tree];
    let n_leaves = 1u64 << (log_l_prev - log_k);
    let leaf = raw % n_leaves;
    let vals = &section.cosets[tree][q];

    // `proven`: the multiproof check already bound T_{i−1}'s openings to its root; this pins its
    // leaf indices to ours.
    let opened = match proven {
        Some(ix) => ix.get(q) == Some(&leaf),
        None => verify_mt::<Goldilocks, LeafHash, CompressionHash>(
            &section.roots[tree],
            &section.last_levels[tree],
            &section.siblings[tree][q],
            leaf,
            vals,
            params.arity,
            params.last_level_verification,
        ),
    };
    if !opened {
        v_error!("Merkle verification of T_{} failed at query {}", tree, q);
        return None;
    }

    let shift = Goldilocks::new(Goldilocks::SHIFT);
    let folded = if let Some(ctx) = prev_ctx {
        // Member j of the leaf is fᵢ₋₁'s domain index leaf + j·nLeaves — `commit`'s coset layout.
        let k = 1usize << log_k;
        let mut fvals = vec![Goldilocks::ZERO; k * 3];
        for j in 0..k {
            let x = domain_point(shift, log_l_prev, leaf + j as u64 * n_leaves);
            let gx = CubicExtensionField { value: [vals[j * 3], vals[j * 3 + 1], vals[j * 3 + 2]] };
            let fx = ctx.apply(gx, x);
            fvals[j * 3..j * 3 + 3].copy_from_slice(&fx.value);
        }
        fold_coset(log_l_prev, log_k, r_fold, leaf, &fvals)
    } else {
        // f_0 is not the prover's to choose: hand the value at the query's own member (not the
        // coset representative — see stir.hpp on why) to the caller's cross-check.
        let member = (raw / n_leaves) as usize;
        let claim = CubicExtensionField { value: [vals[member * 3], vals[member * 3 + 1], vals[member * 3 + 2]] };
        if !check_f0(q, raw, claim) {
            v_error!("f_0 cross-check failed at query {}", q);
            return None;
        }
        fold_coset(log_l_prev, log_k, r_fold, leaf, vals)
    };
    Some(folded)
}

/// Fold(f, 2^{log_k}, r) at the coset of leaf `m` of L = 7·⟨ω⟩, |L| = 2^{log_l} — the C++
/// `foldCoset`. `verify_fold` with prev_bits = n_bits_ext is exactly it: the shift-squaring
/// loop degenerates and it INTTs the coset and Horner-evaluates at r·(7·ω^m)⁻¹.
fn fold_coset(log_l: u64, log_k: u64, r: E3, m: u64, coset: &[Goldilocks]) -> E3 {
    let v = verify_fold(log_l, log_l - log_k, log_l, r, m, coset);
    CubicExtensionField { value: [v[0], v[1], v[2]] }
}

/// Verify the STIR argument alone: `transcript` must be in the state the prover received it in,
/// right after the challenges that defined f_0. `check_f0` is called once per round-1 query (in
/// query order) with a uniform index of L_0 and the value T_0's leaf claims for that point;
/// returning false rejects. The STARK verifier records the claims and checks them against the
/// recomputed DEEP polynomial afterwards; a self-contained test can compare directly.
pub fn stir_verify<LeafHash, CompressionHash, TranscriptT, GrindingHash>(
    transcript: &mut TranscriptT,
    section: &StirSection,
    params: &StirParams,
    check_f0: &mut dyn FnMut(usize, u64, E3) -> bool,
) -> bool
where
    LeafHash: Hash<Goldilocks>,
    CompressionHash: Hash<Goldilocks>,
    TranscriptT: TranscriptLike<Goldilocks>,
    GrindingHash: Hash<Goldilocks>,
{
    if !params.validate() {
        return false;
    }
    let challenges = stir_transcript(
        transcript,
        params,
        &section.roots,
        &section.betas,
        &section.ans_coeffs,
        &section.shake_coeffs,
        &section.final_pol,
        &section.nonces,
    );
    stir_verify_impl::<LeafHash, CompressionHash, GrindingHash>(section, params, &challenges, check_f0, None)
}

/// [`stir_verify`] given the STIR rounds' challenges, with `proven[i]` the leaves of T_i a multiproof
/// expansion already checked.
fn stir_verify_impl<LeafHash, CompressionHash, GrindingHash>(
    section: &StirSection,
    params: &StirParams,
    challenges: &StirTranscript,
    check_f0: &mut dyn FnMut(usize, u64, E3) -> bool,
    proven: Option<&[Vec<u64>]>,
) -> bool
where
    LeafHash: Hash<Goldilocks>,
    CompressionHash: Hash<Goldilocks>,
    GrindingHash: Hash<Goldilocks>,
{
    if !params.validate() {
        return false;
    }
    if proven.is_some_and(|p| p.len() != params.m()) {
        return false;
    }
    let m = params.m();
    let shift = Goldilocks::new(Goldilocks::SHIFT);

    // With a published bottom level, the root must be the reduction of that level: check it once
    // per tree, before anything is read out of it.
    for i in 0..m {
        let n_leaves = 1u64 << (params.log_domain_sizes[i] - params.folding_factors[i]);
        if !last_level_ok::<CompressionHash>(
            &section.roots[i],
            &section.last_levels[i],
            n_leaves,
            params.arity,
            params.last_level_verification,
        ) {
            v_error!("Root of T_{} does not match its published last level", i);
            return false;
        }
    }

    // ctx[i] is iteration i's (Gᵢ, Ansᵢ, r_combᵢ): what turns an opened value of the committed
    // gᵢ into the corresponding value of the virtual fᵢ. ctx[0] is unused — f_0 is committed
    // directly, not as a quotient.
    let mut ctx: Vec<QuotientContext> = (0..m).map(|_| QuotientContext::new()).collect();
    // A replay of another schedule would have the zip below skip rounds.
    if challenges.rounds.len() + 1 != m {
        return false;
    }
    let mut r_fold = challenges.r_fold0;

    // ---- Main loop: iterations i = 1, …, M−1 --------------------------------------------------
    for (i, round) in (1..m).zip(&challenges.rounds) {
        // 2(b)  r_out ← F \ Lᵢ (s = 1): one squeeze; the prover aborts if it lands in Lᵢ.
        let r_out = round.r_out;
        if domain_contains(shift, params.log_domain_sizes[i], r_out) {
            v_error!("r_out lands in L_{}", i);
            return false;
        }

        // 2(c)  the prover's β; 2(d)  r_foldᵢ, r_combᵢ, r_shift.
        let r_comb = round.r_comb;
        if !check_query_grinding::<GrindingHash>(params, i, &round.query, section.nonces[i - 1]) {
            return false;
        }
        let raw = &round.queries;

        // 2(e)  build (Gᵢ, Ansᵢ): the out-of-domain claim, plus the fold values the verifier
        //       recomputes itself from T_{i−1}. No equality is checked here — the binding is what
        //       the quotient does to the next iteration's opened values.
        let (done, rest) = ctx.split_at_mut(i);
        let cur = &mut rest[0];
        cur.reset(r_comb);
        cur.add(r_out, section.betas[i - 1]);
        let log_k = params.folding_factors[i - 1];
        let log_lprev_k = params.log_domain_sizes[i - 1] - log_k; // log |Lᵢ₋₁^{kᵢ₋₁}|
        let shift_k = shift.exp_power_of_2(log_k as usize);
        let prev_ctx = if i == 1 { None } else { Some(&done[i - 1]) };
        for (q, &raw_q) in raw.iter().enumerate() {
            let tree_proven = proven.map(|p| p[i - 1].as_slice());
            let Some(v) = fold_at_query::<LeafHash, CompressionHash>(
                section,
                params,
                prev_ctx,
                i,
                q,
                raw_q,
                r_fold,
                check_f0,
                tree_proven,
            ) else {
                return false;
            };
            let pt = embed(domain_point(shift_k, log_lprev_k, raw_q % (1u64 << log_lprev_k)));
            cur.add(pt, v);
        }
        if cur.size() as u64 >= 1u64 << params.log_degrees[i] {
            v_error!("|G| is not below d_i in STIR iteration {}", i);
            return false;
        }

        // 2(f)  Âns_i and Sh_i from the proof: zero-padded beyond |G_i| (a longer Âns_i is not the
        //       interpolant), absorbed padding included, then ρ_i is squeezed and Âns_i is checked to
        //       interpolate G_i at ρ_i alone.
        let n_g = cur.size();
        let ans = &section.ans_coeffs[i - 1];
        let sh = &section.shake_coeffs[i - 1];
        if ans.len() < n_g || sh.len() != ans.len() {
            v_error!("malformed Âns/shake hints in STIR iteration {}", i);
            return false;
        }
        if ans[n_g..].iter().chain(sh[n_g..].iter()).any(|c| *c != e3_zero()) {
            v_error!("Âns/shake hint of STIR iteration {} is not zero-padded beyond |G|", i);
            return false;
        }
        cur.set_ans(ans);
        if !cur.check_shake(sh, round.rho) {
            v_error!("Âns does not interpolate G in STIR iteration {}", i);
            return false;
        }

        r_fold = round.r_fold;
    }

    // ---- Final step ---------------------------------------------------------------------------
    // p in the clear, then the only explicit equality check of the whole protocol:
    //   Fold(f_{M−1}, k_{M−1}, r_fold_{M−1})(r_shift) = p(r_shift).
    // p arrives as d_M coefficients, so its degree bound is structural — no INTT check needed.
    if !check_query_grinding::<GrindingHash>(params, m, &challenges.final_query, section.nonces[m - 1]) {
        return false;
    }
    let raw = &challenges.final_queries;
    let log_k = params.folding_factors[m - 1];
    let log_lprev_k = params.log_domain_sizes[m - 1] - log_k;
    let shift_k = shift.exp_power_of_2(log_k as usize);
    let prev_ctx = if m == 1 { None } else { Some(&ctx[m - 1]) };
    for (q, &raw_q) in raw.iter().enumerate() {
        let tree_proven = proven.map(|p| p[m - 1].as_slice());
        let Some(v) = fold_at_query::<LeafHash, CompressionHash>(
            section,
            params,
            prev_ctx,
            m,
            q,
            raw_q,
            r_fold,
            check_f0,
            tree_proven,
        ) else {
            return false;
        };
        let x = embed(domain_point(shift_k, log_lprev_k, raw_q % (1u64 << log_lprev_k)));
        let px = eval_pol_e3(&section.final_pol, x);
        if px != v {
            v_error!("STIR final consistency check failed at query {}", q);
            return false;
        }
    }

    true
}

/// The STIR rounds after the prefix, checking everything but f₀ itself: the round-1 query indices of L_0 and
/// T_0's claims about f₀ there, for the DEEP check. `proven[i]`: T_i's leaves a multiproof check already proved.
pub(crate) fn stir_f0_claims<LeafHash, CompressionHash, GrindingHash>(
    section: &StirSection,
    params: &StirParams,
    challenges: &StirTranscript,
    proven: Option<&[Vec<u64>]>,
) -> Option<(Vec<u64>, Vec<E3>)>
where
    LeafHash: Hash<Goldilocks>,
    CompressionHash: Hash<Goldilocks>,
    GrindingHash: Hash<Goldilocks>,
{
    let t0 = params.num_queries[0] as usize;
    let (mut queries, mut claims) = (vec![0u64; t0], vec![e3_zero(); t0]);
    let mut record = |q: usize, raw: u64, claim: E3| -> bool {
        queries[q] = raw;
        claims[q] = claim;
        true
    };
    if !stir_verify_impl::<LeafHash, CompressionHash, GrindingHash>(section, params, challenges, &mut record, proven) {
        v_error!("STIR verification failed");
        return None;
    }
    Some((queries, claims))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e(a: u64, b: u64, c: u64) -> E3 {
        CubicExtensionField { value: [Goldilocks::new(a), Goldilocks::new(b), Goldilocks::new(c)] }
    }

    #[test]
    fn geometric_sum_matches_the_naive_sum() {
        let y = e(12345, 678, 9);
        for exp in 0..7u64 {
            let mut naive = e3_zero();
            let mut pow = e3_one();
            for _ in 0..=exp {
                naive += pow;
                pow *= y;
            }
            assert_eq!(geometric_sum(y, exp), naive);
        }
        assert_eq!(geometric_sum(e3_one(), 4), embed(Goldilocks::new(5)));
    }

    #[test]
    fn interpolation_reproduces_the_values() {
        let points = [e(1, 2, 3), e(4, 5, 6), e(7, 0, 1), e(2, 9, 4)];
        let values = [e(10, 20, 30), e(1, 1, 1), e(0, 3, 7), e(5, 5, 5)];
        let coeffs = interpolate(&points, &values);
        assert_eq!(coeffs.len(), 4);
        for (p, v) in points.iter().zip(values.iter()) {
            assert_eq!(eval_pol_e3(&coeffs, *p), *v);
        }
    }

    #[test]
    fn quotient_context_dedups_and_anchors_ans() {
        let mut ctx = QuotientContext::new();
        ctx.reset(e(3, 1, 4));
        ctx.add(e(1, 0, 0), e(2, 0, 0));
        ctx.add(e(5, 0, 0), e(7, 0, 0));
        ctx.add(e(5, 0, 0), e(9, 9, 9)); // repeated point: dropped, G is a set
        assert_eq!(ctx.size(), 2);
        ctx.build();

        // Âns interpolates the kept values.
        assert_eq!(eval_pol_e3(&ctx.ans_coeffs, e(1, 0, 0)), e(2, 0, 0));
        assert_eq!(eval_pol_e3(&ctx.ans_coeffs, e(5, 0, 0)), e(7, 0, 0));

        // apply is the paper's formula: ((g(x) − Âns(x)) / ∏(x − a)) · Σ_{j=0}^{|G|} (r_comb·x)ʲ.
        let x = e(11, 0, 0);
        let gx = e(100, 50, 25);
        let ans = eval_pol_e3(&ctx.ans_coeffs, x);
        let denom = (x - e(1, 0, 0)) * (x - e(5, 0, 0));
        let expected = (gx - ans) * denom.inverse() * geometric_sum(ctx.r_comb * x, 2);
        assert_eq!(ctx.apply(gx, Goldilocks::new(11)), expected);
    }

    #[test]
    fn vanishing_poly_is_the_product_of_its_roots() {
        let points = [e(1, 2, 3), e(5, 0, 7), e(9, 4, 0), e(13, 1, 1)];
        let v = vanishing_poly(&points);
        assert_eq!(v.len(), points.len() + 1);
        for x in [Goldilocks::new(11), Goldilocks::new(1 << 40), Goldilocks::new(3)] {
            let direct = points.iter().fold(e3_one(), |acc, a| acc * (embed(x) - *a));
            assert_eq!(eval_pol_base(&v, x), direct);
        }
    }

    /// The shake polynomial of a small G, built by hand as Σ (Âns − y)/(X − a): the check must
    /// accept it and reject any other Âns, at a point that is not in G.
    #[test]
    fn shake_check_accepts_the_interpolant_and_rejects_others() {
        let mut ctx = QuotientContext::new();
        ctx.reset(e(3, 1, 4));
        ctx.add(e(1, 0, 0), e(2, 0, 0));
        ctx.add(e(5, 0, 0), e(7, 0, 0));
        ctx.add(e(9, 2, 0), e(4, 4, 1));
        ctx.build();
        let ans = ctx.ans_coeffs.clone();
        // (Âns − y)/(X − a) by synthetic division, summed over G.
        let n = ans.len();
        let mut shake = vec![e3_zero(); n - 1];
        for (a, y) in ctx.points.iter().zip(&ctx.values) {
            let mut acc = ans[n - 1];
            for j in (0..n - 1).rev() {
                shake[j] += acc;
                acc = acc * *a + ans[j];
            }
            assert_eq!(acc, *y, "Âns must interpolate G");
        }
        let rho = e(123, 456, 789);
        assert!(ctx.check_shake(&shake, rho));
        // Zero padding beyond deg Sh is harmless…
        let mut padded = shake.clone();
        padded.push(e3_zero());
        assert!(ctx.check_shake(&padded, rho));
        // …a different Âns is not.
        let mut other = ctx.ans_coeffs.clone();
        other[0] += e(1, 0, 0);
        ctx.set_ans(&other);
        assert!(!ctx.check_shake(&shake, rho));
    }

    #[test]
    fn schedule_validation_mirrors_the_paper_invariants() {
        let params = StirParams {
            folding_factors: vec![3, 3, 2],
            log_degrees: vec![12, 9, 6, 4],
            log_domain_sizes: vec![14, 13, 12, 11],
            num_queries: vec![12, 8, 6],
            grinding_bits_queries: vec![2, 2, 2],
            arity: 4,
            last_level_verification: 0,
        };
        assert!(params.validate());

        let mut broken = StirParams { log_degrees: vec![12, 9, 6, 5], ..params };
        assert!(!broken.validate(), "d_{{i+1}}·k_i = d_i must be enforced");
        broken.log_degrees = vec![12, 9, 6, 4];
        broken.log_domain_sizes = vec![14, 13, 12, 10];
        assert!(!broken.validate(), "|L_{{i+1}}| = |L_i|/2 must be enforced");
    }
}
