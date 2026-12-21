//! The Fiat–Shamir transcript as a pure function of the proof: every challenge, query position and grinding the
//! verifier checks, nothing checked here. Both sides replay its seed, the stage-2 challenges and the late values.

use alloc::format;
use alloc::vec;
use alloc::vec::Vec;

use proofman_fields::{Field, Goldilocks, PrimeField64};

use super::{
    block_query_counts, bus_layout, digest, fold_schedule, gkr_steps, Ext, FractionalSumcheckProof, Grind, MlError,
    MlParams, MlProof, MlSeed, MlShape, MlTranscript, MlVerifierKey, PowSite, WhirOpeningProof,
};

/// The transcript up to the stage-2 challenges and the instance's own roots (`SPEC.md` §5),
/// and those challenges in `challenge_stages` order (zero for the other stages).
#[allow(clippy::too_many_arguments)]
pub fn start_transcript(
    ir: &MlShape,
    seed: MlSeed,
    const_root: Option<&[Goldilocks; 4]>,
    custom_roots: &[[Goldilocks; 4]],
    root1: Option<&[Goldilocks; 4]>,
    publics: &[Goldilocks],
    air_values: &[Ext],
    proof_values: &[Ext],
) -> (MlTranscript, Vec<Ext>) {
    let mut t = MlTranscript::new(ir.params.hash);
    match seed {
        MlSeed::Global(global_challenge) => t.absorb_ext(&global_challenge),
        MlSeed::SelfContained => {
            t.absorb_root(const_root.unwrap_or(&[Goldilocks::ZERO; 4]));
            if !publics.is_empty() {
                t.absorb_root(&digest(ir.params.hash, publics));
            }
            if let Some(root) = root1 {
                t.absorb_root(root);
            }
            absorb_by_stage(&mut t, &ir.airvalue_stages, air_values, |st| st == 1);
            absorb_by_stage(&mut t, &ir.proofvalue_stages, proof_values, |st| st == 1);
        }
    }
    let mut challenges = vec![Ext::ZERO; ir.challenge_stages.len()];
    for id in challenge_ids_for_stage(ir, 2) {
        challenges[id] = t.challenge();
    }
    if let MlSeed::Global(_) = seed {
        // Names the air after the challenges every air shares, as `genProof`.
        t.absorb(&[Goldilocks::from_u64(ir.circuit_type)]);
    }
    for root in custom_roots {
        t.absorb_root(root);
    }
    (t, challenges)
}

/// The values no seed binds: air values past stage 1 and every airgroup value (the bus result).
pub fn absorb_late_values(t: &mut MlTranscript, ir: &MlShape, air_values: &[Ext], airgroup_values: &[Ext]) {
    absorb_by_stage(t, &ir.airvalue_stages, air_values, |st| st > 1);
    absorb_by_stage(t, &ir.airgroupvalue_stages, airgroup_values, |_| true);
}

fn absorb_by_stage(t: &mut MlTranscript, stages: &[u8], values: &[Ext], keep: impl Fn(u8) -> bool) {
    for (v, &st) in values.iter().zip(stages) {
        if keep(st) {
            t.absorb_ext(v);
        }
    }
}

/// The stage-2 challenges an instance derives from `global_challenge` (proofman's `set_global_challenge`).
pub fn stage2_challenges(ir: &MlShape, global_challenge: Ext) -> Vec<Ext> {
    start_transcript(ir, MlSeed::Global(global_challenge), None, &[], None, &[], &[], &[]).1
}

/// Indices of the challenges the multilinear protocol actually derives:
/// those of stages `2..=n_stages`. Later stages (quotient/evals/FRI batching)
/// belong to the univariate protocol and stay zero.
pub fn challenge_ids_for_stage(ir: &MlShape, stage: u8) -> impl Iterator<Item = usize> + '_ {
    ir.challenge_stages.iter().enumerate().filter(move |&(_, &st)| st == stage).map(|(i, _)| i)
}

pub fn powers(base: Ext, n: usize) -> Vec<Ext> {
    let mut out = Vec::with_capacity(n);
    let mut cur = Ext::ONE;
    for _ in 0..n {
        out.push(cur);
        cur *= base;
    }
    out
}

/// Every challenge of an instance's transcript, in the order it is drawn.
pub struct MlChallenges {
    /// By `challengesMap` id: stage 2's drawn, the others zero.
    pub stage: Vec<Ext>,
    pub bus: Option<GkrChallenges>,
    /// The zerocheck's row point: the GKR walk's row coordinates when there is a bus.
    pub r: Vec<Ext>,
    pub alpha: Ext,
    /// Zero without a bus.
    pub beta: Ext,
    /// The skip round's challenge (zero without a skip round).
    pub skip_gamma: Ext,
    /// The Gruen rounds' challenges.
    pub lambda_x: Vec<Ext>,
    /// Batches the claims.
    pub gamma: Ext,
    /// The opening-reduction point.
    pub u: Vec<Ext>,
    pub batching: Grind,
    /// Batches the columns into Φ.
    pub delta: Ext,
    pub whir: WhirChallenges,
}

/// The GKR walk's challenges.
pub struct GkrChallenges {
    pub steps: Vec<GkrStep>,
    /// The input layer's point.
    pub point: Vec<Ext>,
    pub mu: Ext,
}

pub struct GkrStep {
    pub lambda: Ext,
    /// The point the step's claim is at.
    pub point: Vec<Ext>,
    /// The step sumcheck's round challenges.
    pub rho: Vec<Ext>,
    /// Bind the merged children.
    pub mus: Vec<Ext>,
}

/// WHIR's challenges.
pub struct WhirChallenges {
    pub blocks: Vec<WhirRound>,
    pub tail: Vec<Ext>,
    pub grinds: Vec<Grind>,
}

pub struct WhirRound {
    /// The block's sumcheck challenges.
    pub alphas: Vec<Ext>,
    /// The out-of-domain point (every block but the last).
    pub ood_point: Option<Vec<Ext>>,
    pub queries: Vec<u64>,
    pub gamma: Ext,
}

/// The transcript of `proof`, an instance of `vk` decoded by `MlProof::from_flat`.
pub fn ml_transcript(vk: &MlVerifierKey, proof: &MlProof, seed: MlSeed) -> Result<MlChallenges, MlError> {
    let n = vk.n_bits as usize;
    let l = vk.params.univariate_skip_bits.min(n);
    let (mut t, stage) = start_transcript(
        vk,
        seed,
        (vk.n_const_cols > 0).then_some(&proof.const_root),
        &proof.custom_roots,
        proof.stage_roots.first(),
        &proof.publics,
        &proof.air_values,
        &proof.proof_values,
    );
    absorb_late_values(&mut t, vk, &proof.air_values, &proof.airgroup_values);

    // The bus's GKR walk runs first; its row point is the zerocheck's.
    let (bus, r) = match (vk.bus(), &proof.bus) {
        (Some(b), Some(bp)) => {
            let nu = bus_layout(b.n_terms).1;
            let gkr = gkr_transcript(&mut t, &bp.fractional, nu + n);
            let r = gkr.point[..gkr.point.len() - nu].to_vec();
            (Some(gkr), r)
        }
        (None, None) => (None, t.challenges(n)),
        _ => return Err(MlError::Malformed("bus phase presence does not match the AIR".into())),
    };
    let alpha = t.challenge();
    let beta = if bus.is_some() { t.challenge() } else { Ext::ZERO };

    let mut zc_rounds = proof.zerocheck_round_polys.iter();
    let mut skip_gamma = Ext::ZERO;
    if l > 0 {
        t.absorb_exts(zc_rounds.next().ok_or_else(|| MlError::Malformed("missing skip round".into()))?);
        skip_gamma = t.challenge();
    }
    let lambda_x = zc_rounds.map(|sent| absorb_then_draw(&mut t, sent)).collect();

    t.absorb_exts(&proof.claims);
    let gamma = t.challenge();
    let u = proof.reduction_round_polys.iter().map(|evals| absorb_then_draw(&mut t, evals)).collect();

    t.absorb_exts(&proof.column_evals);
    let batching = t.replay_grind(proof.batching_nonce, vk.params.grinding.batching, PowSite::Batching);
    let delta = t.challenge();
    t.absorb_root(&proof.phi_root);
    let whir = whir_transcript(&mut t, &vk.params, n, &proof.opening)?;

    Ok(MlChallenges { stage, bus, r, alpha, beta, skip_gamma, lambda_x, gamma, u, batching, delta, whir })
}

fn absorb_then_draw(t: &mut MlTranscript, sent: &[Ext]) -> Ext {
    t.absorb_exts(sent);
    t.challenge()
}

/// The GKR walk over `2^n_vars` input fractions.
pub fn gkr_transcript(t: &mut MlTranscript, proof: &FractionalSumcheckProof, n_vars: usize) -> GkrChallenges {
    t.absorb_ext(&proof.p_out);
    t.absorb_ext(&proof.q_out);
    let mut point: Vec<Ext> = Vec::new();
    let mut steps = Vec::new();
    for ((&(_, a), rounds), vals) in gkr_steps(n_vars).iter().zip(&proof.layer_round_polys).zip(&proof.layer_claims) {
        let lambda = t.challenge();
        let rho: Vec<Ext> = rounds.iter().map(|sent| absorb_then_draw(t, sent)).collect();
        t.absorb_exts(vals);
        let mus = t.challenges(a);
        let next = mus.iter().chain(&rho).copied().collect();
        steps.push(GkrStep { lambda, point: core::mem::replace(&mut point, next), rho, mus });
    }
    let mu = t.challenge();
    GkrChallenges { steps, point, mu }
}

/// WHIR over the `n`-variate Φ: per block its sumcheck, out-of-domain sample, queries and combination challenge.
pub fn whir_transcript(
    t: &mut MlTranscript,
    params: &MlParams,
    n: usize,
    proof: &WhirOpeningProof,
) -> Result<WhirChallenges, MlError> {
    let ks = fold_schedule(params, n)?;
    let schedule = block_query_counts(params, ks.len())?;
    let n0_bits = params.n0_bits(n);
    let mut grinds = Vec::new();
    let mut blocks = Vec::with_capacity(ks.len());
    let (mut folded, mut dom_bits) = (0, n0_bits);
    for (b, (&k, block)) in ks.iter().zip(&proof.blocks).enumerate() {
        let i = b + 1;
        let mut alphas = Vec::with_capacity(k);
        for (round, (ev, &nonce)) in block.round_polys.iter().zip(&block.folding_nonces).enumerate() {
            t.absorb_exts(ev);
            grinds.push(t.replay_grind(nonce, params.grinding.folding(b, round), PowSite::Folding { block: i, round }));
            alphas.push(t.challenge());
        }
        folded += k;
        let ood_point = if i < ks.len() {
            let missing = || MlError::Malformed(format!("block {i}: missing fold root or OOD answer"));
            t.absorb_root(&block.fold_root.ok_or_else(missing)?);
            grinds.push(t.replay_grind(block.ood_nonce, params.grinding.ood(b), PowSite::Ood { block: i }));
            let z = t.challenges(n - folded);
            t.absorb_ext(&block.ood_answer.ok_or_else(missing)?);
            Some(z)
        } else {
            t.absorb_exts(&proof.final_poly);
            None
        };
        // The first block queries the rows' domain, the others the previous fold's fibers. Block 1's points must be
        // uniform (not its fibers): Φ is checked against the rows only at its point, so that entry must be uniform.
        let q_bits = if i == 1 { dom_bits } else { dom_bits - k };
        let site = PowSite::Queries { block: i };
        let (grind, queries) = t.replay_grind_queries(
            block.pow_nonce,
            params.grinding.queries(b),
            schedule[b] as u64,
            q_bits as u64,
            site,
        );
        grinds.push(grind);
        let gamma = t.challenge();
        blocks.push(WhirRound { alphas, ood_point, queries, gamma });
        if i < ks.len() {
            dom_bits = n0_bits - i;
        }
    }
    let tail = proof.tail_round_polys.iter().map(|ev| absorb_then_draw(t, ev)).collect();
    Ok(WhirChallenges { blocks, tail, grinds })
}
