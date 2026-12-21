//! The multilinear STARK verifier.

use alloc::format;
use alloc::vec::Vec;

use proofman_fields::Goldilocks;

use super::{
    absorb_late_values, boolean_point, constraint_weights, eq_eval, gruen_round, interpolate_at,
    kernel_index_of_boundary, powers, skip_kernel_eval, start_transcript, verifier_sumcheck_round, verify_bus_phase,
    whir_verify, Boundary, ClaimIndex, Ext, KernelSpec, MlConstraints, MlError, MlProof, MlScalars, MlSeed,
    MlVerifierKey,
};

/// The sum of the scalar bus terms as one fraction `(num, den)`; a zero denominator is refused.
fn scalar_fraction(cons: &MlConstraints, scalars: &MlScalars) -> Result<(Ext, Ext), MlError> {
    let layout = cons.layout();
    let which: Vec<usize> =
        (0..layout.n_scalar_terms()).flat_map(|t| <[usize; 2]>::from(layout.scalar_term(t))).collect();
    let vals = cons
        .eval(&which, scalars, |_, _| None)
        .ok_or_else(|| MlError::Malformed("a scalar bus term reads a column".into()))?;
    let (mut num, mut den) = (Ext::ZERO, Ext::ONE);
    for nd in vals.as_chunks::<2>().0 {
        if nd[1].is_zero() {
            return Err(MlError::Malformed("scalar bus term has zero denominator".into()));
        }
        num = num * nd[1] + nd[0] * den;
        den *= nd[1];
    }
    Ok((num, den))
}

/// The kernel's MLE evaluated at the opening point `z` (verifier side).
fn kernel_mle_eval(spec: &KernelSpec, l: usize, gamma: Ext, lambda_x: &[Ext], z: &[Ext]) -> Ext {
    match spec {
        KernelSpec::Rot(s) => skip_kernel_eval(l, *s as i64, gamma, lambda_x, z),
        KernelSpec::Point(row) => eq_eval(&boolean_point(*row, z.len()), z),
    }
}

/// Verify a multilinear STARK proof against its verifying key `vk` and the public inputs; the constraints and bus
/// terms are `cons`'s (the setup's constraint DAG), which must describe `vk`.
///
/// `expected_const_root` is the trusted commitment to the fixed columns
/// (computed at setup time); pass `None` to accept the root carried in the
/// proof (useful in tests).
///
/// `seed` must be the prover's: with [`MlSeed::Global`] the caller derives the
/// global challenge from every instance's contribution, which is what binds this
/// proof's rootC, root1, publics and stage-1 values.
pub fn verify_air(
    vk: &MlVerifierKey,
    proof: &MlProof,
    publics: &[Goldilocks],
    expected_const_root: Option<&[Goldilocks; 4]>,
    seed: MlSeed,
    expected_proof_values: Option<&[Ext]>,
) -> Result<(), MlError> {
    if proof.airgroup_id != vk.airgroup_id || proof.air_id != vk.air_id || proof.n_bits != vk.n_bits {
        return Err(MlError::Malformed("proof does not match the AIR".into()));
    }
    if vk.n_stages() != 1 {
        return Err(MlError::Unsupported(format!("{} witness stages; only stage 1 is proven", vk.n_stages())));
    }
    let cons = &vk.constraints;
    if publics.len() != vk.n_publics as usize {
        return Err(MlError::Malformed(format!("expected {} public inputs", vk.n_publics)));
    }

    // Column-less stages have no commitment.
    let mut stage_n_cols: Vec<usize> = vk.cols_per_stage.iter().filter(|&&c| c > 0).map(|&c| c as usize).collect();
    if proof.stage_roots.len() != stage_n_cols.len() {
        return Err(MlError::Malformed(format!("expected {} stage roots", stage_n_cols.len())));
    }

    // Without fixed columns the verifying key is [0; 4] (`SPEC.md` §4).
    let has_const_commitment = vk.n_const_cols > 0;
    if let Some(expected) = expected_const_root {
        let actual = if has_const_commitment { proof.const_root } else { [Goldilocks::new(0); 4] };
        if actual != *expected {
            return Err(MlError::Malformed("const-column commitment does not match the verifying key".into()));
        }
    }
    if proof.custom_roots.len() != vk.custom_commits.len() {
        return Err(MlError::Malformed("custom commit root count mismatch".into()));
    }
    // A custom root is fixed by its publics, as univariate (`stark_verify.hpp`).
    for (cc, root) in vk.custom_commits.iter().zip(&proof.custom_roots) {
        if cc.publics.iter().zip(root).any(|(&i, r)| publics.get(i as usize) != Some(r)) {
            return Err(MlError::Malformed(format!("custom commit '{}' root differs from its publics", cc.name)));
        }
    }
    if proof.air_values.len() != vk.airvalue_stages.len()
        || proof.airgroup_values.len() != vk.airgroupvalue_stages.len()
        || proof.proof_values.len() != vk.proofvalue_stages.len()
    {
        return Err(MlError::Malformed("value vector shape mismatch".into()));
    }
    // Stage-1 air values are base field; contributions bind only coordinate 0.
    if proof.air_values.iter().zip(&vk.airvalue_stages).any(|(v, &st)| st <= 1 && *v != Ext::from_base(v.value[0])) {
        return Err(MlError::Malformed("stage-1 air value outside the base field".into()));
    }
    if let Some(expected) = expected_proof_values {
        if proof.proof_values != expected {
            return Err(MlError::Malformed("proof values do not match the globally shared proof values".into()));
        }
    }
    let bus = vk.bus();
    if proof.bus.is_some() != bus.is_some() {
        return Err(MlError::Malformed("bus phase presence does not match the AIR".into()));
    }

    let n = vk.n_bits as usize;
    let l = vk.params.univariate_skip_bits.min(n);
    let params = &vk.params;
    let kernels = vk.kernels();
    let total_cols = vk.total_cols();
    let pairs = &vk.claims;
    let index = ClaimIndex::new(total_cols, kernels.len(), pairs);

    if proof.claims.len() != pairs.len() {
        return Err(MlError::Malformed(format!("expected {} claims", pairs.len())));
    }
    if proof.column_evals.len() != total_cols {
        return Err(MlError::Malformed(format!("expected {total_cols} column evaluations")));
    }
    // One skip round (if any) + `n − l` Gruen rounds.
    let expected_polys = if l > 0 { n - l + 1 } else { n };
    if proof.zerocheck_round_polys.len() != expected_polys {
        return Err(MlError::Malformed(format!("expected {expected_polys} zerocheck round polynomials")));
    }

    // --- Transcript replay: seed, stage-2 challenges, late values.
    let (mut transcript, challenges) = start_transcript(
        vk,
        seed,
        has_const_commitment.then_some(&proof.const_root),
        &proof.custom_roots,
        proof.stage_roots.first(),
        publics,
        &proof.air_values,
        &proof.proof_values,
    );
    absorb_late_values(&mut transcript, vk, &proof.air_values, &proof.airgroup_values);

    // --- Bus: the GKR walk runs first; its row point is the zerocheck's `r`.
    let bus_ver = match (&bus, &proof.bus) {
        (Some(bus), Some(bp)) => Some(verify_bus_phase(bus.n_terms, bp, n, &mut transcript)?),
        _ => None,
    };

    // --- Fused zerocheck: Σ_x eq(r, x)·[C_α(x) + β·Σ_t c_t·(Num_t + μ·Den_t)(x)] = β·target.
    let r = match &bus_ver {
        Some(b) => b.u_row.clone(),
        None => transcript.challenges(n),
    };
    let alpha = transcript.challenge();
    let beta = if bus_ver.is_some() { transcript.challenge() } else { Ext::ZERO };
    let d = vk.degree;

    let mut claim = bus_ver.as_ref().map_or(Ext::ZERO, |b| beta * b.target);
    let mut skip_gamma = Ext::ZERO;
    let mut lambda_x = Vec::with_capacity(n - l);
    let mut round_polys = proof.zerocheck_round_polys.iter();

    if l > 0 {
        // Skip round 0: v(Z) of degree d·(2^l − 1) at Z = 0..deg. The check is
        // the Gruen check generalised to l variables: Σ_p eq(p, r_P)·v(φ(p)) = prev.
        let v = round_polys.next().expect("skip round polynomial");
        let np = 1usize << l;
        let want = d * (np - 1) + 1;
        if v.len() != want {
            return Err(MlError::Malformed(format!("skip round: expected {want} evaluations")));
        }
        transcript.absorb_exts(v);
        skip_gamma = transcript.challenge();
        let mut lhs = Ext::ZERO;
        for (p, &dp) in super::d_subgroup(l).iter().enumerate() {
            lhs += eq_eval(&boolean_point(p as u64, l), &r[..l]) * interpolate_at(v, Ext::from_base(dp));
        }
        if lhs != claim {
            return Err(MlError::SumcheckRound { round: 0 });
        }
        claim = interpolate_at(v, skip_gamma);
    }

    // Gruen suffix rounds over r_X = r[l..].
    for (round, sent) in round_polys.enumerate() {
        if sent.len() != d {
            return Err(MlError::Malformed(format!("zerocheck round {round}: expected {d} evaluations")));
        }
        transcript.absorb_exts(sent);
        let ch = transcript.challenge();
        claim = gruen_round(claim, sent, r[l + round], ch);
        lambda_x.push(ch);
    }

    // --- Claims and their batching challenge.
    transcript.absorb_exts(&proof.claims);
    let gamma = transcript.challenge();

    // --- Fused final check: claim == Σ_t α^t C_t + β·Σ_t c_t·(Num_t + μ·Den_t) on the claimed openings.
    let publics_ext = Ext::from_base_batch(publics);
    let scalars = MlScalars {
        publics: &publics_ext,
        challenges: &challenges,
        air_values: &proof.air_values,
        airgroup_values: &proof.airgroup_values,
        proof_values: &proof.proof_values,
    };
    let unclaimed = || MlError::Malformed("a constraint reads an opening the proof does not claim".into());
    let layout = *cons.layout();
    let weights = constraint_weights((0..layout.n_constraints).map(|t| cons.boundary(t)), alpha);
    let mut which: Vec<usize> = (0..layout.n_constraints).filter(|&t| !weights[t].is_zero()).collect();
    let n_weighted = which.len();
    if bus_ver.is_some() {
        for t in 0..layout.n_bus_terms() {
            let (num, den) = layout.bus_term(t);
            which.extend([num, den]);
        }
    }
    let at_point = |c: usize, off: i32| vk.offset_index(off).and_then(|k| index.find(c, k)).map(|i| proof.claims[i]);
    let vals = cons.eval(&which, &scalars, at_point).ok_or_else(unclaimed)?;
    let mut batched = Ext::ZERO;
    for (&t, v) in which[..n_weighted].iter().zip(&vals) {
        batched += weights[t] * *v;
    }
    if let Some(bv) = &bus_ver {
        for (t, nd) in vals[n_weighted..].as_chunks::<2>().0.iter().enumerate() {
            batched += beta * bv.term_weights[t] * (nd[0] + bv.mu * nd[1]);
        }
    }

    if claim != batched {
        return Err(MlError::FinalCheck("zerocheck claim inconsistent with claimed openings".into()));
    }

    // --- Boundary constraints: their dependency cones on the corner claims, one pass per corner.
    for b in [Boundary::FirstRow, Boundary::LastRow] {
        let which: Vec<usize> = (0..layout.n_constraints).filter(|&t| cons.boundary(t) == b).collect();
        if which.is_empty() {
            continue;
        }
        let kernel = kernel_index_of_boundary(vk, &kernels, b);
        let at_corner =
            |c: usize, off: i32| (off == 0).then(|| index.find(c, kernel)).flatten().map(|i| proof.claims[i]);
        let vals = cons.eval(&which, &scalars, at_corner).ok_or_else(unclaimed)?;
        if let Some((&t, v)) = which.iter().zip(&vals).find(|(_, v)| !v.is_zero()) {
            return Err(MlError::Constraint(format!("boundary value {v}"), t));
        }
    }

    // --- Bus: the result airgroup value against the output fraction.
    if let (Some(bus), Some(bp)) = (&bus, &proof.bus) {
        let (p_out, q_out) = (bp.fractional.p_out, bp.fractional.q_out);
        // result·q_out·s_den == p_out·s_den + s_num·q_out  (no inversions).
        let (s_num, s_den) = scalar_fraction(cons, &scalars)?;
        let expected = match bus.result_airgroupvalue {
            Some(idx) => proof.airgroup_values[idx as usize],
            None => Ext::ZERO,
        };
        if expected * q_out * s_den != p_out * s_den + s_num * q_out {
            return Err(MlError::FinalCheck("bus result airgroup value inconsistent with the output fraction".into()));
        }
    }

    // --- Opening reduction: Σ_b Σ_k γ^k·K_k(b)·w_k(b) = Σ_k γ^k·claim_k.
    let claim_weights = powers(gamma, pairs.len());
    let sigma: Ext = claim_weights.iter().zip(&proof.claims).map(|(w, v)| *w * *v).sum();
    if proof.reduction_round_polys.len() != n {
        return Err(MlError::Malformed(format!("expected {n} opening-reduction round polynomials")));
    }
    let mut red_claim = sigma;
    let mut u = Vec::with_capacity(n);
    for (t, evals) in proof.reduction_round_polys.iter().enumerate() {
        // Tweak 1: the prover omits g(0), sending the 2 evals g(1), g(2) of the
        // degree-2 round poly; `verifier_sumcheck_round` recovers g(0).
        if evals.len() != 2 {
            return Err(MlError::Malformed(format!("reduction round {t}: expected 2 evaluations")));
        }
        transcript.absorb_exts(evals);
        let ch = transcript.challenge();
        red_claim = verifier_sumcheck_round(red_claim, evals, ch, t)?;
        u.push(ch);
    }

    // The remaining claim is Σ_k γ^k·K̃_k(u)·w̃_k(u), on the prover's column values at `u`.
    let kernel_at_u: Vec<Ext> =
        kernels.iter().map(|spec| kernel_mle_eval(spec, l, skip_gamma, &lambda_x, &u)).collect();
    let expected: Ext =
        pairs.iter().zip(&claim_weights).map(|(&(col, k), w)| *w * kernel_at_u[k] * proof.column_evals[col]).sum();
    if red_claim != expected {
        return Err(MlError::FinalCheck("opening reduction inconsistent with the column values".into()));
    }

    // --- Φ = Σ_j δ^j w_j, committed after the column values; its value at `u` follows from them.
    transcript.absorb_exts(&proof.column_evals);
    if !transcript.verify_grind(proof.batching_nonce, params.grinding.batching) {
        return Err(MlError::FinalCheck("batching proof-of-work check failed".into()));
    }
    let delta = transcript.challenge();
    transcript.absorb_root(&proof.phi_root);
    let col_coeffs = powers(delta, total_cols);
    let phi_at_u: Ext = col_coeffs.iter().zip(&proof.column_evals).map(|(c, v)| *c * *v).sum();

    // --- WHIR opening of `Φ̃(u)` over the committed matrices (const-less AIRs have no const tree).
    let mut roots: Vec<[Goldilocks; 4]> = proof.stage_roots.clone();
    if has_const_commitment {
        roots.push(proof.const_root);
        stage_n_cols.push(vk.n_const_cols as usize);
    }
    roots.extend(proof.custom_roots.iter().copied());
    stage_n_cols.extend(vk.custom_commits.iter().map(|c| c.n_cols as usize));

    whir_verify(
        params,
        &mut transcript,
        n,
        phi_at_u,
        &proof.opening,
        &proof.phi_root,
        &roots,
        &stage_n_cols,
        &col_coeffs,
        &u,
    )?;

    Ok(())
}
