//! The multilinear STARK verifier.

use alloc::format;
use alloc::vec::Vec;

use proofman_fields::Goldilocks;

use super::{
    boolean_point, check_bus_phase, check_grinds, constraint_weights, eq_eval, gruen_round, interpolate_at,
    kernel_index_of_boundary, ml_transcript, powers, skip_kernel_eval, verifier_sumcheck_round, whir_check, Boundary,
    ClaimIndex, Ext, KernelSpec, MlChallenges, MlConstraints, MlError, MlProof, MlScalars, MlSeed, MlVerifierKey,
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

/// Verify the flat proof `words` of an instance of `vk` (as `MlProof::to_flat` writes it) under the proof's
/// `publics` and `proof_values`; the verified proof on success, to read its airgroup values from.
///
/// `const_root` is the setup's commitment to the fixed columns (`[0; 4]` without any). `seed` must be the prover's:
/// with [`MlSeed::Global`] the caller derives the global challenge from every instance's contribution, which is what
/// binds this proof's rootC, root1, publics and stage-1 values.
pub fn verify_air(
    vk: &MlVerifierKey,
    words: &[u64],
    publics: &[Goldilocks],
    const_root: &[Goldilocks; 4],
    seed: MlSeed,
    proof_values: &[Ext],
) -> Result<MlProof, MlError> {
    if vk.n_stages() != 1 {
        return Err(MlError::Unsupported(format!("{} witness stages; only stage 1 is proven", vk.n_stages())));
    }
    if publics.len() != vk.n_publics as usize || proof_values.len() != vk.proofvalue_stages.len() {
        return Err(MlError::Malformed("public inputs or proof values of another shape".into()));
    }
    let proof = MlProof::from_flat(vk, words, publics, proof_values)?;
    let ch = ml_transcript(vk, &proof, seed)?;
    check_air(vk, &proof, const_root, &ch)?;
    Ok(proof)
}

/// The checks of [`verify_air`] on a decoded proof and its replayed transcript.
fn check_air(
    vk: &MlVerifierKey,
    proof: &MlProof,
    const_root: &[Goldilocks; 4],
    ch: &MlChallenges,
) -> Result<(), MlError> {
    let cons = &vk.constraints;
    let has_const_commitment = vk.n_const_cols > 0;
    let actual = if has_const_commitment { proof.const_root } else { [Goldilocks::new(0); 4] };
    if actual != *const_root {
        return Err(MlError::Malformed("const-column commitment does not match the verifying key".into()));
    }
    // A custom root is fixed by its publics, as univariate (`stark_verify.hpp`).
    for (cc, root) in vk.custom_commits.iter().zip(&proof.custom_roots) {
        if cc.publics.iter().zip(root).any(|(&i, r)| proof.publics.get(i as usize) != Some(r)) {
            return Err(MlError::Malformed(format!("custom commit '{}' root differs from its publics", cc.name)));
        }
    }
    // Stage-1 air values are base field; contributions bind only coordinate 0.
    if proof.air_values.iter().zip(&vk.airvalue_stages).any(|(v, &st)| st <= 1 && *v != Ext::from_base(v.value[0])) {
        return Err(MlError::Malformed("stage-1 air value outside the base field".into()));
    }

    let n = vk.n_bits as usize;
    let l = vk.params.univariate_skip_bits.min(n);
    let kernels = vk.kernels();
    let total_cols = vk.total_cols();
    let pairs = &vk.claims;
    let index = ClaimIndex::new(total_cols, kernels.len(), pairs);
    let bus = vk.bus();

    // --- Bus: the GKR walk; its row point is the zerocheck's `r`.
    let bus_ver = match (&bus, &proof.bus, &ch.bus) {
        (Some(b), Some(bp), Some(gkr)) => Some(check_bus_phase(b.n_terms, bp, gkr)?),
        (None, None, None) => None,
        _ => return Err(MlError::Malformed("bus phase presence does not match the AIR".into())),
    };

    // --- Fused zerocheck: Σ_x eq(r, x)·[C_α(x) + β·Σ_t c_t·(Num_t + μ·Den_t)(x)] = β·target.
    let mut claim = bus_ver.as_ref().map_or(Ext::ZERO, |b| ch.beta * b.target);
    let mut round_polys = proof.zerocheck_round_polys.iter();
    if l > 0 {
        // Skip round 0: v(Z) of degree d·(2^l − 1) at Z = 0..deg. The check is the Gruen check generalised to l
        // variables: Σ_p eq(p, r_P)·v(φ(p)) = prev.
        let v = round_polys.next().ok_or_else(|| MlError::Malformed("missing skip round".into()))?;
        let mut lhs = Ext::ZERO;
        for (p, &dp) in super::d_subgroup(l).iter().enumerate() {
            lhs += eq_eval(&boolean_point(p as u64, l), &ch.r[..l]) * interpolate_at(v, Ext::from_base(dp));
        }
        if lhs != claim {
            return Err(MlError::SumcheckRound { round: 0 });
        }
        claim = interpolate_at(v, ch.skip_gamma);
    }
    // Gruen suffix rounds over r_X = r[l..].
    for ((sent, &r), &lambda) in round_polys.zip(&ch.r[l..]).zip(&ch.lambda_x) {
        claim = gruen_round(claim, sent, r, lambda);
    }

    // --- Fused final check: claim == Σ_t α^t C_t + β·Σ_t c_t·(Num_t + μ·Den_t) on the claimed openings.
    let publics_ext = Ext::from_base_batch(&proof.publics);
    let scalars = MlScalars {
        publics: &publics_ext,
        challenges: &ch.stage,
        air_values: &proof.air_values,
        airgroup_values: &proof.airgroup_values,
        proof_values: &proof.proof_values,
    };
    let unclaimed = || MlError::Malformed("a constraint reads an opening the proof does not claim".into());
    let layout = *cons.layout();
    let weights = constraint_weights((0..layout.n_constraints).map(|t| cons.boundary(t)), ch.alpha);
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
            batched += ch.beta * bv.term_weights[t] * (nd[0] + bv.mu * nd[1]);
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
    let claim_weights = powers(ch.gamma, pairs.len());
    let mut red_claim: Ext = claim_weights.iter().zip(&proof.claims).map(|(w, v)| *w * *v).sum();
    for (t, (evals, &u_t)) in proof.reduction_round_polys.iter().zip(&ch.u).enumerate() {
        // The prover omits g(0), sending g(1), g(2) of the degree-2 round poly.
        red_claim = verifier_sumcheck_round(red_claim, evals, u_t, t)?;
    }

    // The remaining claim is Σ_k γ^k·K̃_k(u)·w̃_k(u), on the prover's column values at `u`.
    let kernel_at_u: Vec<Ext> =
        kernels.iter().map(|spec| kernel_mle_eval(spec, l, ch.skip_gamma, &ch.lambda_x, &ch.u)).collect();
    let expected: Ext =
        pairs.iter().zip(&claim_weights).map(|(&(col, k), w)| *w * kernel_at_u[k] * proof.column_evals[col]).sum();
    if red_claim != expected {
        return Err(MlError::FinalCheck("opening reduction inconsistent with the column values".into()));
    }

    // --- Φ = Σ_j δ^j w_j, committed after the column values; its value at `u` follows from them.
    check_grinds(&[ch.batching], vk.params.hash)?;
    let col_coeffs = powers(ch.delta, total_cols);
    let phi_at_u: Ext = col_coeffs.iter().zip(&proof.column_evals).map(|(c, v)| *c * *v).sum();

    // --- WHIR opening of `Φ̃(u)` over the committed matrices: stages, the fixed one, the custom ones.
    let mut roots: Vec<[Goldilocks; 4]> = proof.stage_roots.clone();
    let mut stage_n_cols: Vec<usize> = vk.cols_per_stage.iter().filter(|&&c| c > 0).map(|&c| c as usize).collect();
    if has_const_commitment {
        roots.push(proof.const_root);
        stage_n_cols.push(vk.n_const_cols as usize);
    }
    roots.extend(proof.custom_roots.iter().copied());
    stage_n_cols.extend(vk.custom_commits.iter().map(|c| c.n_cols as usize));
    whir_check(
        &vk.params,
        n,
        phi_at_u,
        &proof.opening,
        &proof.phi_root,
        &roots,
        &stage_n_cols,
        &col_coeffs,
        &ch.u,
        &ch.whir,
    )?;
    Ok(())
}
