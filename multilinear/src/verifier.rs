//! The multilinear STARK verifier.

use crate::pcs::{MlPcs, Pcs};
use crate::constraints::{MlConstraints, MlScalars};
use crate::eq::{eq_eval, skip_kernel_eval};
use crate::error::MlError;
use crate::hypercube::{boolean_point, Ext};
use crate::ir::Boundary;
use crate::logup_gkr::verify_bus_phase;
use crate::prover::{absorb_late_values, powers, start_transcript, MlProof, MlSeed};
use crate::sumcheck::{interpolate_at, verifier_sumcheck_round};
use crate::constraints::MlVerifierKey;
use crate::zerocheck::{constraint_weights, kernel_index_of_boundary, ClaimIndex, KernelSpec};
use proofman_fields::Goldilocks;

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

    let n_committed_stages = vk.cols_per_stage.iter().filter(|&&c| c > 0).count();
    if proof.stage_roots.len() != n_committed_stages {
        return Err(MlError::Malformed(format!("expected {n_committed_stages} stage roots")));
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
    if proof.bus.is_some() != vk.bus().is_some() {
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
    let bus_ver = match (&vk.bus(), &proof.bus) {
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
        for (p, &dp) in crate::eq::d_subgroup(l).iter().enumerate() {
            lhs += eq_eval(&boolean_point(p as u64, l), &r[..l]) * interpolate_at(v, Ext::from_base(dp));
        }
        if lhs != claim {
            return Err(MlError::SumcheckRound { round: 0 });
        }
        claim = interpolate_at(v, skip_gamma);
    }

    // Gruen suffix rounds over r_X = r[l..].
    let n_evals = d;
    for (round, sent) in round_polys.enumerate() {
        if sent.len() != n_evals {
            return Err(MlError::Malformed(format!("zerocheck round {round}: expected {n_evals} evaluations")));
        }
        transcript.absorb_exts(sent);
        let ch = transcript.challenge();
        let rk = r[l + round];
        // sent[0] = g'(1); recover g'(0) = (claim − rₖ·g'(1)) / (1 − rₖ).
        let g0 = (claim - rk * sent[0]) * (Ext::ONE - rk).inverse();
        let mut evals = Vec::with_capacity(d + 1);
        evals.push(g0);
        evals.extend_from_slice(sent);
        claim = interpolate_at(&evals, ch);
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
    if let (Some(bus), Some(_)) = (&vk.bus(), &bus_ver) {
        let fr = &proof.bus.as_ref().expect("bus presence checked").fractional;
        let (p_out, q_out) = (fr.p_out, fr.q_out);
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

    // --- Batched Basefold opening of `Φ̃(u)`.
    // Column-less stages and const-less AIRs have no commitment: the roots
    // and column-count vectors carry only the committed matrices.
    let mut roots: Vec<[Goldilocks; 4]> = proof.stage_roots.clone();
    let mut stage_n_cols: Vec<usize> = vk.cols_per_stage.iter().filter(|&&c| c > 0).map(|&c| c as usize).collect();
    if has_const_commitment {
        roots.push(proof.const_root);
        stage_n_cols.push(vk.n_const_cols as usize);
    }
    roots.extend(proof.custom_roots.iter().copied());
    stage_n_cols.extend(vk.custom_commits.iter().map(|c| c.n_cols as usize));

    Pcs::verify(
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::AirIr;
    use crate::pcs::MlParams;
    use crate::evaluator::test_air::{fib_ir, fib_trace, test_key};
    use crate::prover::prove_air;
    use proofman_fields::Field;

    /// `verify_air` under `ir`'s own key and constraints.
    fn verify(
        ir: &AirIr,
        proof: &MlProof,
        publics: &[Goldilocks],
        const_root: Option<&[Goldilocks; 4]>,
        seed: MlSeed,
        proof_values: Option<&[Ext]>,
    ) -> Result<(), MlError> {
        verify_air(&test_key(ir), proof, publics, const_root, seed, proof_values)
    }

    fn test_params() -> MlParams {
        MlParams {
            log_blowup: 2,
            n_queries: 12,
            whir_query_schedule: vec![],
            whir_fold_schedule: vec![],
            log_final_poly_len: 2,
            grinding: Default::default(),
            last_level_verification: 0,
            univariate_skip_bits: 0,
            target_security_bits: 128,
            n_ood_samples: 1,
            hash: crate::MlHashFamily::Blake3,
        }
    }

    #[test]
    fn prove_verify_roundtrip() {
        let n_bits = 5;
        let ir = fib_ir(n_bits, test_params());
        let (witness, consts, publics) = fib_trace(n_bits);
        let proof = prove_air(
            &ir,
            &test_key(&ir),
            &witness,
            &consts,
            None,
            &[],
            None,
            &publics,
            MlSeed::SelfContained,
            &[],
            &[],
            &[],
        )
        .expect("prove");
        verify(&ir, &proof, &publics, None, MlSeed::SelfContained, None).expect("verify");
    }

    /// Full prove→verify with the univariate skip enabled (`l = 1..3`), which
    /// exercises the skip round, the skip-kernel opening, and shifted (offset-1)
    /// reads through the skip block.
    #[test]
    fn prove_verify_roundtrip_with_skip() {
        let n_bits = 6;
        for l in 1..=3usize {
            let params = MlParams { univariate_skip_bits: l, ..test_params() };
            let ir = fib_ir(n_bits, params);
            let (witness, consts, publics) = fib_trace(n_bits);
            let proof = prove_air(
                &ir,
                &test_key(&ir),
                &witness,
                &consts,
                None,
                &[],
                None,
                &publics,
                MlSeed::SelfContained,
                &[],
                &[],
                &[],
            )
            .expect("prove");
            verify(&ir, &proof, &publics, None, MlSeed::SelfContained, None)
                .unwrap_or_else(|e| panic!("verify l={l}: {e}"));
        }
    }

    /// A corrupted trace must be rejected with the skip enabled too.
    #[test]
    fn corrupted_trace_rejected_with_skip() {
        let n_bits = 6;
        for l in 1..=3usize {
            let params = MlParams { univariate_skip_bits: l, ..test_params() };
            let ir = fib_ir(n_bits, params);
            let (mut witness, consts, publics) = fib_trace(n_bits);
            witness[0][0][7] += Goldilocks::ONE;
            let proof = prove_air(
                &ir,
                &test_key(&ir),
                &witness,
                &consts,
                None,
                &[],
                None,
                &publics,
                MlSeed::SelfContained,
                &[],
                &[],
                &[],
            )
            .expect("prove runs");
            assert!(
                verify(&ir, &proof, &publics, None, MlSeed::SelfContained, None).is_err(),
                "invalid trace must not verify (l={l})"
            );
        }
    }

    #[test]
    fn corrupted_trace_rejected() {
        let n_bits = 5;
        let ir = fib_ir(n_bits, test_params());
        let (mut witness, consts, publics) = fib_trace(n_bits);
        witness[0][0][7] += Goldilocks::ONE;
        let proof = prove_air(
            &ir,
            &test_key(&ir),
            &witness,
            &consts,
            None,
            &[],
            None,
            &publics,
            MlSeed::SelfContained,
            &[],
            &[],
            &[],
        )
        .expect("prove runs");
        assert!(
            verify(&ir, &proof, &publics, None, MlSeed::SelfContained, None).is_err(),
            "invalid trace must not verify"
        );
    }

    /// A prebuilt fixed-column commitment, saved and reloaded as a proving-key
    /// artifact, must yield a proof identical to the one built inline — and it
    /// must verify. Locks in the `commit_matrix`/`CommittedMatrix::{save,load}`
    /// reuse path that the setup `.mlconst.bin` artifact feeds into `prove_air`.
    #[test]
    fn reused_const_matrix_matches_inline() {
        use crate::pcs::{MlPcs, Pcs};

        let n_bits = 5;
        let ir = fib_ir(n_bits, test_params());
        let (witness, consts, publics) = fib_trace(n_bits);

        // Build, persist, and reload the fixed-column commitment via the active
        // PCS (the `.mlconst.bin` reuse path setup feeds into `prove_air`).
        let const_refs: Vec<&[Goldilocks]> = consts.iter().map(|c| c.as_slice()).collect();
        let built = Pcs::commit(&const_refs, &ir.params);
        let path = std::env::temp_dir().join(format!("ml_reused_const_{}.bin", std::process::id()));
        Pcs::save_commitment(&built, &path).expect("save const matrix");
        let loaded = Pcs::load_commitment(&path).expect("load const matrix");
        let _ = std::fs::remove_file(&path);

        // Reloaded root must match the freshly built one.
        assert_eq!(Pcs::commitment_root(&loaded), Pcs::commitment_root(&built), "reloaded root differs");

        // A proof reusing the artifact must be byte-identical to one that builds
        // the commitment inline (same transcript, same challenges).
        let inline = prove_air(
            &ir,
            &test_key(&ir),
            &witness,
            &consts,
            None,
            &[],
            None,
            &publics,
            MlSeed::SelfContained,
            &[],
            &[],
            &[],
        )
        .expect("prove inline");
        let reused = prove_air(
            &ir,
            &test_key(&ir),
            &witness,
            &consts,
            Some(&loaded),
            &[],
            None,
            &publics,
            MlSeed::SelfContained,
            &[],
            &[],
            &[],
        )
        .expect("prove reused");
        assert_eq!(reused.const_root, inline.const_root, "const roots differ");
        let enc = |p: &crate::MlProof| bincode::serde::encode_to_vec(p, bincode::config::standard()).expect("encode");
        assert_eq!(enc(&reused), enc(&inline), "reused proof differs from inline proof");
        verify(&ir, &reused, &publics, None, MlSeed::SelfContained, None).expect("reused proof must verify");
    }

    /// A custom commit's root must equal the publics it names, as univariate.
    #[test]
    fn custom_root_bound_to_publics() {
        use crate::pcs::{MlPcs, Pcs};
        let n_bits = 5;
        let mut ir = fib_ir(n_bits, test_params());
        ir.custom_commits = vec![crate::MlCustomCommit { name: "rom".into(), n_cols: 1, publics: [2, 3, 4, 5] }];
        ir.n_publics = 6;
        let (witness, consts, mut publics) = fib_trace(n_bits);
        let rom: Vec<Goldilocks> = (0..1u64 << n_bits).map(Goldilocks::new).collect();
        let root = Pcs::commitment_root(&Pcs::commit(&[rom.as_slice()], &ir.params));
        publics.extend(root);
        // Global: the seed doesn't absorb the publics, so only the binding can catch it
        let seed = MlSeed::Global(Ext::from_base(Goldilocks::TWO));
        let proof =
            prove_air(&ir, &test_key(&ir), &witness, &consts, None, &[vec![rom]], None, &publics, seed, &[], &[], &[])
                .expect("prove");
        verify(&ir, &proof, &publics, None, seed, None).expect("verify");
        publics[4] += Goldilocks::ONE;
        assert!(verify(&ir, &proof, &publics, None, seed, None).is_err());
    }

    /// Contributions bind only coordinate 0 of a stage-1 air value; the rest must be zero.
    #[test]
    fn stage1_air_value_outside_base_field_rejected() {
        let n_bits = 5;
        let mut ir = fib_ir(n_bits, test_params());
        ir.airvalue_stages = vec![1];
        let (witness, consts, publics) = fib_trace(n_bits);
        let seed = MlSeed::Global(Ext::from_base(Goldilocks::TWO));
        let av = [Ext::from_base(Goldilocks::TWO)];
        let mut proof =
            prove_air(&ir, &test_key(&ir), &witness, &consts, None, &[], None, &publics, seed, &av, &[], &[])
                .expect("prove");
        verify(&ir, &proof, &publics, None, seed, None).expect("verify");
        proof.air_values[0].value[1] = Goldilocks::ONE;
        assert!(verify(&ir, &proof, &publics, None, seed, None).is_err());
    }

    #[test]
    fn wrong_publics_rejected() {
        let n_bits = 5;
        let ir = fib_ir(n_bits, test_params());
        let (witness, consts, publics) = fib_trace(n_bits);
        let proof = prove_air(
            &ir,
            &test_key(&ir),
            &witness,
            &consts,
            None,
            &[],
            None,
            &publics,
            MlSeed::SelfContained,
            &[],
            &[],
            &[],
        )
        .expect("prove");

        // Different publics break both the transcript binding and the
        // first-row constraints.
        let bad = vec![Goldilocks::TWO, Goldilocks::TWO];
        assert!(verify(&ir, &proof, &bad, None, MlSeed::SelfContained, None).is_err());
    }

    #[test]
    fn tampered_proof_rejected() {
        let n_bits = 5;
        let ir = fib_ir(n_bits, test_params());
        let (witness, consts, publics) = fib_trace(n_bits);

        // Tamper with a claimed opening.
        let mut proof = prove_air(
            &ir,
            &test_key(&ir),
            &witness,
            &consts,
            None,
            &[],
            None,
            &publics,
            MlSeed::SelfContained,
            &[],
            &[],
            &[],
        )
        .expect("prove");
        proof.claims[0] += Ext::ONE;
        assert!(verify(&ir, &proof, &publics, None, MlSeed::SelfContained, None).is_err());

        // Tamper with a zerocheck round polynomial.
        let mut proof2 = prove_air(
            &ir,
            &test_key(&ir),
            &witness,
            &consts,
            None,
            &[],
            None,
            &publics,
            MlSeed::SelfContained,
            &[],
            &[],
            &[],
        )
        .expect("prove");
        proof2.zerocheck_round_polys[0][0] += Ext::ONE;
        assert!(verify(&ir, &proof2, &publics, None, MlSeed::SelfContained, None).is_err());

        // Tamper with the final polynomial.
        let mut proof3 = prove_air(
            &ir,
            &test_key(&ir),
            &witness,
            &consts,
            None,
            &[],
            None,
            &publics,
            MlSeed::SelfContained,
            &[],
            &[],
            &[],
        )
        .expect("prove");
        proof3.opening.final_poly[0] += Ext::ONE;
        assert!(verify(&ir, &proof3, &publics, None, MlSeed::SelfContained, None).is_err());

        // Tamper with an opening-reduction round polynomial.
        let mut proof4 = prove_air(
            &ir,
            &test_key(&ir),
            &witness,
            &consts,
            None,
            &[],
            None,
            &publics,
            MlSeed::SelfContained,
            &[],
            &[],
            &[],
        )
        .expect("prove");
        proof4.reduction_round_polys[1][0] += Ext::ONE;
        assert!(verify(&ir, &proof4, &publics, None, MlSeed::SelfContained, None).is_err());
    }

    // --- LogUp-GKR bus tests on the hand-built lookup AIR ---

    use crate::evaluator::test_air::{lookup_ir, lookup_trace};

    fn random_gamma() -> Ext {
        use proofman_fields::PrimeField64;
        use rand::{rng, RngExt};
        let mut r = rng();
        Ext::from_array(&[
            Goldilocks::new(r.random::<u64>() % Goldilocks::ORDER_U64),
            Goldilocks::new(r.random::<u64>() % Goldilocks::ORDER_U64),
            Goldilocks::new(r.random::<u64>() % Goldilocks::ORDER_U64),
        ])
    }

    /// A balanced lookup proves and verifies with a zero bus result.
    #[test]
    fn bus_prove_verify_roundtrip() {
        let n_bits = 5;
        let ir = lookup_ir(n_bits, test_params(), false);
        let (witness, consts) = lookup_trace(n_bits);
        let seed = MlSeed::Global(random_gamma());

        let proof =
            prove_air(&ir, &test_key(&ir), &witness, &consts, None, &[], None, &[], seed, &[], &[Ext::ZERO], &[])
                .expect("prove");
        verify(&ir, &proof, &[], None, seed, None).expect("verify");
        assert_eq!(proof.airgroup_values[0], Ext::ZERO, "balanced lookup must have zero bus result");
    }

    /// Bus + univariate skip: the bus reduction point coexists with the skip-form
    /// zerocheck kernels. l = 2 also runs blake3 trees, stored last levels and the
    /// batching grind, and rejects a wrong batching nonce or Φ root.
    #[test]
    fn bus_prove_verify_roundtrip_with_skip() {
        let n_bits = 5;
        for l in 1..=2usize {
            let mut params = MlParams { univariate_skip_bits: l, ..test_params() };
            if l == 2 {
                params.hash = crate::pcs::MlHashFamily::Blake3;
                params.last_level_verification = 2;
                params.grinding = crate::pcs::MlGrinding { batching: 20, queries: vec![2; 4], ..Default::default() };
            }
            let ir = lookup_ir(n_bits, params, false);
            let (witness, consts) = lookup_trace(n_bits);
            let seed = MlSeed::Global(random_gamma());
            let proof =
                prove_air(&ir, &test_key(&ir), &witness, &consts, None, &[], None, &[], seed, &[], &[Ext::ZERO], &[])
                    .expect("prove");
            verify(&ir, &proof, &[], None, seed, None).unwrap_or_else(|e| panic!("verify l={l}: {e}"));
            if l == 2 {
                let mut bad = proof.clone();
                bad.batching_nonce += 1;
                assert!(verify(&ir, &bad, &[], None, seed, None).is_err(), "wrong batching nonce must fail");
                let mut bad = proof;
                bad.phi_root[0] += Goldilocks::ONE;
                assert!(verify(&ir, &bad, &[], None, seed, None).is_err(), "tampered Φ root must fail");
            }
        }
    }

    /// The stage-2 challenges are proofman's `set_global_challenge` ones, and a proof
    /// verifies only under the global challenge it was made with.
    #[test]
    fn global_seed_matches_proofman_and_binds_the_proof() {
        let n_bits = 5;
        let ir = lookup_ir(n_bits, test_params(), false);
        let gc = random_gamma();
        let mut t = proofman_fields::new_transcript::<Goldilocks>(ir.params.hash.id());
        t.put(&gc.value);
        let derived = crate::prover::stage2_challenges(&ir, gc);
        for (id, _) in ir.challenge_stages.iter().enumerate().filter(|(_, &st)| st == 2) {
            let mut c = [Goldilocks::ZERO; 3];
            t.get_field(&mut c);
            assert_eq!(derived[id], Ext::from_array(&c), "challenge {id}");
        }

        let (witness, consts) = lookup_trace(n_bits);
        let seed = MlSeed::Global(gc);
        let proof =
            prove_air(&ir, &test_key(&ir), &witness, &consts, None, &[], None, &[], seed, &[], &[Ext::ZERO], &[])
                .expect("prove");
        verify(&ir, &proof, &[], None, seed, None).expect("verify");
        let other = MlSeed::Global(gc + Ext::ONE);
        assert!(verify(&ir, &proof, &[], None, other, None).is_err(), "another global challenge");
        assert!(verify(&ir, &proof, &[], None, MlSeed::SelfContained, None).is_err(), "another seed mode");
    }

    /// Scalar ("direct") bus terms enter the result airgroup value and its
    /// consistency check.
    #[test]
    fn bus_scalar_term_enters_result() {
        use proofman_fields::PrimeField64;
        let n_bits = 4;
        let ir = lookup_ir(n_bits, test_params(), true);
        let (witness, consts) = lookup_trace(n_bits);
        let global_challenge = random_gamma();
        let seed = MlSeed::Global(global_challenge);
        let gamma = crate::prover::stage2_challenges(&ir, global_challenge)[0];
        let publics = vec![Goldilocks::from_u64(5), Goldilocks::from_u64(9)];
        let pv = Ext::from_base(Goldilocks::from_u64(7));

        let proof = prove_air(
            &ir,
            &test_key(&ir),
            &witness,
            &consts,
            None,
            &[],
            None,
            &publics,
            seed,
            &[],
            &[Ext::ZERO],
            &[pv],
        )
        .expect("prove");
        verify(&ir, &proof, &publics, None, seed, Some(&[pv])).expect("verify");

        // result = 0 (balanced rows) + pub0/(γ + pub1 + pv).
        let expected = Ext::from_base(publics[0]) * (gamma + publics[1] + pv).inverse();
        assert_eq!(proof.airgroup_values[0], expected);

        // A different proof value must be rejected by the expected check.
        let other = Ext::from_base(Goldilocks::from_u64(8));
        assert!(verify(&ir, &proof, &publics, None, seed, Some(&[other])).is_err());
    }

    /// A corrupted multiplicity still yields a VALID per-instance proof — the
    /// imbalance surfaces only in the (nonzero) bus result, which the global
    /// balance check rejects at the set level.
    #[test]
    fn corrupted_multiplicity_shifts_bus_result() {
        let n_bits = 4;
        let ir = lookup_ir(n_bits, test_params(), false);
        let (mut witness, consts) = lookup_trace(n_bits);
        witness[0][2][3] += Goldilocks::ONE; // mul[3] += 1
        let seed = MlSeed::Global(random_gamma());

        let proof =
            prove_air(&ir, &test_key(&ir), &witness, &consts, None, &[], None, &[], seed, &[], &[Ext::ZERO], &[])
                .expect("prove");
        verify(&ir, &proof, &[], None, seed, None).expect("per-instance proof stays valid");
        assert_ne!(proof.airgroup_values[0], Ext::ZERO, "imbalance must show in the bus result");
    }

    /// Tampering with the bus result (claiming balance for an unbalanced
    /// trace) must be rejected by the result consistency check.
    #[test]
    fn tampered_bus_result_rejected() {
        let n_bits = 4;
        let ir = lookup_ir(n_bits, test_params(), false);
        let (mut witness, consts) = lookup_trace(n_bits);
        witness[0][2][3] += Goldilocks::ONE;
        let seed = MlSeed::Global(random_gamma());

        let mut proof =
            prove_air(&ir, &test_key(&ir), &witness, &consts, None, &[], None, &[], seed, &[], &[Ext::ZERO], &[])
                .expect("prove");
        proof.airgroup_values[0] = Ext::ZERO;
        assert!(verify(&ir, &proof, &[], None, seed, None).is_err(), "faked balance must be rejected");
    }

    /// Tampering with bus messages must be rejected.
    #[test]
    fn tampered_bus_messages_rejected() {
        let n_bits = 4;
        let ir = lookup_ir(n_bits, test_params(), false);
        let (witness, consts) = lookup_trace(n_bits);
        let seed = MlSeed::Global(random_gamma());
        let prove = || {
            prove_air(&ir, &test_key(&ir), &witness, &consts, None, &[], None, &[], seed, &[], &[Ext::ZERO], &[])
                .expect("prove")
        };

        let mut p1 = prove();
        p1.bus.as_mut().unwrap().fractional.p_out += Ext::ONE;
        assert!(verify(&ir, &p1, &[], None, seed, None).is_err(), "tampered p_out");

        let mut p2 = prove();
        p2.bus.as_mut().unwrap().fractional.layer_claims[2][0] += Ext::ONE;
        assert!(verify(&ir, &p2, &[], None, seed, None).is_err(), "tampered split value");

        let mut p3 = prove();
        p3.zerocheck_round_polys.last_mut().unwrap()[0] += Ext::ONE;
        assert!(verify(&ir, &p3, &[], None, seed, None).is_err(), "tampered fused round");

        let mut p4 = prove();
        let last = p4.bus.as_mut().unwrap().fractional.layer_round_polys.last_mut().unwrap();
        last[0][0] += Ext::ONE;
        assert!(verify(&ir, &p4, &[], None, seed, None).is_err(), "tampered walk round");
    }

    /// Inside a proof the global challenge binds the instance: another one, or the self-contained
    /// seed, must not verify it, nor may its stage-1 root change.
    #[test]
    fn global_seed_binding() {
        let n_bits = 4;
        let ir = lookup_ir(n_bits, test_params(), false);
        let (witness, consts) = lookup_trace(n_bits);
        let seed = MlSeed::Global(random_gamma());
        let proof =
            prove_air(&ir, &test_key(&ir), &witness, &consts, None, &[], None, &[], seed, &[], &[Ext::ZERO], &[])
                .expect("prove");
        verify(&ir, &proof, &[], None, seed, None).expect("verify");

        let other = MlSeed::Global(random_gamma() + Ext::ONE);
        assert!(verify(&ir, &proof, &[], None, other, None).is_err(), "another global challenge");
        assert!(verify(&ir, &proof, &[], None, MlSeed::SelfContained, None).is_err(), "self-contained seed");

        let mut p = proof.clone();
        p.stage_roots[0][0] += Goldilocks::ONE;
        assert!(verify(&ir, &p, &[], None, seed, None).is_err(), "tampered stage-1 root");
    }

    /// The verifying key pins the fixed columns: a proof over other ones must not verify.
    #[test]
    fn wrong_verkey_rejected() {
        let n_bits = 5;
        let ir = fib_ir(n_bits, test_params());
        let (witness, consts, publics) = fib_trace(n_bits);
        let proof = prove_air(
            &ir,
            &test_key(&ir),
            &witness,
            &consts,
            None,
            &[],
            None,
            &publics,
            MlSeed::SelfContained,
            &[],
            &[],
            &[],
        )
        .expect("prove");
        let vk = proof.const_root;
        verify(&ir, &proof, &publics, Some(&vk), MlSeed::SelfContained, None).expect("verify with its verkey");

        let mut other = vk;
        other[0] += Goldilocks::ONE;
        assert!(verify(&ir, &proof, &publics, Some(&other), MlSeed::SelfContained, None).is_err());

        // Forging the root to the expected key breaks the openings instead.
        let mut forged = proof.clone();
        forged.const_root = other;
        assert!(verify(&ir, &forged, &publics, Some(&other), MlSeed::SelfContained, None).is_err());
    }

    #[test]
    fn proof_serialization_roundtrip() {
        let n_bits = 4;
        let ir = fib_ir(n_bits, test_params());
        let (witness, consts, publics) = fib_trace(n_bits);
        let proof = prove_air(
            &ir,
            &test_key(&ir),
            &witness,
            &consts,
            None,
            &[],
            None,
            &publics,
            MlSeed::SelfContained,
            &[],
            &[],
            &[],
        )
        .expect("prove");

        let dir = std::env::temp_dir().join("ml_proof_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("fib.mlproof.bin");
        proof.save(&path).expect("save");
        let loaded = MlProof::load(&path).expect("load");
        verify(&ir, &loaded, &publics, None, MlSeed::SelfContained, None).expect("verify loaded proof");
    }
}
