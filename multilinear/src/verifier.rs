//! Tests of the verifier (`proofman_verifier::multilinear::verify_air`) against the prover.

pub use proofman_verifier::multilinear::verify_air;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Ext, MlError, MlProof, MlSeed};
    use proofman_fields::Goldilocks;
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
        // `None`: the proof's own const root and proof values, as a self-contained test has no other.
        let key = test_key(ir);
        let words = proof.to_flat(&key)?;
        let own_root = if key.n_const_cols > 0 { proof.const_root } else { [Goldilocks::ZERO; 4] };
        let root = const_root.copied().unwrap_or(own_root);
        verify_air(&key, &words, publics, &root, seed, proof_values.unwrap_or(&proof.proof_values)).map(|_| ())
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

    /// A key asking for two OOD samples is refused: the prover draws one.
    #[test]
    fn two_ood_samples_are_refused() {
        let n_bits = 5;
        let ir = fib_ir(n_bits, test_params());
        let (witness, consts, publics) = fib_trace(n_bits);
        let mut key = test_key(&ir);
        let seed = MlSeed::SelfContained;
        let proof =
            prove_air(&ir, &key, &witness, &consts, None, &[], None, &publics, seed, &[], &[], &[]).expect("prove");
        let words = proof.to_flat(&key).unwrap();
        key.params.n_ood_samples = 2;
        let r = verify_air(&key, &words, &publics, &proof.const_root, seed, &proof.proof_values);
        assert!(matches!(r, Err(MlError::Unsupported(_))));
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
        use crate::pcs::Whir;

        let n_bits = 5;
        let ir = fib_ir(n_bits, test_params());
        let (witness, consts, publics) = fib_trace(n_bits);

        // Build, persist, and reload the fixed-column commitment via the active
        // PCS (the `.mlconst.bin` reuse path setup feeds into `prove_air`).
        let const_refs: Vec<&[Goldilocks]> = consts.iter().map(|c| c.as_slice()).collect();
        let built = Whir::commit(&const_refs, &ir.params);
        let path = std::env::temp_dir().join(format!("ml_reused_const_{}.bin", std::process::id()));
        Whir::save_commitment(&built, &path).expect("save const matrix");
        let loaded = Whir::load_commitment(&path).expect("load const matrix");
        let _ = std::fs::remove_file(&path);

        // Reloaded root must match the freshly built one.
        assert_eq!(Whir::commitment_root(&loaded), Whir::commitment_root(&built), "reloaded root differs");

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

    /// A custom commit's root is the publics it names, as univariate: other publics fail its openings.
    #[test]
    fn custom_root_bound_to_publics() {
        use crate::pcs::Whir;
        let n_bits = 5;
        let mut ir = fib_ir(n_bits, test_params());
        ir.custom_commits = vec![crate::MlCustomCommit { name: "rom".into(), n_cols: 1, publics: [2, 3, 4, 5] }];
        ir.n_publics = 6;
        let (witness, consts, mut publics) = fib_trace(n_bits);
        let rom: Vec<Goldilocks> = (0..1u64 << n_bits).map(Goldilocks::new).collect();
        let root = Whir::commitment_root(&Whir::commit(&[rom.as_slice()], &ir.params));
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

    /// A stage-1 airgroup value is one field element too, as univariate.
    #[test]
    fn stage1_airgroup_value_outside_base_field_rejected() {
        let n_bits = 5;
        let mut ir = fib_ir(n_bits, test_params());
        ir.airgroupvalue_stages = vec![1];
        let (witness, consts, publics) = fib_trace(n_bits);
        let seed = MlSeed::Global(Ext::from_base(Goldilocks::TWO));
        let prove = |agv: Ext| {
            prove_air(&ir, &test_key(&ir), &witness, &consts, None, &[], None, &publics, seed, &[], &[agv], &[])
                .expect("prove")
        };
        verify(&ir, &prove(Ext::from_base(Goldilocks::TWO)), &publics, None, seed, None).expect("verify");
        // proven as sent: only the encoding check refuses it
        let padded = Ext::from_array(&[Goldilocks::TWO, Goldilocks::ZERO, Goldilocks::ONE]);
        assert!(verify(&ir, &prove(padded), &publics, None, seed, None).is_err());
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

    /// A key whose constraints read a challenge of a stage the transcript never draws is refused.
    #[test]
    fn non_stage_2_challenge_is_refused() {
        let ir = lookup_ir(5, test_params(), false);
        let mut shape = ir.shape.clone();
        assert!(shape.challenge_stages.contains(&2));
        shape.challenge_stages.iter_mut().for_each(|s| *s = 3);
        let r = crate::MlVerifierKey::new(shape, crate::constraints::from_ir::test_constraints(&ir));
        assert!(matches!(r, Err(MlError::Malformed(_))));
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

        // The root is the key's, not the proof's: under another key the openings fail.
        let mut other = vk;
        other[0] += Goldilocks::ONE;
        assert!(verify(&ir, &proof, &publics, Some(&other), MlSeed::SelfContained, None).is_err());
    }
}
