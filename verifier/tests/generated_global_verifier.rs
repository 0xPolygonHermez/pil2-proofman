// A generated global verifier (the setup's `global.verifier.rs`) against a real `basic_proofs.bin`.
// Run: PIL2_GLOBAL_GENERATED_VERIFIER=<abs .rs> PIL2_BASIC_PROOFS=<basic_proofs.bin> \
//   cargo test --release -p proofman-verifier --features generated-verifier-test --test generated_global_verifier
#![cfg(feature = "generated-verifier-test")]

extern crate alloc;
use proofman_fields::{Goldilocks, PrimeField64};
use proofman_verifier::global::{BasicInstance, GlobalError};
use proofman_verifier::*;

// the per-air `Verifier`s are the consumer's to use; this test reads the global one
#[allow(dead_code)]
mod gen {
    include!(env!("PIL2_GLOBAL_GENERATED_VERIFIER"));
}

mod basic_proofs;
use basic_proofs::{load, proof_values, BasicProof};

/// The set verifies under the file's global challenge; a tampered word, a moved public or a dropped instance does
/// not. A set with a univariate instance is refused: this verifier has only the multilinear airs'.
#[test]
fn the_set() {
    let proofs = load();
    let verifier = gen::Verifier::new().expect("the embedded keys resolve");
    let proof_values = proof_values(&proofs.proof_values, &verifier.key().tables.proof_values_stage);
    let publics: Vec<Goldilocks> = proofs.publics.iter().map(|&v| Goldilocks::new(v)).collect();
    let instances: Vec<BasicInstance> = (proofs.instances.iter())
        .map(|i| {
            let (BasicProof::Univariate(words) | BasicProof::Multilinear(words)) = &i.proof;
            BasicInstance { airgroup_id: i.airgroup_id, air_id: i.air_id, words }
        })
        .collect();
    let verify =
        |publics: &[Goldilocks], instances: &[BasicInstance]| verifier.verify(publics, &proof_values, instances);

    if let Some(k) = proofs.instances.iter().position(|i| matches!(i.proof, BasicProof::Univariate(_))) {
        match verify(&publics, &instances) {
            Err(GlobalError::Instance { index, reason }) if reason.contains("not multilinear") => {
                assert_eq!(index, k, "refused at the first univariate instance")
            }
            r => panic!("a univariate instance must be refused: {r:?}"),
        }
        return;
    }
    let gc = verify(&publics, &instances).expect("the real set verifies");
    assert_eq!(gc.map(|g| g.as_canonical_u64()), proofs.global_challenge, "the global challenge is the prover's");

    if !publics.is_empty() {
        let mut moved = publics.clone();
        moved[0] += Goldilocks::new(1);
        assert!(verify(&moved, &instances).is_err(), "a moved public");
    }
    if instances.len() > 1 {
        assert!(verify(&publics, &instances[1..]).is_err(), "a dropped instance");
    }
    let mut bad = instances[0].words.to_vec();
    let mid = bad.len() / 2;
    bad[mid] = (bad[mid] + 1) % 0xFFFF_FFFF_0000_0001;
    let mut tampered = instances.clone();
    tampered[0].words = &bad;
    assert!(verify(&publics, &tampered).is_err(), "a tampered word");
}
