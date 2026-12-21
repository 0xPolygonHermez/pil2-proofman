// A generated global verifier (the setup's `global.verifier.rs`) against a real `basic_proofs.bin`.
// Run: PIL2_GLOBAL_GENERATED_VERIFIER=<abs .rs> PIL2_BASIC_PROOFS=<basic_proofs.bin> \
//   cargo test --release -p proofman-verifier --features generated-verifier-test --test generated_global_verifier
#![cfg(feature = "generated-verifier-test")]

extern crate alloc;
use proofman_fields::{Goldilocks, PrimeField64};
use proofman_verifier::global::BasicInstance;
use proofman_verifier::multilinear::Ext;
use proofman_verifier::*;
use serde::Deserialize;

mod gen {
    include!(env!("PIL2_GLOBAL_GENERATED_VERIFIER"));
}

// proofman's `BasicProofs`, as `basic_proofs.bin` holds it after its magic.
#[derive(Deserialize)]
enum BasicProof {
    #[allow(dead_code)]
    Univariate(Vec<u64>),
    Multilinear(Vec<u64>),
}

#[derive(Deserialize)]
struct BasicInstanceProof {
    airgroup_id: usize,
    air_id: usize,
    proof: BasicProof,
}

#[derive(Deserialize)]
struct BasicProofs {
    #[allow(dead_code)]
    hash: String,
    publics: Vec<u64>,
    proof_values: Vec<u64>,
    global_challenge: [u64; 3],
    instances: Vec<BasicInstanceProof>,
}

fn load() -> BasicProofs {
    let bytes = std::fs::read(std::env::var("PIL2_BASIC_PROOFS").expect("set PIL2_BASIC_PROOFS")).unwrap();
    assert_eq!(&bytes[..8], b"BASICP02", "not a basic proofs file");
    bincode::serde::decode_from_slice(&bytes[8..], bincode::config::standard()).unwrap().0
}

/// Proof values packed as the prover keeps them (one word at stage 1, three after), by `stages`.
fn proof_values(packed: &[u64], stages: &[u32]) -> Vec<Ext> {
    let mut at = 0;
    (stages.iter())
        .map(|&st| {
            let n = if st == 1 { 1 } else { 3 };
            at += n;
            Ext::from_array(&core::array::from_fn::<_, 3, _>(|k| Goldilocks::new(packed[at - n..at].get(k).copied().unwrap_or(0))))
        })
        .collect()
}

/// The set verifies under the file's global challenge; a tampered word, a moved public or a dropped instance does
/// not. Every instance is tampered in turn, so each air's verifier (multilinear or univariate) is seen to reject.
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
    for k in 0..instances.len() {
        let mut bad = instances[k].words.to_vec();
        let mid = bad.len() / 2;
        bad[mid] = (bad[mid] + 1) % 0xFFFF_FFFF_0000_0001;
        let mut tampered = instances.clone();
        tampered[k].words = &bad;
        assert!(verify(&publics, &tampered).is_err(), "a tampered word in instance {k}");
    }
}
