// A generated multilinear verifier (the setup's `<AIR>.verifier.rs` of a multilinear air) against the instances of
// its air in a real `basic_proofs.bin`.
// Run: PIL2_ML_GENERATED_VERIFIER=<abs .rs> PIL2_BASIC_PROOFS=<basic_proofs.bin> \
//   cargo test --release -p proofman-verifier --features generated-verifier-test --test generated_ml_verifier
#![cfg(feature = "generated-verifier-test")]

extern crate alloc;
use proofman_fields::Goldilocks;
use proofman_verifier::multilinear::{Ext, MlSeed};
use proofman_verifier::*;
use serde::Deserialize;

mod gen {
    include!(env!("PIL2_ML_GENERATED_VERIFIER"));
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

fn ext(w: &[u64]) -> Ext {
    Ext::from_array(&core::array::from_fn::<_, 3, _>(|k| Goldilocks::new(w.get(k).copied().unwrap_or(0))))
}

/// Every instance of the verifier's air verifies; a tampered word or another seed does not (the publics are the
/// global challenge's to bind).
#[test]
fn the_instances_of_its_air() {
    let proofs = load();
    let verifier = gen::Verifier::new().expect("the embedded key resolves");
    let key = verifier.key();
    // proof values packed: one word at stage 1, three after
    let mut at = 0;
    let proof_values: Vec<Ext> = (key.proofvalue_stages.iter())
        .map(|&st| {
            let n = if st == 1 { 1 } else { 3 };
            at += n;
            ext(&proofs.proof_values[at - n..at])
        })
        .collect();
    let publics: Vec<Goldilocks> = proofs.publics.iter().map(|&v| Goldilocks::new(v)).collect();
    let seed = MlSeed::Global(ext(&proofs.global_challenge));
    let mine = (proofs.instances.iter())
        .filter(|i| (i.airgroup_id, i.air_id) == (key.airgroup_id as usize, key.air_id as usize))
        .map(|i| match &i.proof {
            BasicProof::Multilinear(words) => words,
            BasicProof::Univariate(_) => panic!("a univariate proof of a multilinear air"),
        });
    let mut n = 0;
    for words in mine {
        verifier.verify(words, &publics, seed, &proof_values).expect("the real proof verifies");
        let mut bad = words.clone();
        let mid = bad.len() / 2;
        bad[mid] = (bad[mid] + 1) % 0xFFFF_FFFF_0000_0001;
        assert!(verifier.verify(&bad, &publics, seed, &proof_values).is_err(), "a tampered word");
        let other = MlSeed::Global(ext(&[proofs.global_challenge[0] ^ 1, 0, 0]));
        assert!(verifier.verify(words, &publics, other, &proof_values).is_err(), "another seed");
        n += 1;
    }
    assert!(n > 0, "the file holds no instance of air [{}:{}]", key.airgroup_id, key.air_id);
}
