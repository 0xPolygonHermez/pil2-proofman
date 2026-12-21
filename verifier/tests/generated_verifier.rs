// A generated verifier (the setup's `vadcop_final.verifier.rs`, or one rendered from the DAG) against a real proof.
// Run: PIL2_GENERATED_VERIFIER=<abs .rs> PIL2_PROOF=<vadcop_final_proof.bin> PIL2_VERKEY=<vadcop_final.verkey.bin> \
//   cargo test --release -p proofman-verifier --features generated-verifier-test --test generated_verifier
#![cfg(feature = "generated-verifier-test")]

extern crate alloc;
use proofman_verifier::*;

mod gen {
    include!(env!("PIL2_GENERATED_VERIFIER"));

    /// The generated module's private info and constraints, for the multiproof test.
    pub fn parts() -> (VerifierInfo, AirConstraints) {
        (verifier_info(), AirConstraints::from_json(CONSTRAINT_DAG, &dag_tables()).unwrap())
    }
}

fn load() -> (VadcopFinalProof, Vec<u64>) {
    let proof = VadcopFinalProof::load(std::env::var("PIL2_PROOF").expect("set PIL2_PROOF")).unwrap();
    let bytes = std::fs::read(std::env::var("PIL2_VERKEY").expect("set PIL2_VERKEY")).unwrap();
    let vk = bytes.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
    (proof, vk)
}

/// The real proof verifies and a tampered one does not; with PIL2_EXPECT_REJECT=1 the verifier was rendered from a
/// changed DAG (pil2-stark-setup's `render_rust_verifier` with MUTATE_CONST=1) and must reject the real proof.
#[test]
fn real_tampered_and_changed_dag() {
    let (mut proof, vk) = load();
    if std::env::var("PIL2_EXPECT_REJECT").is_ok_and(|v| v == "1") {
        assert!(!gen::verify(&proof, &vk), "a verifier from a changed DAG must reject the real proof");
        return;
    }
    assert!(gen::verify(&proof, &vk), "the real proof must verify");
    let verifier = gen::Verifier::new().expect("the DAG checks against its tables");
    assert!(verifier.verify(&proof, &vk), "the real proof must verify with a held verifier");
    // the first evals word follows the n_stages + 1 roots; the generator emits nStages = 2 only
    proof.proof[4 * 3] = proof.proof[4 * 3].wrapping_add(1);
    assert!(!verifier.verify(&proof, &vk), "a tampered evals word must be rejected");
}

/// The real proof as a multiproof verifies through `verify_multiproof`, and a tampered evals word does not
/// (BLAKE3 keys).
#[test]
fn the_real_proof_as_a_multiproof() {
    use proofman_fields::{Blake3Transcript, Blake3_8, Goldilocks, PrimeField64};
    type T = Blake3Transcript<Goldilocks>;
    if std::env::var("PIL2_EXPECT_REJECT").is_ok_and(|v| v == "1") {
        return;
    }
    let (proof, vk) = load();
    let (info, constraints) = gen::parts();
    let flat = proof.proof_with_publics();
    // A multiproof key's proof is already one.
    let wire = match is_multiproof(&flat) {
        true => flat.clone(),
        false => prune_proof::<T>(&flat, &vk, &info.proof_layout()).expect("the proof prunes"),
    };
    assert!(verify_multiproof::<Blake3_8, Blake3_8, T, Blake3_8>(&wire, &vk, &info, &constraints));
    // publics, the tag, then the n_stages + 1 roots: the first evals word
    let mut bad = wire.clone();
    let at = 1 + flat[0] as usize + 1 + 4 * 3;
    bad[at] = (bad[at] + 1) % Goldilocks::ORDER_U64;
    assert!(!verify_multiproof::<Blake3_8, Blake3_8, T, Blake3_8>(&bad, &vk, &info, &constraints));
}

#[test]
#[ignore = "timing: -- --ignored --nocapture"]
fn time_verify_20() {
    let (proof, vk) = load();
    let mut runs: Vec<_> = (0..20)
        .map(|_| {
            let t = std::time::Instant::now();
            assert!(gen::verify(&proof, &vk));
            t.elapsed()
        })
        .collect();
    runs.sort();
    println!("verify x20: median {:?}, min {:?}, max {:?}", runs[10], runs[0], runs[19]);
}
