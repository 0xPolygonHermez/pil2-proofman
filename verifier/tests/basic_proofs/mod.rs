//! proofman's `BasicProofs` as `basic_proofs.bin` holds it, for the generated verifiers' tests.

use proofman_fields::Goldilocks;
use proofman_verifier::multilinear::Ext;
use serde::Deserialize;

#[derive(Deserialize)]
pub enum BasicProof {
    #[allow(dead_code)]
    Univariate(Vec<u64>),
    Multilinear(Vec<u64>),
}

#[derive(Deserialize)]
pub struct BasicInstanceProof {
    pub airgroup_id: usize,
    pub air_id: usize,
    pub proof: BasicProof,
}

#[derive(Deserialize)]
pub struct BasicProofs {
    #[allow(dead_code)]
    hash: String,
    pub publics: Vec<u64>,
    pub proof_values: Vec<u64>,
    pub global_challenge: [u64; 3],
    pub instances: Vec<BasicInstanceProof>,
}

pub fn load() -> BasicProofs {
    let bytes = std::fs::read(std::env::var("PIL2_BASIC_PROOFS").expect("set PIL2_BASIC_PROOFS")).unwrap();
    assert_eq!(&bytes[..8], b"BASICP02", "not a basic proofs file");
    bincode::serde::decode_from_slice(&bytes[8..], bincode::config::standard()).unwrap().0
}

pub fn ext(w: &[u64]) -> Ext {
    Ext::from_array(&core::array::from_fn::<_, 3, _>(|k| Goldilocks::new(w.get(k).copied().unwrap_or(0))))
}

/// Proof values packed as the prover keeps them (one word at stage 1, three after), by `stages`.
pub fn proof_values<S: Copy + Into<u32>>(packed: &[u64], stages: &[S]) -> Vec<Ext> {
    let mut at = 0;
    (stages.iter())
        .map(|&st| {
            let n = if st.into() == 1 { 1 } else { 3 };
            at += n;
            ext(&packed[at - n..at])
        })
        .collect()
}
