//! `BasicValues` on real basic proofs of both systems: the vadcop values circom mints from a proof are the
//! native ones (its airgroup values, and the lattice contribution the global challenge sums).
//! Run: PIL2_PROVING_KEY=<provingKey> PIL2_BASIC_PROOFS=<basic_proofs.bin> \
//!   cargo test --release -p pil2-stark-recurser basic_values -- --ignored

use std::collections::BTreeSet;
use std::path::Path;

use proofman_common::{load_ml_key, GlobalInfo, ProofType, StarkInfo};
use proofman_fields::{Goldilocks, PrimeField64};
use proofman_verifier::global::{lattice_contribution, GlobalAir};
use proofman_verifier::multilinear::MlHashFamily;
use serde::Deserialize;
use serde_json::Value;

use super::tests::{circom_exec, gl_libs, Scratch};
use super::witness::{compile, Backend, Circom};
use crate::stark2circom::circom_verifier::lib_params::{key_functions, parse_stark_info, KeyData, KeyOpts, Val};
use crate::stark2circom::circuit_templates::vadcop_inputs::vadcop_data;

// proofman's `BasicProofs`, as `basic_proofs.bin` holds it after its magic (bincode reads by position).
#[derive(Deserialize)]
pub(super) enum BasicProof {
    Univariate(Vec<u64>),
    Multilinear(Vec<u64>),
}

#[derive(Deserialize)]
pub(super) struct Instance {
    pub airgroup_id: usize,
    pub air_id: usize,
    pub proof: BasicProof,
}

#[derive(Deserialize)]
pub(super) struct BasicProofs {
    _hash: String,
    pub publics: Vec<u64>,
    pub proof_values: Vec<u64>,
    pub global_challenge: [u64; 3],
    pub instances: Vec<Instance>,
}

/// The proving key and the basic proofs the env names (`PIL2_PROVING_KEY`, `PIL2_BASIC_PROOFS`).
pub(super) fn env_basic_proofs() -> (String, BasicProofs) {
    let pk = std::env::var("PIL2_PROVING_KEY").expect("set PIL2_PROVING_KEY");
    let bytes = std::fs::read(std::env::var("PIL2_BASIC_PROOFS").expect("set PIL2_BASIC_PROOFS")).unwrap();
    assert_eq!(&bytes[..8], b"BASICP02", "not a basic proofs file");
    (pk, bincode::serde::decode_from_slice(&bytes[8..], bincode::config::standard()).unwrap().0)
}

/// The key data of the air at `base`, from the same files the setup reads.
fn key_data(base: &str, si: &StarkInfo, si_json: &Value, multilinear: bool) -> KeyData {
    if multilinear {
        let vk = load_ml_key(si, &std::fs::read_to_string(format!("{base}.mlverifier.json")).unwrap()).unwrap();
        KeyData::ml(&vk, &Default::default(), String::new()).unwrap()
    } else {
        KeyData::new(
            &parse_stark_info(si_json).unwrap(),
            &KeyOpts { input_challenges: true, ..Default::default() },
            String::new(),
        )
        .unwrap()
    }
}

/// One instance of each air of the set: `BasicValues` over its proof is its native contribution and airgroup values.
#[test]
#[ignore = "needs PIL2_PROVING_KEY and PIL2_BASIC_PROOFS"]
fn basic_values_are_the_native_contribution() {
    let Some(exec) = circom_exec() else { return };
    let (pk, proofs) = env_basic_proofs();
    let gi: Value =
        serde_json::from_str(&std::fs::read_to_string(Path::new(&pk).join("pilout.globalInfo.json")).unwrap()).unwrap();
    let hash = MlHashFamily::from_id(gi["hash"].as_str().unwrap()).unwrap();
    assert_eq!(gi["hash"], "blake3", "the test includes the blake3 transcript");
    let lattice = gi["latticeSize"].as_u64().unwrap() as usize;
    let paths = GlobalInfo::new(Path::new(&pk)).unwrap();
    let libs = gl_libs();
    let dir = Scratch::new("basic_values");

    let mut seen = BTreeSet::new();
    let mut keys = Vec::new();
    for inst in proofs.instances.iter().filter(|i| seen.insert((i.airgroup_id, i.air_id))) {
        let (ag, air) = (inst.airgroup_id, inst.air_id);
        let base = paths.get_air_setup_path(ag, air, &ProofType::Basic).display().to_string();
        let si_json: Value =
            serde_json::from_str(&std::fs::read_to_string(format!("{base}.starkinfo.json")).unwrap()).unwrap();
        let (words, multilinear) = match &inst.proof {
            BasicProof::Univariate(w) => (w, false),
            BasicProof::Multilinear(w) => (w, true),
        };
        let si = StarkInfo::try_from_value(&si_json).unwrap();
        let key = key_data(&base, &si, &si_json, multilinear);
        let root_c: Vec<u64> =
            serde_json::from_str(&std::fs::read_to_string(format!("{base}.verkey.json")).unwrap()).unwrap();
        let circuit_type = si.circuit_type.unwrap();
        let n_agg = gi["aggTypes"][ag].as_array().map_or(0, Vec::len);

        let main = format!(
            "pragma circom 2.1.0;\npragma custom_templates;\ninclude \"verifier/transcript_blake3.circom\";\n\
             include \"vadcop/values.circom\";\n{}{}\ncomponent main = BasicValues(0, {circuit_type}, {n_agg}, 0);\n",
            key_functions(std::slice::from_ref(&key)),
            vadcop_data(&gi, &[], &[], ag as u64, air as u64).unwrap(),
        );
        let stem = format!("basic_{ag}_{air}");
        let c = compile(&Circom { exec: &exec, libs: &libs }, &dir.0, &stem, &main, "goldilocks", Backend::Wasm)
            .unwrap_or_else(|e| panic!("[{ag}:{air}] {e:#}"));
        let input = serde_json::json!({ "rootC": root_c.iter().map(u64::to_string).collect::<Vec<_>>(),
            "proof": words.iter().map(u64::to_string).collect::<Vec<_>>() });
        let w: Vec<Goldilocks> = c.witness(&input.to_string(), "proof").unwrap();
        let out = |i: usize| w[c.wire(&format!("vadcopValues[{i}]")).unwrap()].as_canonical_u64();

        let native = GlobalAir {
            const_root: root_c.clone().try_into().map(|r: [u64; 4]| r.map(Goldilocks::new)).unwrap(),
            circuit_type,
            n_airgroup_values: n_agg,
            airvalue_stages: si.airvalues_map.iter().flatten().map(|v| v.stage as u32).collect(),
        };
        let contribution = lattice_contribution(hash, lattice, &native.contributed(words).unwrap()).unwrap();
        let mut expected = vec![circuit_type, 1];
        expected.extend((gi["aggTypes"][ag].as_array().into_iter().flatten()).map(|t| t["aggType"].as_u64().unwrap()));
        expected.extend(&words[..3 * n_agg]);
        expected.extend(contribution.iter().map(Goldilocks::as_canonical_u64));
        let got: Vec<u64> = (0..expected.len()).map(out).collect();
        assert_eq!(got, expected, "[{ag}:{air}] multilinear={multilinear}");
        eprintln!("[{ag}:{air}] multilinear={multilinear}: {} vadcop values match", expected.len());
        keys.push(key);
    }
    assert!(!seen.is_empty(), "no instances");

    // Every key's data in one library: each key reads each of its own scalars.
    let reads: String = keys
        .iter()
        .enumerate()
        .flat_map(|(k, key)| key.fields.iter().filter(|f| matches!(f.1, Val::N(_))).map(move |f| (k, f.0)))
        .map(|(k, name)| format!("    x += key_{name}({k});\n"))
        .collect();
    let main = format!(
        "pragma circom 2.1.0;\n{}template Reads() {{\n    var x = 0;\n{reads}    signal output out <== x;\n}}\n\
         component main = Reads();\n",
        key_functions(&keys)
    );
    compile(&Circom { exec: &exec, libs: &libs }, &dir.0, "all_keys", &main, "goldilocks", Backend::Wasm)
        .unwrap_or_else(|e| panic!("every key's data: {e:#}"));
}
