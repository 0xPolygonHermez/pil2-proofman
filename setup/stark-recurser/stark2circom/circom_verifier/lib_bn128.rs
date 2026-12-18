//! The BN128 verifier (a blake3 recursivef's, in the final SNARK's circuit) of one key: its entry
//! (`verifier/bn128_open_blake3.circom`) and constraints (`ConstraintEval`), and its data
//! (`lib_params`, for the main). The verifier itself is the static `StarkVerifierBN128(k)`
//! (`helper_circuits/verifier/stark_verifier_bn128.circom`).

use anyhow::{bail, Context, Result};
use serde_json::Value;

use super::constraint_roots::constraint_eval_bn128;
use super::lib_params::{parse_stark_info, KeyData, KeyOpts};
use super::{KeyVerifier, Pil2CircomOptions};

/// The BN128 verifier of a Goldilocks STARK hashed with blake3: the recursivef of a blake3 key,
/// which the final SNARK's circuit verifies. Its arithmetic is the BN128 verifier's, its hashing the
/// Goldilocks verifier's: roots of four words, the GL transcript over circuits.gl's blake3 circuits
/// (field parts in `circuits.bn128/b3_field.circom`), binary Merkle paths with their last levels.
pub fn gen_stark_verifier_bn128_blake3(
    const_root: Option<&[String; 4]>,
    stark_info: &Value,
    verifier_info: &Value,
    opts: &Pil2CircomOptions,
) -> Result<KeyVerifier> {
    let info = parse_stark_info(stark_info)?;
    let ss = &info.stark_struct;
    if ss.verification_hash_type != "GL" || !opts.hash.is_blake3() {
        bail!("gen_stark_verifier_bn128_blake3: expected a Goldilocks STARK hashed with blake3");
    }
    if ss.merkle_tree_arity != 2 {
        bail!("gen_stark_verifier_bn128_blake3: blake3 trees are binary");
    }
    ss.low_degree_test.fri().context("the BN128 verifier checks FRI, and this STARK opens with STIR")?;
    if !info.custom_commits.is_empty() {
        bail!("the BN128 verifier does not support custom commits");
    }
    // Its transcript absorbs none of them, so they would be free after the challenges.
    for (name, map) in [
        ("airvalues", &info.airvalues_map),
        ("airgroupvalues", &info.airgroupvalues_map),
        ("proofvalues", &info.proofvalues_map),
    ] {
        if map.as_ref().is_some_and(|m| !m.is_empty()) {
            bail!("the BN128 verifier does not support {name}: its transcript does not absorb them");
        }
    }
    let data = KeyData::new(
        &info,
        &KeyOpts {
            verkey_input: opts.verkey_input,
            enable_input: opts.enable_input,
            const_root: const_root.cloned(),
            ..Default::default()
        },
        String::new(),
    )?;

    // The entry includes its field, hash, transcript and verifier files.
    let mut circom =
        "pragma circom 2.1.0;\npragma custom_templates;\n\ninclude \"verifier/bn128_open_blake3.circom\";\n"
            .to_string();
    let (dag, ctx) = super::dag_and_ctx(&info, verifier_info)?;
    circom += &format!("\n{}", constraint_eval_bn128(&dag, &ctx)?);
    Ok(KeyVerifier { circom, data })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use proofman_common::hash_family::HashFamily;
    use serde_json::json;

    pub(crate) fn stark_info(ll: u64) -> Value {
        json!({
            "keyVersion": proofman_common::KEY_VERSION,
            "starkStruct": {
                "verificationHashType": "GL", "numQueries": 4, "nBits": 6, "nBitsExt": 10, "grindingBitsQueries": 0,
                "merkleTreeArity": 2, "lastLevelVerification": ll,
                "transcriptArity": 2, "foldingFactors": [4], "logDegrees": [6, 2], "logDomainSizes": [10, 6]
            },
            "nStages": 2, "qDim": 3, "cExpId": 0, "security": {"regime": "test"}, "nPublics": 2, "nConstants": 2,
            "evMap": [{"type": "const", "id": 0, "prime": 0, "openingPos": 0}, {"type": "cm", "id": 0, "prime": 0, "openingPos": 0}],
            "cmPolsMap": [{"name": "q", "stage": 3, "stagePos": 0, "stageId": 0, "dim": 3}],
            "customCommits": [], "customCommitsMap": [],
            "challengesMap": [
                {"name": "std_vc", "stage": 3, "stageId": 0, "dim": 3}, {"name": "xi", "stage": 4, "stageId": 0, "dim": 3},
                {"name": "vf1", "stage": 5, "stageId": 0, "dim": 3}, {"name": "vf2", "stage": 5, "stageId": 1, "dim": 3}
            ],
            "boundaries": [{"name": "everyRow"}], "airgroupValuesMap": [], "airValuesMap": [], "proofValuesMap": [],
            "mapSectionsN": {"cm1": 0, "cm2": 0, "cm3": 3}, "openingPoints": [0], "qDeg": 1
        })
    }

    pub(crate) fn verifier_info() -> Value {
        json!({ "constraintDag": { "version": 1, "field": "gl", "extDim": 3, "nodes": [[5, 1, 0, 0]], "roots": [[0, 0, "c"]] } })
    }

    fn opts() -> Pil2CircomOptions {
        Pil2CircomOptions { hash: HashFamily::Blake3, ..Default::default() }
    }

    /// The key's verifier file and, after it, the data its main carries.
    fn render(si: &Value) -> Result<String> {
        let root = ["7".to_string(), "0".into(), "0".into(), "0".into()];
        let v = gen_stark_verifier_bn128_blake3(Some(&root), si, &verifier_info(), &opts())?;
        Ok(format!("{}\n{}", v.circom, super::super::lib_params::key_functions(std::slice::from_ref(&v.data))))
    }

    #[test]
    fn per_key_output_is_includes_data_and_constraints() {
        let out = render(&stark_info(0)).unwrap();
        assert!(
            out.starts_with(
                "pragma circom 2.1.0;\npragma custom_templates;\n\ninclude \"verifier/bn128_open_blake3.circom\";\n\n// The constraints at xi"
            ),
            "out:\n{out}"
        );
        assert!(out.contains("function key_ROOT_C(k) { return [7, 0, 0, 0]; }"), "out:\n{out}");
        let templates: Vec<&str> = out.lines().filter(|l| l.starts_with("template ")).collect();
        assert_eq!(templates, ["template ConstraintEval() {"], "{out}");
    }

    #[test]
    fn last_levels_reach_the_data() {
        let out = render(&stark_info(2)).unwrap();
        assert!(out.contains("function key_lastLevels(k) { return 2; }"), "out:\n{out}");
    }

    #[test]
    fn refuses_what_the_wrap_cannot_take() {
        let mut si = stark_info(0);
        si["customCommits"] = json!([{"name": "rom", "publicValues": [{"idx": 0}], "stageWidths": [1]}]);
        assert!(render(&si).unwrap_err().to_string().contains("custom commits"));
        let mut si = stark_info(0);
        si["starkStruct"]["merkleTreeArity"] = json!(4);
        assert!(render(&si).unwrap_err().to_string().contains("binary"));
        let mut si = stark_info(0);
        si["starkStruct"]["verificationHashType"] = json!("BN128");
        let e = render(&si).unwrap_err().to_string();
        assert!(e.contains("no longer supported"), "{e}");
    }
}
