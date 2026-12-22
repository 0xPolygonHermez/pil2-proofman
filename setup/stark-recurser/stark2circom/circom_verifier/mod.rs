//! Per-air stark verifier circom generator (port of `pil2circom.js`).
//!
//! Generates a `stark_verifier.circom` from `starkInfo` + `verifierInfo`.
//! Supports GL (blake3) and BN128 (blake3 over a GL STARK) verifiers.
//!
//! Both are the static library `helper_circuits/verifier/` (`StarkVerifierUnivariate(k)`, `StarkVerifierBN128(k)`)
//! plus per key only data and constraints: `lib_univariate` (FRI or STIR) and `lib_bn128` (FRI, Goldilocks
//! emulated over BN128). A key's verifier file holds its constraints; its data goes to the circuit's
//! main ([`KeyVerifier::data`], [`key_dispatch`]).
//! Field and hash circuits live in `circom_verifier/circuits.gl/` and `circom_verifier/circuits.bn128/`.
//!
//! Entry points:
//! - [`gen_stark_verifier`]         — dispatches by `verificationHashType`
//! - [`gen_stark_verifier_univariate`]      — Goldilocks (blake3, `opts.hash`)
//! - [`gen_stark_verifier_bn128_blake3`] — the BN128 verifier of a blake3 recursivef

pub(crate) mod gl_field;
pub(crate) mod lib_bn128;
pub(crate) mod lib_params;
pub(crate) mod constraint_roots;
pub(crate) mod lib_univariate;
pub(crate) mod lib_multilinear;
pub(crate) mod ml_constraints;

use anyhow::{anyhow, bail, Context, Result};
use pil_info::core::dag::format::ConstraintDag;
use pil_info::core::dag::lower_code::{LowerCtx, LowerTables};
use proofman_common::hash_family::HashFamily;
use proofman_common::StarkInfo;
use pil_info::FieldCfg;
use serde_json::Value;

pub(crate) use lib_univariate::{gen_stark_verifier_univariate, key_suffix};
pub use lib_bn128::gen_stark_verifier_bn128_blake3;
pub use lib_params::KeyData;

/// A key's verifier: the circom file (its family's include and its constraints) and its data, which
/// the main of the circuit that verifies it carries as `key_<name>(k)`.
#[derive(Debug)]
pub struct KeyVerifier {
    pub circom: String,
    pub data: KeyData,
}

#[derive(Debug, Clone)]
pub struct Pil2CircomOptions {
    pub verkey_input: bool,
    pub enable_input: bool,
    pub input_challenges: bool,
    pub fri_queries_batch_size: Option<usize>,
    pub hash: HashFamily,
}

impl Default for Pil2CircomOptions {
    fn default() -> Self {
        Self {
            verkey_input: false,
            enable_input: false,
            input_challenges: false,
            fri_queries_batch_size: None,
            hash: HashFamily::DEFAULT,
        }
    }
}

/// Generate the Goldilocks stark verifier circom (`verificationHashType` GL); a multilinear key's `verifier_info` is
/// its `mlverifier.json`.
///
/// Pass `const_root = None` when `opts.verkey_input` is `true`.
pub fn gen_stark_verifier(
    const_root: Option<&[String; 4]>,
    stark_info: &Value,
    verifier_info: &Value,
    opts: &Pil2CircomOptions,
) -> Result<KeyVerifier> {
    if stark_info["multilinear"].as_bool() == Some(true) {
        return lib_multilinear::gen_stark_verifier_multilinear(const_root, stark_info, verifier_info, opts);
    }
    let hash_type = stark_info["starkStruct"]["verificationHashType"].as_str();
    match hash_type.context("starkStruct.verificationHashType missing")? {
        "GL" => gen_stark_verifier_univariate(const_root, stark_info, verifier_info, opts),
        other => bail!("gen_stark_verifier: unsupported hash type '{other}'"),
    }
}

/// The main's access to the keys it verifies, key `k` being `keys[k]`: their data `key_<name>(k)` and, for
/// univariate GL keys, `ConstraintRootsAt(k)` (a BN128 key's `ConstraintEval` is called directly) or, for
/// multilinear ones, `Ml<Pass>RootsAt(k)`.
pub fn key_dispatch(keys: &[KeyData], gl: bool) -> String {
    if keys.is_empty() {
        return String::new();
    }
    let mut out = String::from(
        "// The data of the keys this circuit verifies (lib_params.rs): key_<name>(k) is key k's <name>.\n",
    );
    out += &lib_params::key_functions(keys);
    out += &ml_constraints::ml_key_dispatch(keys);
    let uni: Vec<(usize, &KeyData)> = keys.iter().enumerate().filter(|(_, key)| !key.ml).collect();
    if gl && !uni.is_empty() {
        out += "
// Key k's constraints at xi.
template ConstraintRootsAt(k) {
    signal input evals[key_nEvals(k)][3];
    signal input challenges[key_nChallenges(k)][3];
    signal input publics[nonEmpty(key_nPublics(k))];
    signal input proofvalues[nonEmpty(key_nProofValues(k))][3];
    signal input airvalues[nonEmpty(key_nAirValues(k))][3];
    signal input airgroupvalues[nonEmpty(key_nAirgroupValues(k))][3];
    signal output roots[key_nRoots(k)][3];

";
        let call = |s: &str| {
            format!(
                "roots <== ConstraintRoots{s}()(evals, challenges, publics, proofvalues, airvalues, airgroupvalues);"
            )
        };
        // One key: its roots; more: one branch per key.
        if keys.len() == 1 {
            out += &format!("    {}\n", call(&keys[0].suffix));
        } else {
            for (k, key) in uni {
                out += &format!("    if (k == {k}) {{ {} }}\n", call(&key.suffix));
            }
        }
        out += "}\n";
    }
    out
}

/// The validated constraint DAG of `vi` and the resolver of `si`.
pub(crate) fn dag_and_ctx(si: &StarkInfo, vi: &Value) -> Result<(ConstraintDag, LowerCtx)> {
    let dag = ConstraintDag::from_verifierinfo(vi, &FieldCfg::goldilocks()).map_err(|e| anyhow!("{e:?}"))?;
    let ctx = LowerCtx::new(lower_tables(si)?).map_err(|e| anyhow!("{e:?}"))?;
    Ok((dag, ctx))
}

/// The constraint DAG's resolver tables of a Goldilocks starkinfo.
pub fn lower_tables(si: &StarkInfo) -> Result<LowerTables> {
    si.dag_lower_tables().map_err(|e| anyhow!(e))
}
