//! The multilinear verifier of one key ([`gen_stark_verifier_ml`]): its constraints (`MlRoots<sfx><Pass>`) and its
//! data past the shared prefix ([`ML_FIELDS`], emitted by `KeyData::ml`): its shape, the bus and WHIR schedules, the
//! grinding bits per site and where each section of its flat proof (`MlProofLayout`) starts. Names a univariate key
//! also has keep its meaning; an offset is -1 for a section the key's proof has none of. Everything else is the static
//! `StarkVerifierML(k)` (`helper_circuits/verifier/ml/ml_verifier.circom`).

use anyhow::{anyhow, bail, Result};
use proofman_common::hash_family::HashFamily;
use proofman_common::load_ml_key;
use serde_json::Value;
use proofman_verifier::multilinear::{
    block_fiber_bits, block_query_counts, challenge_ids_for_stage, fold_schedule, gkr_steps, KernelSpec, MlProofLayout,
    MlVerifierKey,
};

use super::lib_gl::key_suffix;
use super::lib_params::{a, n, parse_stark_info, KeyData, KeyOpts, Val};
use super::ml_constraints::ml_constraint_templates;
use super::{KeyVerifier, Pil2CircomOptions};

/// Generate the multilinear verifier constraints and data of a starkinfo and its `mlverifier.json`.
#[cfg_attr(not(test), allow(dead_code))] // the setup calls it from Task 11 (recursion)
pub(crate) fn gen_stark_verifier_ml(
    const_root: Option<&[String; 4]>,
    si: &Value,
    mlverifier: &Value,
    opts: &Pil2CircomOptions,
) -> Result<KeyVerifier> {
    let sfx = key_suffix(si);
    let info = parse_stark_info(si)?;
    let vk = load_ml_key(&info, &mlverifier.to_string()).map_err(|e| anyhow!("{e}"))?;
    let roots = ml_constraint_templates(&sfx, &info, mlverifier, &vk)?;
    let o = KeyOpts {
        verkey_input: opts.verkey_input,
        enable_input: opts.enable_input,
        const_root: const_root.cloned(),
        ..Default::default()
    };
    let data = KeyData::ml(&vk, &o, sfx)?;
    let family = match opts.hash {
        HashFamily::Blake3 => "blake3",
    };
    let circom = format!(
        "pragma circom 2.1.0;\npragma custom_templates;\n\ninclude \"verifier/family_ml_{family}.circom\";\n{roots}"
    );
    Ok(KeyVerifier { circom, data })
}

/// The names [`ml_fields`] emits, in order.
pub(crate) const ML_FIELDS: &[&str] = &[
    // Shape.
    "nBits",
    "circuitType",
    // How the circuit takes the key: rootC as an input or ROOT_C, and an enable input (as a univariate key).
    "verkeyInput",
    "enableInput",
    "ROOT_C",
    "arity",
    "lastLevels",
    "nStage2Challenges",
    "skipBits",
    "degree",
    "nCols",
    "nClaims",
    // The opening kernels (a rotation's shift mod 2^nBits, or a corner's row) and each claim's column and kernel.
    "nKernels",
    "KERNEL_ROT",
    "KERNEL_SHIFT",
    "CLAIM_COL",
    "CLAIM_KERNEL",
    // The constraints (batched by α), the scalar bus terms and the airgroup value of the bus result (-1: it must be 0).
    "nConstraints",
    "nScalarTerms",
    "busResult",
    "nMatrices",
    "MATRIX_COLS",
    "nCustom",
    "CUSTOM_ROOT_PUBLICS",
    "AIRGROUP_VALUE_STAGE",
    // The bus: its terms (0 without a bus) and GKR steps (sumcheck rounds, arity bits).
    "nBusTerms",
    "nGkrSteps",
    "GKR_ROUNDS",
    "GKR_ARITY",
    // WHIR: blocks, their folded variables and queries, the tail, and the grinding bits per site.
    "n0Bits",
    "nBlocks",
    "WHIR_K",
    "WHIR_QUERIES",
    "nTail",
    "batchingBits",
    "FOLD_BITS",
    "OOD_BITS",
    "QUERY_BITS",
    // Offsets of the flat proof's sections; arrays per GKR step, matrix or WHIR block.
    "offGkrPOut",
    "offGkrQOut",
    "OFF_GKR_ROUNDS",
    "OFF_GKR_CLAIMS",
    "offZcSkip",
    "offZcRounds",
    "offClaims",
    "offReductionRounds",
    "offColumnEvals",
    "offBatchingNonce",
    "offPhiRoot",
    "OFF_LAST_LEVEL",
    "offPhiLastLevel",
    "OFF_WHIR_ROUNDS",
    "OFF_WHIR_FOLDING_NONCES",
    "OFF_WHIR_ROOT",
    "OFF_WHIR_LAST_LEVEL",
    "OFF_WHIR_OOD_NONCE",
    "OFF_WHIR_OOD_ANSWER",
    "offFinalPoly",
    "OFF_WHIR_QUERY_NONCE",
    "OFF_WHIR1_ROWS",
    "OFF_WHIR1_ROW_PATHS",
    "offWhir1PhiLeaves",
    "offWhir1PhiPaths",
    "OFF_WHIR_LEAVES",
    "OFF_WHIR_PATHS",
    "offTailRounds",
];

/// Where `layout`'s section `name` starts, -1 when it has none.
pub(crate) fn offset(layout: &MlProofLayout, name: &str) -> i64 {
    layout.section(name).map_or(-1, |(at, _)| at as i64)
}

/// The [`ML_FIELDS`] of `vk`, whose flat proof is `layout`.
pub(crate) fn ml_fields(vk: &MlVerifierKey, layout: &MlProofLayout, o: &KeyOpts) -> Result<Vec<(&'static str, Val)>> {
    // verify_air refuses these
    if vk.n_stages() != 1 || vk.params.n_ood_samples != 1 {
        bail!("a multilinear key with {} stages and {} OOD samples", vk.n_stages(), vk.params.n_ood_samples);
    }
    let off = |name: &str| n(offset(layout, name));
    let offs = |r: std::ops::Range<usize>, name: fn(usize) -> String| {
        a(&r.map(|i| offset(layout, &name(i))).collect::<Vec<_>>())
    };
    let params = &vk.params;
    let nb = vk.n_bits as usize;
    let ks = fold_schedule(params, nb).map_err(|e| anyhow!("{e}"))?;
    let queries = block_query_counts(params, ks.len()).map_err(|e| anyhow!("{e}"))?;
    let (n0, llv) = (params.n0_bits(nb), params.last_level_verification);
    // the circuit takes arity^llv last-level nodes (univariate's format): every tree needs that many leaves
    if let Some(bits) = (0..ks.len()).map(|b| block_fiber_bits(n0, &ks, b)).min() {
        if llv > 0 && (1u64 << bits) < params.hash.arity().pow(llv as u32) {
            bail!("a WHIR tree of 2^{bits} leaves is below the {llv} last levels sent in clear");
        }
    }
    let blocks = 1..ks.len() + 1;
    let bus = vk.bus();
    let steps = bus.as_ref().map_or_else(Vec::new, |b| gkr_steps(b.term_bits() + nb));
    let committed = vk.cols_per_stage.iter().filter(|&&c| c > 0).map(|&c| c as usize);
    let consts = (vk.n_const_cols > 0).then_some(vk.n_const_cols as usize);
    let matrix_cols: Vec<usize> =
        committed.chain(consts).chain(vk.custom_commits.iter().map(|c| c.n_cols as usize)).collect();
    let kernels = vk.kernels();
    let shift = |k: &KernelSpec| match *k {
        KernelSpec::Rot(s) => (s as i64).rem_euclid(1 << nb) as u64,
        KernelSpec::Point(row) => row,
    };
    let fold_bits: Vec<u32> =
        ks.iter().enumerate().flat_map(|(b, &k)| (0..k).map(move |r| params.grinding.folding(b, r))).collect();

    let fields = vec![
        ("nBits", n(nb)),
        ("circuitType", n(vk.circuit_type)),
        ("verkeyInput", n(u64::from(o.verkey_input))),
        ("enableInput", n(u64::from(o.enable_input))),
        ("ROOT_C", a(&o.const_root.clone().unwrap_or_else(|| ["0".into(), "0".into(), "0".into(), "0".into()]))),
        ("arity", n(params.hash.arity())),
        ("lastLevels", n(params.last_level_verification)),
        ("nStage2Challenges", n(challenge_ids_for_stage(vk, 2).count())),
        ("skipBits", n(params.univariate_skip_bits.min(nb))),
        ("degree", n(vk.degree)),
        ("nCols", n(vk.total_cols())),
        ("nClaims", n(vk.claims.len())),
        ("nKernels", n(kernels.len())),
        ("KERNEL_ROT", a(&kernels.iter().map(|k| u8::from(matches!(k, KernelSpec::Rot(_)))).collect::<Vec<_>>())),
        ("KERNEL_SHIFT", a(&kernels.iter().map(shift).collect::<Vec<_>>())),
        ("CLAIM_COL", a(&vk.claims.iter().map(|c| c.0).collect::<Vec<_>>())),
        ("CLAIM_KERNEL", a(&vk.claims.iter().map(|c| c.1).collect::<Vec<_>>())),
        ("nConstraints", n(vk.constraints.layout().n_constraints)),
        ("nScalarTerms", n(bus.as_ref().map_or(0, |b| b.n_scalar_terms))),
        ("busResult", n(bus.and_then(|b| b.result_airgroupvalue).map_or(-1, i64::from))),
        ("nMatrices", n(matrix_cols.len())),
        ("MATRIX_COLS", a(&matrix_cols)),
        ("nCustom", n(vk.custom_commits.len())),
        ("CUSTOM_ROOT_PUBLICS", a(&vk.custom_commits.iter().flat_map(|c| c.publics).collect::<Vec<_>>())),
        ("AIRGROUP_VALUE_STAGE", a(&vk.airgroupvalue_stages)),
        ("nBusTerms", n(bus.as_ref().map_or(0, |b| b.n_terms))),
        ("nGkrSteps", n(steps.len())),
        ("GKR_ROUNDS", a(&steps.iter().map(|s| s.0).collect::<Vec<_>>())),
        ("GKR_ARITY", a(&steps.iter().map(|s| s.1).collect::<Vec<_>>())),
        ("n0Bits", n(n0)),
        ("nBlocks", n(ks.len())),
        ("WHIR_K", a(&ks)),
        ("WHIR_QUERIES", a(&queries)),
        ("nTail", n(nb - ks.iter().sum::<usize>())),
        ("batchingBits", n(params.grinding.batching)),
        ("FOLD_BITS", a(&fold_bits)),
        ("OOD_BITS", a(&(0..ks.len().saturating_sub(1)).map(|b| params.grinding.ood(b)).collect::<Vec<_>>())),
        ("QUERY_BITS", a(&(0..ks.len()).map(|b| params.grinding.queries(b)).collect::<Vec<_>>())),
        ("offGkrPOut", off("gkr_p_out")),
        ("offGkrQOut", off("gkr_q_out")),
        ("OFF_GKR_ROUNDS", offs(0..steps.len(), |i| format!("gkr{i}_rounds"))),
        ("OFF_GKR_CLAIMS", offs(0..steps.len(), |i| format!("gkr{i}_claims"))),
        ("offZcSkip", off("zc_skip")),
        ("offZcRounds", off("zc_rounds")),
        ("offClaims", off("claims")),
        ("offReductionRounds", off("reduction_rounds")),
        ("offColumnEvals", off("column_evals")),
        ("offBatchingNonce", off("batching_nonce")),
        ("offPhiRoot", off("phi_root")),
        ("OFF_LAST_LEVEL", offs(0..matrix_cols.len(), |m| format!("last_level{m}"))),
        ("offPhiLastLevel", off("phi_last_level")),
        ("OFF_WHIR_ROUNDS", offs(blocks.clone(), |i| format!("whir{i}_rounds"))),
        ("OFF_WHIR_FOLDING_NONCES", offs(blocks.clone(), |i| format!("whir{i}_folding_nonces"))),
        ("OFF_WHIR_ROOT", offs(blocks.clone(), |i| format!("whir{i}_root"))),
        ("OFF_WHIR_LAST_LEVEL", offs(blocks.clone(), |i| format!("whir{i}_last_level"))),
        ("OFF_WHIR_OOD_NONCE", offs(blocks.clone(), |i| format!("whir{i}_ood_nonce"))),
        ("OFF_WHIR_OOD_ANSWER", offs(blocks.clone(), |i| format!("whir{i}_ood_answer"))),
        ("offFinalPoly", off("final_poly")),
        ("OFF_WHIR_QUERY_NONCE", offs(blocks.clone(), |i| format!("whir{i}_query_nonce"))),
        ("OFF_WHIR1_ROWS", offs(0..matrix_cols.len(), |m| format!("whir1_rows{m}"))),
        ("OFF_WHIR1_ROW_PATHS", offs(0..matrix_cols.len(), |m| format!("whir1_row_paths{m}"))),
        ("offWhir1PhiLeaves", off("whir1_phi_leaves")),
        ("offWhir1PhiPaths", off("whir1_phi_paths")),
        ("OFF_WHIR_LEAVES", offs(blocks.clone(), |i| format!("whir{i}_leaves"))),
        ("OFF_WHIR_PATHS", offs(blocks.clone(), |i| format!("whir{i}_paths"))),
        ("offTailRounds", off("tail_rounds")),
    ];
    debug_assert!(fields.iter().map(|f| f.0).eq(ML_FIELDS.iter().copied()));
    Ok(fields)
}
