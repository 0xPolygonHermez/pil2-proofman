use anyhow::{anyhow, Result};
use std::fs;

use proofman_common::hash_family::{self, HashFamily};
use proofman_common::LowDegreeLayout;
use proofman_verifier::{AirConstraints, LowerTables};
use crate::types::stark_info::{StarkInfo, VerifierInfo};
use crate::types::stark_struct::LowDegreeTest;

pub fn write_verifier_rust_file(
    path: &str,
    stark_info: &StarkInfo,
    verifier_info: &VerifierInfo,
    hash: HashFamily,
) -> Result<()> {
    println!("> Writing rust verifier file");
    fs::write(path, prepare_verifier_rust(stark_info, verifier_info, hash, Api::Final)?)?;
    Ok(())
}

/// A basic univariate air's `<AIR>.verifier.rs` for the global verifier: its geometry, constraints and constant root.
pub fn basic_verifier_rust(
    stark_info: &StarkInfo,
    verifier_info: &VerifierInfo,
    hash: HashFamily,
    const_root: &[u64; 4],
) -> Result<String> {
    prepare_verifier_rust(stark_info, verifier_info, hash, Api::Basic(*const_root))
}

/// What a rendered verifier verifies: a final proof against its key, or a basic one in a set.
#[derive(Clone, Copy)]
enum Api {
    Final,
    Basic([u64; 4]),
}

/// The `challengesMap` position of challenge `stage_id` of stage `nStages + after` (xi: 2, vf1/vf2: 3).
fn deep_challenge_idx(stark_info: &StarkInfo, after: u64, stage_id: u64) -> Result<u64> {
    let stage = stark_info.n_stages + after;
    stark_info
        .challenges_map
        .iter()
        .position(|c| c.stage == stage && c.stage_id == stage_id)
        .map(|i| i as u64)
        .ok_or_else(|| anyhow::anyhow!("challengesMap has no challenge {stage_id} of stage {stage}"))
}

fn prepare_verifier_rust(
    stark_info: &StarkInfo,
    verifier_info: &VerifierInfo,
    family: HashFamily,
    api: Api,
) -> Result<String> {
    // The multiproof codec replays a final proof of three roots and no values or custom trees.
    let common = &stark_info.common;
    let layout = common.proof_layout();
    if stark_info.multiproof && (layout.n_values > 0 || !layout.custom_widths.is_empty() || stark_info.n_stages != 2) {
        anyhow::bail!("a multiproof key has 2 stages and no values or custom commits");
    }
    // The transcript draws the challenges in the map's order, stage by stage.
    let challenge_stages = (stark_info.challenges_map.iter())
        .map(|c| u32::try_from(c.stage).map_err(|_| anyhow!("challenge stage {} past u32", c.stage)))
        .collect::<Result<Vec<u32>>>()?;
    anyhow::ensure!(challenge_stages.windows(2).all(|w| w[0] <= w[1]), "challengesMap is not ordered by stage");
    // The Rust verifier checks f_M's values; only the recursivef carries its coefficients.
    if let LowDegreeTest::Fri(fri) = &stark_info.stark_struct.low_degree_test {
        if fri.final_pol_coefs {
            anyhow::bail!(
                "the Rust verifier reads FRI's final polynomial as values, and this stark info has finalPolCoefs"
            );
        }
    }
    let hash = stark_info.stark_struct.commitment_hash.unwrap_or_else(|| family.commitment_hash());
    // Leaf + compression hashes follow the Merkle tree arity; grinding is a fixed-width hash.
    let merkle_arity = stark_info.stark_struct.merkle_tree_arity;
    let merkle_hash_type = hash_family::rust_hash_type(hash, merkle_arity as u64);
    // The transcript CONSTRUCTION, not a hash to wrap in a sponge: BLAKE3's is not a sponge.
    let transcript_type = hash_family::rust_transcript_type(hash);
    let grinding_type = hash_family::rust_grinding_type(hash);
    // The constraints are the verifierinfo's constraintDag, verbatim: the verifier crate checks and resolves it
    // against the tables (as C++ checkConstraintDag), here first so that a key it refuses fails the setup.
    let dag_json = serde_json::to_string(&verifier_info.constraint_dag)?;
    let tables = stark_info.lower_tables.clone();
    AirConstraints::from_json(&dag_json, &tables).map_err(|e| anyhow!("the native verifier refuses the DAG: {e:?}"))?;

    let mut lines: Vec<String> = Vec::new();

    lines.push("use alloc::vec;".to_string());
    let mut hash_imports: Vec<&str> = Vec::new();
    for ht in [merkle_hash_type, grinding_type].into_iter().chain(hash_family::rust_transcript_imports(hash)) {
        if !hash_imports.contains(&ht) {
            hash_imports.push(ht);
        }
    }
    let verify_fn = match (api, stark_info.multiproof) {
        (Api::Basic(_), _) => "stark_verify_basic",
        (Api::Final, true) => "verify_multiproof",
        (Api::Final, false) => "stark_verify",
    };
    let ldt_import = match stark_info.stark_struct.low_degree_test {
        LowDegreeTest::Fri(_) => "FriInfo",
        LowDegreeTest::Stir(_) => "StirParams",
    };
    lines.push(format!("use proofman_fields::{{Goldilocks, {}}};", hash_imports.join(", ")));
    let cc_import = if layout.custom_widths.is_empty() { "" } else { "CustomCommitInfo, " };
    lines.push(format!(
        "use crate::{{{verify_fn}, {cc_import}FriEvalGroup, FriEvalRef, LdtInfo, {ldt_import}, VerifierInfo}};"
    ));
    lines.push("use crate::{AirConstraints, ColRef, ColType, LowerTables};".to_string());
    lines.push(match api {
        Api::Final => "use crate::VadcopFinalProof;".to_string(),
        Api::Basic(_) => "use crate::global::UniAir;".to_string(),
    });
    lines.push(String::new());

    // The constraint DAG and what it resolves against.
    lines.push(format!("const CONSTRAINT_DAG: &str = {dag_json:?};"));
    lines.push(String::new());
    lines.extend(dag_tables_rust(&tables));
    lines.push(String::new());

    // The shared STARK geometry, identical for both low-degree tests.

    let opening_points_str: Vec<String> = stark_info.opening_points.iter().map(|p| p.to_string()).collect();

    // The FRI query polynomial is structural, so the verifier evaluates it from
    // the evaluation map instead of an unrolled per-air function.
    let group_strs: Vec<String> = proofman_common::deep::fri_ev_groups(common)
        .iter()
        .map(|g| {
            let refs: Vec<String> = g
                .refs
                .iter()
                .map(|r| format!("FriEvalRef::new({}, {}, {}, {})", r.bucket, r.offset, r.dim, r.col))
                .collect();
            format!("FriEvalGroup {{ opening: {}, refs: vec![{}] }}", g.opening, refs.join(", "))
        })
        .collect();
    let fri_ev_groups_str =
        format!("        fri_ev_groups: vec![\n            {}\n        ],", group_strs.join(",\n            "));

    // Find q_index: the evMap index of the cm polynomial at stage nStages+1, stageId 0
    let q_index = (stark_info.cm_pols_map.iter().position(|p| p.stage == stark_info.n_stages + 1 && p.stage_id == 0))
        .ok_or_else(|| anyhow!("no Q column in cmPolsMap"))?;
    let q_ev_index = (stark_info
        .ev_map
        .iter()
        .position(|ev| ev.ev_type == proofman_common::EvMapEType::Cm && ev.id == q_index as u64))
    .ok_or_else(|| anyhow!("the Q column is not opened in evMap"))?;

    let num_vals: Vec<String> = layout.num_vals.iter().map(|v| v.to_string()).collect();
    let xi_idx = deep_challenge_idx(stark_info, 2, 0)?;
    let n_challenges_total = stark_info.challenges_map.len() + common.stark_struct.low_degree_test.num_ldt_challenges();
    let (vf1_idx, vf2_idx) = (deep_challenge_idx(stark_info, 3, 0)?, deep_challenge_idx(stark_info, 3, 1)?);
    let vec_str = |v: &[u64]| -> String { v.iter().map(|b| b.to_string()).collect::<Vec<String>>().join(", ") };

    // verifier_info function
    lines.push("#[rustfmt::skip]".to_string());
    lines.push("fn verifier_info() -> VerifierInfo {".to_string());
    lines.push("    VerifierInfo {".to_string());
    lines.push(format!("        n_stages: {},", stark_info.n_stages));
    lines.push(format!("        n_constants: {},", layout.n_constants));
    lines.push(format!("        n_evals: {},", layout.n_evals));
    lines.push(format!("        n_bits: {},", stark_info.stark_struct.n_bits));
    lines.push(format!("        n_bits_ext: {},", layout.n_bits_ext));
    lines.push(format!("        challenge_stages: vec!{challenge_stages:?},"));
    lines.push(format!("        airgroup_values_stage: vec!{:?},", tables.airgroup_values_stage));
    lines.push(format!("        air_values_stage: vec!{:?},", tables.air_values_stage));
    lines.push("        custom_commits: vec![".to_string());
    for (cc, &n_cols) in common.custom_commits.iter().zip(&layout.custom_widths) {
        let pv: Vec<u64> = cc.public_values.iter().map(|p| p.idx).collect();
        anyhow::ensure!(pv.len() == 4, "custom commit {}: its root is not 4 publics", cc.name);
        lines.push(format!("            CustomCommitInfo {{ n_cols: {n_cols}, public_values: {pv:?} }},"));
    }
    lines.push("        ],".to_string());
    lines.push(format!("        circuit_type: {:?},", common.circuit_type));
    lines.push(format!("        xi_idx: {xi_idx},"));
    lines.push(format!("        vf1_idx: {vf1_idx},"));
    lines.push(format!("        vf2_idx: {vf2_idx},"));
    lines.push(format!("        n_challenges_total: {n_challenges_total},"));
    lines.push(format!("        num_vals: vec![{}],", num_vals.join(", ")));
    lines.push(format!("        opening_points: vec![{}],", opening_points_str.join(", ")));
    lines.push(format!("        q_deg: {},", stark_info.q_deg));
    lines.push(format!("        q_index: {},", q_ev_index));
    lines.push(fri_ev_groups_str);
    match (&stark_info.stark_struct.low_degree_test, &layout.ldt) {
        (LowDegreeTest::Fri(fri), LowDegreeLayout::Fri { steps, n_queries, .. }) => {
            lines.push("        ldt: LdtInfo::Fri(FriInfo {".to_string());
            lines.push(format!("            arity: {},", layout.arity));
            lines.push(format!("            n_queries: {n_queries},"));
            lines.push(format!("            steps: vec![{}],", vec_str(steps)));
            lines.push(format!("            last_level_verification: {},", layout.last_level_verification));
            lines.push(format!("            pow_bits: {},", fri.grinding_bits_queries));
        }
        (LowDegreeTest::Stir(_), LowDegreeLayout::Stir(stir)) => {
            lines.push("        ldt: LdtInfo::Stir(StirParams {".to_string());
            lines.push(format!("            folding_factors: vec![{}],", vec_str(&stir.folding_factors)));
            lines.push(format!("            log_degrees: vec![{}],", vec_str(&stir.log_degrees)));
            lines.push(format!("            log_domain_sizes: vec![{}],", vec_str(&stir.log_domain_sizes)));
            lines.push(format!("            num_queries: vec![{}],", vec_str(&stir.num_queries)));
            lines.push(format!("            grinding_bits_queries: vec![{}],", vec_str(&stir.grinding_bits_queries)));
            lines.push(format!("            arity: {},", stir.arity));
            lines.push(format!("            last_level_verification: {},", stir.last_level_verification));
        }
        _ => anyhow::bail!("starkinfo and its proof layout disagree on the low-degree test"),
    }
    lines.push("        }),".to_string());
    lines.push("    }".to_string());
    lines.push("}\n".to_string());

    let generics = format!("{merkle_hash_type}, {merkle_hash_type}, {transcript_type}, {grinding_type}");
    if let Api::Basic(root) = api {
        lines.extend([
            format!("pub const CONST_ROOT: [u64; 4] = {root:?};\n"),
            "/// The air's verifier in a set of basic proofs; `None` when the DAG does not check against its tables."
                .into(),
            "pub fn air() -> Option<UniAir> {".into(),
            "    Some(UniAir {".into(),
            "        info: verifier_info(),".into(),
            "        constraints: AirConstraints::from_json(CONSTRAINT_DAG, &dag_tables()).ok()?,".into(),
            "        const_root: CONST_ROOT.map(Goldilocks::new),".into(),
            format!("        verify: {verify_fn}::<{generics}>,"),
            "    })".into(),
            "}".into(),
        ]);
        return Ok(lines.join("\n") + "\n");
    }
    // The verifier holds its constraints, parsed, checked and resolved once; `verify` builds one per call.
    lines.extend([
        "/// The verifier with its constraint DAG parsed, checked and resolved once: build one, verify many proofs."
            .into(),
        "pub struct Verifier {".into(),
        "    info: VerifierInfo,".into(),
        "    constraints: AirConstraints,".into(),
        "}\n".into(),
        "impl Verifier {".into(),
        "    /// `None` when the constraint DAG does not check against its tables.".into(),
        "    pub fn new() -> Option<Self> {".into(),
        "        let constraints = AirConstraints::from_json(CONSTRAINT_DAG, &dag_tables()).ok()?;".into(),
        "        Some(Verifier { info: verifier_info(), constraints })".into(),
        "    }\n".into(),
        "    pub fn verify(&self, proof: &VadcopFinalProof, vk: &[u64]) -> bool {".into(),
        "        self.verify_u64(&proof.proof_with_publics(), vk)".into(),
        "    }\n".into(),
        "    pub fn verify_u64(&self, proof: &[u64], vk: &[u64]) -> bool {".into(),
    ]);
    lines.push(format!("        {verify_fn}::<{generics}>(proof, vk, &self.info, &self.constraints)"));
    lines.extend([
        "    }".to_string(),
        "}\n".into(),
        "/// One `Verifier` per call: hold a `Verifier` to verify more than one proof.".into(),
        "pub fn verify(proof: &VadcopFinalProof, vk: &[u64]) -> bool {".into(),
        "    Verifier::new().is_some_and(|v| v.verify(proof, vk))".into(),
        "}\n".into(),
        "pub fn verify_u64(proof: &[u64], vk: &[u64]) -> bool {".into(),
        "    Verifier::new().is_some_and(|v| v.verify_u64(proof, vk))".into(),
        "}\n".into(),
    ]);

    if stark_info.multiproof {
        lines.push("/// Upper bound: a multiproof never outgrows the flat proof by more than its tag.".to_string());
        lines.push("pub fn max_proof_bytes() -> usize {".to_string());
        lines.push("    crate::expected_proof_size_bytes(&verifier_info()) + 8".to_string());
    } else {
        lines.push("pub fn expected_proof_bytes() -> usize {".to_string());
        lines.push("    crate::expected_proof_size_bytes(&verifier_info())".to_string());
    }
    lines.push("}\n".to_string());

    Ok(lines.join("\n"))
}

/// `fn dag_tables() -> LowerTables` rendering `t`.
pub(crate) fn dag_tables_rust(t: &LowerTables) -> Vec<String> {
    let mut lines =
        vec!["#[rustfmt::skip]".to_string(), "fn dag_tables() -> LowerTables {".into(), "    LowerTables {".into()];
    lines.push("        ev_map: vec![".into());
    for e in &t.ev_map {
        lines.push(format!(
            "            ColRef {{ col: ColType::{:?}, commit_id: {:?}, id: {}, offset: {} }},",
            e.col, e.commit_id, e.id, e.offset
        ));
    }
    lines.push("        ],".into());
    lines.push("        challenges: vec![".into());
    for &(stage, stage_id) in &t.challenges {
        lines.push(format!("            ({stage}, {stage_id}),"));
    }
    lines.push("        ],".into());
    lines.push(format!("        vc: {},", t.vc));
    lines.push(format!("        n_publics: {},", t.n_publics));
    lines.push(format!("        air_values_stage: vec!{:?},", t.air_values_stage));
    lines.push(format!("        proof_values_stage: vec!{:?},", t.proof_values_stage));
    lines.push(format!("        airgroup_values_stage: vec!{:?},", t.airgroup_values_stage));
    lines.push(format!("        ext_dim: {},", t.ext_dim));
    lines.push("    }".into());
    lines.push("}".into());
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::output::test_support::full_random;
    use pil_info::core::dag::format::{DagBoundary, DagNode, DagRoot};

    /// The rendered verifier carries the DAG verbatim and the tables it resolves against, and calls the DAG path.
    #[test]
    fn the_rendered_verifier_reads_the_dag() {
        let mut rendered = 0;
        for f in full_random(6) {
            let mut si = f.si.clone();
            si.custom_commits.clear();
            let out = match prepare_verifier_rust(&si, &f.vi, HashFamily::Blake3, Api::Final) {
                Ok(out) => out,
                // a random DAG may read a value, which the native verifier refuses
                Err(e) => {
                    assert!(format!("{e:#}").contains("value"), "{e:#}");
                    continue;
                }
            };
            let json = serde_json::to_string(&f.vi.constraint_dag).unwrap();
            assert!(out.contains(&format!("const CONSTRAINT_DAG: &str = {json:?};")), "{out}");
            assert!(out.contains(&format!("        n_publics: {},", si.n_publics)), "{out}");
            assert_eq!(out.matches("            ColRef {").count(), si.ev_map.len());
            assert_eq!(out.matches("            (").count(), si.challenges_map.len());
            assert!(out.contains("AirConstraints::from_json(CONSTRAINT_DAG, &dag_tables()).ok()?"), "{out}");
            assert!(out.contains("(proof, vk, &self.info, &self.constraints)"), "{out}");
            assert!(!out.contains("q_verify"), "{out}");
            rendered += 1;
        }
        assert!(rendered > 0, "every random key read a value");
    }

    #[test]
    fn the_setup_fails_on_a_dag_the_native_verifier_refuses() {
        let f = full_random(1).pop().expect("a random key");
        let (si, mut vi) = (f.si, f.vi);
        let dag = &mut vi.constraint_dag;
        dag.nodes.push(DagNode::AirValue { id: 0 });
        dag.roots.push(DagRoot {
            node: dag.nodes.len() as u32 - 1,
            boundary: DagBoundary::EveryRow,
            label: "av".into(),
        });
        let e = prepare_verifier_rust(&si, &vi, HashFamily::Blake3, Api::Final).expect_err("an air value is refused");
        assert!(format!("{e:#}").contains("value"), "{e:#}");
    }
}
