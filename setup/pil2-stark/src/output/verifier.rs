use anyhow::{anyhow, Result};
use std::fs;

use proofman_common::hash_family::{self, HashFamily};
use proofman_verifier::LdtInfo;
use proofman_verifier::{AirConstraints, LowerTables};
use crate::types::stark_info::{StarkInfo, VerifierInfo};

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

fn prepare_verifier_rust(
    stark_info: &StarkInfo,
    verifier_info: &VerifierInfo,
    family: HashFamily,
    api: Api,
) -> Result<String> {
    let common = &stark_info.common;
    let info = common.verifier_info().map_err(|e| anyhow!("the native verifier cannot take this key: {e}"))?;
    // The multiproof codec replays a final proof of three roots and no values or custom trees.
    let layout = info.proof_layout();
    if stark_info.multiproof && (layout.n_values > 0 || !layout.custom_widths.is_empty() || info.n_stages != 2) {
        anyhow::bail!("a multiproof key has 2 stages and no values or custom commits");
    }
    let hash = common.commitment_hash(family);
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
    let ldt_import = match info.ldt {
        LdtInfo::Fri(_) => "FriInfo",
        LdtInfo::Stir(_) => "StirParams",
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

    lines.extend(verifier_info_rust(&info));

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

/// `fn verifier_info() -> VerifierInfo` rendering `info`.
fn verifier_info_rust(info: &proofman_verifier::VerifierInfo) -> Vec<String> {
    let mut lines = vec!["#[rustfmt::skip]".to_string(), "fn verifier_info() -> VerifierInfo {".into()];
    lines.push("    VerifierInfo {".into());
    lines.push(format!("        n_stages: {},", info.n_stages));
    lines.push(format!("        n_constants: {},", info.n_constants));
    lines.push(format!("        n_evals: {},", info.n_evals));
    lines.push(format!("        n_bits: {},", info.n_bits));
    lines.push(format!("        n_bits_ext: {},", info.n_bits_ext));
    lines.push(format!("        challenge_stages: vec!{:?},", info.challenge_stages));
    lines.push(format!("        airgroup_values_stage: vec!{:?},", info.airgroup_values_stage));
    lines.push(format!("        air_values_stage: vec!{:?},", info.air_values_stage));
    lines.push("        custom_commits: vec![".into());
    for cc in &info.custom_commits {
        lines.push(format!(
            "            CustomCommitInfo {{ n_cols: {}, public_values: {:?} }},",
            cc.n_cols, cc.public_values
        ));
    }
    lines.push("        ],".into());
    lines.push(format!("        circuit_type: {:?},", info.circuit_type));
    lines.push(format!("        xi_idx: {},", info.xi_idx));
    lines.push(format!("        vf1_idx: {},", info.vf1_idx));
    lines.push(format!("        vf2_idx: {},", info.vf2_idx));
    lines.push(format!("        n_challenges_total: {},", info.n_challenges_total));
    lines.push(format!("        num_vals: vec!{:?},", info.num_vals));
    lines.push(format!("        opening_points: vec!{:?},", info.opening_points));
    lines.push(format!("        q_deg: {},", info.q_deg));
    lines.push(format!("        q_index: {},", info.q_index));
    lines.push("        fri_ev_groups: vec![".into());
    for g in &info.fri_ev_groups {
        let refs: Vec<String> = (g.refs.iter())
            .map(|r| format!("FriEvalRef::new({}, {}, {}, {})", r.bucket, r.offset, r.dim, r.col))
            .collect();
        lines.push(format!("            FriEvalGroup {{ opening: {}, refs: vec![{}] }},", g.opening, refs.join(", ")));
    }
    lines.push("        ],".into());
    match &info.ldt {
        LdtInfo::Fri(f) => {
            lines.push("        ldt: LdtInfo::Fri(FriInfo {".into());
            lines.push(format!("            arity: {},", f.arity));
            lines.push(format!("            n_queries: {},", f.n_queries));
            lines.push(format!("            steps: vec!{:?},", f.steps));
            lines.push(format!("            last_level_verification: {},", f.last_level_verification));
            lines.push(format!("            pow_bits: {},", f.pow_bits));
        }
        LdtInfo::Stir(p) => {
            lines.push("        ldt: LdtInfo::Stir(StirParams {".into());
            lines.push(format!("            folding_factors: vec!{:?},", p.folding_factors));
            lines.push(format!("            log_degrees: vec!{:?},", p.log_degrees));
            lines.push(format!("            log_domain_sizes: vec!{:?},", p.log_domain_sizes));
            lines.push(format!("            num_queries: vec!{:?},", p.num_queries));
            lines.push(format!("            grinding_bits_queries: vec!{:?},", p.grinding_bits_queries));
            lines.push(format!("            arity: {},", p.arity));
            lines.push(format!("            last_level_verification: {},", p.last_level_verification));
        }
    }
    lines.extend(["        }),".to_string(), "    }".into(), "}\n".into()]);
    lines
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
