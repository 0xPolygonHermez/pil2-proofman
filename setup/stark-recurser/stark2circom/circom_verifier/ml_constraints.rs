//! A multilinear key's constraints as circom: per pass (the constraints and bus terms, the scalar bus terms) the cone
//! of its roots lowered by `constraint_roots`, read from the claimed openings as `MlConstraints::eval`.
//! `MlFinalCheck` (`verifier/ml/final_check.circom`) calls them through `Ml<Pass>RootsAt(k)`. Refused, as natively
//! unreachable: a boundary constraint (the mlverifier format has everyRow roots only), an extension column (only
//! stage 1 is committed) and a scalar bus term reading a column (`verify_air` refuses it).

use anyhow::{anyhow, bail, Result};
use pil_info::core::dag::format::{ConstraintDag, DagBoundary, DagField, DagNode, DagRoot};
use pil_info::core::dag::lower_code::{LowerCtx, Operand};
use proofman_common::{ml_ev_cols, StarkInfo};
use proofman_verifier::multilinear::{challenge_ids_for_stage, Boundary, ClaimIndex, MlRootLayout, MlVerifierKey};

use super::constraint_roots::constraint_roots;
use super::lib_params::KeyData;

/// The passes, in `Ml<Pass>RootsAt` names.
const PASSES: [&str; 2] = ["Constraints", "Scalar"];

/// `dag` reduced to the cone of `roots`, each an everyRow root (the pass decides where it holds).
fn cone_dag(dag: &ConstraintDag, roots: &[usize]) -> ConstraintDag {
    let mut keep = vec![false; dag.nodes.len()];
    let mut stack: Vec<u32> = roots.iter().map(|&r| dag.roots[r].node).collect();
    while let Some(i) = stack.pop() {
        if !std::mem::replace(&mut keep[i as usize], true) {
            match dag.nodes[i as usize] {
                DagNode::Add { a, b } | DagNode::Sub { a, b } | DagNode::Mul { a, b } => stack.extend([a, b]),
                DagNode::Neg { a } => stack.push(a),
                _ => {}
            }
        }
    }
    let mut id = vec![u32::MAX; dag.nodes.len()];
    let mut nodes = Vec::new();
    for (i, node) in dag.nodes.iter().enumerate().filter(|&(i, _)| keep[i]) {
        id[i] = nodes.len() as u32;
        let m = |c: u32| id[c as usize];
        nodes.push(match *node {
            DagNode::Add { a, b } => DagNode::Add { a: m(a), b: m(b) },
            DagNode::Sub { a, b } => DagNode::Sub { a: m(a), b: m(b) },
            DagNode::Mul { a, b } => DagNode::Mul { a: m(a), b: m(b) },
            DagNode::Neg { a } => DagNode::Neg { a: m(a) },
            ref leaf => leaf.clone(),
        });
    }
    let roots = (roots.iter().map(|&r| &dag.roots[r]))
        .map(|r| DagRoot { node: id[r.node as usize], boundary: DagBoundary::EveryRow, label: r.label.clone() })
        .collect();
    ConstraintDag { version: dag.version, field: dag.field.clone(), ext_dim: dag.ext_dim, nodes, roots }
}

/// The root indices of each pass.
fn passes(vk: &MlVerifierKey) -> Result<[Vec<usize>; 2]> {
    let (cons, lay) = (&vk.constraints, *vk.constraints.layout());
    if let Some(t) = (0..lay.n_constraints).find(|&t| cons.boundary(t) != Boundary::EveryRow) {
        bail!("constraint {t} is a boundary one, which no mlverifier key has");
    }
    let terms = |n: usize, at: fn(&MlRootLayout, usize) -> (usize, usize)| {
        (0..n).flat_map(move |t| <[usize; 2]>::from(at(&lay, t)))
    };
    let constraints = (0..lay.n_constraints).chain(terms(lay.n_bus_terms(), MlRootLayout::bus_term)).collect();
    Ok([constraints, terms(lay.n_scalar_terms(), MlRootLayout::scalar_term).collect()])
}

/// `template MlRoots{suffix}{Pass}()` of each pass, its roots from the claims (`claims[nonEmpty(nClaims)]`), the
/// stage-2 challenges and the scalar inputs, each padded to one entry, as `Ml<Pass>RootsAt` passes them.
pub(crate) fn ml_constraint_templates(
    suffix: &str,
    si: &StarkInfo,
    mlverifier: &serde_json::Value,
    vk: &MlVerifierKey,
) -> Result<String> {
    let dag = ConstraintDag::from_verifierinfo(mlverifier, DagField::Goldilocks)
        .map_err(|e| anyhow!("mlverifier constraintDag: {e:?}"))?;
    let ctx = LowerCtx::new(si.dag_lower_tables().map_err(|e| anyhow!(e))?).map_err(|e| anyhow!("{e:?}"))?;
    let t = ctx.tables();
    let ev_cols = ml_ev_cols(si, &vk.shape, t);
    let len1 = |n: usize| n.max(1);
    let n_ch2 = challenge_ids_for_stage(vk, 2).count();
    let sizes = [
        (t.n_publics as usize, vk.n_publics as usize),
        (t.proof_values_stage.len(), vk.proofvalue_stages.len()),
        (t.air_values_stage.len(), vk.airvalue_stages.len()),
        (t.airgroup_values_stage.len(), vk.airgroupvalue_stages.len()),
        (t.challenges.len(), vk.challenge_stages.len()),
    ];
    if let Some((a, b)) = sizes.iter().find(|(a, b)| a != b) {
        bail!("the starkinfo's tables ({a}) and the key ({b}) disagree");
    }
    let index = ClaimIndex::new(vk.total_cols(), vk.kernels().len(), &vk.claims);
    let claim = |slot: usize, kernel: usize| {
        index.find(slot, kernel).ok_or_else(|| anyhow!("slot {slot} has no claim at kernel {kernel}"))
    };

    let mut out = String::new();
    for (pass, roots) in PASSES.iter().zip(passes(vk)?) {
        let mut w = format!(
            "template MlRoots{suffix}{pass}() {{\n    signal input claims[{}][3];\n    signal input ch2[{}][3];\n    \
             signal input publics[{}];\n    signal input proofvalues[{}][3];\n    signal input airvalues[{}][3];\n    \
             signal input airgroupvalues[{}][3];\n    signal output roots[{}][3];\n",
            len1(vk.claims.len()),
            len1(n_ch2),
            len1(t.n_publics as usize),
            len1(t.proof_values_stage.len()),
            len1(t.air_values_stage.len()),
            len1(t.airgroup_values_stage.len()),
            roots.len(),
        );
        if roots.is_empty() {
            out += &w;
            out += "}\n\n";
            continue;
        }
        let cone = cone_dag(&dag, &roots);
        let core = constraint_roots(&format!("Ml{suffix}{pass}"), &cone, &ctx)?;

        // evals[k]: the opening of evMap column k at its offset's kernel
        let mut evals = vec![None; t.ev_map.len()];
        for (i, node) in cone.nodes.iter().enumerate() {
            let Some(Operand::Eval(k)) = ctx.resolve(i as u32, node).map_err(|e| anyhow!("{e:?}"))? else { continue };
            let (k, r) = (k as usize, &t.ev_map[k as usize]);
            let (c, dim) = ev_cols[k].ok_or_else(|| anyhow!("evMap {k} is not opened"))?;
            // only stage 1 is committed: every opened column is a base one
            if dim != 1 || *pass == "Scalar" {
                bail!("{pass} root reads evMap {k} ({dim} slots), which verify_air refuses");
            }
            let kernel = (i32::try_from(r.offset).ok().and_then(|o| vk.offset_index(o)))
                .ok_or_else(|| anyhow!("no kernel opens offset {}", r.offset))?;
            evals[k] = Some(format!("claims[{}]", claim(c, kernel)?));
        }
        w += &format!("    signal evals[{}][3];\n", t.ev_map.len());
        for (k, e) in evals.iter().enumerate() {
            w += &format!("    evals[{k}] <== {};\n", e.as_deref().unwrap_or("[0, 0, 0]"));
        }
        w += &format!("    signal challenges[{}][3];\n", len1(t.challenges.len()));
        let mut ch = vec![None; len1(t.challenges.len())];
        for (j, id) in challenge_ids_for_stage(vk, 2).enumerate() {
            ch[id] = Some(j);
        }
        for (id, j) in ch.iter().enumerate() {
            w += &match j {
                Some(j) => format!("    challenges[{id}] <== ch2[{j}];\n"),
                None => format!("    challenges[{id}] <== [0, 0, 0];\n"),
            };
        }
        w += &format!(
            "    roots <== ConstraintRootsMl{suffix}{pass}()(evals, challenges, publics, proofvalues, airvalues, \
             airgroupvalues);\n}}\n\n"
        );
        out += &core.template;
        out += &w;
    }
    Ok(out)
}

/// `template Ml<Pass>RootsAt(k)` of each pass over the multilinear keys among `keys` (none: nothing): key `k`'s
/// `MlRoots{suffix}{Pass}`.
pub(crate) fn ml_key_dispatch(keys: &[KeyData]) -> String {
    let ml: Vec<(usize, &KeyData)> = keys.iter().enumerate().filter(|(_, key)| key.ml).collect();
    if ml.is_empty() {
        return String::new();
    }
    let sizes = ["key_nConstraints(k) + 2 * key_nBusTerms(k)", "2 * key_nScalarTerms(k)"];
    let mut out = String::new();
    for (pass, size) in PASSES.iter().zip(sizes) {
        out += &format!(
            "\n// Key k's {pass} constraint roots on its claims.\ntemplate Ml{pass}RootsAt(k) {{\n    \
             signal input claims[nonEmpty(key_nClaims(k))][3];\n    \
             signal input ch2[nonEmpty(key_nStage2Challenges(k))][3];\n    \
             signal input publics[nonEmpty(key_nPublics(k))];\n    \
             signal input proofvalues[nonEmpty(key_nProofValues(k))][3];\n    \
             signal input airvalues[nonEmpty(key_nAirValues(k))][3];\n    \
             signal input airgroupvalues[nonEmpty(key_nAirgroupValues(k))][3];\n    \
             signal output roots[{size}][3];\n\n"
        );
        for &(k, key) in &ml {
            let s = &key.suffix;
            let call =
                format!("roots <== MlRoots{s}{pass}()(claims, ch2, publics, proofvalues, airvalues, airgroupvalues);");
            out += &if keys.len() == 1 { format!("    {call}\n") } else { format!("    if (k == {k}) {{ {call} }}\n") };
        }
        out += "}\n";
    }
    out
}
