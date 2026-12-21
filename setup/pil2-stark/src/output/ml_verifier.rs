//! `<AIR>.verifier.rs`: a multilinear AIR's native verifier, its key embedded (as univariate's `verifier.rs`): the
//! shape and constraint DAG as JSON, the tables the DAG resolves against, each evMap column's slots and the fixed
//! columns' root. The verifier crate builds the key from them once (`MlVerifierKey::from_embedded`).

use anyhow::{anyhow, Result};
use proofman_common::{ml_ev_cols, StarkInfo};
use proofman_multilinear::MlVerifierKey;

use crate::output::verifier::dag_tables_rust;

/// The verifier of `key`, the air of starkinfo `si` whose `mlverifier` value is `verifier` (its `params` are the
/// key's own); `const_root` is the setup's commitment to the fixed columns.
pub fn ml_verifier_rust(
    key: &MlVerifierKey,
    verifier: &serde_json::Value,
    si: &StarkInfo,
    const_root: &[u64; 4],
) -> Result<String> {
    let tables = &si.dag_lower_tables().map_err(|e| anyhow!("the verifier's tables: {e}"))?;
    let ev_cols = &ml_ev_cols(si, &key.shape, tables);
    let shape = serde_json::to_string(&key.shape)?;
    let mut constraints = verifier.clone();
    constraints.as_object_mut().ok_or_else(|| anyhow!("mlverifier is not an object"))?.remove("params");
    let constraints = serde_json::to_string(&constraints)?;
    // what the verifier will rebuild: refuse here a key the embedded parts do not give back
    let rebuilt = MlVerifierKey::from_embedded(&shape, &constraints, tables.clone(), ev_cols)
        .map_err(|e| anyhow!("the embedded key does not resolve: {e}"))?;
    anyhow::ensure!(rebuilt == *key, "the embedded key is not the setup's");

    let mut lines = vec![
        "use alloc::vec;".to_string(),
        "use proofman_fields::Goldilocks;".into(),
        "use crate::global::MlAir;".into(),
        "use crate::multilinear::{MlError, MlVerifierKey};".into(),
        "use crate::{ColRef, ColType, LowerTables};".into(),
        String::new(),
        format!("const SHAPE: &str = {shape:?};"),
        format!("const CONSTRAINTS: &str = {constraints:?};"),
        "/// The fixed columns' commitment.".into(),
        format!("pub const CONST_ROOT: [u64; 4] = {const_root:?};"),
        "/// The first global slot and slot count of each `dag_tables()` evMap column.".into(),
        format!("const EV_COLS: &[Option<(usize, u8)>] = &{ev_cols:?};"),
        String::new(),
    ];
    lines.extend(dag_tables_rust(tables));
    lines.extend([
        String::new(),
        "/// The air's verifier in a set of basic proofs: its key, built from the embedded parts, and constant root."
            .into(),
        "pub fn air() -> Result<MlAir, MlError> {".into(),
        "    let key = MlVerifierKey::from_embedded(SHAPE, CONSTRAINTS, dag_tables(), EV_COLS)?;".into(),
        "    Ok(MlAir { key, const_root: CONST_ROOT.map(Goldilocks::new) })".into(),
        "}".into(),
    ]);
    Ok(lines.join("\n") + "\n")
}
