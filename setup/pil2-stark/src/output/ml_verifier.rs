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
        "use crate::multilinear::{verify_air, Ext, MlError, MlProof, MlSeed, MlVerifierKey};".into(),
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
        "/// The key, built from the embedded parts.".into(),
        "pub fn key() -> Result<MlVerifierKey, MlError> {".into(),
        "    MlVerifierKey::from_embedded(SHAPE, CONSTRAINTS, dag_tables(), EV_COLS)".into(),
        "}\n".into(),
        "/// The verifier with its key built once: build one, verify many proofs.".into(),
        "pub struct Verifier {".into(),
        "    key: MlVerifierKey,".into(),
        "}\n".into(),
        "impl Verifier {".into(),
        "    pub fn new() -> Result<Self, MlError> {".into(),
        "        Ok(Verifier { key: key()? })".into(),
        "    }\n".into(),
        "    pub fn key(&self) -> &MlVerifierKey {".into(),
        "        &self.key".into(),
        "    }\n".into(),
        "    /// The flat proof `words` under the publics, `seed` and proof values; the proof, for its airgroup values."
            .into(),
        "    pub fn verify(".into(),
        "        &self,".into(),
        "        words: &[u64],".into(),
        "        publics: &[Goldilocks],".into(),
        "        seed: MlSeed,".into(),
        "        proof_values: &[Ext],".into(),
        "    ) -> Result<MlProof, MlError> {".into(),
        "        verify_air(&self.key, words, publics, &CONST_ROOT.map(Goldilocks::new), seed, proof_values)".into(),
        "    }".into(),
        "}".into(),
    ]);
    Ok(lines.join("\n") + "\n")
}
