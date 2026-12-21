//! Loading a multilinear AIR's verifying key: its shape from the starkinfo, its constraints from
//! `<AIR>.mlverifier.json`.

use constraint_dag::{ColRef, ColType, LowerTables};
use proofman_verifier::multilinear::{
    global_col, global_const_col, global_custom_col, MlCustomCommit, MlError, MlParams, MlShape, MlVerifierKey,
};

use crate::{PolMap, PublicValues, StarkInfo};

/// The key of the AIR of `si`, from its `<AIR>.mlverifier.json`.
pub fn load_ml_key(si: &StarkInfo, json: &str) -> Result<MlVerifierKey, MlError> {
    let v: serde_json::Value =
        serde_json::from_str(json).map_err(|e| MlError::Malformed(format!("mlverifier: {e}")))?;
    let params = serde_json::from_value(v["params"].clone())
        .map_err(|e| MlError::Malformed(format!("mlverifier params: {e}")))?;
    resolve_ml_key(si, &v, params)
}

/// [`load_ml_key`] of an `mlverifier` JSON value, under `params`.
pub fn resolve_ml_key(si: &StarkInfo, v: &serde_json::Value, params: MlParams) -> Result<MlVerifierKey, MlError> {
    let shape = ml_shape(si, params)?;
    let tables = si.dag_lower_tables().map_err(MlError::Malformed)?;
    let ev_cols = ml_ev_cols(si, &shape, &tables);
    MlVerifierKey::from_resolved(shape, v, tables, &ev_cols)
}

/// The first global slot and slot count of each evMap column of `tables`, `None` for one the proof does not open.
pub fn ml_ev_cols(si: &StarkInfo, shape: &MlShape, tables: &LowerTables) -> Vec<Option<(usize, u8)>> {
    let cm = si.cm_pols_map.as_deref().unwrap_or(&[]);
    let col = |r: &ColRef| -> Option<(usize, u8)> {
        match r.col {
            ColType::Witness => {
                let p = cm.get(r.id as usize)?;
                let (stage, dim) = (p.stage as usize, p.dim.max(1));
                // an extension column's slots stay inside its stage's section
                let fits = |n: &u32| p.stage_pos + dim <= *n as u64;
                (stage >= 1 && shape.cols_per_stage.get(stage - 1).is_some_and(fits))
                    .then(|| (global_col(shape, stage as u8, p.stage_pos as u32), dim as u8))
            }
            ColType::Fixed => (r.id < shape.n_const_cols).then(|| (global_const_col(shape, r.id), 1)),
            ColType::Custom => {
                let c = r.commit_id? as usize;
                let p = si.custom_commits_map.get(c)?.as_ref()?.get(r.id as usize)?;
                (c < shape.custom_commits.len() && p.dim <= 1)
                    .then(|| (global_custom_col(shape, c as u8, p.stage_pos as u32), 1))
            }
        }
    };
    tables.ev_map.iter().map(col).collect()
}

/// The shape the starkinfo of a multilinear AIR describes, under `params`.
fn ml_shape(si: &StarkInfo, params: MlParams) -> Result<MlShape, MlError> {
    let bad = |what: &str| MlError::Malformed(format!("starkinfo: {what}"));
    let small = |x: u64, what: &str| u32::try_from(x).map_err(|_| bad(what));
    let section = |k: &str| si.map_sections_n.get(k).copied().ok_or_else(|| bad(&format!("no {k} section")));
    let mut cols_per_stage = (1..=si.n_stages)
        .map(|s| small(section(&format!("cm{s}"))?, "a stage width past u32"))
        .collect::<Result<Vec<_>, _>>()?;
    // GKR-mode airs declare stage-2 challenges but commit no stage-2 columns: no empty matrices
    while cols_per_stage.last() == Some(&0) {
        cols_per_stage.pop();
    }
    if cols_per_stage.is_empty() {
        return Err(bad("the AIR commits no witness columns"));
    }
    let custom_commits = (si.custom_commits.iter())
        .map(|cc| {
            let root = |p: &PublicValues| small(p.idx, "a root public");
            let publics = cc.public_values.iter().map(root).collect::<Result<Vec<_>, _>>()?;
            let publics =
                publics.try_into().map_err(|_| bad(&format!("custom commit '{}' needs 4 root publics", cc.name)))?;
            let n_cols = small(section(&format!("{}0", cc.name))?, "a custom commit width")?;
            Ok(MlCustomCommit { name: cc.name.clone(), n_cols, publics })
        })
        .collect::<Result<Vec<_>, MlError>>()?;
    let stages = |m: &Option<Vec<PolMap>>| m.iter().flatten().map(|p| p.stage as u8).collect::<Vec<u8>>();
    let opening_offsets = (si.opening_points.iter())
        .map(|&o| i32::try_from(o).map_err(|_| bad("an opening point past i32")))
        .collect::<Result<_, _>>()?;
    Ok(MlShape {
        airgroup_id: small(si.airgroup_id, "airgroupId")?,
        air_id: small(si.air_id, "airId")?,
        circuit_type: si.circuit_type.ok_or_else(|| bad("no circuitType"))?,
        n_bits: small(si.stark_struct.n_bits, "nBits")?,
        cols_per_stage,
        n_const_cols: small(si.n_constants, "nConstants")?,
        custom_commits,
        n_publics: small(si.n_publics, "nPublics")?,
        challenge_stages: stages(&si.challenges_map),
        airvalue_stages: stages(&si.airvalues_map),
        airgroupvalue_stages: stages(&si.airgroupvalues_map),
        proofvalue_stages: stages(&si.proofvalues_map),
        opening_offsets,
        params,
    })
}
