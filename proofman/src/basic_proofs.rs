//! A proof without aggregation, on disk: every basic instance's proof, univariate or multilinear,
//! with the publics and proof values that bind them, and its verifier. The verifier derives the
//! global challenge from the instances' own stage-1 roots, so no instance can be swapped or edited
//! without changing the challenge every other instance was proven under.

use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::path::Path;

use colored::Colorize;
use serde::{Deserialize, Serialize};

use proofman_common::hash_family::uni_verify_fn;
use proofman_common::{ProofCtx, ProofType, ProofmanError, ProofmanResult, Setup, SetupCtx};
use proofman_fields::{Goldilocks, PrimeField64};
use proofman_verifier::global::{verify_basic, BasicInstance, GlobalAir, GlobalError, GlobalVerifierKey, UniAir};
use proofman_verifier::AirConstraints;
use proofman_verifier::multilinear::{verify_air, Ext, MlSeed};

use crate::{ext_values_by_stage, AirIrCache};

/// Format tag prefixed to `basic_proofs.bin`; bump when the layout changes.
const MAGIC: &[u8; 8] = b"BASICP02";

/// One instance's proof, in the system its air is proven with.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum BasicProof {
    /// The flat univariate proof (`proof2pointer`), publics excluded.
    Univariate(Vec<u64>),
    /// The flat multilinear proof (`MlProofLayout`), publics and proof values excluded.
    Multilinear(Vec<u64>),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BasicInstanceProof {
    pub airgroup_id: usize,
    pub air_id: usize,
    pub proof: BasicProof,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BasicProofs {
    pub hash: String,
    pub publics: Vec<u64>,
    /// Packed as the prover keeps them: one slot at stage 1, three after.
    pub proof_values: Vec<u64>,
    /// The prover's; the verifier derives its own and rejects a different one.
    pub global_challenge: [u64; 3],
    pub instances: Vec<BasicInstanceProof>,
}

impl BasicProofs {
    pub fn save(&self, path: impl AsRef<Path>) -> ProofmanResult<()> {
        let mut bytes = MAGIC.to_vec();
        bincode::serde::encode_into_std_write(self, &mut bytes, bincode::config::standard())
            .map_err(|e| ProofmanError::ProofmanError(format!("encoding the basic proofs: {e}")))?;
        std::fs::write(path.as_ref(), bytes)?;
        Ok(())
    }

    pub fn load(path: impl AsRef<Path>) -> ProofmanResult<Self> {
        let bytes = std::fs::read(path.as_ref())?;
        let payload = bytes.strip_prefix(MAGIC.as_slice()).ok_or_else(|| {
            ProofmanError::InvalidProof(format!("{}: not a basic proofs file", path.as_ref().display()))
        })?;
        let (proofs, _) = bincode::serde::decode_from_slice(payload, bincode::config::standard())
            .map_err(|e| ProofmanError::InvalidProof(format!("{}: {e}", path.as_ref().display())))?;
        Ok(proofs)
    }
}

/// The global verifying key of the loaded proving key: its globalInfo and each air's setup.
fn global_key<F: PrimeField64>(pctx: &ProofCtx<F>, sctx: &SetupCtx<F>) -> ProofmanResult<GlobalVerifierKey> {
    let path = sctx.get_global_info_file();
    let gi: serde_json::Value = std::fs::read_to_string(&path)
        .map_err(|e| ProofmanError::InvalidSetup(format!("{path}: {e}")))
        .and_then(|s| serde_json::from_str(&s).map_err(|e| ProofmanError::InvalidSetup(format!("{path}: {e}"))))?;
    let mut airs = Vec::with_capacity(pctx.global_info.airs.len());
    for (airgroup_id, group) in pctx.global_info.airs.iter().enumerate() {
        let mut out = Vec::with_capacity(group.len());
        for air_id in 0..group.len() {
            let setup = sctx.get_setup(airgroup_id, air_id)?;
            let si = &setup.stark_info;
            let circuit_type = si.circuit_type.ok_or_else(|| {
                ProofmanError::InvalidSetup(format!("{} has no circuitType: regenerate the setup", setup.air_name))
            })?;
            let vk = setup.get_vk();
            out.push(GlobalAir {
                const_root: std::array::from_fn(|i| Goldilocks::new(vk[i])),
                circuit_type,
                n_airgroup_values: si.airgroupvalues_map.as_ref().map_or(0, Vec::len),
                airvalue_stages: si.airvalues_map.iter().flatten().map(|v| v.stage as u32).collect(),
            });
        }
        airs.push(out);
    }
    GlobalVerifierKey::from_global_info(&gi, airs).map_err(|e| ProofmanError::InvalidSetup(format!("{path}: {e}")))
}

/// A univariate air's native verifier: its geometry, the verifierinfo's constraint DAG and its constant root.
fn uni_air<F: PrimeField64>(
    pctx: &ProofCtx<F>,
    setup: &Setup<F>,
    airgroup_id: usize,
    air_id: usize,
) -> Result<UniAir, String> {
    let si = &setup.stark_info;
    let base = pctx.global_info.get_air_setup_path(airgroup_id, air_id, &ProofType::Basic).display().to_string();
    let path = format!("{base}.verifierinfo.json");
    let vi: serde_json::Value = std::fs::read_to_string(&path)
        .map_err(|e| e.to_string())
        .and_then(|s| serde_json::from_str(&s).map_err(|e| e.to_string()))
        .map_err(|e| format!("{path}: {e}"))?;
    let dag = vi.get("constraintDag").ok_or_else(|| format!("{path}: no constraintDag"))?.to_string();
    let constraints = AirConstraints::from_json(&dag, &si.dag_lower_tables()?).map_err(|e| format!("{path}: {e:?}"))?;
    let hash = si.commitment_hash(pctx.global_info.hash);
    let vk = setup.get_vk();
    Ok(UniAir {
        info: si.verifier_info().map_err(|e| format!("{}: {e}", setup.air_name))?,
        constraints,
        const_root: std::array::from_fn(|i| Goldilocks::new(vk[i])),
        verify: uni_verify_fn(hash, si.stark_struct.merkle_tree_arity)?,
    })
}

/// Verify `proofs` against the proving key loaded in `pctx`/`sctx` with the crate's `verify_basic`: the global
/// challenge from the instances' contributions, each instance with its own verifier, then the global constraints.
pub fn verify_basic_proofs<F>(
    pctx: &ProofCtx<F>,
    sctx: &SetupCtx<F>,
    ir_cache: &AirIrCache,
    proofs: &BasicProofs,
) -> ProofmanResult<()>
where
    F: PrimeField64,
{
    let invalid = |m: String| Err(ProofmanError::InvalidProof(m));
    if proofs.hash != pctx.global_info.hash.as_str() {
        return invalid(format!("proven with {}, the key is {}", proofs.hash, pctx.global_info.hash.as_str()));
    }
    let n_packed = pctx.get_proof_values().len();
    if proofs.proof_values.len() != n_packed {
        return invalid(format!("{} proof values, the key holds {n_packed}", proofs.proof_values.len()));
    }
    let gvk = global_key(pctx, sctx)?;
    let publics: Vec<Goldilocks> = proofs.publics.iter().map(|&v| Goldilocks::new(v)).collect();
    let stages: Vec<u8> = gvk.tables.proof_values_stage.iter().map(|&st| st as u8).collect();
    let packed: Vec<Goldilocks> = proofs.proof_values.iter().map(|&v| Goldilocks::new(v)).collect();
    let proof_values = ext_values_by_stage(&packed, &stages)?;
    let instances: Vec<BasicInstance> = (proofs.instances.iter())
        .map(|inst| {
            let (BasicProof::Univariate(words) | BasicProof::Multilinear(words)) = &inst.proof;
            BasicInstance { airgroup_id: inst.airgroup_id, air_id: inst.air_id, words }
        })
        .collect();
    let line = |i: usize| -> String {
        let inst = &proofs.instances[i];
        let name = sctx.get_setup(inst.airgroup_id, inst.air_id).map_or("?", |s| s.air_name.as_str());
        format!("Proof of {name} (instance {i} of the file)")
    };

    let mut uni_airs: HashMap<(usize, usize), UniAir> = HashMap::new();
    let mut i = 0;
    let verified = verify_basic(&gvk, &publics, &proof_values, &instances, |inst, gc| {
        let proof = &proofs.instances[i].proof;
        let setup = sctx.get_setup(inst.airgroup_id, inst.air_id).map_err(|e| e.to_string())?;
        if matches!(proof, BasicProof::Multilinear(_)) != setup.stark_info.multilinear {
            return Err(format!("{}: a proof of the other system", setup.air_name));
        }
        let values = if setup.stark_info.multilinear {
            let key = ir_cache.key(setup).map_err(|e| e.to_string())?;
            let vk = setup.get_vk();
            let root = std::array::from_fn(|k| Goldilocks::new(vk[k]));
            let seed = MlSeed::Global(Ext::from_array(gc));
            let proof = verify_air(&key, inst.words, &publics, &root, seed, &proof_values)
                .map_err(|e| format!("{}: multilinear proof rejected: {e}", setup.air_name))?;
            proof.airgroup_values
        } else {
            let air = match uni_airs.entry((inst.airgroup_id, inst.air_id)) {
                Entry::Occupied(e) => e.into_mut(),
                Entry::Vacant(e) => e.insert(uni_air(pctx, setup, inst.airgroup_id, inst.air_id)?),
            };
            (air.verify)(inst.words, &publics, &air.const_root, &proof_values, gc, &air.info, &air.constraints)
                .ok_or_else(|| format!("{}: univariate proof rejected", setup.air_name))?
        };
        tracing::info!("    {}", format!("\u{2713} {} was verified", line(i)).bright_green().bold());
        i += 1;
        Ok(values)
    });
    match verified {
        Ok(gc) if gc.map(|v| v.as_canonical_u64()) != proofs.global_challenge => {
            return invalid("the global challenge does not follow from the instances' contributions".into());
        }
        Ok(_) => {}
        Err(GlobalError::Instance { index, reason }) => {
            tracing::error!("{reason}");
            tracing::info!("··· {}", format!("\u{2717} {} was not verified", line(index)).bright_red().bold());
            return invalid("Basic proofs were not verified".into());
        }
        Err(GlobalError::Constraint(id)) => {
            let labels = pctx.global_info.global_constraint_labels();
            let label = labels.get(id).filter(|l| l.len() <= 100).map_or("", String::as_str);
            tracing::info!("    · Global Constraint #{id} {} -> {label}", "is invalid".bright_red());
            return invalid("Basic proofs were not verified".into());
        }
        Err(e) => return invalid(e.to_string()),
    }
    tracing::info!("··· {}", "\u{2713} All proofs were successfully verified".bright_green().bold());
    Ok(())
}
