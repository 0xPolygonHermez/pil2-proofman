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
use proofman_verifier::global::{BasicInstance, GlobalAir, GlobalVerifierKey, UniAir};
use proofman_verifier::AirConstraints;
use proofman_verifier::multilinear::Ext;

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

/// Verify `proofs` against the proving key loaded in `pctx`/`sctx`: the global challenge from the
/// instances' contributions, each instance with its own verifier, then the global constraints.
/// Writes the publics, proof values and global challenge into `pctx`.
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
    #[cfg(feature = "ml-negtest")]
    let (proofs, trust_recomputed) = negtest::tamper(proofs.clone(), sctx)?;
    #[cfg(feature = "ml-negtest")]
    let proofs = &proofs;
    if proofs.hash != pctx.global_info.hash.as_str() {
        return invalid(format!("proven with {}, the key is {}", proofs.hash, pctx.global_info.hash.as_str()));
    }
    {
        let mut publics = pctx.get_publics();
        if proofs.publics.len() != publics.len() {
            return invalid(format!("{} publics, the key declares {}", proofs.publics.len(), publics.len()));
        }
        publics.iter_mut().zip(&proofs.publics).for_each(|(p, &v)| *p = F::from_u64(v));
        let mut proof_values = pctx.get_proof_values();
        if proofs.proof_values.len() != proof_values.len() {
            return invalid(format!(
                "{} proof values, the key holds {}",
                proofs.proof_values.len(),
                proof_values.len()
            ));
        }
        proof_values.iter_mut().zip(&proofs.proof_values).for_each(|(p, &v)| *p = F::from_u64(v));
    }
    let gvk = global_key(pctx, sctx)?;
    let publics: Vec<Goldilocks> = proofs.publics.iter().map(|&v| Goldilocks::new(v)).collect();
    let stages: Vec<u8> = gvk.tables.proof_values_stage.iter().map(|&st| st as u8).collect();
    let proof_values = ext_values_by_stage(&pctx.get_proof_values(), &stages)?;
    let instances: Vec<BasicInstance> = (proofs.instances.iter())
        .map(|inst| {
            let (BasicProof::Univariate(words) | BasicProof::Multilinear(words)) = &inst.proof;
            BasicInstance { airgroup_id: inst.airgroup_id, air_id: inst.air_id, words }
        })
        .collect();

    // ── Global challenge: [rootC | root1 | circuitType | stage-1 airvalues], hashed and summed per airgroup.
    let global_challenge = gvk
        .basic_challenge(&publics, &proof_values, &instances)
        .map_err(|e| ProofmanError::InvalidProof(e.to_string()))?;
    #[cfg(feature = "ml-negtest")]
    let expected =
        if trust_recomputed { global_challenge.map(|v| v.as_canonical_u64()) } else { proofs.global_challenge };
    #[cfg(not(feature = "ml-negtest"))]
    let expected = proofs.global_challenge;
    if global_challenge.map(|v| v.as_canonical_u64()) != expected {
        return invalid("the global challenge does not follow from the instances' contributions".into());
    }
    let gc = global_challenge;
    let mut global_challenge = global_challenge.map(|v| F::from_u64(v.as_canonical_u64()));
    pctx.set_global_challenge(2, &mut global_challenge);

    // ── Each instance, by its own system.
    let mut valid = true;
    let mut uni_airs: HashMap<(usize, usize), UniAir> = HashMap::new();
    let mut airgroup_values: Vec<(usize, Vec<Ext>)> = Vec::with_capacity(proofs.instances.len());
    for (i, inst) in proofs.instances.iter().enumerate() {
        let setup = sctx.get_setup(inst.airgroup_id, inst.air_id)?;
        if (matches!(inst.proof, BasicProof::Multilinear(_))) != setup.stark_info.multilinear {
            return invalid(format!("{}: a proof of the other system", setup.air_name));
        }
        let verified = match &inst.proof {
            BasicProof::Univariate(words) => {
                let air = match uni_airs.entry((inst.airgroup_id, inst.air_id)) {
                    Entry::Occupied(e) => Ok(e.into_mut()),
                    Entry::Vacant(e) => uni_air(pctx, setup, inst.airgroup_id, inst.air_id).map(|a| e.insert(a)),
                };
                air.map_err(|e| Some(ProofmanError::InvalidSetup(e))).and_then(|air| {
                    (air.verify)(words, &publics, &air.const_root, &proof_values, &gc, &air.info, &air.constraints)
                        .ok_or(None)
                })
            }
            BasicProof::Multilinear(words) => {
                ir_cache.key(setup).and_then(|k| crate::ml_verify_proof(pctx, setup, &k, words)).map_err(Some)
            }
        };
        let line = format!("Proof of {} (instance {i} of the file)", setup.air_name);
        match verified {
            Ok(values) => {
                tracing::info!("    {}", format!("\u{2713} {line} was verified").bright_green().bold());
                airgroup_values.push((inst.airgroup_id, values));
            }
            Err(e) => {
                if let Some(e) = e {
                    tracing::error!("{e}");
                }
                tracing::info!("··· {}", format!("\u{2717} {line} was not verified").bright_red().bold());
                valid = false;
            }
        }
    }

    // ── Global constraints, on the airgroup values aggregated.
    let by_instance: Vec<(usize, &[Ext])> = airgroup_values.iter().map(|(ag, v)| (*ag, v.as_slice())).collect();
    let failing = gvk
        .aggregate(&by_instance)
        .and_then(|aggregated| gvk.failing_constraints(&publics, &gc, &proof_values, &aggregated));
    let labels = pctx.global_info.global_constraint_labels();
    match failing {
        Ok(ids) => {
            for id in ids {
                let line = labels.get(id).filter(|l| l.len() <= 100).map_or("", String::as_str);
                tracing::info!("    · Global Constraint #{id} {} -> {line}", "is invalid".bright_red());
                valid = false;
            }
        }
        Err(e) => {
            tracing::error!("{e}");
            valid = false;
        }
    }
    if !valid {
        return invalid("Basic proofs were not verified".into());
    }
    tracing::info!("··· {}", "\u{2713} All proofs were successfully verified".bright_green().bold());
    Ok(())
}

/// Test-only tampering of a loaded file, picked by `PROOFMAN_ML_NEGTEST`: `file-root` (an ML
/// instance's root1), `file-regc` (the same, with the derived challenge accepted as the file's),
/// `file-uni` (a word of a univariate proof), `file-public` (a public).
#[cfg(feature = "ml-negtest")]
mod negtest {
    use super::{BasicProof, BasicProofs};
    use proofman_common::{ProofmanResult, SetupCtx};
    use proofman_fields::PrimeField64;

    pub fn tamper<F: PrimeField64>(mut proofs: BasicProofs, sctx: &SetupCtx<F>) -> ProofmanResult<(BasicProofs, bool)> {
        let mode = std::env::var("PROOFMAN_ML_NEGTEST").unwrap_or_default();
        match mode.as_str() {
            "file-root" | "file-regc" => {
                let inst = proofs.instances.iter_mut().find(|i| matches!(i.proof, BasicProof::Multilinear(_)));
                let inst = inst.expect("an ML instance");
                let si = &sctx.get_setup(inst.airgroup_id, inst.air_id)?.stark_info;
                // root1 follows the airgroup values and the air values
                let len = |m: &Option<Vec<_>>| m.as_ref().map_or(0, Vec::len);
                let at = 3 * (len(&si.airgroupvalues_map) + len(&si.airvalues_map));
                let BasicProof::Multilinear(words) = &mut inst.proof else { unreachable!() };
                words[at] = (words[at] + 1) % proofman_fields::Goldilocks::ORDER_U64;
            }
            "file-uni" => {
                let words = proofs.instances.iter_mut().find_map(|i| match &mut i.proof {
                    BasicProof::Univariate(w) => Some(w),
                    _ => None,
                });
                let words = words.expect("a univariate instance");
                let mid = words.len() / 2;
                words[mid] ^= 1;
            }
            "file-public" => proofs.publics[0] += 1,
            _ => return Ok((proofs, false)),
        }
        tracing::warn!("ml-negtest: tampering ({mode})");
        Ok((proofs, mode == "file-regc"))
    }
}
