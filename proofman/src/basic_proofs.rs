//! A proof without aggregation, on disk: every basic instance's proof, univariate or multilinear,
//! with the publics and proof values that bind them, and its verifier. The verifier derives the
//! global challenge from the instances' own stage-1 roots, so no instance can be swapped or edited
//! without changing the challenge every other instance was proven under.

use std::path::Path;

use colored::Colorize;
use serde::{Deserialize, Serialize};

use proofman_common::{DebugInfo, ProofCtx, ProofType, ProofmanError, ProofmanResult, SetupCtx};
use proofman_fields::{ExtensionField, GoldilocksQuinticExtension, PrimeField64};
use proofman_hints::aggregate_airgroupvals_of;

use crate::challenge_accumulation::{add_contributions, calculate_global_challenge, instance_contribution};
use crate::{verify_global_constraints_proof, verify_proof, AirIrCache, ContributionsInfo};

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

/// The instance's root1 and stage-1 air values, read from its proof.
fn stage1_of<F: PrimeField64>(sctx: &SetupCtx<F>, inst: &BasicInstanceProof) -> ProofmanResult<([u64; 4], Vec<u64>)> {
    let setup = sctx.get_setup(inst.airgroup_id, inst.air_id)?;
    let si = &setup.stark_info;
    let airvalues_map = si.airvalues_map.as_deref().unwrap_or(&[]);
    let stage1 = airvalues_map.iter().enumerate().filter(|(_, v)| v.stage == 1).map(|(i, _)| i);
    // both flat proofs open with the airgroup values, the air values (3 words each), then root1
    let ((BasicProof::Univariate(words), false) | (BasicProof::Multilinear(words), true)) =
        (&inst.proof, si.multilinear)
    else {
        let ml = si.multilinear;
        return Err(ProofmanError::InvalidProof(format!(
            "{}: a {} proof for a {} air",
            setup.air_name,
            if ml { "univariate" } else { "multilinear" },
            if ml { "multilinear" } else { "univariate" }
        )));
    };
    let n_airgroup_values = si.airgroupvalues_map.as_ref().map_or(0, |m| m.len());
    let n_values = 3 * (n_airgroup_values + airvalues_map.len());
    let root = words
        .get(n_values..n_values + 4)
        .ok_or_else(|| ProofmanError::InvalidProof(format!("{}: proof too short", setup.air_name)))?;
    let airvalues = stage1.map(|i| words[3 * (n_airgroup_values + i)]);
    Ok((root.try_into().unwrap(), airvalues.collect()))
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
    GoldilocksQuinticExtension: ExtensionField<F>,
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

    // ── Global challenge: [rootC | root1 | circuitType | stage-1 airvalues], hashed and summed per airgroup.
    let n_airgroups = pctx.global_info.air_groups.len();
    let mut rows: Vec<Vec<Vec<F>>> = vec![Vec::new(); n_airgroups];
    for inst in &proofs.instances {
        if pctx.global_info.airs.get(inst.airgroup_id).is_none_or(|airs| inst.air_id >= airs.len()) {
            return invalid(format!("no air [{}:{}] in the key", inst.airgroup_id, inst.air_id));
        }
        let setup = sctx.get_setup(inst.airgroup_id, inst.air_id)?;
        let circuit_type = setup.stark_info.circuit_type.ok_or_else(|| {
            ProofmanError::InvalidSetup(format!("{} has no circuitType: regenerate the setup", setup.air_name))
        })?;
        let (root1, airvalues) = stage1_of(sctx, inst)?;
        let values: Vec<F> = setup
            .get_vk()
            .iter()
            .chain(&root1)
            .chain(std::iter::once(&circuit_type))
            .chain(&airvalues)
            .map(|&v| F::from_u64(v))
            .collect();
        rows[inst.airgroup_id].push(instance_contribution(pctx, &values));
    }
    let contributions: Vec<ContributionsInfo> = rows
        .iter()
        .enumerate()
        .map(|(airgroup_id, group)| ContributionsInfo {
            challenge: add_contributions(pctx, group).iter().map(|v| v.as_canonical_u64()).collect(),
            airgroup_id,
            worker_index: 0,
            aggregated: false,
        })
        .collect();
    let mut global_challenge = calculate_global_challenge(pctx, &contributions)?;
    #[cfg(feature = "ml-negtest")]
    let expected =
        if trust_recomputed { global_challenge.map(|v| v.as_canonical_u64()) } else { proofs.global_challenge };
    #[cfg(not(feature = "ml-negtest"))]
    let expected = proofs.global_challenge;
    if global_challenge.map(|v| v.as_canonical_u64()) != expected {
        return invalid("the global challenge does not follow from the instances' contributions".into());
    }
    pctx.set_global_challenge(2, &mut global_challenge);

    // ── Each instance, by its own system.
    let mut valid = true;
    let mut airgroup_values: Vec<(usize, Vec<F>)> = Vec::with_capacity(proofs.instances.len());
    for (i, inst) in proofs.instances.iter().enumerate() {
        let setup = sctx.get_setup(inst.airgroup_id, inst.air_id)?;
        let (ok, values) = match &inst.proof {
            BasicProof::Univariate(words) => {
                let path = pctx.global_info.get_air_setup_path(inst.airgroup_id, inst.air_id, &ProofType::Basic);
                let ok = verify_proof(
                    words,
                    &path.display().to_string(),
                    Some(pctx.get_publics().clone()),
                    Some(pctx.get_proof_values().clone()),
                    Some(global_challenge.to_vec()),
                );
                let n = 3 * setup.stark_info.airgroupvalues_map.as_ref().map_or(0, |m| m.len());
                (ok, words.iter().take(n).map(|&v| F::from_u64(v)).collect())
            }
            BasicProof::Multilinear(words) => {
                let ir = ir_cache.get(setup)?;
                let verified = crate::ml_proof_from_flat(pctx, &ir, words)
                    .and_then(|proof| crate::ml_verify_proof(pctx, setup, &ir, &*ir_cache.constraints(setup)?, &proof));
                match verified {
                    Ok(values) => (true, values),
                    Err(e) => {
                        tracing::error!("{e}");
                        (false, Vec::new())
                    }
                }
            }
        };
        let line = format!("Proof of {} (instance {i} of the file)", setup.air_name);
        if ok {
            tracing::info!("    {}", format!("\u{2713} {line} was verified").bright_green().bold());
        } else {
            tracing::info!("··· {}", format!("\u{2717} {line} was not verified").bright_red().bold());
            valid = false;
        }
        airgroup_values.push((inst.airgroup_id, values));
    }

    let by_instance: Vec<(usize, &[F])> = airgroup_values.iter().map(|(ag, v)| (*ag, v.as_slice())).collect();
    let aggregated = aggregate_airgroupvals_of(pctx, &by_instance)?;
    let aggregated = aggregated.iter().map(|v| v.iter().map(|&x| F::from_u64(x)).collect()).collect();
    if verify_global_constraints_proof(pctx, sctx, &DebugInfo::default(), aggregated).is_err() {
        valid = false;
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
