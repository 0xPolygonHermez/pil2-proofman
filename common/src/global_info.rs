use std::path::{Path, PathBuf};

use serde::{Serialize, Deserialize};
use serde_json::Value;
use std::fs;

use crate::hash_family::{self, CommitmentHash, HashFamily};
use crate::ProofType;
use crate::{ProofmanResult, ProofmanError};

fn default_hash() -> HashFamily {
    HashFamily::DEFAULT
}

/// Arities the `recursive2` circuit can be generated for. Larger values are not known to work.
pub const VALID_AGGREGATION_ARITIES: [usize; 3] = [2, 3, 4];

pub fn is_valid_aggregation_arity(n: usize) -> bool {
    VALID_AGGREGATION_ARITIES.contains(&n)
}

#[derive(Clone, Deserialize)]
pub struct ProofValueMap {
    pub name: String,
    #[serde(default)]
    pub id: u64,
    #[serde(default)]
    pub stage: u64,
}
#[derive(Clone, Deserialize)]
pub struct PublicMap {
    pub name: String,
    #[serde(default)]
    pub stage: u64,
    #[serde(default)]
    pub lengths: Vec<u64>,
}

#[derive(Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "PascalCase")]
pub enum CurveType {
    None,
    EcGFp5,
    EcMasFp5,
}

#[derive(Clone, Deserialize)]
pub struct GlobalInfo {
    pub folder_path: String,
    pub name: String,
    pub airs: Vec<Vec<GlobalInfoAir>>,
    pub air_groups: Vec<String>,
    pub curve: CurveType,

    #[serde(rename = "latticeSize")]
    pub lattice_size: Option<usize>,
    #[serde(rename = "aggTypes")]
    pub agg_types: Vec<Vec<GlobalInfoAggType>>,

    #[serde(rename = "nPublics")]
    pub n_publics: usize,
    #[serde(rename = "numChallenges")]
    pub n_challenges: Vec<usize>,

    #[serde(rename = "numProofValues", default)]
    pub n_proof_values: Vec<usize>,

    #[serde(rename = "proofValuesMap")]
    pub proof_values_map: Option<Vec<ProofValueMap>>,

    #[serde(rename = "publicsMap")]
    pub publics_map: Option<Vec<PublicMap>>,

    #[serde(rename = "transcriptArity")]
    pub transcript_arity: usize,

    /// Proofs each `recursive2` circuit aggregates. Fixed at setup, read back here.
    #[serde(rename = "aggregationArity", default)]
    pub aggregation_arity: usize,

    #[serde(default = "default_hash")]
    pub hash: HashFamily,

    /// What the key's STARKs commit with when it is not the family's hash: a key without recursion.
    #[serde(rename = "commitmentHash", default)]
    pub commitment_hash: Option<CommitmentHash>,

    /// Whether this proving key carries the `vadcop_final_compressed` stage.
    ///
    /// Defaults to `true`, which is what every key written before the flag existed means: the stage
    /// was unconditional then. A key that skipped it says so, and the loader honours that rather
    /// than trying to read a starkinfo that was never written.
    #[serde(rename = "hasCompressedFinal", default = "default_has_compressed_final")]
    pub has_compressed_final: bool,

    /// Label the consumer passed to setup (`--setup-version`); `None` for keys built without one.
    /// Proofman never checks it -- the consumer compares it against the version it expects.
    #[serde(rename = "setupVersion", default)]
    pub setup_version: Option<String>,

    /// The global constraints as a DAG, one root each (the setup's kernel builds it; the C++ verifier and
    /// vadcop_final read it). Absent without global constraints. Here only its root labels are read.
    #[serde(rename = "globalConstraintDag", default)]
    pub global_constraint_dag: Option<Value>,
}

fn default_has_compressed_final() -> bool {
    true
}

#[derive(Debug, Clone, Deserialize)]
pub struct GlobalInfoAir {
    pub name: String,

    #[serde(rename = "hasCompressor", default)]
    pub has_compressor: Option<bool>,

    /// Proofs this air's recursive1 verifies in one circuit. Absent means 1.
    #[serde(rename = "r1BatchSize", default)]
    pub r1_batch_size: Option<usize>,

    pub num_rows: usize,
}

impl GlobalInfoAir {
    pub fn new(name: String) -> Self {
        Self { name, has_compressor: None, r1_batch_size: None, num_rows: 0 }
    }
}

#[derive(Clone, Deserialize, Debug)]
pub struct GlobalInfoAggType {
    #[serde(rename = "aggType")]
    pub agg_type: usize,
}

#[derive(Clone, Deserialize)]
pub struct GlobalInfoStepsFRI {
    #[serde(rename = "nBits")]
    pub n_bits: usize,
}

impl GlobalInfo {
    /// The label (pilout line) of each global constraint, in root order.
    pub fn global_constraint_labels(&self) -> Vec<String> {
        let roots = self.global_constraint_dag.as_ref().and_then(|d| d["roots"].as_array());
        // a root is [node, boundary, label]
        roots.into_iter().flatten().map(|r| r[2].as_str().unwrap_or_default().to_string()).collect()
    }

    /// The hash the key's basic proofs and the global challenge commit with, which the process hashes with.
    pub fn commitment_hash(&self) -> CommitmentHash {
        self.commitment_hash.unwrap_or_else(|| self.hash.commitment_hash())
    }

    pub fn new(proving_key_path: &Path) -> ProofmanResult<Self> {
        tracing::debug!("··· Loading GlobalInfo JSON {}", proving_key_path.display());

        Self::from_file(&proving_key_path.display().to_string())
    }

    pub fn from_file(folder_path: &String) -> ProofmanResult<Self> {
        let file_path = Path::new(folder_path).join("pilout.globalInfo.json");

        // Read the JSON file
        let global_info_json = fs::read_to_string(&file_path)?;

        // Parse the JSON into a Value
        let mut global_info_value: Value = serde_json::from_str(&global_info_json)?;

        // Add the folder_path to the JSON object
        if let Some(obj) = global_info_value.as_object_mut() {
            obj.insert("folder_path".to_string(), Value::String(folder_path.to_string()));
        } else {
            return Err(ProofmanError::InvalidConfiguration(format!("JSON is not an object: {}", file_path.display())));
        }

        // Checked before deserializing so a deprecated family's refusal names the key.
        if let Some(hash) = global_info_value["hash"].as_str() {
            hash.parse::<HashFamily>().map_err(|refusal| {
                ProofmanError::InvalidConfiguration(format!("proving key {}: {refusal}", file_path.display()))
            })?;
        }

        // Serialize the updated JSON object back to a string
        let updated_global_info_json = serde_json::to_string(&global_info_value)?;
        // Deserialize into GlobalInfo
        let global_info: GlobalInfo = serde_json::from_str(&updated_global_info_json)?;
        // Both fields postdate keys of hashes no longer supported; such a key has to be rebuilt.
        for field in ["hash", "aggregationArity"] {
            if global_info_value.get(field).is_none() {
                return Err(ProofmanError::InvalidConfiguration(format!(
                    "proving key {} has no `{field}`: rebuild it with --hash {}",
                    file_path.display(),
                    HashFamily::DEFAULT
                )));
            }
        }

        // Every proving key loads through here, so this catches an arity this build has no
        // aggregation path for before any consumer chunks proofs or derives MPI tags from it.
        if !is_valid_aggregation_arity(global_info.aggregation_arity) {
            return Err(ProofmanError::InvalidConfiguration(format!(
                "proving key has aggregationArity {}, which this build does not support; valid values: {:?}",
                global_info.aggregation_arity, VALID_AGGREGATION_ARITIES
            )));
        }

        // The setup writes exactly `hash_family::transcript_arity(hash)`: anything else is not its key.
        let commit = global_info.commitment_hash();
        let expected_arity = hash_family::transcript_arity(commit) as usize;
        if global_info.transcript_arity != expected_arity {
            return Err(ProofmanError::InvalidConfiguration(format!(
                "proving key {} has transcriptArity {} but its commitment hash \"{}\" uses {}",
                file_path.display(),
                global_info.transcript_arity,
                commit,
                expected_arity
            )));
        }

        proofman_starks_lib_c::set_hash_family_c(commit.ffi_id());

        Ok(global_info)
    }

    pub fn get_proving_key_path(&self) -> PathBuf {
        PathBuf::from(self.folder_path.to_string())
    }

    pub fn get_setup_path(&self, template: &str) -> PathBuf {
        let vadcop_final_setup_folder = format!("{}/{}/{}/{}", self.folder_path, self.name, template, template);
        PathBuf::from(vadcop_final_setup_folder)
    }

    pub fn get_air_setup_path(&self, airgroup_id: usize, air_id: usize, proof_type: &ProofType) -> PathBuf {
        let type_str = match proof_type {
            ProofType::Basic => "air",
            ProofType::Compressor => "compressor",
            ProofType::Recursive1 => "recursive1",
            ProofType::Recursive2 => "recursive2",
            ProofType::VadcopFinal => return self.get_setup_path("vadcop_final"),
            ProofType::VadcopFinalCompressed => return self.get_setup_path("vadcop_final_compressed"),
            _ => panic!(),
        };

        let air_setup_folder = match proof_type {
            ProofType::Recursive2 => {
                format!("{}/{}/{}/recursive2/recursive2", self.folder_path, self.name, self.air_groups[airgroup_id])
            }
            ProofType::Compressor | ProofType::Recursive1 => {
                format!(
                    "{}/{}/{}/airs/{}/{}/{}",
                    self.folder_path,
                    self.name,
                    self.air_groups[airgroup_id],
                    self.airs[airgroup_id][air_id].name,
                    type_str,
                    type_str,
                )
            }
            ProofType::Basic => {
                format!(
                    "{}/{}/{}/airs/{}/{}/{}",
                    self.folder_path,
                    self.name,
                    self.air_groups[airgroup_id],
                    self.airs[airgroup_id][air_id].name,
                    type_str,
                    self.get_air_name(airgroup_id, air_id),
                )
            }
            _ => panic!(),
        };

        PathBuf::from(air_setup_folder)
    }

    pub fn get_air_group_name(&self, airgroup_id: usize) -> &str {
        &self.air_groups[airgroup_id]
    }

    pub fn get_airgroup_id(&self, air_group_name: &str) -> usize {
        self.air_groups
            .iter()
            .position(|name| name == air_group_name)
            .unwrap_or_else(|| panic!("Air group '{air_group_name}' not found"))
    }

    pub fn get_air_id(&self, air_group_name: &str, air_name: &str) -> (usize, usize) {
        let airgroup_id = self
            .air_groups
            .iter()
            .position(|name| name == air_group_name)
            .unwrap_or_else(|| panic!("Air group '{air_group_name}' not found"));

        let air_id = self.airs[airgroup_id]
            .iter()
            .position(|air| air.name == air_name)
            .unwrap_or_else(|| panic!("Air '{air_name}' not found in air group '{air_group_name}'"));

        (airgroup_id, air_id)
    }

    pub fn get_air_name(&self, airgroup_id: usize, air_id: usize) -> &str {
        &self.airs[airgroup_id][air_id].name
    }

    pub fn get_air_has_compressor(&self, airgroup_id: usize, air_id: usize) -> bool {
        self.airs[airgroup_id][air_id].has_compressor.unwrap_or(false)
    }

    /// Proofs this air's recursive1 verifies in one circuit; 1 for the unbatched circuit.
    pub fn get_air_r1_batch_size(&self, airgroup_id: usize, air_id: usize) -> usize {
        self.airs[airgroup_id][air_id].r1_batch_size.unwrap_or(1).max(1)
    }

    pub fn get_n_airs_for_airgroup(&self, airgroup_id: usize) -> usize {
        self.airs[airgroup_id].len()
    }

    pub fn get_public_starting_pos(&self, public_name: &str) -> ProofmanResult<usize> {
        if let Some(publics_map) = &self.publics_map {
            for (pos, public) in publics_map.iter().enumerate() {
                if public.name == public_name {
                    return Ok(pos);
                }
            }
        }
        Err(ProofmanError::InvalidConfiguration(format!("Public '{}' not found in publics_map", public_name)))
    }
}

#[cfg(test)]
mod aggregation_arity_tests {
    use super::*;

    #[test]
    fn only_two_three_and_four_are_valid_arities() {
        assert!(is_valid_aggregation_arity(2));
        assert!(is_valid_aggregation_arity(3));
        assert!(is_valid_aggregation_arity(4));
        for n in [0usize, 1, 5, 16] {
            assert!(!is_valid_aggregation_arity(n), "{n} must be rejected");
        }
    }

    #[test]
    fn from_file_rejects_an_unsupported_arity() {
        // Covers `check_setup`, `prove_air` and `soundness`, not just the full proving path.
        let dir = std::env::temp_dir().join(format!("gi_arity_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let json = serde_json::json!({
            "name": "t", "airs": [[]], "air_groups": [], "curve": "None",
            "aggTypes": [], "nPublics": 0, "numChallenges": [0],
            "transcriptArity": 2, "aggregationArity": 5, "hash": "blake3"
        });
        std::fs::write(dir.join("pilout.globalInfo.json"), serde_json::to_string(&json).unwrap()).unwrap();

        let result = GlobalInfo::from_file(&dir.display().to_string());
        let Err(err) = result else { panic!("arity 5 must be rejected at load") };
        assert!(err.to_string().contains("aggregationArity 5"), "unexpected error: {err}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A key with no `hash` or no `aggregationArity` predates them, and a deprecated family's
    /// key is refused: neither loads.
    #[test]
    fn from_file_refuses_an_old_or_deprecated_key() {
        let dir = std::env::temp_dir().join(format!("gi_hash_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let key = serde_json::json!({
            "name": "t", "airs": [[]], "air_groups": [], "curve": "None",
            "aggTypes": [], "nPublics": 0, "numChallenges": [0],
            "transcriptArity": 2, "aggregationArity": 2, "hash": "blake3"
        });
        let load = |json: &serde_json::Value| {
            std::fs::write(dir.join("pilout.globalInfo.json"), serde_json::to_string(json).unwrap()).unwrap();
            GlobalInfo::from_file(&dir.display().to_string()).map(|_| ())
        };
        for field in ["hash", "aggregationArity"] {
            let mut old = key.clone();
            old.as_object_mut().unwrap().remove(field);
            let err = load(&old).unwrap_err().to_string();
            assert!(err.contains(&format!("has no `{field}`")), "{err}");
        }
        for family in hash_family::DEPRECATED_FAMILIES {
            let mut deprecated = key.clone();
            deprecated["hash"] = serde_json::json!(family);
            let err = load(&deprecated).unwrap_err().to_string();
            assert!(err.contains("deprecated"), "{err}");
        }
        let mut zero = key.clone();
        zero["aggregationArity"] = serde_json::json!(0);
        assert!(load(&zero).unwrap_err().to_string().contains("aggregationArity 0"));
        let mut wrong_arity = key.clone();
        wrong_arity["transcriptArity"] = serde_json::json!(4);
        assert!(load(&wrong_arity).unwrap_err().to_string().contains("transcriptArity 4"));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn the_field_round_trips() {
        let json = serde_json::json!({
            "folder_path": "", "name": "t", "airs": [[]], "air_groups": [], "curve": "None",
            "aggTypes": [], "nPublics": 0, "numChallenges": [0],
            "transcriptArity": 2, "aggregationArity": 2, "hash": "blake3"
        });
        let gi: GlobalInfo = serde_json::from_value(json).unwrap();
        assert_eq!(gi.aggregation_arity, 2);
    }

    #[test]
    fn the_setup_version_is_optional() {
        let mut json = serde_json::json!({
            "folder_path": "", "name": "t", "airs": [[]], "air_groups": [], "curve": "None",
            "aggTypes": [], "nPublics": 0, "numChallenges": [0],
            "transcriptArity": 2, "aggregationArity": 2, "hash": "blake3"
        });
        let gi: GlobalInfo = serde_json::from_value(json.clone()).unwrap();
        assert_eq!(gi.setup_version, None);
        json["setupVersion"] = serde_json::json!("1.4.0");
        let gi: GlobalInfo = serde_json::from_value(json).unwrap();
        assert_eq!(gi.setup_version.as_deref(), Some("1.4.0"));
    }

    #[test]
    fn global_constraint_labels_are_the_dag_roots() {
        let mut json = serde_json::json!({
            "folder_path": "", "name": "t", "airs": [[]], "air_groups": [], "curve": "None",
            "aggTypes": [], "nPublics": 1, "numChallenges": [0],
            "transcriptArity": 2, "aggregationArity": 2, "hash": "blake3"
        });
        let gi: GlobalInfo = serde_json::from_value(json.clone()).unwrap();
        assert!(gi.global_constraint_labels().is_empty());
        json["globalConstraintDag"] = serde_json::json!({"version": 1, "field": "gl", "extDim": 3,
            "nodes": [[7, 0], [3, 0]], "roots": [[0, 1, "a.pil:3"], [1, 1, "a.pil:4"]]});
        let gi: GlobalInfo = serde_json::from_value(json).unwrap();
        assert_eq!(gi.global_constraint_labels(), ["a.pil:3", "a.pil:4"]);
    }
}
