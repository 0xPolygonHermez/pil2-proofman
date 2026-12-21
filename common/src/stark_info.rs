use std::collections::HashMap;
use serde::Deserialize;

use crate::hash_family::{CommitmentHash, HashFamily};

pub use proofman_verifier::{LowDegreeLayout, ProofLayout, StirParams};
use proofman_verifier::{CustomCommitInfo, FriInfo, LdtInfo, VerifierInfo};

#[derive(Default, Deserialize, Debug, Clone)]
pub struct SecurityInfo {
    #[serde(default, rename = "proximityParameter")]
    pub proximity_parameter: f64,
    #[serde(default, rename = "proximityGap")]
    pub proximity_gap: f64,
    pub regime: String,
}

#[derive(Default, Deserialize, Debug, Clone)]
pub struct StarkStruct {
    #[serde(rename = "nBits")]
    pub n_bits: u64,
    #[serde(rename = "nBitsExt")]
    pub n_bits_ext: u64,
    #[serde(rename = "verificationHashType")]
    pub verification_hash_type: String,
    /// The hash the key commits with; absent on keys older than the field.
    #[serde(default, rename = "commitmentHash")]
    pub commitment_hash: Option<CommitmentHash>,
    #[serde(rename = "merkleTreeArity")]
    pub merkle_tree_arity: u64,
    #[serde(rename = "transcriptArity")]
    pub transcript_arity: u64,
    #[serde(default, rename = "lastLevelVerification")]
    pub last_level_verification: u64,
    #[serde(default, rename = "splitLinearHash")]
    pub split_linear_hash: bool,
    #[serde(flatten)]
    pub low_degree_test: LowDegreeTest,
}

/// The low-degree test run on the batched DEEP polynomial `f₀`. Untagged: a STIR
/// object is recognised by its `lowDegreeTest: "STIR"` marker; anything else is FRI.
#[derive(Deserialize, Debug, Clone)]
#[serde(untagged)]
pub enum LowDegreeTest {
    Stir(StirStruct),
    Fri(FriStruct),
}

impl Default for LowDegreeTest {
    fn default() -> Self {
        LowDegreeTest::Fri(FriStruct::default())
    }
}

impl LowDegreeTest {
    pub fn fri(&self) -> Option<&FriStruct> {
        match self {
            LowDegreeTest::Fri(fri) => Some(fri),
            _ => None,
        }
    }

    pub fn stir(&self) -> Option<&StirStruct> {
        match self {
            LowDegreeTest::Stir(stir) => Some(stir),
            _ => None,
        }
    }

    /// For the FRI-only code paths: the FRI schedule, or a panic naming the path that still has to
    /// learn about STIR.
    pub fn expect_fri(&self, context: &str) -> &FriStruct {
        self.fri().unwrap_or_else(|| panic!("{context} supports FRI only, but the stark info selects STIR"))
    }

    /// Upper bound on the challenges the low-degree test draws after the shared part of the
    /// protocol, used to size the challenge buffer. FRI draws one folding challenge per step;
    /// STIR draws r_fold^0, then per iteration s out-of-domain points plus r_fold and r_comb, plus
    /// one query challenge per round.
    pub fn num_ldt_challenges(&self) -> usize {
        match self {
            LowDegreeTest::Fri(fri) => fri.log_domain_sizes.len(),
            LowDegreeTest::Stir(stir) => {
                let m = stir.num_iterations();
                1 + m.saturating_sub(1) * (1 + 2) + m
            }
        }
    }
}

/// FRI schedule. FRI keeps the rate
/// constant: iteration `i` folds both the degree bound and the domain by
/// `2^{kᵢ}`; the last entries are the final polynomial's, sent in clear.
#[derive(Default, Deserialize, Debug, Clone)]
pub struct FriStruct {
    /// `kᵢ`, in bits (length `M`).
    #[serde(rename = "foldingFactors")]
    pub folding_factors: Vec<u64>,
    /// `log₂ dᵢ` (length `M+1`).
    #[serde(rename = "logDegrees")]
    pub log_degrees: Vec<u64>,
    /// `log₂|Lᵢ|` (length `M+1`).
    #[serde(rename = "logDomainSizes")]
    pub log_domain_sizes: Vec<u64>,
    /// `t`: queries into `f₀`, checked pointwise through every fold.
    #[serde(default, rename = "numQueries")]
    pub num_queries: u64,
    /// Grinding (proof-of-work) budget in bits on the query-phase challenge.
    #[serde(default, rename = "grindingBitsQueries")]
    pub grinding_bits_queries: u64,
    /// The proof carries `f_M` as its `2^logDegrees.last()` coefficients (the recursivef's), not
    /// its `2^logDomainSizes.last()` values.
    #[serde(default, rename = "finalPolCoefs")]
    pub final_pol_coefs: bool,
}

impl FriStruct {
    /// log₂ of what the proof carries of `f_M`: its coefficients or its values.
    pub fn final_pol_bits(&self) -> u64 {
        let bits = if self.final_pol_coefs { &self.log_degrees } else { &self.log_domain_sizes };
        bits.last().copied().unwrap_or(0)
    }
}

/// Marker that identifies a STIR stark struct (`"lowDegreeTest": "STIR"`).
#[derive(Deserialize, Debug, Clone, Copy, Default)]
pub enum StirKind {
    #[default]
    #[serde(rename = "STIR")]
    Stir,
}

/// STIR schedule, in the notation of the paper (Construction 5.2): iteration `i`
/// folds `fᵢ` by `2^{kᵢ}` and commits `g_{i+1}` on `L_{i+1}`, of half the size.
#[derive(Default, Deserialize, Debug, Clone)]
pub struct StirStruct {
    #[serde(rename = "lowDegreeTest")]
    pub kind: StirKind,
    /// `kᵢ`, in bits (length `M`).
    #[serde(rename = "foldingFactors")]
    pub folding_factors: Vec<u64>,
    /// `log₂ dᵢ` (length `M+1`; the last is the final polynomial's degree bound).
    #[serde(rename = "logDegrees")]
    pub log_degrees: Vec<u64>,
    /// `log₂|Lᵢ|` (length `M+1`).
    #[serde(rename = "logDomainSizes")]
    pub log_domain_sizes: Vec<u64>,
    /// `tᵢ`, shift queries into `fᵢ` (length `M`).
    #[serde(default, rename = "numQueries")]
    pub num_queries: Vec<u64>,
    /// Grinding bits on iteration `i`'s query message (length `M`).
    #[serde(default, rename = "grindingBitsQueries")]
    pub grinding_bits_queries: Vec<u64>,
}

impl StirStruct {
    /// `M`, the number of iterations.
    pub fn num_iterations(&self) -> usize {
        self.folding_factors.len()
    }
}

#[allow(non_camel_case_types)]
#[derive(Deserialize)]
pub enum OpType {
    #[serde(rename = "const")]
    Const = 0,
    #[serde(rename = "cm")]
    Cm = 1,
    #[serde(rename = "tmp")]
    Tmp = 2,
    #[serde(rename = "public")]
    Public = 3,
    #[serde(rename = "airgroupvalue")]
    AirgroupValue = 4,
    #[serde(rename = "challenge")]
    Challenge = 5,
    #[serde(rename = "number")]
    Number = 6,
    #[serde(rename = "string")]
    String = 7,
}

impl OpType {
    pub fn as_integer(&self) -> u32 {
        match self {
            OpType::Const => 0,
            OpType::Cm => 1,
            OpType::Tmp => 2,
            OpType::Public => 3,
            OpType::AirgroupValue => 4,
            OpType::Challenge => 5,
            OpType::Number => 6,
            OpType::String => 7,
        }
    }
}

/// Words a value of `stage` takes in a packed value buffer (air, airgroup or proof values): 1 in stage 1
/// (base field), else 3.
pub fn value_words(stage: u64) -> usize {
    if stage <= 1 {
        1
    } else {
        3
    }
}

/// Length of a packed value buffer whose values have `stages`.
pub fn packed_len(stages: impl IntoIterator<Item = u64>) -> usize {
    stages.into_iter().map(value_words).sum()
}

/// Each value's words in a packed buffer whose values have `stages`, in order; `None` if `buf` is short.
pub fn packed_values<F>(buf: &[F], stages: impl IntoIterator<Item = u64>) -> Option<Vec<&[F]>> {
    let mut off = 0;
    (stages.into_iter())
        .map(|st| {
            let w = buf.get(off..off + value_words(st))?;
            off += w.len();
            Some(w)
        })
        .collect()
}

#[derive(Default, Debug, Clone, Deserialize)]
pub struct PolMap {
    pub name: String,
    #[serde(default)]
    pub stage: u64,
    #[serde(default)]
    pub dim: u64,
    #[serde(default, rename = "imPol")]
    pub im_pol: bool,
    #[serde(default, rename = "stagePos")]
    pub stage_pos: u64,
    #[serde(default, rename = "stageId")]
    pub stage_id: u64,
    #[serde(default)]
    pub lengths: Vec<u64>,
}

#[derive(Deserialize, Debug, Clone, Copy)]
pub struct PublicValues {
    pub idx: u64,
}

#[derive(Default, Deserialize, Debug, Clone)]
pub struct CustomCommits {
    pub name: String,
    #[serde(default, rename = "stageWidths")]
    pub stage_widths: Vec<u32>,
    #[serde(rename = "publicValues")]
    pub public_values: Vec<PublicValues>,
}

#[derive(Default, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EvMapEType {
    #[serde(rename = "cm")]
    #[default]
    Cm,
    #[serde(rename = "const")]
    Const,
    #[serde(rename = "custom")]
    Custom,
}

#[derive(Default, Deserialize, Debug, Clone)]
pub struct EvMap {
    #[serde(rename = "type")]
    pub type_: EvMapEType,
    pub id: u64,
    /// Index into `openingPoints`.
    #[serde(rename = "openingPos")]
    pub opening_pos: usize,
    #[serde(default, rename = "commitId")]
    pub commit_id: u64,
}

#[derive(Default, Deserialize, Debug, Clone)]
pub struct StarkInfo {
    #[serde(rename = "starkStruct")]
    pub stark_struct: StarkStruct,

    /// Proven by the multilinear prover only (no quotient): the univariate prover refuses it.
    #[serde(default)]
    pub multilinear: bool,

    #[serde(default, rename = "airgroupId")]
    pub airgroup_id: u64,
    #[serde(default, rename = "airId")]
    pub air_id: u64,
    /// Set on basic airs by the setup; see `circuit_type_of`.
    #[serde(default, rename = "circuitType")]
    pub circuit_type: Option<u64>,

    #[serde(rename = "nPublics")]
    pub n_publics: u64,
    #[serde(rename = "nConstants")]
    pub n_constants: u64,
    #[serde(default, rename = "nStages")]
    pub n_stages: u32,

    #[serde(rename = "constPolsMap")]
    pub const_pols_map: Option<Vec<PolMap>>,
    #[serde(rename = "cmPolsMap")]
    pub cm_pols_map: Option<Vec<PolMap>>,
    #[serde(rename = "publicsMap")]
    pub publics_map: Option<Vec<PolMap>>,
    #[serde(rename = "customCommitsMap")]
    pub custom_commits_map: Vec<Option<Vec<PolMap>>>,
    #[serde(rename = "challengesMap")]
    pub challenges_map: Option<Vec<PolMap>>,
    #[serde(rename = "airgroupValuesMap")]
    pub airgroupvalues_map: Option<Vec<PolMap>>,
    #[serde(rename = "airValuesMap")]
    pub airvalues_map: Option<Vec<PolMap>>,
    #[serde(default, rename = "proofValuesMap")]
    pub proofvalues_map: Option<Vec<PolMap>>,
    #[serde(rename = "evMap")]
    pub ev_map: Vec<EvMap>,
    /// 0 on keys older than the field.
    #[serde(default, rename = "friBatchSize")]
    pub fri_batch_size: u64,
    /// The proof travels as a Merkle multiproof; false on keys older than the field.
    #[serde(default)]
    pub multiproof: bool,

    #[serde(rename = "customCommits")]
    pub custom_commits: Vec<CustomCommits>,

    #[serde(rename = "openingPoints")]
    pub opening_points: Vec<i64>,

    #[serde(rename = "qDeg")]
    pub q_deg: u64,
    #[serde(rename = "qDim")]
    pub q_dim: u64,

    #[serde(rename = "cExpId")]
    pub c_exp_id: u64,

    #[serde(rename = "mapSectionsN")]
    pub map_sections_n: HashMap<String, u64>,

    #[serde(default, rename = "mapTotalN")]
    pub map_total_n: u64,

    #[serde(default, rename = "nConstraints")]
    pub n_constraints: u64,

    pub security: SecurityInfo,
}

/// The starkinfo `keyVersion` this prover reads.
pub use proofman_util::KEY_VERSION;

#[derive(Debug, thiserror::Error)]
pub enum StarkInfoError {
    #[error("starkinfo keyVersion {0:?}, this prover reads {KEY_VERSION}: regenerate the setup")]
    KeyVersion(Option<u64>),
    #[error("starkinfo: {0}")]
    Json(#[from] serde_json::Error),
    #[error("starkinfo: {0}")]
    Io(#[from] std::io::Error),
}

/// The only `keyVersion` gate of the Rust starkinfo readers.
pub fn check_key_version(j: &serde_json::Value) -> Result<(), StarkInfoError> {
    let v = j.get("keyVersion").and_then(serde_json::Value::as_u64);
    if v == Some(u64::from(KEY_VERSION)) {
        Ok(())
    } else {
        Err(StarkInfoError::KeyVersion(v))
    }
}

/// The starkinfo JSON at `path`, `check_key_version`ed without the full parse.
pub fn check_key_version_file(path: &std::path::Path) -> Result<serde_json::Value, StarkInfoError> {
    let j = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    check_key_version(&j)?;
    Ok(j)
}

impl StarkInfo {
    /// What this air's constraint DAG resolves against (its evMap columns, challenges, publics and value stages).
    pub fn dag_lower_tables(&self) -> Result<constraint_dag::LowerTables, String> {
        use constraint_dag::{ev_col_ref, DagField, LowerTables};
        let small = |x: u64| u32::try_from(x).map_err(|_| format!("starkinfo value {x} past u32"));
        let ev_map = (self.ev_map.iter())
            .map(|e| {
                let ty = match e.type_ {
                    EvMapEType::Cm => "cm",
                    EvMapEType::Const => "const",
                    EvMapEType::Custom => "custom",
                };
                let offset = *self.opening_points.get(e.opening_pos).ok_or("evMap openingPos past openingPoints")?;
                ev_col_ref(ty, Some(small(e.commit_id)?), small(e.id)?, offset).ok_or_else(|| "evMap entry".into())
            })
            .collect::<Result<Vec<_>, String>>()?;
        let challenges = (self.challenges_map.iter().flatten())
            .map(|c| Ok((small(c.stage)?, small(c.stage_id)?, c.name.as_str())))
            .collect::<Result<Vec<_>, String>>()?;
        let stages =
            |m: &Option<Vec<PolMap>>| m.iter().flatten().map(|p| small(p.stage)).collect::<Result<Vec<u32>, String>>();
        let value_stages =
            [stages(&self.airvalues_map)?, stages(&self.proofvalues_map)?, stages(&self.airgroupvalues_map)?];
        LowerTables::new(ev_map, &challenges, small(self.n_publics)?, value_stages, DagField::Goldilocks)
            .map_err(|e| format!("{e:?}"))
    }

    /// A key of another `keyVersion` (checked before the full parse) or malformed JSON is an error.
    pub fn try_from_value(j: &serde_json::Value) -> Result<Self, StarkInfoError> {
        check_key_version(j)?;
        Ok(Self::deserialize(j)?)
    }

    pub fn try_from_json(stark_info_json: &str) -> Result<Self, StarkInfoError> {
        Self::try_from_value(&serde_json::from_str(stark_info_json)?)
    }

    /// The hash this key commits with: the one it names, else its chain's `family`.
    pub fn commitment_hash(&self, family: HashFamily) -> CommitmentHash {
        self.stark_struct.commitment_hash.unwrap_or_else(|| family.commitment_hash())
    }

    /// What the native verifier reads of this key: its STARK geometry, challenges and low-degree test.
    pub fn verifier_info(&self) -> Result<VerifierInfo, String> {
        let small = |v: u64| u32::try_from(v).map_err(|_| format!("{v} past u32"));
        let challenges = self.challenges_map.as_deref().unwrap_or_default();
        // the transcript draws the challenges in the map's order, stage by stage
        let challenge_stages = challenges.iter().map(|c| small(c.stage)).collect::<Result<Vec<u32>, String>>()?;
        if challenge_stages.windows(2).any(|w| w[0] > w[1]) {
            return Err("challengesMap is not ordered by stage".into());
        }
        let challenge = |after: u32, stage_id: u64| {
            let stage = (self.n_stages + after) as u64;
            (challenges.iter().position(|c| c.stage == stage && c.stage_id == stage_id))
                .map(|i| i as u64)
                .ok_or_else(|| format!("challengesMap has no challenge {stage_id} of stage {stage}"))
        };
        let stages =
            |m: &Option<Vec<PolMap>>| m.iter().flatten().map(|p| small(p.stage)).collect::<Result<Vec<_>, _>>();
        let cm = self.cm_pols_map.as_deref().unwrap_or_default();
        let q_col = (cm.iter().position(|p| p.stage == self.n_stages as u64 + 1 && p.stage_id == 0))
            .ok_or("no Q column in cmPolsMap")?;
        let q_index = (self.ev_map.iter().position(|e| e.type_ == EvMapEType::Cm && e.id == q_col as u64))
            .ok_or("the Q column is not opened in evMap")?;
        let layout = self.proof_layout();
        let custom_commits = (self.custom_commits.iter().zip(&layout.custom_widths))
            .map(|(cc, &n_cols)| {
                let pv = cc.public_values.iter().map(|p| small(p.idx)).collect::<Result<Vec<_>, _>>()?;
                let public_values = pv.try_into().map_err(|_| format!("custom commit {}: not 4 publics", cc.name))?;
                Ok(CustomCommitInfo { n_cols, public_values })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let ss = &self.stark_struct;
        let ldt = match (&ss.low_degree_test, &layout.ldt) {
            // the verifier checks f_M's values; only the recursivef carries its coefficients
            (LowDegreeTest::Fri(fri), _) if fri.final_pol_coefs => {
                return Err("FRI's final polynomial as coefficients".into())
            }
            (LowDegreeTest::Fri(fri), LowDegreeLayout::Fri { steps, n_queries, .. }) => LdtInfo::Fri(FriInfo {
                arity: layout.arity,
                n_queries: *n_queries,
                steps: steps.clone(),
                last_level_verification: layout.last_level_verification,
                pow_bits: fri.grinding_bits_queries,
            }),
            (LowDegreeTest::Stir(_), LowDegreeLayout::Stir(stir)) => LdtInfo::Stir(stir.clone()),
            _ => return Err("the starkinfo and its proof layout disagree on the low-degree test".into()),
        };
        Ok(VerifierInfo {
            n_stages: self.n_stages,
            n_constants: layout.n_constants,
            n_evals: layout.n_evals,
            n_bits: ss.n_bits,
            n_bits_ext: layout.n_bits_ext,
            airgroup_values_stage: stages(&self.airgroupvalues_map)?,
            air_values_stage: stages(&self.airvalues_map)?,
            custom_commits,
            circuit_type: self.circuit_type,
            xi_idx: challenge(2, 0)?,
            vf1_idx: challenge(3, 0)?,
            vf2_idx: challenge(3, 1)?,
            n_challenges_total: (challenge_stages.len() + ss.low_degree_test.num_ldt_challenges()) as u64,
            challenge_stages,
            num_vals: layout.num_vals,
            opening_points: self.opening_points.clone(),
            q_deg: self.q_deg,
            q_index: q_index as u64,
            fri_ev_groups: crate::deep::fri_ev_groups(self),
            ldt,
        })
    }

    /// The flat proof's geometry, shared by the prover, the CLI and the generated verifiers.
    pub fn proof_layout(&self) -> ProofLayout {
        let ss = &self.stark_struct;
        let ldt = match &ss.low_degree_test {
            LowDegreeTest::Stir(stir) => LowDegreeLayout::Stir(StirParams {
                folding_factors: stir.folding_factors.clone(),
                log_degrees: stir.log_degrees.clone(),
                log_domain_sizes: stir.log_domain_sizes.clone(),
                num_queries: stir.num_queries.clone(),
                grinding_bits_queries: stir.grinding_bits_queries.clone(),
                arity: ss.merkle_tree_arity,
                last_level_verification: ss.last_level_verification,
            }),
            LowDegreeTest::Fri(fri) => LowDegreeLayout::Fri {
                steps: fri.log_domain_sizes.clone(),
                n_queries: fri.num_queries,
                final_pol_bits: fri.final_pol_bits(),
            },
        };
        ProofLayout {
            n_stages: self.n_stages,
            n_constants: self.n_constants,
            n_evals: self.ev_map.len() as u64,
            n_bits_ext: ss.n_bits_ext,
            num_vals: (0..=self.n_stages)
                .map(|i| self.map_sections_n.get(&format!("cm{}", i + 1)).copied().unwrap_or(0))
                .collect(),
            n_values: [&self.airgroupvalues_map, &self.airvalues_map]
                .iter()
                .map(|m| m.as_ref().map_or(0, Vec::len))
                .sum::<usize>() as u64,
            custom_widths: (self.custom_commits.iter())
                .map(|c| self.map_sections_n.get(&format!("{}0", c.name)).copied().unwrap_or(0))
                .collect(),
            arity: ss.merkle_tree_arity,
            last_level_verification: ss.last_level_verification,
            ldt,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const COMMON: &str = r#""nBits": 17, "merkleTreeArity": 2, "transcriptArity": 2,
        "lastLevelVerification": 4, "nBitsExt": 19, "verificationHashType": "GL""#;

    /// A FRI stark struct is what it always was: flat `steps` + `nQueries`, no marker.
    /// A value takes 1 word in stage 1 and 3 otherwise, whatever the order of the stages.
    #[test]
    fn packed_values_follow_each_stage() {
        let buf = [10, 11, 12, 20, 30, 31, 32];
        assert_eq!(packed_len([2, 1, 2]), 7);
        let w = packed_values(&buf, [2, 1, 2]).unwrap();
        assert_eq!(w, vec![&[10, 11, 12][..], &[20][..], &[30, 31, 32][..]]);
        assert!(packed_values(&buf[..6], [2, 1, 2]).is_none());
    }

    #[test]
    fn fri_stark_struct_deserializes_into_the_fri_variant() {
        let json = format!(
            r#"{{{COMMON}, "foldingFactors": [3, 3], "logDegrees": [17, 14, 11], "logDomainSizes": [19, 16, 13], "numQueries": 106, "grindingBitsQueries": 24}}"#
        );
        let ss: StarkStruct = serde_json::from_str(&json).unwrap();
        let fri = ss.low_degree_test.expect_fri("test");
        assert_eq!(fri.num_queries, 106);
        assert_eq!(fri.log_domain_sizes, vec![19, 16, 13]);
        assert!(ss.low_degree_test.stir().is_none());
        assert_eq!(fri.grinding_bits_queries, 24);
    }

    /// A STIR stark struct is recognised by its marker and carries the paper's schedule.
    #[test]
    fn stir_stark_struct_deserializes_into_the_stir_variant() {
        let json = format!(
            r#"{{{COMMON}, "lowDegreeTest": "STIR", "foldingFactors": [3, 3, 3, 3, 2], "logDegrees": [17, 14, 11, 8, 5, 3],
            "logDomainSizes": [19, 18, 17, 16, 15, 14], "numOodSamples": 1, "numQueries": [106, 53, 36, 27, 22],
            "grindingBitsQueries": [24, 24, 24, 24, 24]}}"#
        );
        let ss: StarkStruct = serde_json::from_str(&json).unwrap();
        let stir = ss.low_degree_test.stir().expect("STIR variant");
        assert_eq!(stir.num_iterations(), 5);
        assert_eq!(stir.folding_factors, vec![3, 3, 3, 3, 2]);
        assert_eq!(stir.log_degrees, vec![17, 14, 11, 8, 5, 3]);
        assert_eq!(stir.log_domain_sizes, vec![19, 18, 17, 16, 15, 14]);
        assert_eq!(stir.num_queries, vec![106, 53, 36, 27, 22]);
        assert!(ss.low_degree_test.fri().is_none());
    }

    /// A starkinfo without the current `keyVersion`, or with another, is a stale setup.
    #[test]
    fn a_starkinfo_of_another_key_version_is_rejected() {
        let version = |j: &str| match StarkInfo::try_from_json(j) {
            Err(e @ StarkInfoError::KeyVersion(v)) => {
                assert!(e.to_string().contains("regenerate the setup"));
                v
            }
            other => panic!("{j}: {other:?}"),
        };
        assert_eq!(version(r#"{"nPublics": 0}"#), None);
        assert_eq!(version(r#"{"keyVersion": 1}"#), Some(1));
    }

    /// The C++ prover's constant is the same `KEY_VERSION`.
    #[test]
    fn cpp_key_version_matches() {
        let hpp = concat!(env!("CARGO_MANIFEST_DIR"), "/../pil2-stark/src/starkpil/stark_info.hpp");
        let src = std::fs::read_to_string(hpp).unwrap();
        let line = src.lines().find(|l| l.contains("STARK_INFO_KEY_VERSION =")).unwrap();
        let n = line.rsplit('=').next().unwrap().trim().trim_end_matches(';');
        assert_eq!(n.parse::<u32>().unwrap(), KEY_VERSION, "{line}");
    }
}
