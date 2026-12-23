use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use proofman_common::hash_family::{self, CommitmentHash, HashFamily};

/// Configuration settings provided by the user to generate a StarkStruct.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct StarkSettings {
    #[serde(default)]
    pub verification_hash_type: Option<String>,
    #[serde(default)]
    pub final_degree: Option<usize>,
    #[serde(default)]
    pub merkle_tree_arity: Option<usize>,
    #[serde(default)]
    pub last_level_verification: Option<usize>,
    /// FRI only: send the final polynomial as its coefficients (see [`FriStruct::final_pol_coefs`]).
    #[serde(default)]
    pub final_pol_coefs: Option<bool>,
    #[serde(default)]
    pub low_degree_test: Option<LowDegreeTestKind>,
    #[serde(default)]
    pub initial_blowup_factor: Option<usize>,
    #[serde(default)]
    pub initial_folding_factor: Option<usize>,
    #[serde(default)]
    pub grinding_bits: Option<usize>,
    /// STIR only: a grinding budget per iteration (length `M`), overriding the
    /// uniform `grinding_bits` seed (basic airs default to `[grinding_bits, 0, …]`). Queries into
    /// `f₀` are the expensive ones, so a decaying schedule shifts proof-of-work to where queries
    /// hurt most.
    #[serde(default)]
    pub grinding_bits_queries: Option<Vec<usize>>,
    /// The folds `kᵢ` in bits, in place of the derived schedule; the final degree is what they leave.
    #[serde(default)]
    pub folding_factors: Option<Vec<usize>>,
    #[serde(default)]
    pub has_compressor: Option<bool>,
    /// The hash this key commits with, in place of its chain family's. GL keys only.
    #[serde(default)]
    pub commitment_hash: Option<CommitmentHash>,
}

/// The low-degree test used to check the batched DEEP polynomial `f₀`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum LowDegreeTestKind {
    #[default]
    #[serde(rename = "FRI")]
    Fri,
    #[serde(rename = "STIR")]
    Stir,
}

impl LowDegreeTestKind {
    pub fn is_fri(&self) -> bool {
        *self == LowDegreeTestKind::Fri
    }
}

/// A single top-level entry in the starkstructs config.
///
/// The config supports two schemas, decided per top-level key:
///   * Nested  — `{ "<airgroup>": { "<air>": { ...settings... } } }`
///   * Flat    — `{ "<air>":      { ...settings... } }`  (and the special keys "default" and
///     "recursion", the latter for the recursion tree, see `recursion_settings`)
///
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
enum ConfigEntry {
    Nested(IndexMap<String, StarkSettings>),
    Flat(StarkSettings),
}

/// Reserved top-level key of the starkstructs config: settings for the recursion tree rather
/// than for an air of that name. See `StarkStructsConfig::recursion_settings`.
pub const RECURSION_KEY: &str = "recursion";

#[derive(Debug, Clone, Default)]
pub struct StarkStructsConfig {
    entries: IndexMap<String, ConfigEntry>,
}

impl StarkStructsConfig {
    /// Parse from JSON. Accepts both nested and flat schemas (mixed is allowed).
    pub fn from_json_str(data: &str) -> serde_json::Result<Self> {
        let raw: IndexMap<String, Box<serde_json::value::RawValue>> = serde_json::from_str(data)?;
        let mut entries = IndexMap::with_capacity(raw.len());
        for (name, raw) in raw {
            // The schema is decided by shape (no setting is an object): deserializing `ConfigEntry`
            // itself tries both and discards why a setting was refused.
            let shape: serde_json::Value = serde_json::from_str(raw.get())?;
            let nested = shape.as_object().is_some_and(|o| o.values().all(|v| v.is_object()));
            // The settings are read from the entry's text: a `Value` keeps the last of a repeated
            // setting, and the setting would not be refused.
            let entry = if nested {
                serde_json::from_str(raw.get()).map(ConfigEntry::Nested)
            } else {
                serde_json::from_str(raw.get()).map(ConfigEntry::Flat)
            };
            let entry = entry.map_err(|e| {
                // serde_json's position is within the entry, not the file.
                let why = e.to_string();
                let why = why.rsplit_once(" at line ").map_or(why.as_str(), |(why, _)| why);
                serde::de::Error::custom(format!("starkstructs entry '{name}': {why}"))
            })?;
            entries.insert(name, entry);
        }
        Ok(Self { entries })
    }

    /// What the user configured for this air, and nothing else. Defaults belong to
    /// `generate_stark_struct`, which knows the hash family; filling one in here made
    /// `pow_bits` family-blind and shadowed the default below it.
    ///
    /// An air's own entry replaces `"default"` whole, but for the commitment hash: it is the
    /// key's, so an entry that names none takes the default's.
    pub fn resolve(&self, airgroup_name: &str, air_name: &str) -> StarkSettings {
        let default = self.lookup_flat("default");
        let mut settings = self
            .lookup_nested(airgroup_name, air_name)
            .or_else(|| if air_name == RECURSION_KEY { None } else { self.lookup_flat(air_name) })
            .or_else(|| default.clone())
            .unwrap_or_default();
        if settings.commitment_hash.is_none() {
            settings.commitment_hash = default.and_then(|d| d.commitment_hash);
        }
        settings
    }

    /// The hash the key's basic airs commit with: what they name, else `family`'s. The prover hashes
    /// with one commitment hash per key, so airs that name different ones are refused.
    pub fn commitment_hash<'a>(
        &self,
        airs: impl IntoIterator<Item = (&'a str, &'a str)>,
        family: HashFamily,
    ) -> anyhow::Result<CommitmentHash> {
        let mut key_hash = None;
        for (airgroup_name, air_name) in airs {
            let h = self.resolve(airgroup_name, air_name).commitment_hash.unwrap_or_else(|| family.commitment_hash());
            if *key_hash.get_or_insert(h) != h {
                anyhow::bail!(
                    "air '{air_name}' commits with {h} and another with {}: a key commits with one hash",
                    key_hash.unwrap()
                );
            }
        }
        Ok(key_hash.unwrap_or_else(|| family.commitment_hash()))
    }

    /// The knobs the user turned on the recursion tree (compressor, recursive1, recursive2), from
    /// the reserved top-level key `"recursion"`. The tree has no per-circuit config: every circuit
    /// is built from `recursive::recursive_stark_settings`, and this entry overlays it. Only the
    /// low-degree-test knobs may be set -- `lowDegreeTest`, `initialFoldingFactor`,
    /// `grindingBits`, `grindingBitsQueries`, `finalDegree`.
    pub fn recursion_settings(&self) -> anyhow::Result<StarkSettings> {
        let Some(s) = self.lookup_flat(RECURSION_KEY) else {
            return Ok(StarkSettings::default());
        };
        let mut fixed = Vec::new();
        if s.initial_blowup_factor.is_some() {
            fixed.push("initialBlowupFactor");
        }
        if s.last_level_verification.is_some() {
            fixed.push("lastLevelVerification");
        }
        if s.merkle_tree_arity.is_some() {
            fixed.push("merkleTreeArity");
        }
        if s.verification_hash_type.is_some() {
            fixed.push("verificationHashType");
        }
        if s.has_compressor.is_some() {
            fixed.push("hasCompressor");
        }
        if s.commitment_hash.is_some() {
            fixed.push("commitmentHash");
        }
        if !fixed.is_empty() {
            anyhow::bail!(
                "starkstructs \"{RECURSION_KEY}\" sets {}: the recursion tree only takes the low-degree-test knobs \
                 (lowDegreeTest, initialFoldingFactor, grindingBits, grindingBitsQueries, finalDegree); blowup and \
                 kept levels are per template and family, the tree geometry is the hash family's",
                fixed.join(", ")
            );
        }
        Ok(s)
    }

    fn lookup_nested(&self, airgroup_name: &str, air_name: &str) -> Option<StarkSettings> {
        match self.entries.get(airgroup_name) {
            Some(ConfigEntry::Nested(airs)) => airs.get(air_name).cloned(),
            _ => None,
        }
    }

    fn lookup_flat(&self, air_name: &str) -> Option<StarkSettings> {
        match self.entries.get(air_name) {
            Some(ConfigEntry::Flat(s)) => Some(s.clone()),
            _ => None,
        }
    }

    pub fn set_has_compressor(&mut self, air_name: &str) {
        match self.entries.get_mut(air_name) {
            Some(ConfigEntry::Flat(s)) => s.has_compressor = Some(true),
            _ => {
                self.entries.insert(
                    air_name.to_string(),
                    ConfigEntry::Flat(StarkSettings { has_compressor: Some(true), ..Default::default() }),
                );
            }
        }
    }

    pub fn has_compressor(&self, airgroup_name: &str, air_name: &str) -> bool {
        self.lookup_nested(airgroup_name, air_name)
            .or_else(|| self.lookup_flat(air_name))
            .and_then(|s| s.has_compressor)
            .unwrap_or(false)
    }
}

/// A generated stark struct for a given air: the commitment geometry shared by
/// every low-degree test, plus the test itself. Also used when loading a
/// starkinfo.json for computation (the solved query counts are populated then).
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct StarkStruct {
    pub n_bits: usize,
    pub n_bits_ext: usize,
    pub merkle_tree_arity: usize,
    pub transcript_arity: usize,
    pub verification_hash_type: String,
    /// What the key's trees, transcript and grinding hash with; `None` on keys that predate it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub commitment_hash: Option<CommitmentHash>,
    pub last_level_verification: usize,
    #[serde(flatten)]
    pub low_degree_test: LowDegreeTest,
}

/// The low-degree test run on the batched DEEP polynomial `f₀`, with the
/// parameters particular to it.
///
/// Untagged: a STIR object is recognised by its `lowDegreeTest: "STIR"` marker
/// (see [`StirStruct::kind`]); anything else is FRI, as every stark struct was
/// before STIR existed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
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
    pub fn kind(&self) -> LowDegreeTestKind {
        match self {
            LowDegreeTest::Fri(_) => LowDegreeTestKind::Fri,
            LowDegreeTest::Stir(_) => LowDegreeTestKind::Stir,
        }
    }

    /// One line naming the test and its solved schedule, for the setup log:
    /// `FRI — folds [3, 3], 228 queries, 16 grinding bits` or
    /// `STIR — folds [3, 3], queries [228, 76], grinding bits [16, 16]`.
    pub fn describe(&self) -> String {
        match self {
            LowDegreeTest::Fri(fri) => format!(
                "FRI — folds {:?}, {} queries, {} grinding bits",
                fri.folding_factors, fri.num_queries, fri.grinding_bits_queries
            ),
            LowDegreeTest::Stir(stir) => format!(
                "STIR — folds {:?}, queries {:?}, grinding bits {:?}",
                stir.folding_factors, stir.num_queries, stir.grinding_bits_queries
            ),
        }
    }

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

    /// For code paths that only exist for FRI: the FRI schedule, or a panic
    /// naming the path that still has to learn about the other test.
    pub fn expect_fri(&self, context: &str) -> &FriStruct {
        self.fri()
            .unwrap_or_else(|| panic!("{context} supports FRI only, but the stark struct selects {:?}", self.kind()))
    }

    /// `log₂|Lᵢ|` of every committed oracle's evaluation domain, starting with
    /// `f₀`'s (`nBitsExt`).
    pub fn log_domain_sizes(&self) -> Vec<usize> {
        match self {
            LowDegreeTest::Fri(fri) => fri.log_domain_sizes.clone(),
            LowDegreeTest::Stir(stir) => stir.log_domain_sizes.clone(),
        }
    }

    /// `kᵢ` in bits: how much each round folds by.
    pub fn log_folding_factors(&self) -> Vec<u32> {
        match self {
            LowDegreeTest::Fri(fri) => fri.folding_factors.iter().map(|&k| k as u32).collect(),
            LowDegreeTest::Stir(stir) => stir.folding_factors.iter().map(|&k| k as u32).collect(),
        }
    }

    /// The Merkle trees the low-degree test commits to, as `(log₂ height,
    /// width in extension-field elements)`: one per folded oracle, each leaf
    /// holding one folding coset. The first tree commits `f₀` itself, grouped
    /// by the first fold.
    pub fn commitment_trees(&self) -> Vec<(usize, usize)> {
        const EXT: usize = 3;
        match self {
            LowDegreeTest::Fri(fri) => {
                fri.log_domain_sizes.windows(2).map(|w| (w[1], (1usize << (w[0] - w[1])) * EXT)).collect()
            }
            LowDegreeTest::Stir(stir) => stir
                .folding_factors
                .iter()
                .zip(&stir.log_domain_sizes)
                .map(|(&k, &log_l)| (log_l - k, (1usize << k) * EXT))
                .collect(),
        }
    }
}

/// FRI schedule, in the same notation as [`StirStruct`]. FRI keeps the rate
/// constant: iteration `i` folds both the degree bound and the domain by
/// `2^{kᵢ}`, and every oracle lives on a subdomain of the previous one.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct FriStruct {
    /// `kᵢ`, in bits: iteration `i` folds by `2^{kᵢ}` (length `M`).
    pub folding_factors: Vec<usize>,
    /// `log₂ dᵢ`, the degree bound of `fᵢ` (length `M+1`; the last entry is
    /// the degree bound of the final polynomial `p`, sent in clear).
    pub log_degrees: Vec<usize>,
    /// `log₂|Lᵢ|`, the evaluation domain of `fᵢ` (length `M+1`).
    pub log_domain_sizes: Vec<usize>,
    /// `t`: queries into `f₀`, checked pointwise through every fold.
    #[serde(default)]
    pub num_queries: usize,
    /// Grinding bits on the query message.
    #[serde(default)]
    pub grinding_bits_queries: usize,
    /// The proof carries `f_M` as its `2^logDegrees.last()` coefficients, not its values: the
    /// recursivef's (setup-recursivef). Written only when set, so other stark infos are unchanged.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub final_pol_coefs: bool,
}

/// Marker that makes a STIR stark struct self-describing in JSON
/// (`"lowDegreeTest": "STIR"`), and lets serde tell it apart from FRI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum StirKind {
    #[default]
    #[serde(rename = "STIR")]
    Stir,
}

/// STIR schedule.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
pub struct StirStruct {
    #[serde(rename = "lowDegreeTest")]
    pub kind: StirKind,
    /// `kᵢ`, in bits: iteration `i` folds by `2^{kᵢ}` (length `M`).
    pub folding_factors: Vec<usize>,
    /// `log₂ dᵢ`, the degree bound of `fᵢ` (length `M+1`; the last entry is
    /// the degree bound of the final polynomial `p`, sent in clear).
    pub log_degrees: Vec<usize>,
    /// `log₂|Lᵢ|`, the evaluation domain of `fᵢ` (length `M+1`).
    pub log_domain_sizes: Vec<usize>,
    /// `tᵢ`: shift queries into `fᵢ` (length `M`).
    #[serde(default)]
    pub num_queries: Vec<usize>,
    /// Grinding bits on iteration `i`'s query message (length `M`).
    #[serde(default)]
    pub grinding_bits_queries: Vec<usize>,
}

impl FriStruct {
    /// log₂ of what the proof carries of `f_M`: its coefficients or its values.
    pub fn final_pol_bits(&self) -> usize {
        let bits = if self.final_pol_coefs { &self.log_degrees } else { &self.log_domain_sizes };
        bits.last().copied().unwrap_or(0)
    }
}

impl StirStruct {
    /// `M`, the number of iterations.
    pub fn num_iterations(&self) -> usize {
        self.folding_factors.len()
    }

    /// `log₂(1/ρᵢ)` for every iteration (length `M+1`).
    pub fn log_inv_rates(&self) -> Vec<usize> {
        self.log_domain_sizes.iter().zip(&self.log_degrees).map(|(l, d)| l - d).collect()
    }
}

/// The FRI folding schedule for a polynomial of degree bound `2^{log_degree}`
/// on a domain of size `2^{log_domain_size}`: fold by `2^{folding_factor}`
/// until the degree bound reaches `2^{final_degree}`. Unlike STIR, the domain
/// shrinks with the degree, so the rate is constant. The last fold is
/// shortened so the final degree is hit exactly; a `final_degree` at or above
/// `log_degree` yields a schedule with no folds (the final polynomial is `f₀`).
pub fn generate_fri_schedule(
    log_degree: usize,
    log_domain_size: usize,
    folding_factor: usize,
    final_degree: usize,
    grinding_bits: usize,
) -> FriStruct {
    assert!(folding_factor >= 1, "FRI folding factor must be >= 1");
    assert!(log_degree < log_domain_size, "degree bound must be strictly less than the domain size");

    let log_inv_rate = log_domain_size - log_degree;
    let mut folding_factors = Vec::new();
    let mut log_degrees = vec![log_degree];
    while *log_degrees.last().unwrap() > final_degree {
        let d = *log_degrees.last().unwrap();
        let k = folding_factor.min(d - final_degree);
        folding_factors.push(k);
        log_degrees.push(d - k);
    }
    let log_domain_sizes = log_degrees.iter().map(|d| d + log_inv_rate).collect();

    FriStruct {
        folding_factors,
        log_degrees,
        log_domain_sizes,
        num_queries: 0,
        grinding_bits_queries: grinding_bits,
        final_pol_coefs: false,
    }
}

/// A FRI schedule given as its committed domain sizes (log2, strictly decreasing, the first one
/// `log_domain_size`), for schedules that are solved for rather than folded uniformly — blake3's
/// `optimal_fri_steps`. FRI keeps the rate constant, so every degree bound is `domain − log_inv_rate`.
pub fn fri_schedule_from_domain_sizes(
    log_domain_sizes: Vec<usize>,
    log_inv_rate: usize,
    grinding_bits: usize,
) -> FriStruct {
    assert!(log_domain_sizes.windows(2).all(|w| w[0] > w[1]), "FRI domains must strictly shrink: {log_domain_sizes:?}");
    assert!(
        log_domain_sizes.first().is_some_and(|&l| l > log_inv_rate),
        "the first FRI domain must hold the degree bound"
    );
    let folding_factors = log_domain_sizes.windows(2).map(|w| w[0] - w[1]).collect();
    let log_degrees = log_domain_sizes.iter().map(|l| l - log_inv_rate).collect();
    FriStruct {
        folding_factors,
        log_degrees,
        log_domain_sizes,
        num_queries: 0,
        grinding_bits_queries: grinding_bits,
        final_pol_coefs: false,
    }
}

/// The STIR folding schedule for a polynomial of degree bound `2^{log_degree}`
/// on a domain of size `2^{log_domain_size}`: fold by `2^{folding_factor}`
/// until the degree bound reaches `2^{final_degree}`, halving the domain each
/// time. The last fold is shortened so the final degree is hit exactly.
pub fn generate_stir_schedule(
    log_degree: usize,
    log_domain_size: usize,
    folding_factor: usize,
    final_degree: usize,
    grinding_bits: usize,
) -> StirStruct {
    assert!(folding_factor >= 2, "STIR folding factor must be >= 2");
    assert!(log_degree < log_domain_size, "degree bound must be strictly less than the domain size");
    assert!(final_degree < log_degree, "final degree must be strictly less than the initial degree");

    let mut folding_factors = Vec::new();
    let mut log_degrees = vec![log_degree];
    let mut log_domain_sizes = vec![log_domain_size];
    while *log_degrees.last().unwrap() > final_degree {
        let d = *log_degrees.last().unwrap();
        let k = folding_factor.min(d - final_degree);
        folding_factors.push(k);
        log_degrees.push(d - k);
        log_domain_sizes.push(log_domain_sizes.last().unwrap() - 1);
    }
    // The rate must stay below 1: |L_i| > d_i for every i. Halving the domain
    // while dividing the degree by at least 2 keeps the initial rate as the
    // worst case, which the `log_degree <= log_domain_size` assert covers.

    let folding_factors_len = folding_factors.len();
    StirStruct {
        kind: StirKind::Stir,
        folding_factors,
        log_degrees,
        log_domain_sizes,
        num_queries: vec![],
        grinding_bits_queries: vec![grinding_bits; folding_factors_len],
    }
}

/// The STIR schedule of explicit folds: `log₂ dᵢ` drops by each `kᵢ`, the domain halves per round.
pub fn stir_schedule_from_folds(
    log_degree: usize,
    log_domain_size: usize,
    folding_factors: &[usize],
    grinding_bits: usize,
) -> StirStruct {
    assert!(!folding_factors.is_empty(), "STIR folding factors must not be empty");
    assert!(folding_factors.iter().all(|&k| k >= 1), "STIR folding factors must be >= 1 bit");
    let total: usize = folding_factors.iter().sum();
    assert!(total < log_degree, "STIR folds {folding_factors:?} take degree 2^{log_degree} below 2^1");
    let mut log_degrees = vec![log_degree];
    let mut log_domain_sizes = vec![log_domain_size];
    for &k in folding_factors {
        log_degrees.push(log_degrees.last().unwrap() - k);
        log_domain_sizes.push(log_domain_sizes.last().unwrap() - 1);
    }
    StirStruct {
        kind: StirKind::Stir,
        folding_factors: folding_factors.to_vec(),
        log_degrees,
        log_domain_sizes,
        num_queries: vec![],
        grinding_bits_queries: vec![grinding_bits; folding_factors.len()],
    }
}

/// Nodes the proof carries at the tree's bottom kept level. Fixing the node count rather than
/// the level count keeps what the proof carries per tree constant across arities.
pub const LAST_LEVEL_NODES: usize = 16;

/// Levels to skip so the kept level holds at most `LAST_LEVEL_NODES` nodes, capped at the tree's
/// own height: every consumer subtracts this from an unsigned level count without a floor.
pub fn default_last_level_verification(arity: usize, n_bits_ext: usize) -> usize {
    if arity < 2 {
        return 0;
    }
    // The same depth every consumer computes, not an integer approximation of it: the two differ
    // for a non-power-of-two arity, and this value is what they subtract.
    let levels = crate::verifier_hashes::merkle_path_permutations(n_bits_ext as u64, arity as u64, 0);
    LAST_LEVEL_NODES.ilog(arity).min(levels as u32) as usize
}

/// Generate a StarkStruct from user settings, the air's power (nBits) and the
/// hash family, which provides the tree/transcript arity defaults (and, for
/// families whose kernels support a single geometry, fixes them).
/// The FRI schedule that costs the in-circuit verifier the least, found exactly instead of by
/// folding at a fixed rate.
///
/// A committed step at `b` bits costs one compression per Merkle level it keeps -- `depth(b) - llv`
/// of them -- and a query opens a folding group of `2^d` extension elements, which is
/// `ceil(2^d * 3 / block)` compressions. **Path cost is linear in the bits, leaf cost exponential in
/// the fold**, so the cheapest schedule folds hard where the bits are high and gently near the end.
/// A uniform folding factor cannot express that shape.
///
/// At nBitsExt 21, arity 2, llv 4 and a terminal of 7 the optimum is `21 > 17 > 13 > 10 > 7` -- folds
/// of 4, 4, 3, 3 -- against the uniform fold-3 schedule's `21 > 18 > 15 > 12 > 9 > 6`. On the
/// fibonacci recursion that is 49 compressions a query rather than 55, and one fewer FRI tree to
/// reduce to a root.
///
/// Uniform folding is the right shape when paths are cheap: at arity 4 a fold of 3 and a fold of 4
/// tie exactly. Arity 2 doubles every path, and that is what moves the optimum off the uniform
/// schedule -- which is why this is scoped to the families that force a binary tree.
///
/// Terminating high is free: the terminal is where the walk STOPS, so folding further only buys
/// leaf cost for no path saving. The DP is free to end anywhere at or below `final_degree` and will
/// always choose `final_degree` itself.
/// One FRI schedule and what it costs: `((per-query compressions, trees), steps)`.
type Walk = ((usize, usize), Vec<usize>);

fn optimal_fri_steps(
    n_bits_ext: usize,
    final_degree: usize,
    llv: usize,
    arity: usize,
    hash: CommitmentHash,
) -> Vec<usize> {
    const FE: usize = 3;
    let block = hash_family::compression_block_elements(hash);
    let log_arity = (arity as f64).log2().round() as usize;
    let depth = |b: usize| b.div_ceil(log_arity.max(1));
    let path = |b: usize| depth(b).saturating_sub(llv);
    let leaf = |d: u32| ((1usize << d) * FE).div_ceil(block);

    // best[b] = (cost, steps) for the walk from b down to a terminal. Cost is compared as
    // (per-query compressions, number of trees): the tree count only breaks ties, since a tree's
    // root reduction is a fixed handful of hashes against thousands per query.
    let mut best: Vec<Option<Walk>> = vec![None; n_bits_ext + 1];
    for b in 0..=n_bits_ext {
        let mut cur: Option<Walk> = if b <= final_degree { Some(((0, 0), vec![b])) } else { None };
        for d in 1..=b {
            let nb = b - d;
            let Some((sub_cost, sub_steps)) = best[nb].clone() else { continue };
            let cost = (sub_cost.0 + leaf(d as u32) + path(nb), sub_cost.1 + 1);
            if cur.as_ref().is_none_or(|(c, _)| cost < *c) {
                let mut steps = vec![b];
                steps.extend(sub_steps);
                cur = Some((cost, steps));
            }
        }
        best[b] = cur;
    }
    best[n_bits_ext].clone().expect("a FRI schedule always exists: folding by 1 reaches any terminal").1
}

pub fn generate_stark_struct(settings: &StarkSettings, n_bits: usize, hash: HashFamily) -> StarkStruct {
    let verification_hash_type = settings.verification_hash_type.clone().unwrap_or_else(|| "GL".to_string());

    // The BN128 recursivef is gone: every STARK is a Goldilocks one.
    if verification_hash_type != "GL" {
        panic!("Invalid verificationHashType: {}", verification_hash_type);
    }

    let initial_blowup_factor = settings.initial_blowup_factor.unwrap_or(1);
    let is_stir = settings.low_degree_test.unwrap_or_default() == LowDegreeTestKind::Stir;
    let initial_folding_factor = settings.initial_folding_factor.unwrap_or(if is_stir { 4 } else { 3 });
    let final_degree =
        settings.final_degree.unwrap_or_else(|| if is_stir { hash_family::fri_terminal_degree(hash) } else { 5 });

    let commit = settings.commitment_hash.unwrap_or_else(|| hash.commitment_hash());
    let (merkle_tree_arity, transcript_arity, last_level_verification, pow_bits) = {
        let family_arity = hash_family::merkle_tree_arity(commit) as usize;
        let mta = if hash_family::has_forced_tree_geometry(commit) {
            if let Some(requested) = settings.merkle_tree_arity {
                if requested != family_arity {
                    panic!(
                        "{hash} kernels only support merkle tree arity {family_arity}, settings request {requested}"
                    );
                }
            }
            family_arity
        } else {
            settings.merkle_tree_arity.unwrap_or(family_arity)
        };
        // Grinding bits are what a family can afford to search for, not a constant: see
        // hash_family::default_grinding_bits. They come straight off the query count.
        let pb = settings.grinding_bits.unwrap_or_else(|| hash_family::default_grinding_bits(hash));
        // Same 16-node bottom level whatever the arity, so switching hash family does not
        // silently change how deep every Merkle path is walked.
        let llv = settings
            .last_level_verification
            .unwrap_or_else(|| default_last_level_verification(mta, n_bits + initial_blowup_factor));
        (mta, hash_family::transcript_arity(commit) as usize, llv, pb)
    };

    let n_bits_ext = n_bits + initial_blowup_factor;

    let low_degree_test = match settings.low_degree_test.unwrap_or_default() {
        LowDegreeTestKind::Fri => {
            assert!(
                settings.grinding_bits_queries.is_none(),
                "grindingBitsQueries is per-iteration and STIR-only; FRI has a single query phase, use grindingBits"
            );
            let final_degree = final_degree.min(n_bits);
            let schedule = if let Some(folds) = &settings.folding_factors {
                let mut steps = vec![n_bits_ext];
                for &k in folds {
                    let last = *steps.last().unwrap();
                    assert!(
                        k >= 1 && k + initial_blowup_factor <= last,
                        "FRI folds {folds:?} fold a 2^{n_bits_ext} domain below its blowup"
                    );
                    steps.push(last - k);
                }
                fri_schedule_from_domain_sizes(steps, initial_blowup_factor, pow_bits)
            } else if hash_family::uses_optimal_fri_schedule(commit) {
                // The solved schedule walks committed DOMAIN sizes down to a terminal domain; the
                // final polynomial's degree bound is that terminal minus the (constant) log rate.
                let steps = optimal_fri_steps(
                    n_bits_ext,
                    final_degree + initial_blowup_factor,
                    last_level_verification,
                    merkle_tree_arity,
                    commit,
                );
                fri_schedule_from_domain_sizes(steps, initial_blowup_factor, pow_bits)
            } else {
                generate_fri_schedule(n_bits, n_bits_ext, initial_folding_factor, final_degree, pow_bits)
            };
            let mut schedule = schedule;
            schedule.final_pol_coefs = settings.final_pol_coefs.unwrap_or(false);
            if schedule.final_pol_coefs {
                // The bounds StarkInfo::load puts on f_M, which the GPU turns into its coefficients in
                // one block: a final domain of at most 2^16, and at most 2^10 coefficients.
                let (last_domain, last_degree) = (
                    schedule.log_domain_sizes[schedule.log_domain_sizes.len() - 1],
                    schedule.log_degrees[schedule.log_degrees.len() - 1],
                );
                assert!(
                    last_domain <= 16 && last_degree <= 10,
                    "the FRI schedule ends on a 2^{last_domain} domain with 2^{last_degree} final coefficients: at most 2^16 and 2^10"
                );
            }
            LowDegreeTest::Fri(schedule)
        }
        LowDegreeTestKind::Stir => {
            let mut schedule = match &settings.folding_factors {
                Some(folds) => stir_schedule_from_folds(n_bits, n_bits_ext, folds, pow_bits),
                None => generate_stir_schedule(
                    n_bits,
                    n_bits_ext,
                    initial_folding_factor,
                    final_degree.min(n_bits.saturating_sub(1)),
                    pow_bits,
                ),
            };
            // Per-round override of the default grinding schedule; the security solver
            // turns each budget into that round's query count.
            if let Some(budgets) = &settings.grinding_bits_queries {
                assert_eq!(
                    budgets.len(),
                    schedule.num_iterations(),
                    "grindingBitsQueries has {} entries but the STIR schedule folds {} times (degrees {:?})",
                    budgets.len(),
                    schedule.num_iterations(),
                    schedule.log_degrees,
                );
                schedule.grinding_bits_queries = budgets.clone();
            }
            LowDegreeTest::Stir(schedule)
        }
    };

    StarkStruct {
        n_bits,
        n_bits_ext,
        merkle_tree_arity,
        transcript_arity,
        commitment_hash: Some(commit),
        verification_hash_type,
        last_level_verification,
        low_degree_test,
    }
}

/// A basic air's StarkStruct: unless configured, STIR grinds only round 1 (queries into f₀).
pub fn generate_basic_stark_struct(settings: &StarkSettings, n_bits: usize, hash: HashFamily) -> StarkStruct {
    let mut ss = generate_stark_struct(settings, n_bits, hash);
    if let (LowDegreeTest::Stir(stir), None) = (&mut ss.low_degree_test, &settings.grinding_bits_queries) {
        stir.grinding_bits_queries.iter_mut().skip(1).for_each(|g| *g = 0);
    }
    ss
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A key commits with its family's hash unless its settings name another.
    #[test]
    fn the_commitment_hash_follows_the_settings_then_the_family() {
        let ss = generate_stark_struct(&StarkSettings::default(), 20, HashFamily::Blake3);
        assert_eq!((ss.commitment_hash, ss.merkle_tree_arity), (Some(CommitmentHash::Blake3), 2));
        let settings = StarkSettings { commitment_hash: Some(CommitmentHash::Blake3), ..Default::default() };
        let ss = generate_stark_struct(&settings, 20, HashFamily::Blake3);
        assert_eq!(ss.commitment_hash, Some(CommitmentHash::Blake3));
        let check = |hash, arity| {
            let settings = StarkSettings { commitment_hash: Some(hash), ..Default::default() };
            let ss = generate_stark_struct(&settings, 20, HashFamily::Blake3);
            assert_eq!((ss.commitment_hash, ss.merkle_tree_arity, ss.transcript_arity), (Some(hash), arity, arity));
        };
        check(CommitmentHash::Sha256, 2);
        check(CommitmentHash::Keccak256, 4);
    }

    /// A key commits with one hash: what its airs name, else the family's; airs that disagree are refused.
    #[test]
    fn a_key_commits_with_one_hash() {
        let airs = [("G", "A"), ("G", "B")];
        let key_hash =
            |json: &str| StarkStructsConfig::from_json_str(json).unwrap().commitment_hash(airs, HashFamily::Blake3);
        assert_eq!(key_hash("{}").unwrap(), CommitmentHash::Blake3);
        assert_eq!(key_hash(r#"{"default": {"commitmentHash": "keccak256"}}"#).unwrap(), CommitmentHash::Keccak256);
        let both = r#"{"A": {"commitmentHash": "sha256"}, "G": {"B": {"commitmentHash": "sha256"}}}"#;
        assert_eq!(key_hash(both).unwrap(), CommitmentHash::Sha256);
        let e = key_hash(r#"{"A": {"commitmentHash": "sha256"}}"#).unwrap_err().to_string();
        assert!(e.contains("a key commits with one hash"), "{e}");
        // An air with an entry of its own takes the default's hash, and nothing else of it.
        let own = r#"{"default": {"commitmentHash": "keccak256", "initialBlowupFactor": 3}, "A": {"finalDegree": 5}}"#;
        assert_eq!(key_hash(own).unwrap(), CommitmentHash::Keccak256);
        let a = StarkStructsConfig::from_json_str(own).unwrap().resolve("G", "A");
        assert_eq!((a.commitment_hash, a.initial_blowup_factor), (Some(CommitmentHash::Keccak256), None));
        let e = key_hash(r#"{"default": {"commitmentHash": "keccak256"}, "A": {"commitmentHash": "sha256"}}"#);
        assert!(e.unwrap_err().to_string().contains("a key commits with one hash"));
        assert!(StarkStructsConfig::from_json_str(r#"{"default": {"commitmentHash": "sha3"}}"#).is_err());
    }

    /// The default is a fixed bottom-level *size*, so every arity carries the same 16 nodes
    /// (64 field elements) and walks its paths to the same place. Levels differ; bytes do not.
    #[test]
    fn the_default_llv_keeps_sixteen_nodes_at_every_arity() {
        for (arity, levels) in [(2, 4), (3, 2), (4, 2), (8, 1), (16, 1)] {
            assert_eq!(default_last_level_verification(arity, 22), levels, "arity {arity}");
            assert!(arity.pow(levels as u32) <= LAST_LEVEL_NODES, "arity {arity} keeps too many nodes");
        }
        assert_eq!(2usize.pow(4), LAST_LEVEL_NODES);
        assert_eq!(4usize.pow(2), LAST_LEVEL_NODES);
    }

    /// Every consumer computes `levels - llv` in unsigned arithmetic with no floor, so a tree
    /// shorter than the default must clamp here rather than underflow there.
    #[test]
    fn the_default_llv_never_exceeds_the_tree_height() {
        for arity in [2usize, 3, 4, 8, 16] {
            for n_bits_ext in 0..8usize {
                let llv = default_last_level_verification(arity, n_bits_ext);
                // Measured with the consumers' own formula, not the one under test.
                let levels =
                    crate::verifier_hashes::merkle_path_permutations(n_bits_ext as u64, arity as u64, 0) as usize;
                assert!(llv <= levels, "arity {arity}, n_bits_ext {n_bits_ext}: llv {llv} > levels {levels}");
            }
        }
        assert_eq!(default_last_level_verification(2, 3), 3);
    }

    /// blake3 hashes cheaply enough to grind 24 bits, which the query count does not pay for.
    #[test]
    fn blake3_defaults_to_24_grinding_bits() {
        let settings = StarkSettings::default();
        assert_eq!(
            generate_stark_struct(&settings, 20, HashFamily::Blake3)
                .low_degree_test
                .expect_fri("test")
                .grinding_bits_queries,
            24
        );
    }

    /// A binary tree gets 4 levels rather than the 2 a quaternary one gets, which is the whole
    /// point: blake3 paths are twice as deep, so a fixed level count would charge it twice over.
    #[test]
    fn a_binary_tree_defaults_to_four_levels() {
        let settings = StarkSettings::default();
        let ss = generate_stark_struct(&settings, 20, HashFamily::Blake3);
        assert_eq!(ss.merkle_tree_arity, 2);
        assert_eq!(ss.last_level_verification, 4);
    }

    /// An explicit setting still wins.
    #[test]
    fn an_explicit_llv_overrides_the_default() {
        let settings = StarkSettings { last_level_verification: Some(1), ..Default::default() };
        assert_eq!(generate_stark_struct(&settings, 20, HashFamily::Blake3).last_level_verification, 1);
    }

    #[test]
    fn test_generate_stark_struct_defaults() {
        let settings = StarkSettings::default();
        let ss = generate_stark_struct(&settings, 20, HashFamily::Blake3);

        assert_eq!(ss.n_bits, 20);
        assert_eq!(ss.n_bits_ext, 21); // 20 + 1 (default blowup)
        assert_eq!(ss.verification_hash_type, "GL");
        assert_eq!(ss.merkle_tree_arity, 2); // blake3 family default
        assert_eq!(ss.transcript_arity, 2);
        assert_eq!(ss.low_degree_test.expect_fri("test").grinding_bits_queries, 24);
        // blake3 is arity 2, so a 16-node bottom level is 4 levels.
        assert_eq!(ss.last_level_verification, 4);

        // First step should be nBitsExt
        assert_eq!(ss.low_degree_test.expect_fri("test").log_domain_sizes[0], 21);
        // Last step should reach finalDegree (6): nBitsExt=21 -> 18 -> 15 -> 12 -> 9 -> 6
        assert_eq!(*ss.low_degree_test.expect_fri("test").log_domain_sizes.last().unwrap(), 6);
    }

    #[test]
    #[should_panic(expected = "Invalid verificationHashType: BN128")]
    fn test_generate_stark_struct_refuses_bn128() {
        let settings = StarkSettings { verification_hash_type: Some("BN128".to_string()), ..Default::default() };
        generate_stark_struct(&settings, 16, HashFamily::Blake3);
    }

    #[test]
    fn test_steps_converge_to_final_degree() {
        let settings = StarkSettings {
            initial_blowup_factor: Some(2),
            initial_folding_factor: Some(3),
            final_degree: Some(5),
            ..Default::default()
        };
        let ss = generate_stark_struct(&settings, 20, HashFamily::Blake3);

        // Degrees fold by 4 down to finalDegree, the last fold shortened: 20, 16, 12, 8, 5; the
        // domain follows at constant rate 1/4 (blowup 2).
        let fri = ss.low_degree_test.expect_fri("test");
        assert_eq!(fri.log_domain_sizes[0], 22);
        assert_eq!(fri.log_degrees, vec![20, 16, 12, 8, 5]);
        let last_step = *fri.log_degrees.last().unwrap();
        assert!(
            last_step == settings.final_degree.unwrap(),
            "Last degree {} should be finalDegree = {}",
            last_step,
            settings.final_degree.unwrap() + 1
        );
    }

    #[test]
    #[should_panic(expected = "Invalid verificationHashType")]
    fn test_invalid_hash_type() {
        let settings = StarkSettings { verification_hash_type: Some("INVALID".to_string()), ..Default::default() };
        generate_stark_struct(&settings, 10, HashFamily::Blake3);
    }

    #[test]
    fn test_blake3_forces_binary_geometry() {
        let ss = generate_stark_struct(&StarkSettings::default(), 20, HashFamily::Blake3);
        assert_eq!(ss.merkle_tree_arity, 2);
        assert_eq!(ss.transcript_arity, 2);
    }

    #[test]
    #[should_panic(expected = "only support merkle tree arity")]
    fn test_blake3_rejects_conflicting_arity_setting() {
        let settings = StarkSettings { merkle_tree_arity: Some(4), ..Default::default() };
        generate_stark_struct(&settings, 20, HashFamily::Blake3);
    }

    #[test]
    fn test_flat_config_resolution() {
        // Flat schema: top-level keys are air names.
        let json_str = r#"{
            "Keccakf": { "grindingBits": 23, "lastLevelVerification": 1, "hasCompressor": true },
            "Sha256f": { "hasCompressor": true },
            "SomeAir": { "initialBlowupFactor": 2 }
        }"#;
        let cfg = StarkStructsConfig::from_json_str(json_str).unwrap();

        // Flat lookup honors all settings regardless of the airgroup name.
        let keccak = cfg.resolve("AnyGroup", "Keccakf");
        assert_eq!(keccak.grinding_bits, Some(23));
        assert_eq!(keccak.last_level_verification, Some(1));
        assert_eq!(keccak.has_compressor, Some(true));

        let some = cfg.resolve("AnyGroup", "SomeAir");
        assert_eq!(some.initial_blowup_factor, Some(2));

        assert!(cfg.has_compressor("AnyGroup", "Keccakf"));
        assert!(cfg.has_compressor("AnyGroup", "Sha256f"));
        assert!(!cfg.has_compressor("AnyGroup", "SomeAir"));
    }

    #[test]
    fn test_nested_config_resolution() {
        // Nested schema: top-level keys are airgroup names, second level are air names.
        let json_str = r#"{
            "Zisk": {
                "Sha256f": { "initialBlowupFactor": 2 },
                "Keccakf": { "grindingBits": 23, "hasCompressor": true }
            }
        }"#;
        let cfg = StarkStructsConfig::from_json_str(json_str).unwrap();

        // Resolves only under the matching airgroup.
        let sha = cfg.resolve("Zisk", "Sha256f");
        assert_eq!(sha.initial_blowup_factor, Some(2));
        assert_eq!(generate_stark_struct(&sha, 20, HashFamily::DEFAULT).n_bits_ext, 22); // 20 + 2

        let kec = cfg.resolve("Zisk", "Keccakf");
        assert_eq!(kec.grinding_bits, Some(23));
        assert!(cfg.has_compressor("Zisk", "Keccakf"));

        // Wrong airgroup -> no match -> nothing configured; generate_stark_struct supplies the
        // defaults, including the family's grinding bits.
        let miss = cfg.resolve("OtherGroup", "Sha256f");
        assert_eq!(miss.initial_blowup_factor, None);
        assert_eq!(miss.grinding_bits, None);
        assert_eq!(
            generate_stark_struct(&miss, 20, HashFamily::Blake3)
                .low_degree_test
                .expect_fri("test")
                .grinding_bits_queries,
            24
        );
        assert_eq!(generate_stark_struct(&miss, 20, HashFamily::DEFAULT).n_bits_ext, 21);
        // 20 + 1
    }

    #[test]
    fn test_default_key_fallback() {
        let cfg = StarkStructsConfig::from_json_str(r#"{ "default": { "initialBlowupFactor": 3 } }"#).unwrap();
        // Any unlisted air falls back to "default".
        assert_eq!(cfg.resolve("G", "Anything").initial_blowup_factor, Some(3));
    }

    #[test]
    fn recursion_key_is_the_tree_s_settings_not_an_air_s() {
        let cfg = StarkStructsConfig::from_json_str(
            r#"{ "default": { "lowDegreeTest": "STIR" }, "recursion": { "lowDegreeTest": "FRI", "grindingBits": 26 } }"#,
        )
        .unwrap();
        let rec = cfg.recursion_settings().unwrap();
        assert_eq!(rec.low_degree_test, Some(LowDegreeTestKind::Fri));
        assert_eq!(rec.grinding_bits, Some(26));
        // The key is reserved: an air that happens to be called "recursion" gets "default".
        assert_eq!(cfg.resolve("G", "recursion").low_degree_test, Some(LowDegreeTestKind::Stir));
        // Absent key: nothing overlaid.
        let none = StarkStructsConfig::from_json_str(r#"{ "default": {} }"#).unwrap();
        assert_eq!(none.recursion_settings().unwrap().low_degree_test, None);
    }

    #[test]
    fn recursion_key_rejects_the_pinned_knobs() {
        let cfg = StarkStructsConfig::from_json_str(
            r#"{ "recursion": { "lowDegreeTest": "FRI", "initialBlowupFactor": 3, "hasCompressor": true } }"#,
        )
        .unwrap();
        let err = cfg.recursion_settings().unwrap_err().to_string();
        assert!(err.contains("initialBlowupFactor, hasCompressor"), "{err}");
    }

    #[test]
    fn test_committed_example_configs_are_nested() {
        // Lock in backward-compat with the nested-schema config files committed in
        // pil2-components/test/special/. These are the canonical example of the
        // airgroup -> air schema. CI does not feed them to the resolver, so this is
        // their only regression coverage.
        let prods =
            concat!(env!("CARGO_MANIFEST_DIR"), "/../../pil2-components/test/special/intermediate_prods.config.json");
        if std::path::Path::new(prods).exists() {
            let data = std::fs::read_to_string(prods).unwrap();
            let cfg = StarkStructsConfig::from_json_str(&data).unwrap();
            // airgroup "Intermediates", air "ImDummyAP_24_5" -> blowupFactor 2
            assert_eq!(cfg.resolve("Intermediates", "ImDummyAP_24_5").initial_blowup_factor, Some(2));
            assert_eq!(cfg.resolve("Intermediates", "ImDummyAP_24_9").initial_blowup_factor, Some(3));
            // Looked up without the airgroup -> no flat entry by that name -> default.
            assert_eq!(cfg.resolve("WrongGroup", "ImDummyAP_24_5").initial_blowup_factor, None);
        }
    }

    #[test]
    fn a_refused_setting_says_its_entry_and_why() {
        let err = |json: &str| StarkStructsConfig::from_json_str(json).unwrap_err().to_string();
        let e = err(r#"{ "default": { "lowDegreeTest": "WHIR" } }"#);
        assert!(e.contains("entry 'default'") && e.contains("WHIR") && e.contains("STIR"), "{e}");
        let e = err(r#"{ "default": { "commitmentHash": "sha3" } }"#);
        assert!(e.contains("entry 'default'") && e.contains("sha3"), "{e}");
        // A misspelled setting is refused, not ignored: the key would silently keep its default.
        let e = err(r#"{ "default": { "commitmentHsh": "blake3" } }"#);
        assert!(e.contains("entry 'default'") && e.contains("commitmentHsh") && e.contains("commitmentHash"), "{e}");
        // A nested entry too: it used to fall back to a flat one with every setting ignored.
        let e = err(r#"{ "G": { "A": { "grindingBits": "many" } } }"#);
        assert!(e.contains("entry 'G'") && e.contains("many"), "{e}");
    }

    #[test]
    fn a_repeated_setting_is_refused() {
        let err = |json: &str| StarkStructsConfig::from_json_str(json).unwrap_err().to_string();
        let e = err(r#"{ "default": { "initialBlowupFactor": 2, "initialBlowupFactor": 3 } }"#);
        assert_eq!(e, "starkstructs entry 'default': duplicate field `initialBlowupFactor`");
        let e = err(r#"{ "G": { "A": { "initialBlowupFactor": 2, "initialBlowupFactor": 3 } } }"#);
        assert_eq!(e, "starkstructs entry 'G': duplicate field `initialBlowupFactor`");
    }

    #[test]
    fn test_empty_object_is_harmless() {
        // An air whose settings object is empty must not panic and must resolve to defaults.
        let cfg = StarkStructsConfig::from_json_str(r#"{ "EmptyAir": {} }"#).unwrap();
        let s = cfg.resolve("G", "EmptyAir");
        assert_eq!(s.initial_blowup_factor, None);
        assert_eq!(s.grinding_bits, None, "resolve reports config, not defaults");
        assert!(!cfg.has_compressor("G", "EmptyAir"));
    }

    #[test]
    fn test_set_has_compressor_runtime() {
        let mut cfg = StarkStructsConfig::from_json_str(r#"{ "Foo": { "initialBlowupFactor": 2 } }"#).unwrap();
        cfg.set_has_compressor("Foo");
        assert!(cfg.has_compressor("G", "Foo"));
        // Existing settings on the flat entry are preserved.
        assert_eq!(cfg.resolve("G", "Foo").initial_blowup_factor, Some(2));

        cfg.set_has_compressor("Bar"); // new air not previously in config
        assert!(cfg.has_compressor("G", "Bar"));
    }

    /// The config may spend a different grinding budget on each STIR round.
    #[test]
    fn grinding_bits_queries_overrides_the_uniform_seed() {
        let settings = StarkSettings {
            low_degree_test: Some(LowDegreeTestKind::Stir),
            grinding_bits_queries: Some(vec![26, 24, 20]),
            ..Default::default()
        };
        let ss = generate_stark_struct(&settings, 17, HashFamily::Blake3);
        let sched = ss.low_degree_test.stir().unwrap();
        assert_eq!(sched.num_iterations(), 3, "degrees {:?}", sched.log_degrees);
        assert_eq!(sched.grinding_bits_queries, vec![26, 24, 20]);
    }

    #[test]
    #[should_panic(expected = "grindingBitsQueries has 2 entries")]
    fn grinding_bits_queries_must_match_the_schedule_length() {
        let settings = StarkSettings {
            low_degree_test: Some(LowDegreeTestKind::Stir),
            grinding_bits_queries: Some(vec![24, 24]),
            ..Default::default()
        };
        generate_stark_struct(&settings, 17, HashFamily::Blake3);
    }

    #[test]
    #[should_panic(expected = "STIR-only")]
    fn grinding_bits_queries_is_rejected_for_fri() {
        let settings = StarkSettings { grinding_bits_queries: Some(vec![24]), ..Default::default() };
        generate_stark_struct(&settings, 17, HashFamily::Blake3);
    }

    /// The STIR schedule: degree drops by kᵢ bits, domain by one bit, rate by kᵢ−1 bits,
    /// and the last fold is shortened to land exactly on the final degree.
    #[test]
    fn stir_schedule_follows_the_paper_recurrence() {
        let s = generate_stir_schedule(17, 18, 3, 4, 24);
        assert_eq!(s.folding_factors, vec![3, 3, 3, 3, 1]);
        assert_eq!(s.log_degrees, vec![17, 14, 11, 8, 5, 4]);
        assert_eq!(s.log_domain_sizes, vec![18, 17, 16, 15, 14, 13]);
        assert_eq!(s.log_inv_rates(), vec![1, 3, 5, 7, 9, 9]);
        assert_eq!(s.num_iterations(), 5);
        assert!(s.num_queries.is_empty());
        // The grinding budget seeds every round uniformly until the solver overwrites it.
        assert_eq!(s.grinding_bits_queries, vec![24; 5]);
    }

    #[test]
    fn explicit_stir_folds_set_the_schedule_and_per_round_grinding() {
        let settings = StarkSettings {
            low_degree_test: Some(LowDegreeTestKind::Stir),
            initial_blowup_factor: Some(5),
            folding_factors: Some(vec![4, 3, 3]),
            grinding_bits_queries: Some(vec![27, 26, 27]),
            ..Default::default()
        };
        let ss = generate_stark_struct(&settings, 18, HashFamily::Blake3);
        let stir = ss.low_degree_test.stir().unwrap();
        assert_eq!(stir.folding_factors, vec![4, 3, 3]);
        assert_eq!(stir.log_degrees, vec![18, 14, 11, 8]);
        assert_eq!(stir.log_domain_sizes, vec![23, 22, 21, 20]);
        assert_eq!(stir.grinding_bits_queries, vec![27, 26, 27]);
    }

    /// A basic air grinds its STIR only on round 1 unless the config says otherwise; FRI and
    /// the shared `generate_stark_struct` (recursion, finals) keep the uniform seed.
    #[test]
    fn basic_air_stir_grinds_only_the_first_round() {
        let stir = StarkSettings { low_degree_test: Some(LowDegreeTestKind::Stir), ..Default::default() };
        let basic = generate_basic_stark_struct(&stir, 22, HashFamily::Blake3);
        assert_eq!(basic.low_degree_test.stir().unwrap().grinding_bits_queries, vec![24, 0, 0, 0]);
        let shared = generate_stark_struct(&stir, 22, HashFamily::Blake3);
        assert_eq!(shared.low_degree_test.stir().unwrap().grinding_bits_queries, vec![24; 4]);

        let explicit = StarkSettings { grinding_bits_queries: Some(vec![24, 20, 10, 0]), ..stir };
        let basic = generate_basic_stark_struct(&explicit, 22, HashFamily::Blake3);
        assert_eq!(basic.low_degree_test.stir().unwrap().grinding_bits_queries, vec![24, 20, 10, 0]);

        let fri = generate_basic_stark_struct(&StarkSettings::default(), 22, HashFamily::Blake3);
        assert_eq!(
            fri.low_degree_test,
            generate_stark_struct(&StarkSettings::default(), 22, HashFamily::Blake3).low_degree_test
        );
    }

    #[test]
    #[should_panic(expected = "must be >= 1 bit")]
    fn a_zero_bit_fold_is_refused() {
        stir_schedule_from_folds(18, 23, &[4, 0, 3], 27);
    }

    #[test]
    fn explicit_folds_set_the_fri_domains() {
        let settings = StarkSettings {
            initial_blowup_factor: Some(5),
            folding_factors: Some(vec![4, 3, 3, 3, 3]),
            ..Default::default()
        };
        let fri = generate_stark_struct(&settings, 18, HashFamily::Blake3).low_degree_test.expect_fri("test").clone();
        assert_eq!(fri.log_domain_sizes, vec![23, 19, 16, 13, 10, 7]);
        assert_eq!(fri.log_degrees, vec![18, 14, 11, 8, 5, 2]);
    }

    /// Selecting STIR must not disturb the FRI output, and vice versa: the default
    /// settings produce exactly the FRI struct of before, with no `stir` block.
    #[test]
    fn low_degree_test_selection() {
        let fri = generate_stark_struct(&StarkSettings::default(), 17, HashFamily::Blake3);
        assert_eq!(fri.low_degree_test.kind(), LowDegreeTestKind::Fri);
        let steps: Vec<usize> = fri.low_degree_test.expect_fri("test").log_domain_sizes.clone();
        assert_eq!(steps, vec![18, 14, 10, 6]);
        assert_eq!(fri.low_degree_test.log_domain_sizes(), steps);
        assert_eq!(fri.low_degree_test.log_folding_factors(), vec![4, 4, 4]);
        assert_eq!(fri.low_degree_test.commitment_trees(), vec![(14, 48), (10, 48), (6, 48)]);
        // The FRI JSON now speaks STIR notation: logDomainSizes, numQueries,
        // grindingBitsQueries — but still no marker.
        let json = serde_json::to_string(&fri).unwrap();
        assert!(json.ends_with(r#""logDomainSizes":[18,14,10,6],"numQueries":0,"grindingBitsQueries":24}"#), "{json}");
        assert!(!json.contains("lowDegreeTest"), "{json}");
        let back: StarkStruct = serde_json::from_str(&json).unwrap();
        assert_eq!(back.low_degree_test, fri.low_degree_test);

        let settings = StarkSettings { low_degree_test: Some(LowDegreeTestKind::Stir), ..Default::default() };
        let stir = generate_stark_struct(&settings, 17, HashFamily::Blake3);
        let sched = stir.low_degree_test.stir().unwrap();
        // STIR stops at the family's terminal (blake3's d_M = 2^7) and folds by 16, the last fold
        // shortened to land on it: three rounds.
        assert_eq!(sched.log_degrees, vec![17, 13, 9, 7]);
        assert_eq!(stir.low_degree_test.log_domain_sizes(), sched.log_domain_sizes);
        assert_eq!(stir.low_degree_test.log_folding_factors(), vec![4, 4, 2]);
        assert_eq!(stir.low_degree_test.commitment_trees(), vec![(14, 48), (13, 48), (14, 12)]);
        let json = serde_json::to_string(&stir).unwrap();
        assert!(json.contains(r#""lowDegreeTest":"STIR""#), "{json}");
        let back: StarkStruct = serde_json::from_str(&json).unwrap();
        assert_eq!(back.low_degree_test, stir.low_degree_test);
    }
}

#[cfg(test)]
mod optimal_fri_tests {
    use super::{optimal_fri_steps, CommitmentHash};

    /// The schedule the cost model picks at the recursion's own size. Folds of 4, 4, 3, 3 -- hard
    /// where the bits are high, gently near the end -- against the uniform fold-3 schedule's
    /// 21 > 18 > 15 > 12 > 9 > 6. Pinned because it is a proof format: change it and every
    /// generated verifier changes with it.
    #[test]
    fn blake3_recursion_schedule_is_the_measured_optimum() {
        assert_eq!(optimal_fri_steps(21, 7, 4, 2, CommitmentHash::Blake3), vec![21, 17, 13, 10, 7]);
    }

    /// Terminating high is free, so the solver always ends exactly at the ceiling rather than
    /// folding past it for no path saving.
    #[test]
    fn the_walk_stops_at_the_terminal_it_is_given() {
        for ext in 12..=24 {
            for terminal in [5usize, 7] {
                let s = optimal_fri_steps(ext, terminal, 4, 2, CommitmentHash::Blake3);
                assert_eq!(s[0], ext, "the committed domain opens the schedule");
                assert_eq!(*s.last().unwrap(), terminal, "ext {ext}, terminal {terminal}");
                assert!(s.windows(2).all(|w| w[0] > w[1]), "steps must strictly decrease: {s:?}");
            }
        }
    }

    /// It has to actually beat the uniform fold it replaces, at every size the pipeline builds --
    /// otherwise the family scoping is buying nothing.
    #[test]
    fn it_never_loses_to_a_uniform_fold() {
        const FE: usize = 3;
        let cost = |steps: &[usize]| -> usize {
            steps.windows(2).map(|w| ((1usize << (w[0] - w[1])) * FE).div_ceil(8) + w[1].saturating_sub(4)).sum()
        };
        for ext in 12..=24 {
            let solved = optimal_fri_steps(ext, 7, 4, 2, CommitmentHash::Blake3);
            for fold in 2..=6usize {
                let mut uniform = vec![ext];
                let mut b = ext;
                while b > 8 {
                    b = if b > fold + 7 { b - fold } else { 7 };
                    uniform.push(b);
                }
                if *uniform.last().unwrap() != 7 {
                    continue;
                }
                assert!(
                    cost(&solved) <= cost(&uniform),
                    "ext {ext}: solved {solved:?} ({}) lost to uniform fold {fold} {uniform:?} ({})",
                    cost(&solved),
                    cost(&uniform)
                );
            }
        }
    }
}
