//! `global.verifier.rs`: the native verifier of a set of basic proofs. It embeds the parts of the globalInfo the
//! global key reads, each air's contribution inputs, and each air's `<AIR>.verifier.rs` (multilinear or univariate)
//! as a module; `verify_basic_airs` does the rest.

use std::fs;
use std::path::Path;

use anyhow::{anyhow, Context, Result};
use proofman_common::{GlobalInfo, ProofType, StarkInfo};
use proofman_fields::{Goldilocks, PrimeField64};
use proofman_verifier::global::{GlobalAir, GlobalVerifierKey};

/// The globalInfo keys `GlobalVerifierKey::from_global_info` reads.
const GLOBAL_KEYS: [&str; 9] = [
    "hash",
    "curve",
    "latticeSize",
    "nPublics",
    "numChallenges",
    "proofValuesMap",
    "aggTypes",
    "airs",
    "globalConstraintDag",
];

/// Write `<proving_key>/global.verifier.rs` when every air has a native verifier; whether it did.
pub fn write_global_verifier(proving_key: &Path) -> Result<bool> {
    let gi_path = proving_key.join("pilout.globalInfo.json");
    let gi: serde_json::Value = serde_json::from_str(&fs::read_to_string(&gi_path)?)?;
    let embedded: serde_json::Map<_, _> =
        GLOBAL_KEYS.iter().filter_map(|&k| Some((k.to_string(), gi.get(k)?.clone()))).collect();
    let paths = GlobalInfo::new(proving_key)?;

    let (mut airs, mut modules, mut ml) = (Vec::new(), Vec::new(), Vec::new());
    for (ag, group) in paths.airs.iter().enumerate() {
        let (mut out, mut row) = (Vec::with_capacity(group.len()), Vec::with_capacity(group.len()));
        for (air, info) in group.iter().enumerate() {
            let base = paths.get_air_setup_path(ag, air, &ProofType::Basic).display().to_string();
            let read = |ext: &str| fs::read_to_string(format!("{base}.{ext}")).with_context(|| format!("{base}.{ext}"));
            // a skipped air (no rows) or one without a native verifier leaves the global verifier incomplete
            if ["starkinfo.json", "verkey.json", "verifier.rs"]
                .iter()
                .any(|e| !Path::new(&format!("{base}.{e}")).exists())
            {
                return Ok(false);
            }
            let si = StarkInfo::try_from_value(&serde_json::from_str(&read("starkinfo.json")?)?)?;
            let vk: Vec<u64> = serde_json::from_str(&read("verkey.json")?)?;
            let vk: [u64; 4] = vk.try_into().map_err(|_| anyhow!("{base}.verkey.json: not 4 words"))?;
            out.push(GlobalAir {
                const_root: vk.map(Goldilocks::new),
                circuit_type: si.circuit_type.ok_or_else(|| anyhow!("{base}: no circuitType"))?,
                n_airgroup_values: si.airgroupvalues_map.as_ref().map_or(0, Vec::len),
                airvalue_stages: si.airvalues_map.iter().flatten().map(|v| v.stage as u32).collect(),
            });
            modules.push((ag, air, info.name.clone(), read("verifier.rs")?));
            let m = format!("air_{ag}_{air}");
            row.push(match si.multilinear {
                true => format!("BasicAir::Ml({m}::air()?)"),
                false => {
                    format!("BasicAir::Uni({m}::air().ok_or_else(|| GlobalError::Malformed(\"{m}: its DAG\".into()))?)")
                }
            });
        }
        airs.push(out);
        ml.push(format!("            vec![{}],", row.join(", ")));
    }
    let embedded = serde_json::to_string(&embedded)?;
    // the key the verifier will build: refuse here one it cannot
    GlobalVerifierKey::from_embedded(&embedded, airs.clone()).map_err(|e| anyhow!("the global key: {e}"))?;

    let mut lines = vec![
        "use alloc::vec;".to_string(),
        "use alloc::vec::Vec;".into(),
        "use proofman_fields::Goldilocks;".into(),
        "use crate::global::{verify_basic_airs, BasicAir, BasicInstance, GlobalAir, GlobalError, GlobalVerifierKey};"
            .into(),
        "use crate::multilinear::Ext;".into(),
        String::new(),
    ];
    for (ag, air, name, rs) in &modules {
        lines.push(format!("/// {name} [{ag}:{air}]"));
        lines.push(format!("pub mod air_{ag}_{air} {{"));
        lines.extend(rs.lines().map(|l| if l.is_empty() { String::new() } else { format!("    {l}") }));
        lines.push("}\n".into());
    }
    lines.push(format!("const GLOBAL_INFO: &str = {embedded:?};\n"));
    lines.extend(["#[rustfmt::skip]".to_string(), "fn airs() -> Vec<Vec<GlobalAir>> {".into(), "    vec![".into()]);
    for group in &airs {
        lines.push("        vec![".into());
        for a in group {
            let root = a.const_root.map(|g| g.as_canonical_u64());
            lines.push(format!(
                "            GlobalAir {{ const_root: {root:?}.map(Goldilocks::new), circuit_type: {}, \
                 n_airgroup_values: {}, airvalue_stages: vec!{:?} }},",
                a.circuit_type, a.n_airgroup_values, a.airvalue_stages
            ));
        }
        lines.push("        ],".into());
    }
    lines.extend(["    ]".to_string(), "}\n".into()]);

    lines.extend([
        "/// The verifier of a set of basic proofs, every key built once: build one, verify many sets.".to_string(),
        "pub struct Verifier {".into(),
        "    global: GlobalVerifierKey,".into(),
        "    airs: Vec<Vec<BasicAir>>,".into(),
        "}\n".into(),
        "impl Verifier {".into(),
        "    pub fn new() -> Result<Self, GlobalError> {".into(),
        "        let global = GlobalVerifierKey::from_embedded(GLOBAL_INFO, airs())?;".into(),
        "        let airs = vec![".into(),
    ]);
    lines.extend(ml);
    lines.extend([
        "        ];".to_string(),
        "        Ok(Verifier { global, airs })".into(),
        "    }\n".into(),
        "    pub fn key(&self) -> &GlobalVerifierKey {".into(),
        "        &self.global".into(),
        "    }\n".into(),
        "    /// The set's instances under its publics and proof values; its global challenge on success.".into(),
        "    pub fn verify(".into(),
        "        &self,".into(),
        "        publics: &[Goldilocks],".into(),
        "        proof_values: &[Ext],".into(),
        "        instances: &[BasicInstance],".into(),
        "    ) -> Result<[Goldilocks; 3], GlobalError> {".into(),
        "        verify_basic_airs(&self.global, &self.airs, publics, proof_values, instances)".into(),
        "    }".into(),
        "}".into(),
    ]);
    fs::write(proving_key.join("global.verifier.rs"), lines.join("\n") + "\n")?;
    Ok(true)
}
