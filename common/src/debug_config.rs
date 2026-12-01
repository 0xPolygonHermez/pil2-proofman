//! `debug.json`: what to verify and how to report it. Every section is optional and only changes
//! what it names; see `DEBUG_JSON.md`.

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

use proofman_fields::PrimeField64;
use serde::{Deserialize, Serialize};

use crate::{GlobalInfo, ProofCtx, ProofmanError, ProofmanResult};

pub const DEFAULT_N_PRINT_CONSTRAINTS: usize = 10;
pub const DEFAULT_PRINT_VALS: usize = 10;
/// Cells per partition of each opid's bus sketch; it recovers up to ~0.8x3x this many unmatched values.
pub const DEFAULT_SKETCH_CAPACITY: usize = 4096;
/// Sampled levels of each opid's sketch: level k (1..=this) only takes the values whose level hash has
/// at least k + SKETCH_LEVEL_SKIP leading zeros, so one of them decodes when level 0 holds too many values to.
pub const SKETCH_LEVELS: usize = 12;
/// A sampled level has 1/8 of level 0's cells, so it cannot decode a sample of 1/2..1/8 of what level 0
/// could not: those rates are skipped. Must match BUS_LEVEL_SKIP in bus_sketch.cu.
pub const SKETCH_LEVEL_SKIP: usize = 3;

/// Cells per partition of a sampled level: a sample of up to ~0.8x3x this many values is enough.
pub fn sketch_sampled_capacity(capacity: usize) -> usize {
    (capacity / 8).max(32)
}

/// Cells of one opid's sketch, every level included.
pub fn sketch_cells(capacity: usize) -> usize {
    3 * (capacity + SKETCH_LEVELS * sketch_sampled_capacity(capacity))
}
pub const DEFAULT_DEBUG_LOG: &str = "tmp/debug.log";
pub const DEFAULT_DEBUG_TRACE: &str = "tmp/debug_trace.json";

/// Hash of a bus value over its canonical elements, extension components in order. The GPU bus
/// sketch (pil2-stark/src/starkpil/bus_sketch.cu) computes the same function: change both or neither.
pub fn bus_hash(elems: impl IntoIterator<Item = u64>) -> u64 {
    let step = |(h, n): (u64, u64), x: u64| ((h ^ x).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(29), n + 1);
    let (h, n) = elems.into_iter().fold((0x243f_6a88_85a3_08d3, 0u64), step);
    let mut x = h ^ n.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum InstancesMode {
    #[default]
    All,
    OnlyListed,
}

#[derive(Debug, Clone, Default)]
pub struct InstancesInfo {
    pub constraints: Vec<usize>,
}

pub type AirGroupMap = HashMap<usize, AirIdMap>;
pub type AirIdMap = HashMap<usize, InstanceMap>;
pub type InstanceMap = HashMap<usize, InstancesInfo>;

#[derive(Debug, Clone)]
pub struct BusDebug {
    pub enabled: bool,
    /// Empty means every opid.
    pub opids: Vec<u64>,
    pub max_print: usize,
    pub capacity: usize,
    /// Non-empty switches to the detail pass: only these values are tracked, with their rows.
    pub trace_hashes: Vec<u64>,
    /// A run with unmatched values reruns itself as the detail pass, so it reports their rows too.
    pub auto_detail: bool,
}

impl BusDebug {
    fn disabled() -> Self {
        Self {
            enabled: false,
            opids: Vec::new(),
            max_print: DEFAULT_PRINT_VALS,
            capacity: DEFAULT_SKETCH_CAPACITY,
            trace_hashes: Vec::new(),
            auto_detail: true,
        }
    }

    pub fn tracks(&self, opid: u64) -> bool {
        self.opids.is_empty() || self.opids.contains(&opid)
    }
}

#[derive(Debug, Clone)]
pub struct OutputConfig {
    /// The bus values go to `file_path` instead of the log; the summary stays in the log.
    pub to_file: bool,
    pub file_path: PathBuf,
    pub report_path: Option<PathBuf>,
    /// Where a run with unmatched values writes the `debug.json` of its detail pass.
    pub trace_path: PathBuf,
}

impl Default for OutputConfig {
    fn default() -> Self {
        Self {
            to_file: false,
            file_path: PathBuf::from(DEFAULT_DEBUG_LOG),
            report_path: None,
            trace_path: PathBuf::from(DEFAULT_DEBUG_TRACE),
        }
    }
}

#[derive(Debug, Clone)]
pub struct DebugInfo {
    pub instances_mode: InstancesMode,
    /// Only with `OnlyListed`: tables are kept by default, since skipping one breaks every bus that uses it.
    pub skip_tables: bool,
    pub debug_instances: AirGroupMap,
    /// AIR constraints; `false` leaves only the global constraints and the bus.
    pub constraints: bool,
    pub n_print_constraints: usize,
    pub global_constraints: bool,
    /// Empty means every global constraint.
    pub global_constraint_ids: Vec<usize>,
    pub bus: BusDebug,
    pub output: OutputConfig,
}

impl Default for DebugInfo {
    fn default() -> Self {
        Self {
            instances_mode: InstancesMode::All,
            skip_tables: false,
            debug_instances: HashMap::new(),
            constraints: true,
            n_print_constraints: DEFAULT_N_PRINT_CONSTRAINTS,
            global_constraints: true,
            global_constraint_ids: Vec::new(),
            bus: BusDebug::disabled(),
            output: OutputConfig::default(),
        }
    }
}

impl DebugInfo {
    /// `-d` without a file: everything, bus included.
    pub fn new_debug() -> Self {
        let mut info = Self::default();
        info.bus.enabled = true;
        info
    }

    /// The detail pass of a sketch run: only the bus, tracing `hashes` on `opids`.
    pub fn detail_pass(&self, opids: Vec<u64>, hashes: Vec<u64>) -> Self {
        let mut info = self.clone();
        info.constraints = false;
        info.global_constraints = false;
        info.bus.opids = opids;
        info.bus.trace_hashes = hashes;
        info
    }
}

/// Whether instance `global_idx` is left out, and its per-instance settings when listed.
pub fn skip_prover_instance<F: PrimeField64>(
    pctx: &ProofCtx<F>,
    global_idx: usize,
) -> ProofmanResult<(bool, Option<InstancesInfo>)> {
    let debug_info = pctx.debug_info.read().unwrap();
    if debug_info.instances_mode == InstancesMode::All && debug_info.debug_instances.is_empty() {
        return Ok((false, None));
    }
    let listed = |airgroup_id, air_id, air_instance_id| {
        debug_info
            .debug_instances
            .get(&airgroup_id)
            .and_then(|airs| airs.get(&air_id))
            .and_then(|instances| instances.get(&air_instance_id))
            .cloned()
    };

    let (airgroup_id, air_id) = pctx.dctx_get_instance_info(global_idx)?;
    let air_instance_id = pctx.dctx_find_air_instance_id(global_idx)?;

    if debug_info.instances_mode == InstancesMode::All {
        return Ok((false, listed(airgroup_id, air_id, air_instance_id)));
    }
    if pctx.dctx_is_table(global_idx) && !debug_info.skip_tables {
        return Ok((false, None));
    }

    // An airgroup or air listed without children selects all of them.
    let Some(airs) = debug_info.debug_instances.get(&airgroup_id) else { return Ok((true, None)) };
    if airs.is_empty() {
        return Ok((false, None));
    }
    let Some(instances) = airs.get(&air_id) else { return Ok((true, None)) };
    if instances.is_empty() {
        return Ok((false, None));
    }
    match instances.get(&air_instance_id) {
        Some(info) => Ok((false, Some(info.clone()))),
        None => Ok((true, None)),
    }
}

/// One opid's bus sketch as the GPU accumulated it, for the std to fold into its own: per cell
/// `width` field elements, (count, hash, len, tuple...), the std's cell without ext_mask.
#[derive(Debug, Clone)]
pub struct GpuBusSketch {
    pub opid: u64,
    pub is_prod: bool,
    pub width: usize,
    pub cells: Vec<u64>,
}

/// One occurrence of a traced value found on the GPU by the detail pass, as the CPU path would
/// have recorded it.
#[derive(Debug, Clone)]
pub struct GpuBusTraceRecord {
    pub opid: u64,
    pub is_prod: bool,
    pub hint_id: usize,
    pub airgroup_id: usize,
    pub air_id: usize,
    pub air_instance_id: usize,
    pub row: usize,
    /// As in the hint; a free term's side is in the sign of `sel`.
    pub type_piop: u64,
    pub sel: u64,
    pub vals: Vec<u64>,
}

// ---------------------------------------------------------------------------------------------
// Report
// ---------------------------------------------------------------------------------------------

/// What the bus debug found, for callers that render it themselves. See `DEBUG_JSON.md`.
#[derive(Debug, Clone, Default, Serialize)]
pub struct DebugReport {
    pub buses: Vec<BusReport>,
}

impl DebugReport {
    pub fn bus_ok(&self) -> bool {
        self.buses.is_empty()
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct BusReport {
    pub opid: u64,
    /// Product bus (`gprod`) or sum bus (`gsum`): the two may reuse an opid.
    pub is_prod: bool,
    /// False when there were more unmatched values than the sketch could recover.
    pub complete: bool,
    /// When not complete: unmatched values estimated from a sampled sketch level.
    pub estimated_total: Option<u64>,
    pub values: Vec<BusValueReport>,
}

/// Field elements and hashes are strings: JSON numbers lose precision past 2^53.
#[derive(Debug, Clone, Serialize)]
pub struct BusValueReport {
    /// Base-field components in decimal, extension elements flattened in order.
    pub vals: Vec<String>,
    /// `0x`-prefixed, as `bus.trace_hashes` takes it.
    pub hash: String,
    /// Proves minus assumes.
    pub net: i64,
    /// Detail pass only.
    pub num_assumes: Option<u64>,
    pub num_proves: Option<u64>,
    pub origins: Vec<BusValueOrigin>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BusValueOrigin {
    pub airgroup_id: usize,
    pub airgroup_name: String,
    /// None for a global (airgroup-level) bus term.
    pub air_id: Option<usize>,
    pub air_name: Option<String>,
    pub instance_id: Option<usize>,
    pub hint_id: usize,
    pub piop_name: String,
    pub expression_names: Vec<String>,
    pub is_prod: bool,
    pub rows: Vec<usize>,
}

// ---------------------------------------------------------------------------------------------
// Parsing
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct DebugJson {
    #[serde(default)]
    instances: Option<InstancesJson>,
    #[serde(default)]
    constraints: Option<ConstraintsJson>,
    #[serde(default)]
    global_constraints: Option<GlobalConstraintsJson>,
    #[serde(default)]
    bus: Option<BusJson>,
    #[serde(default)]
    output: Option<OutputJson>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct InstancesJson {
    #[serde(default)]
    mode: InstancesMode,
    #[serde(default)]
    skip_tables: bool,
    #[serde(default)]
    list: Vec<AirGroupJson>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AirGroupJson {
    airgroup_id: Option<usize>,
    airgroup: Option<String>,
    #[serde(default)]
    airs: Vec<AirJson>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct AirJson {
    air_id: Option<usize>,
    air: Option<String>,
    #[serde(default)]
    instances: Vec<InstanceJson>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct InstanceJson {
    #[serde(default)]
    instance_id: usize,
    #[serde(default)]
    constraints: Vec<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ConstraintsJson {
    enabled: Option<bool>,
    max_print: Option<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GlobalConstraintsJson {
    enabled: Option<bool>,
    #[serde(default)]
    ids: Vec<usize>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct BusJson {
    enabled: Option<bool>,
    #[serde(default)]
    opids: Vec<u64>,
    max_print: Option<usize>,
    capacity: Option<usize>,
    #[serde(default)]
    trace_hashes: Vec<String>,
    #[serde(default)]
    trace_values: Vec<Vec<String>>,
    auto_detail: Option<bool>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct OutputJson {
    #[serde(default)]
    to_file: bool,
    file_path: Option<PathBuf>,
    report_path: Option<PathBuf>,
    trace_path: Option<PathBuf>,
}

/// The hash of a bus value written as strings: an element is a number, or `[a, b, c]` for an
/// extension element. Trailing zero elements are dropped, as the bus does (keeping at least one).
fn trace_value_hash(tuple: &[String]) -> ProofmanResult<u64> {
    let mut elems: Vec<Vec<u64>> = tuple
        .iter()
        .map(|e| {
            let e = e.trim();
            let parts: Vec<&str> = match e.strip_prefix('[').and_then(|e| e.strip_suffix(']')) {
                Some(inner) => inner.split(',').collect(),
                None => vec![e],
            };
            if parts.len() != 1 && parts.len() != 3 {
                return Err(ProofmanError::InvalidConfiguration(format!(
                    "debug.json: bus.trace_values element {e:?} is neither a number nor [a, b, c]"
                )));
            }
            parts.iter().map(|x| parse_u64(x).map(|v| v % proofman_fields::Goldilocks::ORDER_U64)).collect()
        })
        .collect::<ProofmanResult<_>>()?;
    while elems.len() > 1 && elems.last().unwrap().iter().all(|&x| x == 0) {
        elems.pop();
    }
    if elems.is_empty() {
        return Err(ProofmanError::InvalidConfiguration("debug.json: empty bus.trace_values tuple".into()));
    }
    Ok(bus_hash(elems.into_iter().flatten()))
}

fn parse_u64(s: &str) -> ProofmanResult<u64> {
    let t = s.trim();
    let parsed = match t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        Some(hex) => u64::from_str_radix(hex, 16),
        None => t.parse::<u64>(),
    };
    parsed.map_err(|_| ProofmanError::InvalidConfiguration(format!("debug.json: {s:?} is not a u64")))
}

fn resolve_id(id: Option<usize>, name: Option<String>, what: &str, names: &[String]) -> ProofmanResult<usize> {
    match (id, name) {
        (Some(id), None) => Ok(id),
        (None, Some(name)) => names.iter().position(|n| *n == name).ok_or_else(|| {
            ProofmanError::InvalidConfiguration(format!("debug.json: {what} {name:?} not found in the proving key"))
        }),
        _ => {
            Err(ProofmanError::InvalidConfiguration(format!("debug.json: give exactly one of `{what}` or `{what}_id`")))
        }
    }
}

/// `air_names[airgroup]` lists that airgroup's airs; names resolve `airgroup`/`air` entries.
fn build_debug_info(
    json: DebugJson,
    airgroup_names: &[String],
    air_names: &[Vec<String>],
) -> ProofmanResult<DebugInfo> {
    let mut info = DebugInfo::default();

    if let Some(instances) = json.instances {
        info.instances_mode = instances.mode;
        info.skip_tables = instances.skip_tables;
        for airgroup in instances.list {
            let airgroup_id = resolve_id(airgroup.airgroup_id, airgroup.airgroup, "airgroup", airgroup_names)?;
            let names = air_names
                .get(airgroup_id)
                .ok_or_else(|| ProofmanError::InvalidConfiguration(format!("debug.json: no airgroup {airgroup_id}")))?;
            let airs = info.debug_instances.entry(airgroup_id).or_default();
            for air in airgroup.airs {
                let air_id = resolve_id(air.air_id, air.air, "air", names)?;
                let entry = airs.entry(air_id).or_default();
                for inst in air.instances {
                    entry.insert(inst.instance_id, InstancesInfo { constraints: inst.constraints });
                }
            }
        }
    }

    if let Some(c) = json.constraints {
        info.constraints = c.enabled.unwrap_or(true);
        info.n_print_constraints = c.max_print.unwrap_or(DEFAULT_N_PRINT_CONSTRAINTS);
    }

    // With only some instances verified the global constraints cannot hold, unless asked for.
    let (global_enabled, global_ids) = match json.global_constraints {
        Some(g) => (g.enabled, g.ids),
        None => (None, Vec::new()),
    };
    info.global_constraints = global_enabled.unwrap_or(info.instances_mode == InstancesMode::All);
    info.global_constraint_ids = global_ids;

    // A debug.json is a `-d` run, so the bus is checked unless the file turns it off.
    let b = json.bus.unwrap_or_default();
    let capacity = b.capacity.unwrap_or(DEFAULT_SKETCH_CAPACITY);
    if capacity == 0 {
        return Err(ProofmanError::InvalidConfiguration("debug.json: bus.capacity must be > 0".into()));
    }
    let mut trace_hashes = b.trace_hashes.iter().map(|h| parse_u64(h)).collect::<ProofmanResult<Vec<_>>>()?;
    for tuple in &b.trace_values {
        trace_hashes.push(trace_value_hash(tuple)?);
    }
    info.bus = BusDebug {
        enabled: b.enabled.unwrap_or(true),
        opids: b.opids,
        max_print: b.max_print.unwrap_or(DEFAULT_PRINT_VALS),
        capacity,
        trace_hashes,
        auto_detail: b.auto_detail.unwrap_or(true),
    };

    if let Some(o) = json.output {
        info.output = OutputConfig {
            to_file: o.to_file,
            file_path: o.file_path.unwrap_or_else(|| PathBuf::from(DEFAULT_DEBUG_LOG)),
            report_path: o.report_path,
            trace_path: o.trace_path.unwrap_or_else(|| PathBuf::from(DEFAULT_DEBUG_TRACE)),
        };
    }

    Ok(info)
}

pub fn json_to_debug_instances_map(proving_key_path: PathBuf, json_path: String) -> ProofmanResult<DebugInfo> {
    if !proving_key_path.exists() {
        return Err(ProofmanError::InvalidConfiguration(format!(
            "Proving key folder not found at path: {proving_key_path:?}"
        )));
    }
    let global_info = GlobalInfo::new(&proving_key_path)?;
    let json: DebugJson = serde_json::from_str(&fs::read_to_string(&json_path)?)
        .map_err(|e| ProofmanError::InvalidConfiguration(format!("{json_path}: {e} (format: DEBUG_JSON.md)")))?;
    let air_names: Vec<Vec<String>> =
        global_info.airs.iter().map(|airs| airs.iter().map(|a| a.name.clone()).collect()).collect();
    build_debug_info(json, &global_info.air_groups, &air_names)
}

/// The `debug.json` of a detail pass over `opids`, restricted to the values in `hashes`, with the
/// rest of `debug`'s configuration so it checks the same scope.
pub fn trace_config_json(opids: &[u64], hashes: &[&str], debug: &DebugInfo) -> serde_json::Value {
    let mut groups: Vec<_> = debug.debug_instances.iter().collect();
    groups.sort_by_key(|(id, _)| **id);
    let list: Vec<_> = groups
        .into_iter()
        .map(|(airgroup_id, airs)| {
            let mut airs: Vec<_> = airs.iter().collect();
            airs.sort_by_key(|(id, _)| **id);
            let airs: Vec<_> = airs
                .into_iter()
                .map(|(air_id, instances)| {
                    let mut instances: Vec<_> = instances.iter().collect();
                    instances.sort_by_key(|(id, _)| **id);
                    let instances: Vec<_> = instances
                        .into_iter()
                        .map(|(id, info)| serde_json::json!({ "instance_id": id, "constraints": info.constraints }))
                        .collect();
                    serde_json::json!({ "air_id": air_id, "instances": instances })
                })
                .collect();
            serde_json::json!({ "airgroup_id": airgroup_id, "airs": airs })
        })
        .collect();
    let output = &debug.output;
    serde_json::json!({
        "instances": { "mode": debug.instances_mode, "skip_tables": debug.skip_tables, "list": list },
        // Only the bus, as the automatic detail pass: the first run already checked the constraints.
        "constraints": { "enabled": false, "max_print": debug.n_print_constraints },
        "global_constraints": { "enabled": false, "ids": debug.global_constraint_ids },
        "bus": { "opids": opids, "trace_hashes": hashes, "max_print": debug.bus.max_print, "capacity": debug.bus.capacity },
        "output": {
            "to_file": output.to_file,
            "file_path": output.file_path,
            "report_path": output.report_path,
            "trace_path": output.trace_path,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(json: &str) -> ProofmanResult<DebugInfo> {
        let json: DebugJson =
            serde_json::from_str(json).map_err(|e| ProofmanError::InvalidConfiguration(e.to_string()))?;
        build_debug_info(json, &["G".to_string()], &[vec!["A".to_string(), "B".to_string()]])
    }

    #[test]
    fn empty_file_is_a_full_debug_run() {
        let d = parse("{}").unwrap();
        assert!(d.global_constraints && d.bus.enabled);
        assert!(!parse(r#"{"bus": {"enabled": false}}"#).unwrap().bus.enabled);
        // A file that only narrows the instances keeps the bus check.
        assert!(parse(r#"{"instances": {"mode": "only_listed"}}"#).unwrap().bus.enabled);
    }

    #[test]
    fn bus_section_reads_its_fields() {
        let d = parse(r#"{"bus": {"opids": [3], "trace_hashes": ["0x11", "16", "0x10"]}}"#).unwrap();
        assert!(d.bus.enabled && d.global_constraints);
        assert_eq!(d.bus.opids, vec![3]);
        assert_eq!(d.bus.trace_hashes, vec![17, 16, 16]);
        assert_eq!(d.bus.capacity, DEFAULT_SKETCH_CAPACITY);
    }

    #[test]
    fn trace_values_hash_like_the_bus() {
        let d = parse(r#"{"bus": {"trace_values": [["5", "0x9", "0"], ["[1, 2, 3]"]]}}"#).unwrap();
        assert_eq!(
            d.bus.trace_hashes,
            vec![bus_hash([5, 9]), bus_hash([1, 2, 3])],
            "trailing zeros dropped, extension flattened"
        );
        assert!(parse(r#"{"bus": {"trace_values": [["[1, 2]"]]}}"#).is_err());
        assert!(parse(r#"{"bus": {"trace_values": [["x"]]}}"#).is_err());
    }

    #[test]
    fn only_listed_drops_globals_unless_asked() {
        let d = parse(r#"{"instances": {"mode": "only_listed"}}"#).unwrap();
        assert!(!d.global_constraints);
        let d = parse(r#"{"instances": {"mode": "only_listed"}, "global_constraints": {"enabled": true}}"#).unwrap();
        assert!(d.global_constraints);
    }

    #[test]
    fn instances_resolve_names() {
        let d = parse(
            r#"{"instances": {"mode": "only_listed", "list": [{"airgroup": "G", "airs": [{"air": "B", "instances": [{"instance_id": 2, "constraints": [1]}]}]}]}}"#,
        )
        .unwrap();
        assert_eq!(d.debug_instances[&0][&1][&2].constraints, vec![1]);
        assert!(parse(r#"{"instances": {"list": [{"airgroup": "X"}]}}"#).is_err());
        assert!(parse(r#"{"instances": {"list": [{"airgroup": "G", "airgroup_id": 0}]}}"#).is_err());
    }

    #[test]
    fn trace_config_keeps_the_scope() {
        let d = parse(
            r#"{"instances": {"mode": "only_listed", "list": [{"airgroup": "G", "airs": [{"air": "B", "instances": [{"instance_id": 2, "constraints": [1]}]}]}]},
                "global_constraints": {"enabled": true, "ids": [0]}, "constraints": {"max_print": 3}, "bus": {"capacity": 64}}"#,
        )
        .unwrap();
        let t = parse(&trace_config_json(&[7], &["0x10"], &d).to_string()).unwrap();
        assert_eq!(t.instances_mode, InstancesMode::OnlyListed);
        assert_eq!(t.debug_instances[&0][&1][&2].constraints, vec![1]);
        // Only the bus: the sketch run already checked the constraints.
        assert!(!t.constraints && !t.global_constraints);
        assert_eq!(t.global_constraint_ids, vec![0]);
        assert_eq!(t.n_print_constraints, 3);
        assert_eq!((t.bus.opids.clone(), t.bus.trace_hashes.clone(), t.bus.capacity), (vec![7], vec![16], 64));
    }

    #[test]
    fn constraints_and_auto_detail_switches() {
        let d = parse("{}").unwrap();
        assert!(d.constraints && d.bus.auto_detail);
        let d = parse(r#"{"constraints": {"enabled": false}, "bus": {"auto_detail": false}}"#).unwrap();
        assert!(!d.constraints && !d.bus.auto_detail);
        let t = d.detail_pass(vec![5], vec![9]);
        assert!(!t.constraints && !t.global_constraints);
        assert_eq!((t.bus.opids, t.bus.trace_hashes), (vec![5], vec![9]));
    }

    #[test]
    fn fibonacci_example_parses() {
        let json: DebugJson =
            serde_json::from_str(include_str!("../../examples/fibonacci-square/src/debug.json")).unwrap();
        let names = [vec!["FibonacciSquare".to_string(), "Module".to_string()]];
        let d = build_debug_info(json, &["FiboCPU".to_string()], &names).unwrap();
        assert_eq!(d.debug_instances[&0][&0][&0].constraints, vec![0, 2, 4]);
        assert!(d.debug_instances[&0][&1].is_empty());
        assert_eq!(d.n_print_constraints, 50);
    }

    #[test]
    fn unknown_fields_are_rejected() {
        assert!(parse(r#"{"std_mode": {}}"#).is_err());
        assert!(parse(r#"{"bus": {"fast_mode": true}}"#).is_err());
    }
}
