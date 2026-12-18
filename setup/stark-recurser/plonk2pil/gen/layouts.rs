//! Every AIR plonk2pil builds, as data: one function per kind, the hash family a parameter.
//!
//! The row-kind masks MIRROR the plonk selectors of the PIL templates named here; `PlonkBand`
//! refuses any placement outside them.

use anyhow::{bail, ensure, Result};
use proofman_common::exec_format::{
    BLAKE3_WRAP_BLOCK_ROWS, BLAKE3_WRAP_RANGE_CHECK_CELLS, BLAKE3_WRAP_RANGE_CHECK_SLOTS, RANGE_CHECK_CHUNK_BITS,
};
use proofman_common::hash_family::{lookup_gate, GateRole, HashFamily};
use proofman_fields::PrimeField;

use super::blocks::{stage1_cols, BAND_COLS, C_COLS, CMUL_PER_ROW, EVPOL4_SIGNALS, PLONK_GATES_PER_ROW};
use super::spec::{rows_of, AirLayout, Blocks, ConstFill, Gates, Init, Param, PlonkPolicy, Run, Section, SetupKind};
use crate::plonk2pil::r1cs::types::{CustomGate, GateBandKind, R1csFile};

/// The widest `Num2Bytes` a wrap places: 5 chunks of 16 bits.
pub const MAX_RANGE_CHECK_BITS: usize = (BLAKE3_WRAP_RANGE_CHECK_CELLS - 1) * RANGE_CHECK_CHUNK_BITS as usize;

const _: () = assert!(BLAKE3_WRAP_RANGE_CHECK_SLOTS * BLAKE3_WRAP_RANGE_CHECK_CELLS <= BAND_COLS);

/// What the pilfflonk setup of a wrap takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WrapKnobs {
    /// The PIL's `set_max_constraint_degree` by default, and the bound of pilfflonk's degree search.
    pub max_constraint_degree: usize,
    /// pilfflonk's `--extra-muls`.
    pub extra_muls: u64,
}

/// The knobs of the wrap of `hash`: blake3's degree 4, below the 5 of the canonical split under the
/// node selector, so the quotient is of degree 3 with 2 im pols.
pub fn wrap_knobs(hash: HashFamily) -> Result<WrapKnobs> {
    match hash {
        HashFamily::Blake3 => Ok(WrapKnobs { max_constraint_degree: 4, extra_muls: BLAKE3_WRAP_EXTRA_MULS }),
    }
}

/// The blake3 wrap's `--extra-muls`: the fewest with the proof time of more (fflonk's grouping
/// follows r − 1's factors, so it is per curve). BLS12-381, fibonacci wrap, 2^24 ptau:
/// 5 → 298,840 gas, 4 → 291,369 (same 782 ms, same SRS), 3 → 282,541 (+15% time, +78% SRS).
/// BN254 takes 5: at 4 its fixed columns make one commitment 64 powers past the official 2^24 ptau.
const BLAKE3_WRAP_EXTRA_MULS: u64 = if str_eq(proofman_pilfflonk::curve::ID, "bn254") { 5 } else { 4 };

const fn str_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < a.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

fn run(signal: usize, len: usize, col: usize, row: usize) -> Run {
    Run { signal, len, col, row }
}

/// The GL layouts: blake3's aggregator at `lanes` (its compressor is the aggregator at a geometry of
/// its own).
pub fn stark(kind: SetupKind, family: HashFamily, lanes: usize) -> AirLayout {
    match family {
        HashFamily::Blake3 => blake3_aggregator(kind, lanes),
    }
}

/// blake3's aggregator (`blake3/aggregator.pil`) at `lanes`: the 56-row blocks, then each band
/// circuit in whole runs of block interiors, plonk last, one coefficient set a row.
fn blake3_aggregator(kind: SetupKind, lanes: usize) -> AirLayout {
    use GateRole as R;
    AirLayout {
        kind,
        family: HashFamily::Blake3,
        committed: stage1_cols(lanes),
        conn_cols: BAND_COLS,
        c_cols: C_COLS,
        pil_file: "blake3/aggregator",
        pil_template: "Aggregator",
        pil_params: vec![
            ("nPublicsStart", Param::PublicsStart),
            ("nPlonkRows", Param::PlonkRows),
            ("nCMulRows", Param::Rows(R::CMul)),
            ("nEvPol4", Param::Uses(R::EvPol4)),
            ("nFFT4", Param::Uses(R::Fft4)),
            ("nTreeSelector4", Param::Uses(R::TreeSelector)),
            ("nSelValRows", Param::Uses(R::SelectValArity2)),
            ("nNodeBlocks", Param::NodeBlocks),
            ("nChunkBlocks", Param::ChunkBlocks),
            ("nParentBlocks", Param::ParentBlocks),
            ("LANES", Param::Lanes),
        ],
        max_degree: 5,
        degree_fixed: false,
        default_name: "Blake3Agg",
        stamped: true,
        blocks: Blocks::Blake3 { lanes },
        sections: vec![
            Section {
                per_row: CMUL_PER_ROW,
                stride: 9,
                ..Section::plain(Gates::Role(R::CMul), 9, 1, vec![run(0, 9, 0, 0)])
            },
            // The outputs on the next row, which the PIL reads through primes.
            Section::plain(Gates::Role(R::EvPol4), EVPOL4_SIGNALS, 2, rows_of(EVPOL4_SIGNALS, BAND_COLS)),
            Section {
                fill: ConstFill::Fft4,
                ..Section::plain(Gates::Role(R::Fft4), 24, 2, vec![run(0, 12, 0, 0), run(12, 12, 0, 1)])
            },
            Section::plain(Gates::Role(R::TreeSelector), 17, 1, vec![run(0, 17, 0, 0)]),
            Section::plain(Gates::Role(R::SelectValArity2), 13, 1, vec![run(0, 13, 0, 0)]),
        ],
        row_kinds: vec![],
        plonk: PlonkPolicy::GroupByKey { gates_per_row: PLONK_GATES_PER_ROW, sorted: true, selector: None },
        fixed: vec![("C", C_COLS, Init::Zero), ("S", BAND_COLS, Init::Zero), ("FLAGS", 1, Init::Zero)],
        publics_row_fixed: false,
        min_bits: 0,
        // LANES low, band width high: the expander reads where every lane column starts from them.
        band_aux: (lanes as u64) | ((BAND_COLS as u64) << 32),
    }
}

/// The BN128 wrap of `hash` for `r1cs`, or why it cannot place one of its gates.
pub fn wrap<F: PrimeField>(hash: HashFamily, r1cs: &R1csFile<F>) -> Result<AirLayout> {
    let knobs = wrap_knobs(hash)?;
    let chunks = admit_wrap(hash, r1cs)?;
    Ok(match hash {
        HashFamily::Blake3 => blake3_wrap(&chunks, knobs),
    })
}

/// The blake3 BN128 wrap (`blake3_wrap/wrap.pil`): a 64-row block per BLAKE3 compression, then on
/// the rows the blocks leave free, the range checks (three `Num2Bytes` of `chunks` chunks a row) and
/// the plonk rows (six constraints of one coefficient set). Every selector is a fixed column here.
fn blake3_wrap(chunks: &[usize], knobs: WrapKnobs) -> AirLayout {
    let sections = chunks
        .iter()
        .map(|&n| Section {
            per_row: BLAKE3_WRAP_RANGE_CHECK_SLOTS,
            stride: BLAKE3_WRAP_RANGE_CHECK_CELLS,
            pad: true,
            band: Some(GateBandKind::Blake3WrapRangeCheck),
            fill: ConstFill::RangeCheck { weights: "C" },
            ..Section::plain(Gates::RangeChunks(n), 1 + n, 1, vec![run(0, 1 + n, 0, 0)])
        })
        .collect();
    let one = |name| (name, 1, Init::Zero);
    let mut fixed = vec![("S", BAND_COLS, Init::Zero), ("C", C_COLS, Init::Zero), one("PLONK"), one("RANGE_CHECK")];
    fixed.extend([("G", 8, Init::Zero), one("HOLD"), one("INIT_NODE"), one("INIT_CHUNK"), one("INIT_PARENT")]);
    fixed.extend([one("IN_NODE"), one("IN_CHUNK"), one("IN_PARENT"), one("BLOCKLEN_ROW"), one("FLAGS")]);
    fixed.extend([one("MSG_KEY_X"), one("MSG_KEY_Y"), one("MSG_MUL"), ("FF", 8, Init::Zero), one("FF_NODE")]);
    fixed.extend([one("FF_CV"), ("FF_IV", 2, Init::Zero)]);
    AirLayout {
        kind: SetupKind::Wrap,
        family: HashFamily::Blake3,
        committed: BAND_COLS,
        conn_cols: BAND_COLS,
        c_cols: C_COLS,
        pil_file: "blake3_wrap/wrap",
        pil_template: "Wrap",
        pil_params: vec![],
        max_degree: knobs.max_constraint_degree,
        degree_fixed: false,
        default_name: "Wrap",
        stamped: false,
        blocks: Blocks::Blake3Wrap,
        sections,
        row_kinds: vec![],
        plonk: PlonkPolicy::GroupByKey { gates_per_row: PLONK_GATES_PER_ROW, sorted: true, selector: Some("PLONK") },
        fixed,
        publics_row_fixed: true,
        // blake3Tables' XOR table is 2^17 rows.
        min_bits: 17,
        band_aux: BLAKE3_WRAP_BLOCK_ROWS as u64,
    }
}

/// The gate's one parameter, if it has one that fits a `usize`.
fn parameter<F: PrimeField>(gate: &CustomGate<F>) -> Option<usize> {
    match gate.parameters.as_slice() {
        [p] => usize::try_from(&p.as_canonical_biguint()).ok(),
        _ => None,
    }
}

/// Checks every gate and use of `r1cs` is one `hash`'s wrap places; returns the `Num2Bytes` chunk
/// counts used, ascending.
fn admit_wrap<F: PrimeField>(hash: HashFamily, r1cs: &R1csFile<F>) -> Result<Vec<usize>> {
    // Per gate: the signals of a use and, for Num2Bytes, its chunks.
    let mut gates: Vec<(usize, Option<usize>, String)> = Vec::new();
    for (id, gate) in r1cs.custom_gates.iter().enumerate() {
        let p = parameter(gate);
        let label = match &gate.parameters[..] {
            [] => gate.template_name.clone(),
            ps => {
                format!("{}({})", gate.template_name, ps.iter().map(|p| p.to_string()).collect::<Vec<_>>().join(", "))
            }
        };
        let role = lookup_gate(&gate.template_name).map(|(role, _)| role);
        gates.push(match (role, p) {
            (Some(GateRole::Blake3Node | GateRole::Blake3Compress), _) => (0, None, label),
            (Some(GateRole::RangeCheck), Some(bits)) if (1..=MAX_RANGE_CHECK_BITS).contains(&bits) => {
                let chunks = bits.div_ceil(RANGE_CHECK_CHUNK_BITS as usize);
                (1 + chunks, Some(chunks), label)
            }
            _ => bail!(
                "plonk2pil: the {hash} wrap places {} and Num2Bytes(nBits), 0 < nBits <= {MAX_RANGE_CHECK_BITS}, \
                 only, and custom gate {id} is {label}",
                "Blake3Node, Blake3Compress"
            ),
        });
    }
    let n_vars = u64::from(r1cs.header.n_vars);
    let mut chunks = std::collections::BTreeSet::new();
    for (i, cgu) in r1cs.custom_gates_uses.iter().enumerate() {
        let Some((n_signals, n_chunks, label)) = gates.get(cgu.id as usize) else {
            bail!("plonk2pil: custom gate use {i} is of gate {}, and the r1cs defines {}", cgu.id, gates.len());
        };
        if *n_signals > 0 {
            let what = if n_chunks.is_some() { "in and out" } else { "in, im and out" };
            ensure!(
                cgu.signals.len() == *n_signals,
                "plonk2pil: use {i} of {label} has {} signals, not the {n_signals} of its {what}",
                cgu.signals.len()
            );
        }
        if let Some(signal) = cgu.signals.iter().find(|&&s| s >= n_vars) {
            bail!("plonk2pil: use {i} of {label} reads signal {signal}, and the r1cs has {n_vars}");
        }
        if let Some(n) = n_chunks {
            ensure!(!cgu.signals.contains(&0), "plonk2pil: a Num2Bytes signal of use {i} is the constant wire 0");
            chunks.insert(*n);
        }
    }
    Ok(chunks.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    fn pil_dir() -> std::path::PathBuf {
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("plonk2pil/pil")
    }

    /// Names the `airtemplate <name> (...)` header of `file` declares.
    fn airtemplate_params(file: &str, template: &str) -> HashSet<String> {
        let src = std::fs::read_to_string(pil_dir().join(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
        let head = src
            .lines()
            .find(|l| l.trim_start().starts_with(&format!("airtemplate {template} ")))
            .unwrap_or_else(|| panic!("{file} has no `airtemplate {template}`"));
        let args = &head[head.find('(').unwrap() + 1..head.rfind(')').unwrap()];
        args.split(',').map(|a| a.trim().rsplit(' ').next().unwrap().to_string()).filter(|a| !a.is_empty()).collect()
    }

    /// Every argument the generated call passes is one the airtemplate declares: a renamed
    /// parameter is otherwise invisible until `compile-pil` runs on a real r1cs.
    #[test]
    fn generated_calls_match_their_airtemplates() {
        let knobs = |h| wrap_knobs(h).unwrap();
        let layouts = [blake3_aggregator(SetupKind::Aggregation, 4), blake3_wrap(&[4], knobs(HashFamily::Blake3))];
        for l in &layouts {
            let params: Vec<(&str, usize)> = l.pil_params.iter().map(|&(n, _)| (n, 0)).collect();
            let pil = super::super::pil_str::gen_pil_str(l, "Recursion", 19, 0, 5, &params);
            let call = pil.rsplit_once('(').expect("a call").1.split_once(')').expect("terminated").0;
            let emitted: Vec<&str> = call.split(',').filter_map(|a| a.split_once(':').map(|(n, _)| n.trim())).collect();
            let declared = airtemplate_params(&format!("{}.pil", l.pil_file), l.pil_template);
            for arg in emitted {
                assert!(declared.contains(arg), "{}: emits `{arg}:`, not among {declared:?}", l.pil_file);
            }
        }
    }

    /// blake3 is an arity-2 family: its aggregator places the one-row SelectValueArity2 and the
    /// radix-4 TreeSelector (17 signals, one row of the 18-wide band; radix 8 needs two).
    #[test]
    fn blake3_is_an_arity_2_family_so_its_selectval_is_arity_2() {
        use proofman_common::hash_family::{has_forced_tree_geometry, merkle_tree_arity};
        assert_eq!(merkle_tree_arity(HashFamily::Blake3.commitment_hash()), 2);
        assert!(has_forced_tree_geometry(HashFamily::Blake3.commitment_hash()));
        let src = std::fs::read_to_string(pil_dir().join("blake3/aggregator.pil")).unwrap();
        assert!(src.contains("selectValueArity2(") && !src.contains("selectValueArity4("));
        assert!(src.contains("treeselector4(") && !src.contains("treeselector8("));
    }
}
