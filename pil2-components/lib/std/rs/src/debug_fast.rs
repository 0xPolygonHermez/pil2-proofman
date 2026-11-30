use colored::Colorize;
use proofman_fields::PrimeField64;
use proofman_common::{BusReport, BusValueReport, ProofCtx, ProofmanResult, DEFAULT_SKETCH_CAPACITY};
use proofman_hints::{format_hint_field_output_vec, HintFieldOutput};

use crate::OpidSketch;

pub struct FastEntry<F: PrimeField64> {
    pub balance: i128,
    pub sketch: OpidSketch<F>,
}

/// Per-opid balance plus the sketch that recovers the unmatched values.
/// Small vec-based map for ~10 opids. Linear search is faster than hashing for small N.
pub struct DebugDataFast<F: PrimeField64> {
    capacity: usize,
    entries: Vec<(u64, FastEntry<F>)>,
}

impl<F: PrimeField64> Default for DebugDataFast<F> {
    fn default() -> Self {
        Self::new(DEFAULT_SKETCH_CAPACITY)
    }
}

impl<F: PrimeField64> DebugDataFast<F> {
    #[inline]
    pub fn new(capacity: usize) -> Self {
        Self { capacity, entries: Vec::with_capacity(16) } // Pre-allocate for ~10 opids
    }

    /// Capacity of the sketches created from now on; partial and shared data must agree on it.
    pub fn set_capacity(&mut self, capacity: usize) {
        self.capacity = capacity;
    }

    #[inline(always)]
    pub fn get_or_insert(&mut self, opid: u64) -> &mut FastEntry<F> {
        let pos = self.entries.iter().position(|(id, _)| *id == opid);
        if let Some(idx) = pos {
            &mut self.entries[idx].1
        } else {
            self.entries.push((opid, FastEntry { balance: 0, sketch: OpidSketch::new(self.capacity) }));
            &mut self.entries.last_mut().unwrap().1
        }
    }

    #[inline(always)]
    pub fn merge_into(&self, other: &mut DebugDataFast<F>) {
        for (opid, entry) in &self.entries {
            let dst = other.get_or_insert(*opid);
            dst.balance = dst.balance.wrapping_add(entry.balance);
            entry.sketch.merge_into(&mut dst.sketch);
        }
    }
}

impl<F: PrimeField64> IntoIterator for DebugDataFast<F> {
    type Item = (u64, FastEntry<F>);
    type IntoIter = std::vec::IntoIter<(u64, FastEntry<F>)>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

#[inline(always)]
pub fn update_debug_data_fast<F: PrimeField64>(
    debug_data_fast: &mut DebugDataFast<F>,
    debug_data_fast_global: &mut DebugDataFastGlobal,
    opid: u64,
    vals: &[HintFieldOutput<F>],
    hash: u64,
    is_proves: bool,
    times: u64,
) -> ProofmanResult<()> {
    if is_global && !debug_data_fast_global.entry(opid).or_default().insert(hash) {
        return Ok(());
    }

    let contribution = (hash as u128).wrapping_mul(times as u128) as i128;
    let bus = debug_data_fast.get_or_insert(opid);

    let times_f = F::from_u64(times);
    if is_proves {
        bus.balance = bus.balance.wrapping_add(contribution);
        bus.sketch.add(vals, hash, times_f);
    } else {
        bus.balance = bus.balance.wrapping_sub(contribution);
        bus.sketch.add(vals, hash, -times_f);
    }

    Ok(())
}

fn flatten<F: PrimeField64>(vals: &[HintFieldOutput<F>]) -> Vec<String> {
    let mut out = Vec::with_capacity(vals.len());
    for v in vals {
        match v {
            HintFieldOutput::Field(x) => out.push(x.as_canonical_u64().to_string()),
            HintFieldOutput::FieldExtended(e) => out.extend(e.value.iter().map(|x| x.as_canonical_u64().to_string())),
        }
    }
    out
}

/// Reports every opid whose bus does not balance, with the unmatched values its sketch recovers.
pub fn check_invalid_opids<F: PrimeField64>(
    pctx: &ProofCtx<F>,
    debug_data_fast: DebugDataFast<F>,
    max_values_to_print: usize,
) -> Vec<u64> {
    let mut invalid = Vec::new();
    for (opid, entry) in debug_data_fast.into_iter() {
        if entry.balance != 0 {
            invalid.push((opid, entry.sketch));
        }
    }
    invalid.sort_by_key(|(opid, _)| *opid);
    let invalid_opids: Vec<u64> = invalid.iter().map(|(opid, _)| *opid).collect();

    if invalid_opids.is_empty() {
        tracing::info!("··· {}", "\u{2713} All bus values match.".bright_green().bold());
        return invalid_opids;
    }

    tracing::error!(
        "··· {}",
        format!("\u{2717} The following opids do not match {invalid_opids:?}").bright_red().bold()
    );
    for (opid, sketch) in invalid {
        let (mut values, complete) = sketch.decode();
        values.sort_by_key(|v| (v.net_signed(), v.hash));
        let (assumed, proven): (Vec<_>, Vec<_>) = values.iter().partition(|v| v.net_signed() < 0);
        let total = if complete { values.len().to_string() } else { format!("at least {}", values.len()) };
        tracing::error!("    ► opid {opid}: {total} unmatched values");
        for (label, group) in [("assumed but not proven", &assumed), ("proven but not assumed", &proven)] {
            if group.is_empty() {
                continue;
            }
            tracing::error!("      ⁃ {} {label}:", group.len());
            for v in group.iter().take(max_values_to_print) {
                tracing::error!(
                    "        [{}]  x{}  (hash 0x{:016x})",
                    format_hint_field_output_vec(&v.vals),
                    v.net_signed().unsigned_abs(),
                    v.hash
                );
            }
            if group.len() > max_values_to_print {
                tracing::error!("        ...");
            }
        }
        if !complete {
            tracing::error!(
                "      ⁃ more than the sketch can recover: raise bus.capacity or narrow down with bus.opids"
            );
        }

        let values = values
            .iter()
            .map(|v| BusValueReport {
                vals: flatten(&v.vals),
                hash: format!("0x{:016x}", v.hash),
                net: v.net_signed() as i64,
                num_assumes: None,
                num_proves: None,
                origins: Vec::new(),
            })
            .collect();
        pctx.debug_report.write().unwrap().buses.push(BusReport { opid, complete, values });
    }

    invalid_opids
}
