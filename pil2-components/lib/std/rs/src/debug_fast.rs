use colored::Colorize;
use proofman_fields::PrimeField64;
use proofman_common::{BusReport, BusValueReport, DebugInfo, ProofCtx, DEFAULT_SKETCH_CAPACITY};
use proofman_hints::{format_hint_field_output_vec, HintFieldOutput};

use crate::{OpidSketch, SketchDecode};

/// Per-opid sketch: zero exactly when the bus balances, and it recovers the unmatched values.
/// Small vec-based map for ~10 opids. Linear search is faster than hashing for small N.
pub struct DebugDataFast<F: PrimeField64> {
    capacity: usize,
    entries: Vec<(u64, OpidSketch<F>)>,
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
    pub fn get_or_insert(&mut self, opid: u64) -> &mut OpidSketch<F> {
        let pos = self.entries.iter().position(|(id, _)| *id == opid);
        if let Some(idx) = pos {
            &mut self.entries[idx].1
        } else {
            self.entries.push((opid, OpidSketch::new(self.capacity)));
            &mut self.entries.last_mut().unwrap().1
        }
    }

    #[inline(always)]
    pub fn merge_into(&self, other: &mut DebugDataFast<F>) {
        for (opid, sketch) in &self.entries {
            sketch.merge_into(other.get_or_insert(*opid));
        }
    }
}

impl<F: PrimeField64> IntoIterator for DebugDataFast<F> {
    type Item = (u64, OpidSketch<F>);
    type IntoIter = std::vec::IntoIter<(u64, OpidSketch<F>)>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

/// Sums every rank's sketches into rank 0's, which alone decodes them; the others end up empty.
/// Sketches add, so this is exact whichever rank saw each assume or prove.
pub fn reduce_debug_data_fast<F: PrimeField64>(pctx: &ProofCtx<F>, data: &mut DebugDataFast<F>) {
    if pctx.mpi_ctx.n_processes <= 1 {
        return;
    }
    let mut blob = Vec::new();
    for (opid, sketch) in &data.entries {
        if let Some((width, raw)) = sketch.to_raw() {
            blob.extend([*opid, width as u64, raw.len() as u64]);
            blob.extend(raw);
        }
    }
    let parts = pctx.mpi_ctx.gather_parts_to_root(blob);
    let mut merged = DebugDataFast::new(data.capacity);
    if pctx.mpi_ctx.rank == 0 {
        for part in parts {
            let mut rest = part.as_slice();
            while let [opid, width, len, tail @ ..] = rest {
                let (raw, tail) = tail.split_at(*len as usize);
                merged.get_or_insert(*opid).merge_raw(raw, *width as usize);
                rest = tail;
            }
        }
    }
    *data = merged;
}

#[inline(always)]
pub fn update_debug_data_fast<F: PrimeField64>(
    debug_data_fast: &mut DebugDataFast<F>,
    opid: u64,
    vals: &[HintFieldOutput<F>],
    hash: u64,
    is_proves: bool,
    times: u64,
) {
    let times = F::from_u64(times);
    debug_data_fast.get_or_insert(opid).add(vals, hash, if is_proves { times } else { -times });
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
/// The summary goes to the log; the values too, or with `output.to_file` to `output.file_path`.
pub fn check_invalid_opids<F: PrimeField64>(
    pctx: &ProofCtx<F>,
    debug_data_fast: DebugDataFast<F>,
    debug_info: &DebugInfo,
) {
    let max_values_to_print = debug_info.bus.max_print;
    let output = &debug_info.output;
    let mut invalid = Vec::new();
    for (opid, sketch) in debug_data_fast.into_iter() {
        if !sketch.is_zero() {
            invalid.push((opid, sketch));
        }
    }
    invalid.sort_by_key(|(opid, _)| *opid);
    let invalid_opids: Vec<u64> = invalid.iter().map(|(opid, _)| *opid).collect();

    if invalid_opids.is_empty() {
        tracing::info!("··· {}", "\u{2713} All bus values match.".bright_green().bold());
        return;
    }

    tracing::error!(
        "··· {}",
        format!("\u{2717} The following opids do not match {invalid_opids:?}").bright_red().bold()
    );
    let mut details = String::new();
    for (opid, sketch) in invalid {
        let SketchDecode { mut values, complete, estimated_total } = sketch.decode();
        values.sort_by_key(|v| (v.net_signed(), v.hash));
        let (assumed, proven): (Vec<_>, Vec<_>) = values.iter().partition(|v| v.net_signed() < 0);
        let total = match (complete, estimated_total) {
            (true, _) => format!("{} unmatched values", values.len()),
            (false, Some(e)) => format!("~{e} unmatched values (estimated; a random sample of {} below)", values.len()),
            (false, None) => format!("more than {} unmatched values", values.len()),
        };
        details.push_str(&format!("► opid {opid}: {total}\n"));
        for (label, group) in [("assumed but not proven", &assumed), ("proven but not assumed", &proven)] {
            if group.is_empty() {
                continue;
            }
            details.push_str(&format!("  ⁃ {} {label}:\n", group.len()));
            for v in group.iter().take(max_values_to_print) {
                details.push_str(&format!(
                    "    [{}]  x{}  (hash 0x{:016x})\n",
                    format_hint_field_output_vec(&v.vals),
                    v.net_signed().unsigned_abs(),
                    v.hash
                ));
            }
            if group.len() > max_values_to_print {
                details.push_str("    ...\n");
            }
        }
        if !complete {
            details.push_str("  ⁃ too many to recover them all: raise bus.capacity or narrow down with bus.opids\n");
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
        pctx.debug_report.write().unwrap().buses.push(BusReport { opid, complete, estimated_total, values });
    }

    // The file was emptied when the run started; the sum and product buses both append.
    let to_file = output.to_file
        && std::fs::OpenOptions::new()
            .append(true)
            .create(true)
            .open(&output.file_path)
            .and_then(|mut f| std::io::Write::write_all(&mut f, details.as_bytes()))
            .inspect_err(|e| tracing::error!("bus debug: cannot write {}: {e}", output.file_path.display()))
            .is_ok();
    if to_file {
        details.lines().filter(|l| l.starts_with('►')).for_each(|l| tracing::error!("    {l}"));
        tracing::error!("    The unmatched values are in {}", output.file_path.display());
    } else {
        details.lines().for_each(|l| tracing::error!("    {l}"));
    }
}
