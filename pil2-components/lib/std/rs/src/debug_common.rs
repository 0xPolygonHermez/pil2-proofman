use std::sync::RwLock;

use rayon::prelude::*;

use proofman_fields::PrimeField64;

use proofman_common::{skip_prover_instance, DebugInfo, ProofCtx, ProofmanError, ProofmanResult, SetupCtx};
use proofman_hints::{
    get_hint_field, get_hint_field_a, get_hint_field_gc, get_hint_field_gc_a, get_hint_ids_by_name, HintFieldOptions,
    HintFieldOutput, HintFieldValue, HintFieldValuesVec,
};

use crate::{
    add_detail_term, check_invalid_opids, get_global_hint_field, get_global_hint_field_constant_as,
    get_hint_field_constant_as, get_hint_field_constant_as_field, get_row_field_value, max_positive_multiplicity,
    print_debug_info, reduce_debug_data, reduce_debug_data_fast, DebugData, DebugDataFast, DebugDataInfo, HintMetadata,
    hash_vals, normalize_vals, TermOrigin, PIOP_TYPE_ASSUMES, PIOP_TYPE_FREE, PIOP_TYPE_PROVES,
};

/// One bus term as both passes read it: normalized tuple, its hash, and its side and multiplicity.
pub struct BusTerm<F: PrimeField64> {
    pub opid: u64,
    pub is_proves: bool,
    pub times: u64,
    pub vals: Vec<HintFieldOutput<F>>,
    pub hash: u64,
}

impl<F: PrimeField64> BusTerm<F> {
    /// A free term carries its side in the sign of `num_reps`; None when it is zero.
    pub fn new(opid: u64, type_piop: u64, num_reps: F, mut vals: Vec<HintFieldOutput<F>>) -> Option<Self> {
        if num_reps.is_zero() {
            return None;
        }
        let (is_proves, times) = match type_piop {
            PIOP_TYPE_ASSUMES => (false, num_reps),
            PIOP_TYPE_PROVES => (true, num_reps),
            _ if num_reps.as_canonical_u64() > max_positive_multiplicity::<F>() => (false, -num_reps),
            _ => (true, num_reps),
        };
        let len = normalize_vals(&vals).len();
        vals.truncate(len);
        let hash = hash_vals(&vals);
        Some(Self { opid, is_proves, times: times.as_canonical_u64(), vals, hash })
    }
}

/// The term at `row`, or None when its opid is not tracked or its multiplicity is zero.
fn read_bus_term<F: PrimeField64>(
    opids: &[u64],
    busid: &HintFieldValue<F>,
    type_piop: u64,
    num_reps: &HintFieldValue<F>,
    expressions: &HintFieldValuesVec<F>,
    row: usize,
) -> ProofmanResult<Option<BusTerm<F>>> {
    let opid = get_row_field_value(busid, row, "busid")?.as_canonical_u64();
    if !opids.is_empty() && !opids.contains(&opid) {
        return Ok(None);
    }
    let num_reps = get_row_field_value(num_reps, row, "num_reps")?;
    Ok(BusTerm::new(opid, type_piop, num_reps, expressions.get(row)))
}

/// Where the terms go: the sketch, or the detail pass's maps for the traced (sorted) hashes.
enum Sink<'a, F: PrimeField64> {
    Sketch(&'a mut DebugDataFast<F>),
    Detail(&'a mut DebugData, &'a mut DebugDataInfo, &'a [u64]),
}

impl<F: PrimeField64> Sink<'_, F> {
    fn add(&mut self, t: &BusTerm<F>, origin: TermOrigin, is_prod: bool) {
        match self {
            Sink::Sketch(sketch) => sketch.add(t),
            Sink::Detail(data, info, hashes) => {
                if hashes.binary_search(&t.hash).is_ok() {
                    add_detail_term(data, info, t, origin, is_prod)
                }
            }
        }
    }
}

/// The airgroup-level bus terms. Every hint is its own term: two with the same value both count.
fn extract_global_hint_fields<F: PrimeField64>(
    pctx: &ProofCtx<F>,
    sctx: &SetupCtx<F>,
    sink: &mut Sink<F>,
    is_prod: bool,
) -> ProofmanResult<()> {
    let debug_data_name = if is_prod { "gprod_debug_data_global" } else { "gsum_debug_data_global" };
    let debug_data_hints = get_hint_ids_by_name(sctx.get_global_bin(), debug_data_name);
    if debug_data_hints.is_empty() {
        return Ok(());
    }
    let num_global_hints =
        get_global_hint_field_constant_as::<usize, F>(sctx, debug_data_hints[0], "num_global_hints")?;
    for hint_id in 0..num_global_hints {
        let hint = debug_data_hints[1 + hint_id];
        let airgroup_id = get_global_hint_field_constant_as::<usize, F>(sctx, hint, "airgroup_id")?;
        let type_piop = get_global_hint_field_constant_as::<u64, F>(sctx, hint, "type_piop")?;
        if ![PIOP_TYPE_ASSUMES, PIOP_TYPE_PROVES, PIOP_TYPE_FREE].contains(&type_piop) {
            return Err(ProofmanError::StdError(format!("Invalid type_piop: {type_piop}")));
        }
        let opid = get_global_hint_field(sctx, hint, "busid")?.as_canonical_u64();
        if !pctx.debug_info.read().unwrap().bus.tracks(opid) {
            continue;
        }
        let num_reps = get_row_field_value(&get_hint_field_gc(pctx, sctx, hint, "num_reps", false)?, 0, "num_reps")?;
        let vals = get_hint_field_gc_a(pctx, sctx, hint, "expressions", false)?.get(0);
        if let Some(t) = BusTerm::new(opid, type_piop, num_reps, vals) {
            sink.add(&t, TermOrigin::Global { airgroup_id, hint_id }, is_prod);
        }
    }
    Ok(())
}

/// A bus's debug state (sum or product): the sketch, or the detail pass's maps.
#[derive(Default)]
pub struct BusDebugState<F: PrimeField64> {
    data: RwLock<DebugData>,
    info: RwLock<DebugDataInfo>,
    fast: RwLock<DebugDataFast<F>>,
}

impl<F: PrimeField64> BusDebugState<F> {
    /// A run that aborted before `end` leaves its partial bus data behind.
    pub fn reset(&self, capacity: usize) {
        self.data.write().unwrap().clear();
        self.info.write().unwrap().clear();
        *self.fast.write().unwrap() = DebugDataFast::new(capacity);
    }

    /// Adds the bus terms of the instances among `instance_ids` that are this bus's users.
    pub fn debug(
        &self,
        pctx: &ProofCtx<F>,
        sctx: &SetupCtx<F>,
        users: impl Iterator<Item = (usize, usize)> + Clone,
        instance_ids: &[usize],
        is_prod: bool,
    ) -> ProofmanResult<()> {
        // With the GPU the trace is on the device, where proofman sketches it (bus_sketch.cu).
        if pctx.bus_debug_on_device.load(std::sync::atomic::Ordering::Relaxed) {
            return Ok(());
        }
        let instances = pctx.dctx_get_instances();
        for &id in pctx.dctx_get_process_instances().iter() {
            let (ag, air) = (instances[id].airgroup_id, instances[id].air_id);
            if instance_ids.contains(&id) && users.clone().any(|u| u == (ag, air)) && !skip_prover_instance(pctx, id)?.0
            {
                self.extract_instance(pctx, sctx, id, is_prod)?;
            }
        }
        Ok(())
    }

    /// One instance's bus terms.
    fn extract_instance(&self, pctx: &ProofCtx<F>, sctx: &SetupCtx<F>, id: usize, is_prod: bool) -> ProofmanResult<()> {
        // One instance at a time: each one materializes every hint's expressions over all its rows
        // (GBs for a large air), and instances are verified concurrently.
        let (mut data, mut info) = (self.data.write().unwrap(), self.info.write().unwrap());

        let (airgroup_id, air_id) = pctx.dctx_get_instance_info(id)?;
        let instance_id = pctx.dctx_find_air_instance_id(id)?;
        let setup = sctx.get_setup(airgroup_id, air_id)?;
        let debug_data_name = if is_prod { "gprod_debug_data" } else { "gsum_debug_data" };
        let num_rows = pctx.global_info.airs[airgroup_id][air_id].num_rows;

        let hint_metadatas: Vec<HintMetadata<F>> =
            get_hint_ids_by_name(setup.p_setup.p_expressions_bin, debug_data_name)
                .iter()
                .enumerate()
                .map(|(i, &hint)| -> ProofmanResult<HintMetadata<F>> {
                    let opts = HintFieldOptions::default;
                    let field = |name: &str| get_hint_field(pctx, setup, id, hint as usize, name, opts());
                    let constant = |name: &str| {
                        get_hint_field_constant_as_field(pctx, setup, airgroup_id, air_id, hint as usize, name, opts())
                    };
                    let type_piop = get_hint_field_constant_as::<u64, F>(
                        pctx,
                        setup,
                        airgroup_id,
                        air_id,
                        hint as usize,
                        "type_piop",
                        opts(),
                    )?;
                    if ![PIOP_TYPE_ASSUMES, PIOP_TYPE_PROVES, PIOP_TYPE_FREE].contains(&type_piop) {
                        return Err(ProofmanError::StdError(format!("Invalid type_piop: {type_piop}")));
                    }
                    Ok(HintMetadata {
                        hint_id: i,
                        busid: field("busid")?,
                        type_piop,
                        num_reps: field("num_reps")?,
                        expressions: get_hint_field_a(pctx, setup, id, hint as usize, "expressions", opts())?,
                        deg_expr: constant("deg_expr")?,
                        deg_mul: constant("deg_sel")?,
                    })
                })
                .collect::<ProofmanResult<_>>()?;

        let (opids, capacity, hashes) = {
            let d = pctx.debug_info.read().unwrap();
            (d.bus.opids.clone(), d.bus.capacity, d.bus.trace_hashes.clone())
        };
        // A degree-0 term is one value for the whole instance.
        let rows = |h: &HintMetadata<F>| if h.deg_expr.is_zero() && h.deg_mul.is_zero() { 1 } else { num_rows };
        let term =
            |h: &HintMetadata<F>, row| read_bus_term(&opids, &h.busid, h.type_piop, &h.num_reps, &h.expressions, row);

        if hashes.is_empty() {
            // One partial sketch per rayon split, not per hint: each holds every level's cells.
            let partial = hint_metadatas
                .par_iter()
                .try_fold(
                    || DebugDataFast::new(capacity),
                    |mut acc, h| -> ProofmanResult<_> {
                        for row in 0..rows(h) {
                            if let Some(t) = term(h, row)? {
                                acc.add(&t);
                            }
                        }
                        Ok(acc)
                    },
                )
                .try_reduce(
                    || DebugDataFast::new(capacity),
                    |mut a, b| {
                        b.merge_into(&mut a);
                        Ok(a)
                    },
                )?;
            partial.merge_into(&mut self.fast.write().unwrap());
        } else {
            let mut sink = Sink::Detail(&mut data, &mut info, &hashes);
            for h in &hint_metadatas {
                for row in 0..rows(h) {
                    if let Some(t) = term(h, row)? {
                        let origin = TermOrigin::Row { airgroup_id, air_id, instance_id, hint_id: h.hint_id, row };
                        sink.add(&t, origin, is_prod);
                    }
                }
            }
        }

        std::thread::spawn(move || drop(hint_metadatas));
        Ok(())
    }

    /// Ends the bus check: folds in the GPU's share and every rank's, adds the global terms once
    /// on rank 0, and reports.
    pub fn end(&self, pctx: &ProofCtx<F>, sctx: &SetupCtx<F>, debug_info: &DebugInfo, is_prod: bool) {
        let (hashes, capacity) = {
            let d = pctx.debug_info.read().unwrap();
            (d.bus.trace_hashes.clone(), d.bus.capacity)
        };
        // Rank 0 must reach the next bus's collective: global-hint errors are logged, never returned.
        if hashes.is_empty() {
            let mut fast = self.fast.write().unwrap();
            let mut gpu_sketches = pctx.gpu_bus_sketch.lock().unwrap();
            for s in gpu_sketches.iter().filter(|s| s.is_prod == is_prod) {
                fast.get_or_insert(s.opid).merge_device(&s.cells, s.width);
            }
            gpu_sketches.retain(|s| s.is_prod != is_prod);
            drop(gpu_sketches);

            reduce_debug_data_fast(pctx, &mut fast);
            if pctx.mpi_ctx.rank == 0 {
                if let Err(e) = extract_global_hint_fields(pctx, sctx, &mut Sink::Sketch(&mut fast), is_prod) {
                    tracing::error!("bus debug: global hints: {e}");
                }
                check_invalid_opids(
                    pctx,
                    std::mem::replace(&mut *fast, DebugDataFast::new(capacity)),
                    debug_info,
                    is_prod,
                );
            }
        } else {
            let (mut data, mut info) = (self.data.write().unwrap(), self.info.write().unwrap());
            let mut records = pctx.gpu_bus_trace.lock().unwrap();
            for r in records.iter().filter(|r| r.is_prod == is_prod) {
                let vals = r.vals.iter().map(|&v| HintFieldOutput::Field(F::from_u64(v))).collect();
                // The device keeps only the traced values.
                if let Some(t) = BusTerm::new(r.opid, r.type_piop, F::from_u64(r.sel), vals) {
                    let origin = TermOrigin::Row {
                        airgroup_id: r.airgroup_id,
                        air_id: r.air_id,
                        instance_id: r.air_instance_id,
                        hint_id: r.hint_id,
                        row: r.row,
                    };
                    add_detail_term(&mut data, &mut info, &t, origin, is_prod);
                }
            }
            records.retain(|r| r.is_prod != is_prod);
            drop(records);

            reduce_debug_data(pctx, &mut data, &mut info);
            if pctx.mpi_ctx.rank == 0 {
                if let Err(e) =
                    extract_global_hint_fields(pctx, sctx, &mut Sink::Detail(&mut data, &mut info, &hashes), is_prod)
                {
                    tracing::error!("bus debug: global hints: {e}");
                }
                print_debug_info(pctx, sctx, debug_info, &mut data, &mut info, is_prod);
            }
            data.clear();
            info.clear();
        }
    }
}
