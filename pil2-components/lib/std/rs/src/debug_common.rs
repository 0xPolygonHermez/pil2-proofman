use std::collections::HashSet;
use std::sync::RwLock;

use rayon::prelude::*;

use proofman_fields::PrimeField64;

use proofman_common::{DebugInfo, ProofCtx, ProofmanError, ProofmanResult, SetupCtx};
use proofman_hints::{
    get_hint_field, get_hint_field_a, get_hint_field_gc, get_hint_field_gc_a, get_hint_ids_by_name, HintFieldOptions,
    HintFieldOutput, HintFieldValue, HintFieldValuesVec,
};

use crate::{
    check_invalid_opids, get_global_hint_field, get_global_hint_field_constant_as, get_hint_field_constant_as,
    get_hint_field_constant_as_field, get_row_field_value, max_positive_multiplicity, print_debug_info,
    reduce_debug_data, reduce_debug_data_fast, update_debug_data, update_debug_data_fast, DebugData, DebugDataFast,
    DebugDataInfo, HintMetadata, hash_vals, normalize_vals, PIOP_TYPE_ASSUMES, PIOP_TYPE_FREE, PIOP_TYPE_PROVES,
};

/// One bus term as both passes read it: normalized tuple, its hash, and its side and multiplicity.
struct BusTerm<F: PrimeField64> {
    opid: u64,
    is_proves: bool,
    times: u64,
    vals: Vec<HintFieldOutput<F>>,
    hash: u64,
}

/// Side and multiplicity of a term: a free term carries its side in the sign of `num_reps`.
fn bus_side<F: PrimeField64>(type_piop: u64, num_reps: F) -> (bool, u64) {
    match type_piop {
        PIOP_TYPE_ASSUMES => (false, num_reps.as_canonical_u64()),
        PIOP_TYPE_PROVES => (true, num_reps.as_canonical_u64()),
        _ if num_reps.as_canonical_u64() > max_positive_multiplicity::<F>() => (false, (-num_reps).as_canonical_u64()),
        _ => (true, num_reps.as_canonical_u64()),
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
    if num_reps.is_zero() {
        return Ok(None);
    }
    let (is_proves, times) = bus_side(type_piop, num_reps);
    let mut vals = expressions.get(row);
    let len = normalize_vals(&vals).len();
    vals.truncate(len);
    let hash = hash_vals(&vals);
    Ok(Some(BusTerm { opid, is_proves, times, vals, hash }))
}

/// The airgroup-level bus terms. A value repeated across global hints counts once, as in the
/// detail pass (update_global_debug_data).
#[allow(clippy::too_many_arguments)]
pub fn extract_global_hint_fields<F: PrimeField64>(
    pctx: &ProofCtx<F>,
    sctx: &SetupCtx<F>,
    debug_data: &mut DebugData,
    debug_data_info: &mut DebugDataInfo,
    debug_data_fast: &mut DebugDataFast<F>,
    is_prod: bool,
    debug_hashes: &[u64],
) -> ProofmanResult<()> {
    let sketch_mode = debug_hashes.is_empty();
    let debug_data_name = if is_prod { "gprod_debug_data_global" } else { "gsum_debug_data_global" };
    let debug_data_hints = get_hint_ids_by_name(sctx.get_global_bin(), debug_data_name);
    if debug_data_hints.is_empty() {
        return Ok(());
    }
    let mut seen: HashSet<(u64, u64)> = HashSet::new();
    let num_global_hints =
        get_global_hint_field_constant_as::<usize, F>(sctx, debug_data_hints[0], "num_global_hints")?;
    for i in 0..num_global_hints {
        let hint = debug_data_hints[1 + i];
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
        if num_reps.is_zero() {
            continue;
        }
        let (is_proves, times) = bus_side(type_piop, num_reps);

        let expressions = get_hint_field_gc_a(pctx, sctx, hint, "expressions", false)?;
        let expr = expressions.get(0);
        let norm_vals = normalize_vals(&expr);
        let hash = hash_vals(norm_vals);
        if sketch_mode {
            if seen.insert((opid, hash)) {
                update_debug_data_fast(debug_data_fast, opid, norm_vals, hash, is_proves, times);
            }
        } else {
            update_debug_data(
                debug_data,
                debug_data_info,
                i,
                opid,
                norm_vals,
                hash,
                airgroup_id,
                None,
                None,
                0,
                is_proves,
                times,
                true,
                is_prod,
                debug_hashes,
            )?;
        }
    }
    Ok(())
}

/// One instance's bus terms: into the sketch, or with `debug_hashes` the detail pass's maps.
#[allow(clippy::too_many_arguments)]
pub fn extract_hint_fields<F: PrimeField64>(
    pctx: &ProofCtx<F>,
    sctx: &SetupCtx<F>,
    instance_id: usize,
    debug_data: &RwLock<DebugData>,
    debug_data_info: &RwLock<DebugDataInfo>,
    debug_data_fast: &RwLock<DebugDataFast<F>>,
    is_prod: bool,
    debug_hashes: &[u64],
) -> ProofmanResult<()> {
    // One instance at a time: each one materializes every hint's expressions over all its rows
    // (GBs for a large air), and instances are verified concurrently.
    let (mut debug_data, mut debug_data_info) = (debug_data.write().unwrap(), debug_data_info.write().unwrap());

    let (airgroup_id, air_id) = pctx.dctx_get_instance_info(instance_id)?;
    let air_instance_id = pctx.dctx_find_air_instance_id(instance_id)?;

    let setup = sctx.get_setup(airgroup_id, air_id)?;
    let p_expressions_bin = setup.p_setup.p_expressions_bin;

    let debug_data_name = if is_prod { "gprod_debug_data" } else { "gsum_debug_data" };
    let debug_data_hints = get_hint_ids_by_name(p_expressions_bin, debug_data_name);
    let num_rows = pctx.global_info.airs[airgroup_id][air_id].num_rows;

    let hint_metadatas: Vec<HintMetadata<F>> = debug_data_hints
        .iter()
        .enumerate()
        .map(|(i, &hint)| -> ProofmanResult<HintMetadata<F>> {
            let field = |name: &str| get_hint_field(pctx, setup, instance_id, hint as usize, name, Default::default());
            let constant = |name: &str| {
                get_hint_field_constant_as_field(
                    pctx,
                    setup,
                    airgroup_id,
                    air_id,
                    hint as usize,
                    name,
                    HintFieldOptions::default(),
                )
            };
            let type_piop = get_hint_field_constant_as::<u64, F>(
                pctx,
                setup,
                airgroup_id,
                air_id,
                hint as usize,
                "type_piop",
                HintFieldOptions::default(),
            )?;
            if ![PIOP_TYPE_ASSUMES, PIOP_TYPE_PROVES, PIOP_TYPE_FREE].contains(&type_piop) {
                return Err(ProofmanError::StdError(format!("Invalid type_piop: {type_piop}")));
            }
            Ok(HintMetadata {
                hint_id: i,
                busid: field("busid")?,
                type_piop,
                num_reps: field("num_reps")?,
                expressions: get_hint_field_a(
                    pctx,
                    setup,
                    instance_id,
                    hint as usize,
                    "expressions",
                    HintFieldOptions::default(),
                )?,
                deg_expr: constant("deg_expr")?,
                deg_mul: constant("deg_sel")?,
            })
        })
        .collect::<ProofmanResult<_>>()?;

    let (opids, capacity) = {
        let debug_info = pctx.debug_info.read().unwrap();
        (debug_info.bus.opids.clone(), debug_info.bus.capacity)
    };
    // A degree-0 term is one value for the whole instance.
    let rows = |h: &HintMetadata<F>| if h.deg_expr.is_zero() && h.deg_mul.is_zero() { 1 } else { num_rows };
    let term =
        |h: &HintMetadata<F>, row| read_bus_term(&opids, &h.busid, h.type_piop, &h.num_reps, &h.expressions, row);

    if debug_hashes.is_empty() {
        hint_metadatas.par_iter().try_for_each(|h| -> ProofmanResult<()> {
            let mut local = DebugDataFast::new(capacity);
            for row in 0..rows(h) {
                if let Some(t) = term(h, row)? {
                    update_debug_data_fast(&mut local, t.opid, &t.vals, t.hash, t.is_proves, t.times);
                }
            }
            let mut shared = debug_data_fast.write().unwrap();
            shared.set_capacity(capacity);
            local.merge_into(&mut shared);
            Ok(())
        })?;
    } else {
        for h in &hint_metadatas {
            for row in 0..rows(h) {
                if let Some(t) = term(h, row)? {
                    update_debug_data(
                        &mut debug_data,
                        &mut debug_data_info,
                        h.hint_id,
                        t.opid,
                        &t.vals,
                        t.hash,
                        airgroup_id,
                        Some(air_id),
                        Some(air_instance_id),
                        row,
                        t.is_proves,
                        t.times,
                        false,
                        is_prod,
                        debug_hashes,
                    )?;
                }
            }
        }
    }

    std::thread::spawn(move || {
        drop(hint_metadatas);
    });
    Ok(())
}

/// Ends the bus check: folds in the GPU's share and every rank's, adds the global terms once on
/// rank 0, and reports.
#[allow(clippy::too_many_arguments)]
pub fn print_std_debug_info<F: PrimeField64>(
    pctx: &ProofCtx<F>,
    sctx: &SetupCtx<F>,
    debug_data: &RwLock<DebugData>,
    debug_data_info: &RwLock<DebugDataInfo>,
    debug_data_fast: &RwLock<DebugDataFast<F>>,
    debug_info: &DebugInfo,
    is_prod: bool,
) -> ProofmanResult<()> {
    // pctx's copy has them sorted.
    let debug_hashes = &pctx.debug_info.read().unwrap().bus.trace_hashes.clone();

    if debug_hashes.is_empty() {
        let mut debug_data_fast = debug_data_fast.write().unwrap();
        debug_data_fast.set_capacity(debug_info.bus.capacity);

        let mut gpu_sketches = pctx.gpu_bus_sketch.lock().unwrap();
        for s in gpu_sketches.iter().filter(|s| s.is_prod == is_prod) {
            debug_data_fast.get_or_insert(s.opid).merge_device(&s.cells, s.width);
        }
        gpu_sketches.retain(|s| s.is_prod != is_prod);
        drop(gpu_sketches);

        reduce_debug_data_fast(pctx, &mut debug_data_fast);
        if pctx.mpi_ctx.rank != 0 {
            return Ok(());
        }
        // Rank 0 must reach the next bus's collective: log, never return early.
        if let Err(e) = extract_global_hint_fields(
            pctx,
            sctx,
            &mut DebugData::default(),
            &mut DebugDataInfo::default(),
            &mut debug_data_fast,
            is_prod,
            debug_hashes,
        ) {
            tracing::error!("bus debug: global hints: {e}");
        }
        check_invalid_opids(pctx, std::mem::take(&mut *debug_data_fast), debug_info);
    } else {
        let mut debug_data_t = debug_data.write().unwrap();
        let mut debug_data_info_t = debug_data_info.write().unwrap();

        let mut records = pctx.gpu_bus_trace.lock().unwrap();
        for r in records.iter().filter(|r| r.is_prod == is_prod) {
            let vals: Vec<HintFieldOutput<F>> =
                r.vals.iter().map(|&v| HintFieldOutput::Field(F::from_u64(v))).collect();
            if let Err(e) = update_debug_data(
                &mut debug_data_t,
                &mut debug_data_info_t,
                r.hint_id,
                r.opid,
                &vals,
                r.hash,
                r.airgroup_id,
                Some(r.air_id),
                Some(r.air_instance_id),
                r.row,
                r.is_proves,
                r.times,
                false,
                is_prod,
                debug_hashes,
            ) {
                tracing::error!("bus debug: device record: {e}");
                break;
            }
        }
        records.retain(|r| r.is_prod != is_prod);
        drop(records);

        reduce_debug_data(pctx, &mut debug_data_t, &mut debug_data_info_t);
        if pctx.mpi_ctx.rank == 0 {
            if let Err(e) = extract_global_hint_fields(
                pctx,
                sctx,
                &mut debug_data_t,
                &mut debug_data_info_t,
                &mut DebugDataFast::default(),
                is_prod,
                debug_hashes,
            ) {
                tracing::error!("bus debug: global hints: {e}");
            }
            print_debug_info(pctx, sctx, debug_info, &mut debug_data_t, &mut debug_data_info_t);
        }
        debug_data_t.clear();
        debug_data_info_t.clear();
    }

    Ok(())
}
