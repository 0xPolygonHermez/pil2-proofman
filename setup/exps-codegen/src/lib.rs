//! Per-AIR expression -> straight-line CUDA kernel codegen.
//!
//! Two kernel families are emitted into each AIR's self-contained
//! `<base>.exps.so` (placed next to that AIR's `.bin`):
//! * the Q (cExp) kernel -- register-bounded, chunk size autotuned to zero
//!   register spill;
//! * one small trace-domain kernel per other covered expression (hint fields,
//!   im columns, ...), dispatched by expId via `exps_generic_covered` /
//!   `exps_generic_launch` (see `emit_exprs_parts`); the ones whose straight-line
//!   kernel spills are re-emitted as register-bounded chunks over the same
//!   scratch, chunk size autotuned to zero spill like Q (`autotune::tune_exprs`).
//!
//! No kernel of a generated library keeps local memory (STACK=0 on every arch,
//! audited after linking): a spilling kernel makes the driver size the context's
//! local-memory pool for every thread the device can hold, outside the prover's
//! planned buffers, at its first launch.
//!
//! The prover `dlopen`s the library by convention and falls back to the
//! bytecode interpreter for anything absent: missing `.so`, missing symbol,
//! or an uncovered expression.
//!
//! Two entry points:
//! * [`generate_air`]  — one AIR dir -> its `.exps.so`.
//! * [`generate_all`]  — a provingKey dir -> every AIR's `.exps.so`.

mod autotune;
mod pilfflonk;
mod check;
mod emit;
mod field;
mod ir;
mod model;
mod opt;
mod toolchain;

pub use toolchain::{nvcc_present, CompileFailed};

use anyhow::{Context, Result};
use ir::{plan_chunks, UnhandledOperand};
use model::{ExpressionsInfo, StarkInfo};
use rayon::prelude::*;
use std::path::{Path, PathBuf};
use toolchain::Toolchain;

const DEFAULT_CAP: usize = 40000; // skip an AIR whose Q has more ops than this
const DEFAULT_CHUNK: usize = 512; // fixed ops/chunk when autotuning is off

/// Codegen configuration (the CLI defaults: cap 60000, autotune on, arch auto, optimizer on).
#[derive(Debug, Clone)]
pub struct GenConfig {
    /// Skip an AIR whose Q has more than this many ops (-> interpreter).
    pub cap: usize,
    /// Fixed ops/chunk for every AIR; `None` turns the no-spill autotuner ON.
    pub chunk: Option<usize>,
    /// CUDA arch spec: `auto` (default), `major`, or a list like `89,120`.
    pub archspec: String,
    /// pil2-stark source root; `None` uses the vendored `proofman-starks-src` tree.
    pub stark_src: Option<PathBuf>,
    /// Retain the generated `.cu`/`.o` here; `None` uses a temp dir removed on exit.
    pub keep_dir: Option<PathBuf>,
    /// Emit the `.cu` sources only — skip compiling/linking the `.so` (so the
    /// provingKey is untouched). Requires `keep_dir`. Used for inspecting the
    /// generated sources.
    pub dry_run: bool,
    /// Run the Q IR optimizer (CSE, Horner→powers, scheduling; see `opt.rs`).
    /// `false` emits the expression exactly as the setup wrote it (A/B baseline).
    pub optimize: bool,
}

impl Default for GenConfig {
    fn default() -> Self {
        GenConfig {
            cap: DEFAULT_CAP,
            chunk: None,
            archspec: "auto".into(),
            stark_src: None,
            keep_dir: None,
            dry_run: false,
            optimize: true,
        }
    }
}

/// One AIR whose kernel was generated.
#[derive(Debug, Clone)]
pub struct GeneratedAir {
    pub name: String,
    pub base: String,
    pub sym: String,
    pub nbits: u64,
    pub cexp: i64,
    pub n_ops: usize,
    pub slots: u64,
}

/// Outcome of a codegen run.
#[derive(Debug, Default)]
pub struct GenSummary {
    pub generated: Vec<GeneratedAir>,
    pub skipped: Vec<(String, String)>,
    pub placed: usize,
    pub max_scratch_bytes: u64,
}

/// A discovered, codegen-eligible AIR (unique per `sym`).
struct Candidate {
    stark_info: StarkInfo,
    expr_info: ExpressionsInfo,
    sym: String,
    nbits: u64,
    cexp: i64,
    name: String,
    n_ops: usize,
    base: String,
}

/// One `.so` destination (every eligible AIR, not deduped by sym).
struct Placement {
    name: String,
    base: String,
    sym: String,
    air_dir: PathBuf,
}

/// Recursively collect `*.starkinfo.json` paths under `root`, sorted.
fn find_starkinfos(root: &Path) -> Vec<PathBuf> {
    find_suffix(root, ".starkinfo.json")
}

/// Recursively collect the paths under `root` whose name ends in `suffix`, sorted.
fn find_suffix(root: &Path, suffix: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.file_name().and_then(|s| s.to_str()).is_some_and(|s| s.ends_with(suffix)) {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

/// The proof phase a circuit belongs to, derived from the AIR dir's leaf
/// component. Part of the kernel identity so circuits from different phases
/// never collide on `(airgroupId, airId, nBits, cExpId)`.
fn proof_phase(air_dir: &Path) -> String {
    let comp = air_dir.file_name().and_then(|s| s.to_str()).unwrap_or("");
    match comp {
        "air" => "basic",
        "compressor" => "compressor",
        "recursive1" | "recursive2" => "recursive",
        c if c.starts_with("vadcop_final") => "final",
        other => other, // unknown layout: keep the raw dir name so it still disambiguates
    }
    .to_string()
}

/// `sym` — an AIR's kernel identity string `<phase>_a<airgroupId>_<airId>_b<nBits>_e<cExpId>`
/// (phase ∈ basic|compressor|recursive|final). Dedup key, file stem, and C/CUDA
/// symbol stem all at once.
fn make_sym(si: &StarkInfo, phase: &str) -> String {
    format!("{phase}_a{}_{}_b{}_e{}", si.airgroup_id, si.air_id, si.stark_struct.n_bits, si.c_exp_id)
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> std::result::Result<T, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

/// Parse one starkinfo + sibling expressionsinfo into a Candidate, or return a
/// skip reason, or `None` if there is no expressionsinfo (not a codegen target).
fn load_candidate(stark_info_path: &Path, root: &Path, cap: usize) -> Result<Candidate, Option<(String, String)>> {
    let air_dir = stark_info_path.parent().unwrap();
    let fname = stark_info_path.file_name().unwrap().to_string_lossy();
    let base = fname.strip_suffix(".starkinfo.json").unwrap().to_string();
    let expr_info_path = air_dir.join(format!("{base}.expressionsinfo.json"));
    if !expr_info_path.exists() {
        return Err(None);
    }
    let name = air_dir.strip_prefix(root).unwrap_or(air_dir).to_string_lossy().to_string();

    let stark_info: StarkInfo = read_json(stark_info_path).map_err(|e| Some((name.clone(), e)))?;
    let expr_info: ExpressionsInfo = read_json(&expr_info_path).map_err(|e| Some((name.clone(), e)))?;

    let cexp = stark_info.c_exp_id;
    let Some(code) = expr_info.expressions_code.iter().find(|e| e.exp_id == cexp) else {
        return Err(Some((name, format!("cExpId {cexp} not in expressionsCode"))));
    };
    let n_ops = code.code.len();
    let nbits = stark_info.stark_struct.n_bits;
    if n_ops > cap {
        return Err(Some((name, format!("{n_ops} ops > CAP"))));
    }
    let sym = make_sym(&stark_info, &proof_phase(air_dir));
    Ok(Candidate { stark_info, expr_info, sym, nbits, cexp, name, n_ops, base })
}

/// Generate every AIR's `.exps.so` under `proving_key`. Returns a summary of
/// what was generated, skipped, and placed.
pub fn generate_all(proving_key: &Path, cfg: &GenConfig) -> Result<GenSummary> {
    if cfg.dry_run && cfg.keep_dir.is_none() {
        anyhow::bail!("dry_run requires keep_dir (nowhere to write the .cu otherwise)");
    }
    let work = WorkDir::new(cfg.keep_dir.clone())?;
    std::fs::write(work.path().join("gen_common.cuh"), emit::COMMON_CUH)?;
    let tc = Toolchain::new(cfg.stark_src.clone(), &cfg.archspec, work.path())?;
    eprintln!("[exps-codegen] generating kernels for {} (archs: {})", proving_key.display(), tc.arch_summary());

    // Phase 1: discovery — unique candidates (by sym) + every placement.
    let mut candidates: Vec<Candidate> = Vec::new();
    let mut placements: Vec<Placement> = Vec::new();
    let mut skipped: Vec<(String, String)> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    for si_path in find_starkinfos(proving_key) {
        match load_candidate(&si_path, proving_key, cfg.cap) {
            Ok(c) => {
                placements.push(Placement {
                    name: c.name.clone(),
                    base: c.base.clone(),
                    sym: c.sym.clone(),
                    air_dir: si_path.parent().unwrap().to_path_buf(),
                });
                if seen.insert(c.sym.clone()) {
                    candidates.push(c);
                }
            }
            Err(Some(skip)) => skipped.push(skip),
            Err(None) => {}
        }
    }

    let mut summary = run_pipeline(&tc, work.path(), &candidates, &placements, cfg)?;
    for info in find_suffix(proving_key, ".pilfflonkinfo.json") {
        let name = info.strip_prefix(proving_key).unwrap_or(&info).display().to_string();
        match generate_pilfflonk(&tc, work.path(), &info, cfg) {
            Ok(Some(_)) => summary.placed += 1,
            Ok(None) => {}
            Err(e) if e.downcast_ref::<CompileFailed>().is_some() => return Err(e),
            Err(e) => skipped.push((name, format!("pilfflonk: {e:#}"))),
        }
    }
    summary.skipped.extend(skipped);
    summary.skipped.sort();
    print_summary(&summary, cfg);
    Ok(summary)
}

/// [`generate_all`], logging each skip (the AIR stays on the interpreter) and the totals under `what`.
pub fn generate_all_logged(proving_key: &Path, cfg: &GenConfig, what: &str) -> Result<GenSummary> {
    let summary = generate_all(proving_key, cfg)?;
    for (air, why) in &summary.skipped {
        tracing::warn!("{what} of {air} skipped (it stays on the interpreter): {why}");
    }
    tracing::info!(
        "{what}: {} generated -> {} .exps.so ({} skipped)",
        summary.generated.len(),
        summary.placed,
        summary.skipped.len()
    );
    Ok(summary)
}

/// Generate the `.exps.so` for a single AIR directory (the dir containing its
/// `*.starkinfo.json` + `*.expressionsinfo.json`). Returns the `.so` path, or
/// an error if the AIR was skipped (unhandled operand, over CAP, or spills).
pub fn generate_air(air_dir: &Path, cfg: &GenConfig) -> Result<PathBuf> {
    let si_path = find_starkinfos(air_dir)
        .into_iter()
        .find(|p| p.parent() == Some(air_dir))
        .with_context(|| format!("no *.starkinfo.json in {}", air_dir.display()))?;

    let work = WorkDir::new(cfg.keep_dir.clone())?;
    std::fs::write(work.path().join("gen_common.cuh"), emit::COMMON_CUH)?;
    let tc = Toolchain::new(cfg.stark_src.clone(), &cfg.archspec, work.path())?;

    let root = air_dir;
    let candidate = match load_candidate(&si_path, root, cfg.cap) {
        Ok(c) => c,
        Err(Some((_, why))) => anyhow::bail!("skipped: {why}"),
        Err(None) => anyhow::bail!("{} has no expressionsinfo", air_dir.display()),
    };
    let placement = Placement {
        name: candidate.name.clone(),
        base: candidate.base.clone(),
        sym: candidate.sym.clone(),
        air_dir: air_dir.to_path_buf(),
    };
    let dest = air_dir.join(format!("{}.exps.so", candidate.base));

    let summary =
        run_pipeline(&tc, work.path(), std::slice::from_ref(&candidate), std::slice::from_ref(&placement), cfg)?;
    if summary.placed == 1 {
        Ok(dest)
    } else {
        let why = summary.skipped.first().map(|(_, w)| w.clone()).unwrap_or_else(|| "unknown".into());
        anyhow::bail!("{}: not generated ({why})", candidate.name)
    }
}

/// The pilfflonk target for one AIR, over the curve its `.bin` is over: `<base>.pilfflonkinfo.json` + `<base>.bin` ->
/// `<base>.exps.so` next to them, covering Q (cExpId). `Ok(None)` when the dry run leaves no
/// library. The prover falls back to its interpreter for whatever the library does not cover.
fn generate_pilfflonk(tc: &Toolchain, work: &Path, info_path: &Path, cfg: &GenConfig) -> Result<Option<PathBuf>> {
    let dir = info_path.parent().context("pilfflonkinfo without a directory")?;
    let fname = info_path.file_name().unwrap().to_string_lossy();
    let base = fname.strip_suffix(".pilfflonkinfo.json").context("not a pilfflonkinfo")?.to_string();
    let info: pilfflonk::PilfflonkInfo = serde_json::from_slice(&std::fs::read(info_path)?)
        .with_context(|| format!("parsing {}", info_path.display()))?;
    let bin = pilfflonk::read_bin(&dir.join(format!("{base}.bin")))?;
    if bin.n_stages as u64 != info.n_stages {
        anyhow::bail!("{base}.bin has {} stages, its pilfflonkinfo {}", bin.n_stages, info.n_stages);
    }
    let sym = format!("pf_{}_b{}_e{}", info.name, info.n_bits, info.c_exp_id);
    let tc = &tc.with_curve(bin.curve);
    let nums = field::FrNumbers::new(bin.curve);
    let q = pilfflonk::build_ir(&bin, info.c_exp_id as u32, info.n_bits, &nums)?;
    let q = if cfg.optimize {
        let (o, st) = opt::optimize(&q);
        if let Err(e) = check::equivalent(&q, &o, 3) {
            anyhow::bail!("optimized IR mismatch: {e}");
        }
        eprintln!(
            "[exps-codegen] {sym}: ops {} -> {} (+{} hoisted, {} table words), max live {} -> {}, horner terms {}, inner chains {}, ltd {}/{}",
            st.ops_before,
            st.ops_after,
            st.tab_ops,
            o.table_words(),
            st.max_live_before,
            st.max_live_after,
            st.horner_terms,
            st.inner_chains,
            st.ltd_terms,
            st.ltd_atoms
        );
        o
    } else {
        q
    };
    let cu = work.join(format!("gen_{sym}.cu"));
    std::fs::write(&cu, pilfflonk::emit_tu(&[(info.c_exp_id as u32, q)], &nums))?;
    if cfg.dry_run {
        return Ok(None);
    }
    let obj = cu.with_extension("o");
    let t0 = std::time::Instant::now();
    tc.compile_tu(&cu, &obj, Some(work))?;
    eprintln!(
        "[exps-codegen] {sym}: compiled in {:.1}s, stack {} bytes",
        t0.elapsed().as_secs_f64(),
        autotune::max_stack(&obj)
    );
    let dest = dir.join(format!("{base}.exps.so"));
    tc.link_objs(&[obj], &dest)?;
    eprintln!("[exps-codegen] {sym}: -> {}", dest.display());
    Ok(Some(dest))
}

/// Optimize the Q IR and prove the result equivalent to the original on random
/// inputs. A mismatch is a generator bug: the AIR is skipped loudly rather than
/// emitted (the prover falls back to the interpreter for it).
fn optimize_checked(ir: ir::Ir, c: &Candidate, cfg: &GenConfig) -> std::result::Result<ir::Ir, String> {
    if !cfg.optimize {
        return Ok(ir);
    }
    let (opt, st) = opt::optimize(&ir);
    if let Err(e) = check::equivalent(&ir, &opt, 3) {
        eprintln!("[exps-codegen] {}: OPTIMIZED IR MISMATCH — {e}; skipping", c.name);
        return Err("optimizer self-check failed".to_string());
    }
    // Decline the optimized IR when CSE inflates live pressure without a large
    // arithmetic win. Measured (aggregation mode, 66-tx block): recursive2 with
    // live 40->223 and cost 84% ran +48% slower, the compressors (58->185, 77%)
    // +21%, vadcop_final (40->223, 75%) +34%; Keccakf (453->349, 76%) ran -35%
    // and ArithEq (55->92, 39%) -22%. Slots, not ops, decide for those shapes.
    // Absolute floor: a jump from 5 to 11 live values is free (Dma64AlignedMemCpy
    // measured -14%); the regressions all sat at 185-223 live, i.e. far past what
    // a chunk can hold in registers, where every extra value is a scratch slot.
    let live_ratio = st.max_live_after as f64 / st.max_live_before.max(1) as f64;
    let cost_ratio = st.cost_after as f64 / st.cost_before.max(1) as f64;
    let decline = !std::env::var("EXPS_NO_DECLINE").is_ok_and(|v| v != "0")
        && live_ratio > 2.0
        && st.max_live_after > 64
        && cost_ratio > 0.5;
    if decline {
        eprintln!(
            "[exps-codegen] {}: optimizer DECLINED (max live {} -> {}, cost {:.1}%): keeping the setup's expression",
            c.name,
            st.max_live_before,
            st.max_live_after,
            100.0 * cost_ratio
        );
        return Ok(ir);
    }
    // cross-chunk slots at the dry-run chunk size (or the default), before/after
    let chunk = cfg.chunk.unwrap_or(DEFAULT_CHUNK);
    let slots = |x: &ir::Ir| ir::plan_chunks(x, chunk, &c.sym).map(|p| (p.n_chunks, p.total_slots)).unwrap_or((0, 0));
    let (nc0, s0) = slots(&ir);
    let (nc1, s1) = slots(&opt);
    eprintln!(
        "[exps-codegen] {}: ops {} -> {} ({:.1}%), cost {} -> {} ({:.1}%), horner terms {}, max live {} -> {}, remat {}, hoisted {} ops -> {} words, inner {}{}, ltd {} terms/{} atoms, chunks {} -> {}, slots {} -> {}",
        c.name,
        st.ops_before,
        st.ops_after,
        100.0 * st.ops_after as f64 / st.ops_before.max(1) as f64,
        st.cost_before,
        st.cost_after,
        100.0 * st.cost_after as f64 / st.cost_before.max(1) as f64,
        st.horner_terms,
        st.max_live_before,
        st.max_live_after,
        st.remat,
        st.tab_ops,
        st.tab_words,
        st.inner_chains,
        if st.inner_selected { " (fold)" } else { " (no fold)" },
        st.ltd_terms,
        st.ltd_atoms,
        nc0,
        nc1,
        s0,
        s1
    );
    Ok(opt)
}

fn run_pipeline(
    tc: &Toolchain,
    work: &Path,
    candidates: &[Candidate],
    placements: &[Placement],
    cfg: &GenConfig,
) -> Result<GenSummary> {
    let autotune = cfg.chunk.is_none();

    // A kept directory may hold the TUs of an earlier run: phase 3b compiles only what has no
    // object and the link takes every file of a sym, so each sym starts from nothing.
    for c in candidates {
        clear_artifacts(work, &c.sym, false)?;
    }

    // Build the Q IR for every candidate (catches unhandled operands here) plus its generic
    // (non-Q) expression IRs. Each entry is (candidate, Ok((q ir, x items)) | Err(skip-reason)).
    type Built<'a> = (&'a Candidate, std::result::Result<(ir::Ir, Vec<(i64, ir::Ir, u64)>), String>);
    let mut built: Vec<Built> = candidates
        .par_iter()
        .map(|c| {
            let r = match ir::build_ir(&c.stark_info, &c.expr_info) {
                Ok(ir) => optimize_checked(ir, c, cfg).map(|ir| (ir, build_x_items(c, cfg))),
                Err(e) if e.downcast_ref::<UnhandledOperand>().is_some() => Err("unhandled operand".to_string()),
                Err(e) => Err(format!("build_ir error: {e}")),
            };
            (c, r)
        })
        .collect();

    // Heaviest AIRs first: phase 2's wall time is the longest per-AIR chain (Main's probes started
    // 230 s late in one run, waiting for a free worker behind small AIRs), and the printed summary
    // is sorted again below.
    built.sort_by_cached_key(|(_, r)| {
        std::cmp::Reverse(r.as_ref().map_or(0, |(ir, xitems)| {
            ir.instrs.len() + ir.tab.len() + xitems.iter().map(|(_, e, _)| e.instrs.len()).sum::<usize>()
        }))
    });

    // Phase 2 (autotune on), per AIR in parallel: the chunk-independent TUs -- the per-launch table
    // (see `emit::emit_pow_tu`) and the generic-expression kernels -- compiled once, alongside the
    // probes rather than inside or after them, and the no-spill chunk autotune.
    // Maps sym -> Ok(chunk) | Err(skip reason).
    let chunk_map: std::collections::HashMap<String, std::result::Result<usize, String>> = if autotune {
        built
            .par_iter()
            .filter_map(|(c, r)| {
                let (ir, xitems) = r.as_ref().ok()?;
                let ((pow, exprs), tuned) = rayon::join(
                    || {
                        rayon::join(
                            || build_pow_tu(tc, work, &c.sym, ir),
                            || build_exprs_tus(tc, work, &c.sym, xitems, &c.expr_info.quotient_pairs()),
                        )
                    },
                    || autotune::tune_chunk(tc, ir, &c.sym, c.n_ops, work),
                );
                if let Err(e) = exprs {
                    return Some(Err(e));
                }
                let verdict = match (pow, tuned) {
                    (Err(e), _) | (_, Err(e)) => return Some(Err(e)),
                    (Ok(()), Ok(Some(ck))) => Ok(ck),
                    (Ok(()), Ok(None)) => {
                        Err(format!("{} ops: still spills at chunk {}", c.n_ops, autotune::q_chunk_floor(c.n_ops)))
                    }
                };
                Some(Ok((c.sym.clone(), verdict)))
            })
            .collect::<Result<std::collections::HashMap<_, _>>>()?
    } else {
        Default::default()
    };

    // Phase 3: emit the .cu sources; record per-sym slot counts.
    let mut slots_by_sym: std::collections::HashMap<String, u64> = std::collections::HashMap::new();
    let mut generated: Vec<GeneratedAir> = Vec::new();
    let mut skipped: Vec<(String, String)> = Vec::new();
    let mut max_scratch: u64 = 0;
    for (c, r) in &built {
        let (ir, xitems) = match r {
            Ok(b) => b,
            Err(why) => {
                skipped.push((c.name.clone(), why.clone()));
                continue;
            }
        };
        let chunk = if autotune {
            match chunk_map.get(&c.sym) {
                Some(Ok(ck)) => *ck,
                Some(Err(why)) => {
                    skipped.push((c.name.clone(), why.clone()));
                    continue;
                }
                None => {
                    skipped.push((c.name.clone(), "no autotune verdict".to_string()));
                    continue;
                }
            }
        } else {
            cfg.chunk.unwrap_or(DEFAULT_CHUNK)
        };
        let plan = match plan_chunks(ir, chunk, &c.sym) {
            Ok(p) => p,
            Err(why) => {
                skipped.push((c.name.clone(), format!("chunk plan failed: {why}")));
                continue;
            }
        };
        if plan.total_slots > emit::SLOTS_CAP {
            skipped.push((c.name.clone(), format!("slots {} > SLOTS_CAP (wide cut)", plan.total_slots)));
            continue;
        }
        for (fname, text) in emit::emit_air(ir, &plan, &c.sym) {
            std::fs::write(work.join(&fname), text)?;
        }
        // With autotune on, the generic-expression TUs were emitted and compiled in phase 2;
        // otherwise they are built here the same way: only Q's chunk depends on `--chunk`.
        if !autotune {
            build_exprs_tus(tc, work, &c.sym, xitems, &c.expr_info.quotient_pairs())?;
        }
        let n_ext = 1u64 << c.stark_info.stark_struct.n_bits_ext;
        max_scratch = max_scratch.max(plan.total_slots * n_ext);
        slots_by_sym.insert(c.sym.clone(), plan.total_slots);
        generated.push(GeneratedAir {
            name: c.name.clone(),
            base: c.base.clone(),
            sym: c.sym.clone(),
            nbits: c.nbits,
            cexp: c.cexp,
            n_ops: c.n_ops,
            slots: plan.total_slots,
        });
    }

    // With a fixed `--chunk` the table TUs of the AIRs that got this far are tuned and compiled as
    // under autotune, across AIRs.
    if !autotune {
        built.par_iter().try_for_each(|(c, r)| match r {
            Ok((ir, _)) if slots_by_sym.contains_key(&c.sym) => build_pow_tu(tc, work, &c.sym, ir),
            _ => Ok(()),
        })?;
    }

    // Phase 3b: compile every emitted .cu that does not already have its .o
    // (parallel). The autotuner leaves the winning Q objects in `work`; the
    // generic-expression TUs (and, without autotune, the Q TUs) are compiled
    // here so the link step below is uniformly object-based.
    {
        let mut jobs: Vec<(PathBuf, PathBuf)> = Vec::new();
        for sym in slots_by_sym.keys() {
            for cu in collect_artifacts(work, sym, "cu") {
                let obj = cu.with_extension("o");
                if !obj.exists() {
                    jobs.push((cu, obj));
                }
            }
        }
        // Plain scoped-thread fan-out (NOT rayon: a worker blocked on a child
        // nvcc inside the global pool can deadlock against the pipeline's
        // outer parallel bridges).
        let par = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
        for batch in jobs.chunks(par) {
            let errs: Vec<anyhow::Error> = std::thread::scope(|scope| {
                let handles: Vec<_> = batch
                    .iter()
                    .map(|(cu, obj)| scope.spawn(move || tc.compile_tu(cu, obj, Some(work)).err()))
                    .collect();
                handles.into_iter().filter_map(|h| h.join().ok().flatten()).collect()
            });
            if let Some(e) = errs.into_iter().next() {
                return Err(e);
            }
        }
    }

    // Phase 4: link one self-contained .so per placement whose sym was generated (parallel).
    let mut placed: Vec<&Placement> = placements.iter().filter(|p| slots_by_sym.contains_key(&p.sym)).collect();
    write_gen_log(work, &placed, &slots_by_sym)?;
    if !cfg.dry_run {
        // Link, then audit the library for local memory: a kernel with STACK>0 would make the
        // driver grow the context's local-memory pool at its first launch, outside the prover's
        // planned buffers, so such a library is not shipped (the AIR stays on the interpreter).
        // Placements of one sym link the same objects, so a hit rejects the sym.
        let audits: Vec<Vec<(String, i64)>> = placed
            .par_iter()
            .map(|p| -> Result<Vec<(String, i64)>> {
                let dest = p.air_dir.join(format!("{}.exps.so", p.base));
                link_one(tc, work, &p.sym, &dest)?;
                let mut bad: Vec<(String, i64)> =
                    autotune::resource_usage(&dest)?.into_iter().filter(|(_, st)| *st > 0).collect();
                bad.sort();
                if !bad.is_empty() {
                    std::fs::remove_file(&dest).with_context(|| format!("removing {}", dest.display()))?;
                }
                Ok(bad)
            })
            .collect::<Result<Vec<_>>>()?;
        let mut rejected: std::collections::HashSet<String> = std::collections::HashSet::new();
        for (p, bad) in placed.iter().zip(audits) {
            if bad.is_empty() {
                continue;
            }
            for (f, st) in &bad {
                eprintln!("  STACK {:38} {st:>6} B  {f}", p.name);
            }
            skipped.push((
                p.name.clone(),
                format!("{} kernel(s) with local memory after link; library removed", bad.len()),
            ));
            rejected.insert(p.sym.clone());
        }
        generated.retain(|g| !rejected.contains(&g.sym));
        placed.retain(|p| !rejected.contains(&p.sym));
        if rejected.is_empty() && !placed.is_empty() {
            eprintln!("spill audit: no kernel with local memory (STACK=0 everywhere)");
        }
    }

    generated.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(GenSummary { placed: placed.len(), generated, skipped, max_scratch_bytes: max_scratch * 8 })
}

/// Link (or compile+link) one AIR's objects/sources into `dest`.
fn link_one(tc: &Toolchain, work: &Path, sym: &str, dest: &Path) -> Result<()> {
    let objs = collect_artifacts(work, sym, "o");
    if !objs.is_empty() {
        tc.link_objs(&objs, dest)
    } else {
        let cus = collect_artifacts(work, sym, "cu");
        tc.compile_link_cus(&cus, dest)
    }
}

/// The generic (non-Q) expression kernels of one AIR: every trace-domain expression the
/// interpreter might be asked for (hint fields, im columns, ...). Small straight-line kernels
/// only; anything odd (zerofier use, non-canonical output shape, oversized) is left out and
/// stays on the interpreter. Returns (expId, ir, out_dim) per covered expression.
fn build_x_items(c: &Candidate, cfg: &GenConfig) -> Vec<(i64, ir::Ir, u64)> {
    let mut items: Vec<(i64, ir::Ir, u64)> = Vec::new();
    for ec in &c.expr_info.expressions_code {
        if ec.exp_id == c.cexp || ec.code.is_empty() {
            continue;
        }
        let Ok(eir) = ir::build_ir_expr(&c.stark_info, &c.expr_info, ec.exp_id, false) else {
            continue;
        };
        if eir.uses_zi() {
            continue;
        }
        let Some(od) = eir.out_dim() else { continue };
        if od != 1 && od != 3 {
            continue;
        }
        // Optimize the standalone expression too (inner-chain fold with the powers kept in
        // registers, CSE, scheduling; no hoisting: no table). Equivalence-gated exactly like Q;
        // on mismatch the original is kept.
        let eir = if cfg.optimize && std::env::var("EXPS_X_OPT").ok().is_none_or(|v| v != "0") {
            let (mut o, _st) = opt::optimize_opts(&eir, false, true);
            if check::equivalent(&eir, &o, 3).is_ok() {
                o.pow_in_regs = true;
                o
            } else {
                eprintln!(
                    "[exps-codegen] {} x{}: OPTIMIZED IR MISMATCH; keeping the setup's expression",
                    c.name, ec.exp_id
                );
                eir
            }
        } else {
            eir
        };
        items.push((ec.exp_id, eir, od));
    }
    items
}

/// Emit the generic-expression kernel parts of one AIR into `work`, compile them (parallel), read
/// their local-memory usage, re-emit every spilling kernel chunked (`autotune::tune_exprs`) and
/// write the dispatch TU (compiled in phase 3b). A failed compile is a generator bug and fails
/// the run. The goal is STACK=0 across the whole `.so`: a spilling kernel makes the driver grow
/// the context's local-memory pool (stack bytes x every thread the device can hold) outside the
/// prover's planned buffers.
fn build_exprs_tus(
    tc: &Toolchain,
    work: &Path,
    sym: &str,
    xitems: &[(i64, ir::Ir, u64)],
    pairs: &[(i64, i64)],
) -> Result<()> {
    if xitems.is_empty() {
        return Ok(());
    }
    // Write and compile part TUs (parallel); with `read_usage`, each object's local-memory usage.
    let compile_parts =
        |files: Vec<(String, String)>, read_usage: bool| -> Result<std::collections::HashMap<String, i64>> {
            let mut cus: Vec<PathBuf> = Vec::new();
            for (fname, text) in files {
                let cu = work.join(fname);
                std::fs::write(&cu, text)?;
                cus.push(cu);
            }
            let usages: Vec<std::collections::HashMap<String, i64>> = cus
                .par_iter()
                .map(|cu| -> Result<_> {
                    let obj = cu.with_extension("o");
                    tc.compile_tu(cu, &obj, Some(work))?;
                    if read_usage {
                        autotune::resource_usage(&obj)
                    } else {
                        Ok(Default::default())
                    }
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(usages.into_iter().flatten().collect())
        };
    // Oversized programs never get a straight-line kernel; the rest are tried and chunked on spill.
    let big = emit::oversized_keys(xitems, pairs);
    let parts = emit::emit_exprs_parts(sym, xitems, pairs, &big);
    let n_parts = parts.len();
    let usage = compile_parts(parts, true)?;
    let candidates: Vec<emit::ExprKey> = xitems
        .iter()
        .map(|(id, _, _)| emit::ExprKey::Single(*id))
        .chain(pairs.iter().map(|&(n, d)| emit::ExprKey::Pair(n, d)))
        .filter(|k| !big.contains(k))
        .collect();
    let spilling = autotune::spilling_exprs(&usage, sym, &candidates);
    let mut to_chunk: Vec<emit::ExprKey> = big.clone();
    to_chunk.extend(spilling.iter().copied());
    // The spilling straight-line kernels are dead now (chunked or excluded): drop them from
    // their parts, so the linked library holds no kernel with local memory at all. Only the
    // parts that lost a kernel are recompiled, alongside the chunk tuning they do not depend on.
    let mut touched: Vec<usize> = spilling
        .iter()
        .filter_map(|k| match k {
            emit::ExprKey::Single(id) | emit::ExprKey::Pair(id, _) => emit::exprs_part_of(xitems, *id),
        })
        .collect();
    touched.sort_unstable();
    touched.dedup();
    let (tuned, recompiled) = rayon::join(
        || autotune::tune_exprs(tc, work, sym, xitems, &to_chunk),
        || {
            compile_parts(
                touched.iter().map(|&k| emit::emit_exprs_part(sym, xitems, pairs, &to_chunk, k)).collect(),
                false,
            )
        },
    );
    let (chunked, excluded) = tuned?;
    recompiled?;
    let summary: Vec<String> = chunked.iter().map(|(k, slots, chunk)| format!("{}@{chunk}/{slots}", k.tag())).collect();
    eprintln!(
        "[exps-codegen] {sym}: {} generic kernels in {n_parts} parts, {} spilling + {} oversized -> {} chunked [{}], {} excluded [{}]",
        candidates.len() + big.len(),
        spilling.len(),
        big.len(),
        chunked.len(),
        summary.join(" "),
        excluded.len(),
        excluded.iter().map(|k| k.tag()).collect::<Vec<_>>().join(" ")
    );
    std::fs::write(work.join(format!("gen_{sym}_cexprs.cu")), emit::emit_exprs_dispatch(sym, n_parts, &chunked))?;
    Ok(())
}

/// Emit the per-launch table TUs of one AIR (if it has any) into `work` and compile them, halving
/// the slice size of the table program while a table kernel keeps local memory. If the smallest
/// slice still spills the TUs stay as they are: the post-link audit rejects the library.
fn build_pow_tu(tc: &Toolchain, work: &Path, sym: &str, ir: &ir::Ir) -> Result<()> {
    // Above `ir.tab.len()` every size is the same whole program.
    let mut slice = emit::tab_slice_start().min(ir.tab.len().max(1));
    let floor = emit::TAB_SLICE_MIN.min(slice);
    loop {
        // Every `gen_<sym>_pow*` object in `work` is linked: none of another try may stay.
        clear_artifacts(work, sym, true)?;
        let mut cus: Vec<PathBuf> = Vec::new();
        for (fname, text) in emit::emit_pow_tu(sym, ir, slice) {
            let cu = work.join(fname);
            std::fs::write(&cu, text)?;
            cus.push(cu);
        }
        cus.par_iter().try_for_each(|cu| tc.compile_tu(cu, &cu.with_extension("o"), Some(work)))?;
        let mut stack = 0i64;
        for cu in &cus {
            let usage = autotune::resource_usage(&cu.with_extension("o"))?;
            stack = stack.max(usage.values().copied().max().unwrap_or(0));
        }
        if !ir.tab.is_empty() {
            eprintln!("  [tune] {sym} table slice={slice} ({} TUs) -> STACK={stack}", cus.len());
        }
        if stack == 0 {
            return Ok(());
        }
        if slice <= floor {
            eprintln!("  [tune] {sym} table program still spills at slice {slice}; the audit will reject the library");
            return Ok(());
        }
        slice = (slice / 2).max(floor);
    }
}

/// Remove the generated sources and objects of `sym` from `work` (`table_only`: its table TUs).
fn clear_artifacts(work: &Path, sym: &str, table_only: bool) -> Result<()> {
    let table = format!("gen_{sym}_pow");
    for ext in ["cu", "o"] {
        for f in collect_artifacts(work, sym, ext) {
            let is_table = f.file_name().and_then(|s| s.to_str()).is_some_and(|s| s.starts_with(&table));
            if !table_only || is_table {
                std::fs::remove_file(&f).with_context(|| format!("removing {}", f.display()))?;
            }
        }
    }
    Ok(())
}

/// `gen_<sym>.<ext>` + `gen_<sym>_pow*.<ext>` (table kernel and its slices) + `gen_<sym>_c*.<ext>`
/// present in `work`.
fn collect_artifacts(work: &Path, sym: &str, ext: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let main = work.join(format!("gen_{sym}.{ext}"));
    if main.exists() {
        out.push(main);
    }
    let prefixes = [format!("gen_{sym}_pow"), format!("gen_{sym}_c")];
    if let Ok(entries) = std::fs::read_dir(work) {
        let mut rest: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name().and_then(|s| s.to_str()).is_some_and(|s| {
                    prefixes.iter().any(|pre| s.starts_with(pre.as_str())) && s.ends_with(&format!(".{ext}"))
                })
            })
            .collect();
        rest.sort();
        out.extend(rest);
    }
    out
}

/// gen.log: one TAB-separated line per placement, written into the work dir as
/// an inspection aid (useful with `--keep-dir`); nothing reads it back.
fn write_gen_log(
    work: &Path,
    placed: &[&Placement],
    slots_by_sym: &std::collections::HashMap<String, u64>,
) -> Result<()> {
    let mut log = String::new();
    for p in placed {
        log.push_str(&format!("{}\t{}\t{}\t{}\n", p.name, p.base, p.sym, slots_by_sym[&p.sym]));
    }
    std::fs::write(work.join("gen.log"), log)?;
    Ok(())
}

fn print_summary(s: &GenSummary, cfg: &GenConfig) {
    let chunk_info = if let Some(chunk) = cfg.chunk { format!(", chunk={}", chunk) } else { String::new() };
    eprintln!(
        "generated {} kernels -> {} per-AIR .exps.so (CAP={}{}, max scratch {:.0}MB):",
        s.generated.len(),
        s.placed,
        cfg.cap,
        chunk_info,
        s.max_scratch_bytes as f64 / 1e6
    );
    for g in &s.generated {
        let chunked = if g.slots > 0 { format!("CHUNKED slots={}", g.slots) } else { "single".into() };
        eprintln!("  {:40} {}.exps.so  nBits={} cExp={} ops={} {}", g.name, g.base, g.nbits, g.cexp, g.n_ops, chunked);
    }
    for (name, why) in &s.skipped {
        eprintln!("  SKIP {name:38} {why}");
    }
}

/// A work dir that is either user-provided (kept) or a unique temp dir removed on drop.
struct WorkDir {
    path: PathBuf,
    temp: bool,
}

impl WorkDir {
    fn new(keep_dir: Option<PathBuf>) -> Result<Self> {
        match keep_dir {
            Some(p) => {
                std::fs::create_dir_all(&p)?;
                eprintln!("[exps-codegen] keeping generated code in {}", p.display());
                Ok(WorkDir { path: p, temp: false })
            }
            None => {
                use std::sync::atomic::{AtomicU64, Ordering};
                static SEQ: AtomicU64 = AtomicU64::new(0);
                let seq = SEQ.fetch_add(1, Ordering::Relaxed);
                // Fresh directory, never a pre-existing path: `create_dir` fails if
                // something (a leftover or a planted symlink) is already there.
                let nanos = std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.subsec_nanos())
                    .unwrap_or(0);
                let p = std::env::temp_dir().join(format!("genexps_{}_{}_{}", std::process::id(), seq, nanos));
                std::fs::create_dir(&p).with_context(|| format!("creating work dir {}", p.display()))?;
                Ok(WorkDir { path: p, temp: true })
            }
        }
    }
    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for WorkDir {
    fn drop(&mut self) {
        if self.temp {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{Instr, Ir, Operand};

    /// 90 short chains whose results are all held to one final product: more live words than a
    /// kernel has registers, so the first slice size spills and a smaller one must be found.
    #[test]
    #[ignore = "needs nvcc and cuobjdump"]
    fn table_slice_is_halved_until_no_kernel_spills() {
        let g3 = |id: u64| Operand::Tmp { id, dim: 3 };
        let ch = Operand::Ch { base: 0, dim: 3 };
        let mut tab: Vec<Instr> = Vec::new();
        let mut push = |op: &str, a: Operand, b: Operand, dst: u64| {
            let idx = tab.len();
            tab.push(Instr { op: op.into(), a, b, dst_is_tmp: true, dst_id: Some(dst), ddim: 3, idx });
        };
        let (chains, mut next) = (90u64, 0u64);
        let mut results: Vec<u64> = Vec::new();
        for c in 0..chains {
            push("mul", ch.clone(), Operand::Pub { id: c }, next);
            for k in 0..2 {
                push("mul", g3(next), ch.clone(), next + 1);
                push("add", g3(next + 1), Operand::Pub { id: c + k + 1 }, next + 2);
                next += 2;
            }
            results.push(next);
            next += 1;
        }
        let mut acc = results[0];
        for &r in &results[1..] {
            push("mul", g3(acc), g3(r), next);
            acc = next;
            next += 1;
        }
        let ir = Ir {
            instrs: Vec::new(),
            ncols: Default::default(),
            n_constants: 0,
            n_bits: 4,
            pow: Vec::new(),
            tab,
            tab_out: vec![(acc, 0, 3)],
            tab_words: 3,
            pow_in_regs: false,
            field: crate::field::Field::Goldilocks,
        };
        assert!(ir.tab.len() > emit::TAB_SLICE);

        let work = WorkDir::new(None).unwrap();
        std::fs::write(work.path().join("gen_common.cuh"), emit::COMMON_CUH).unwrap();
        let tc = Toolchain::new(None, "auto", work.path()).unwrap();
        // Leftovers of an earlier run that planned more slices: they must not reach the link.
        for stale in ["gen_t_pow_s99.cu", "gen_t_pow_s99.o"] {
            std::fs::write(work.path().join(stale), "stale").unwrap();
        }
        build_pow_tu(&tc, work.path(), "t", &ir).unwrap();
        assert!(!work.path().join("gen_t_pow_s99.o").exists() && !work.path().join("gen_t_pow_s99.cu").exists());
        let objs = collect_artifacts(work.path(), "t", "o");
        let first = emit::emit_pow_tu("t", &ir, emit::TAB_SLICE).len();
        assert!(objs.len() > first, "the first size ({first} TUs) spills; a smaller one was needed: {objs:?}");
        for obj in &objs {
            assert_eq!(autotune::resource_usage(obj).unwrap().values().copied().max(), Some(0), "{obj:?}");
        }
    }
}
