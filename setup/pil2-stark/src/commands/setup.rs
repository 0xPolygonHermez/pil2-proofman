//! Non-recursive setup command: the main orchestrator for the setup pipeline.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::{Context, Result};
use rayon::prelude::*;

use pil2_pilout::pilout::{self as pb};
use prost::Message;
use crate::output::global_info::{global_info_json, write_global_constraints, write_global_info_json};
use pil_info::PrepareOptions;
use crate::commands::common::push_im_pols_stats;
use crate::commands::recursive_setup::run_recursive_setup;
use crate::proving_key::pipeline::{self, kinds, PipelineCtx};
use crate::types::stark_struct::{generate_basic_stark_struct, StarkStructsConfig};

/// Setup options parsed from CLI args.
pub struct SetupOptions {
    pub airout_path: String,
    pub build_dir: String,
    pub fixed_dir: Option<String>,
    pub stark_structs_path: Option<String>,
    pub recursive: bool,
    /// Maximum number of recursive1 air pipelines to run in parallel (default 1 = serial).
    /// Each concurrent pipeline runs one circom compile + pil2com at a time.
    /// Rule of thumb: set to available_RAM_GB / per_air_peak_RAM_GB.
    pub recursive_jobs: usize,
    /// Maximum number of AIRs to process in parallel during non-recursive setup (default 1 = serial).
    /// Each slot runs pil_info + file I/O for one AIR.
    /// Rule of thumb: set to available_RAM_GB / per_air_peak_RAM_GB.
    pub setup_jobs: usize,
    /// Optional path to write per-AIR stats (same format as `proofman-setup stats`).
    /// If None, no stats file is written.
    pub stats_output_path: Option<String>,
    pub hash: proofman_common::hash_family::HashFamily,
    /// Proofs each recursive2 circuit aggregates: 2, 3 or 4.
    pub agg_arity: usize,
    /// Build the `vadcop_final_compressed` stage (default true); it can be added later with the
    /// `setup-compressed-final` subcommand.
    pub compressed_final: bool,
    /// Label written as `setupVersion` in globalInfo.json; the consumer (ZisK) checks it at load.
    pub setup_version: Option<String>,
    /// Pin every recursive air to 2^N rows (see the CLI flag).
    pub recursive_n_bits: Option<usize>,
    /// Generate + compile per-AIR Q-expression CUDA kernels (`.exps.so`) at the
    /// end of setup. No-op (logged) if `nvcc` is not on PATH.
    pub gen_exps: bool,
    /// CUDA arch spec for `--gen-exps`: `auto` | `major` | e.g. `89,120` / `sm_120`.
    pub exps_arch: String,
    /// Skip an AIR whose Q has more than this many ops (stays on the interpreter).
    pub exps_cap: usize,
    /// Fixed ops/chunk for every AIR; `None` => the no-spill autotuner.
    pub exps_chunk: Option<usize>,
    /// pil2-stark source root for the nvcc includes; `None` resolves relative to
    /// the exps-codegen crate.
    pub exps_stark_src: Option<String>,
}

/// The exps-codegen settings the setup commands generate a key's Q kernels with.
pub(crate) fn exps_config(archspec: &str) -> proofman_exps_codegen::GenConfig {
    proofman_exps_codegen::GenConfig {
        cap: 60000,
        chunk: None,
        archspec: archspec.to_string(),
        stark_src: None,
        keep_dir: None,
        dry_run: false,
        optimize: true,
    }
}

/// True if the CUDA `nvcc` compiler is resolvable the way the expression
/// codegen resolves it (PATH, `$CUDA_HOME/bin`, `/usr/local/cuda/bin`). Used
/// to gate `--gen-exps` so a setup run on a machine without the CUDA toolchain
/// skips expression-kernel codegen cleanly instead of erroring mid-compile.
pub(crate) fn nvcc_present() -> bool {
    proofman_exps_codegen::nvcc_present()
}

/// Run the non-recursive setup pipeline.
pub fn run_setup(opts: &SetupOptions) -> Result<()> {
    proofman_starks_lib_c::set_hash_family_c(opts.hash.commitment_hash().ffi_id());
    let pilout_data = fs::read(&opts.airout_path)?;
    let pilout = pb::PilOut::decode(pilout_data.as_slice())?;
    let pilout_name = pilout.name.clone().unwrap_or_else(|| "pilout".to_string());

    // Only stage-1 proofValues are bound (via the global challenge); reject the rest.
    if let Some(bad) =
        pilout.symbols.iter().find(|sym| sym.r#type == pb::SymbolType::ProofValue as i32 && sym.stage.unwrap_or(1) != 1)
    {
        anyhow::bail!(
            "proofValue '{}' is stage {}; only stage-1 proofValues are supported",
            bad.name,
            bad.stage.unwrap_or(1)
        );
    }

    // The provers absorb airgroupvalues only after root 2, so stages above 2 would be unbound.
    if let Some(bad) = pilout
        .symbols
        .iter()
        .find(|sym| sym.r#type == pb::SymbolType::AirGroupValue as i32 && sym.stage.unwrap_or(1) > 2)
    {
        anyhow::bail!(
            "airgroupValue '{}' is stage {}; only stage 1 and 2 airgroupValues are supported",
            bad.name,
            bad.stage.unwrap_or(1)
        );
    }

    let settings_map: StarkStructsConfig = if let Some(ref settings_path) = opts.stark_structs_path {
        let data = fs::read_to_string(settings_path)?;
        StarkStructsConfig::from_json_str(&data)?
    } else {
        StarkStructsConfig::default()
    };
    // A malformed "recursion" entry should fail here, not after the per-air setup has run.
    settings_map.recursion_settings()?;

    struct AirWorkItem {
        ag_idx: usize,
        air_idx: usize,
        airgroup_name: String,
        air_name: String,
        num_rows: usize,
    }

    let mut work_items = Vec::new();
    for (ag_idx, airgroup) in pilout.air_groups.iter().enumerate() {
        let airgroup_name = airgroup.name.clone().unwrap_or_else(|| format!("airgroup_{}", ag_idx));
        for (air_idx, air) in airgroup.airs.iter().enumerate() {
            let air_name = air.name.clone().unwrap_or_else(|| format!("air_{}", air_idx));
            let num_rows = air.num_rows.unwrap_or(0) as usize;
            if num_rows == 0 {
                tracing::warn!("Skipping air '{}' with numRows=0", air_name);
                continue;
            }
            work_items.push(AirWorkItem { ag_idx, air_idx, airgroup_name: airgroup_name.clone(), air_name, num_rows });
        }
    }

    tracing::info!("Processing {} AIRs", work_items.len());

    let pilout = Arc::new(pilout);
    let settings_map = Arc::new(settings_map);
    let build_dir = opts.build_dir.clone();
    let fixed_dir = opts.fixed_dir.clone();
    let pilout_name_shared = pilout_name.clone();
    let family = opts.hash;
    let ml_hash = proofman_multilinear::MlHashFamily::from_id(family.as_str())?;

    // Always write globalConstraints first — run_recursive_setup reads them from disk.
    // globalInfo.json is written now only for the non-recursive path; for recursive it is
    // written once at the end after hasCompressor flags are known.
    let header = pil_info::core::pilout_core::PiloutCore::header_of(&pilout)?;
    write_global_constraints(&header, &opts.build_dir)?;
    if !opts.recursive {
        write_global_info_json(
            &header,
            &pilout_name,
            &opts.build_dir,
            &settings_map,
            opts.hash,
            opts.agg_arity,
            opts.compressed_final,
            opts.setup_version.as_deref(),
            &Default::default(),
        )?;
    }

    // Thread pool for per-AIR processing.  setup_jobs > 1 enables parallel AIR
    // pipelines; each gets the 64 MB stack that pil_info requires.
    let air_pool =
        rayon::ThreadPoolBuilder::new().num_threads(opts.setup_jobs.max(1)).stack_size(64 * 1024 * 1024).build()?;

    // Each entry: (ag_idx, air_idx, airgroup_name, air_name, summary, im_pols_info)
    type StatsEntry = (usize, usize, String, String, String, (Vec<String>, Vec<String>));

    let results: Vec<Result<StatsEntry>> = air_pool.install(|| {
        work_items
            .par_iter()
            .map(|item| {
                // A span, not just a log line: with setup_jobs > 1 the pipelines interleave, and
                // every line pil_info, the const-tree builder and the expression codegen emit from
                // inside here would otherwise be unattributable. Entering it prefixes them all.
                let _span = tracing::info_span!("air", name = %item.air_name).entered();
                let n_bits = crate::proving_key::util::exact_log2(item.num_rows as u64)
                    .with_context(|| format!("air '{}' row count", item.air_name))?;
                tracing::info!("Computing setup for air '{}'", item.air_name);

                let air_settings = settings_map.resolve(&item.airgroup_name, &item.air_name);
                // The recursion circuits verify a basic air's proof with the chain's hash.
                if let Some(h) =
                    air_settings.commitment_hash.filter(|&h| opts.recursive && h != family.commitment_hash())
                {
                    anyhow::bail!("air '{}' commits with {h}, but its recursion verifies {family}", item.air_name);
                }

                let stark_struct = generate_basic_stark_struct(&air_settings, n_bits, opts.hash);

                let files_dir = PathBuf::from(&build_dir)
                    .join("provingKey")
                    .join(&pilout_name_shared)
                    .join(&item.airgroup_name)
                    .join("airs")
                    .join(&item.air_name)
                    .join("air");
                let mut ctx = PipelineCtx::new(PathBuf::from(&build_dir), files_dir, &item.air_name, family);
                ctx.label = format!("Air '{}'", item.air_name);
                ctx.pilout = Some(pilout.clone());
                ctx.air = (item.ag_idx, item.air_idx);
                ctx.fixed_dir = fixed_dir.as_ref().map(PathBuf::from);
                ctx.stark_struct = Some(stark_struct);
                ctx.prepare = PrepareOptions { im_pols_stages: false, inplace_stage_commit: true };
                ctx.key = crate::pil::stark_setup::KeyIdentity {
                    name: Some(item.air_name.clone()),
                    circuit_type: Some(proofman_common::circuit_type_of(item.ag_idx as u64, item.air_idx as u64 + 1)),
                    ..Default::default()
                };
                // without recursion the basic proofs are the final ones: each air gets a native verifier
                let cfg = kinds::BasicCfg { user_fixed: fixed_dir.is_some(), native_verifier: !opts.recursive };
                let multilinear = has_gkr_bus(&pilout, item.ag_idx, item.air_idx);
                if multilinear && opts.recursive {
                    anyhow::bail!(
                        "air '{}' has a LogUp-GKR bus: the multilinear prover has no recursion",
                        item.air_name
                    );
                }
                let steps = if multilinear {
                    let h = ml_hash;
                    let mut s = kinds::steps_for_multilinear_basic(&cfg);
                    s.push(pipeline::Step::Custom {
                        name: "mlinfo",
                        run: Box::new(move |c| crate::output::mlinfo::write_ml_artifacts(c, h)),
                    });
                    s
                } else {
                    kinds::steps_for_basic(&cfg)
                };
                pipeline::run(&steps, &mut ctx)?;
                let (summary, im_pols_info) = ctx.stats.take().context("basic setup produced no stats")?;

                tracing::info!("Setup for air '{}' complete", item.air_name);
                Ok((
                    item.ag_idx,
                    item.air_idx,
                    item.airgroup_name.clone(),
                    item.air_name.clone(),
                    summary,
                    im_pols_info,
                ))
            })
            .collect()
    });

    let mut stats_entries: Vec<StatsEntry> = Vec::new();
    for result in results {
        stats_entries.push(result?);
    }

    // multilinear airs have no recursion: their basic proofs are the final ones
    if !opts.recursive
        && crate::output::global_verifier::write_global_verifier(&PathBuf::from(&opts.build_dir).join("provingKey"))?
    {
        tracing::info!("Wrote global.verifier.rs");
    }

    if let Some(ref stats_path) = opts.stats_output_path {
        // Sort by (ag_idx, air_idx) so the file is deterministic regardless of parallel order.
        stats_entries.sort_by_key(|(ag, air, ..)| (*ag, *air));

        if let Some(parent) = std::path::PathBuf::from(stats_path).parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }

        let mut stats_lines: Vec<String> = Vec::new();
        for (_, _, airgroup_name, air_name, summary, (base_field, extended_field)) in &stats_entries {
            stats_lines.push(format!("Airgroup: {} Air: {}", airgroup_name, air_name));
            stats_lines.push(format!("Summary: {}", summary));
            push_im_pols_stats(&mut stats_lines, base_field, extended_field);
        }

        fs::write(stats_path, stats_lines.join("\n"))?;
        tracing::info!("Stats written to {}", stats_path);
    }

    if opts.recursive {
        tracing::info!("Starting recursive setup...");
        let global_info_base = global_info_json(
            &header,
            &pilout_name,
            &settings_map,
            opts.hash,
            opts.agg_arity,
            opts.compressed_final,
            opts.setup_version.as_deref(),
            &Default::default(),
        )?;
        let summary = run_recursive_setup(&pilout, &pilout_name, opts, &settings_map, global_info_base)?;

        // Build final settings map: start from user-supplied settings and overlay any
        // hasCompressor flags auto-detected at runtime via NeedsCompressorError.
        // Then write globalInfo.json exactly once with the complete information.
        let mut final_settings: StarkStructsConfig = (*settings_map).clone();
        for air_name in &summary.airs_with_compressor {
            final_settings.set_has_compressor(air_name);
        }
        write_global_info_json(
            &header,
            &pilout_name,
            &opts.build_dir,
            &final_settings,
            opts.hash,
            opts.agg_arity,
            opts.compressed_final,
            opts.setup_version.as_deref(),
            &summary.r1_batch_sizes,
        )?;
        tracing::info!("Wrote globalInfo.json with hasCompressor flags and recursive1 batch sizes");
    }

    if opts.gen_exps {
        let gen_opts = crate::commands::gen_exps::GenExpsOptions {
            proving_key: std::path::PathBuf::from(&opts.build_dir).join("provingKey"),
            arch: opts.exps_arch.clone(),
            cap: opts.exps_cap,
            chunk: opts.exps_chunk,
            stark_src: opts.exps_stark_src.clone().map(std::path::PathBuf::from),
        };
        // A kernel that does not compile is a generator or toolchain bug; skips are only warned.
        crate::commands::gen_exps::run_gen_exps(&gen_opts).context("expression kernel codegen")?;
    }

    tracing::info!("Setup complete");
    Ok(())
}

/// The air's bus is LogUp-GKR (the STD's `@gkr_sum_bus` marker): only the multilinear prover proves it.
pub(crate) fn has_gkr_bus(pilout: &pb::PilOut, ag: usize, air: usize) -> bool {
    pilout
        .hints
        .iter()
        .any(|h| h.name == "gkr_sum_bus" && h.air_group_id == Some(ag as u32) && h.air_id == Some(air as u32))
}

#[cfg(test)]
mod tests {
    use super::*;
    use pil2_pilout::pilout as pb;
    use prost::Message;

    #[test]
    fn setup_options_has_gen_exps_fields() {
        // Compile-level guard: the new gen-exps fields exist with the expected types.
        let o = SetupOptions {
            airout_path: String::new(),
            build_dir: String::new(),
            fixed_dir: None,
            stark_structs_path: None,
            recursive: false,
            recursive_jobs: 1,
            setup_jobs: 1,
            stats_output_path: None,
            hash: proofman_common::hash_family::HashFamily::Blake3,
            agg_arity: 3,
            recursive_n_bits: None,
            compressed_final: true,
            setup_version: None,
            gen_exps: false,
            exps_arch: "auto".to_string(),
            exps_cap: 60000,
            exps_chunk: None,
            exps_stark_src: None,
        };
        assert!(!o.gen_exps);
        assert_eq!(o.exps_arch, "auto");
        assert_eq!(o.exps_cap, 60000);
        assert!(o.exps_chunk.is_none());
    }

    #[test]
    fn nvcc_present_returns_bool_without_panicking() {
        // Can't assert true/false (host-dependent), but it must not panic and
        // must never be false when nvcc is on PATH (the generator looks there first).
        let got = nvcc_present();
        if which::which("nvcc").is_ok() {
            assert!(got);
        }
    }

    // Build a minimal pilout (one empty air) carrying one ProofValue symbol at `stage`.
    fn pilout_with_proof_value(stage: Option<u32>) -> Vec<u8> {
        let pilout_proto = pb::PilOut {
            name: Some("pvtest".to_string()),
            air_groups: vec![pb::AirGroup {
                name: Some("G".to_string()),
                airs: vec![pb::Air { name: Some("A".to_string()), num_rows: Some(0), ..Default::default() }],
                ..Default::default()
            }],
            symbols: vec![pb::Symbol {
                name: "pv".to_string(),
                r#type: pb::SymbolType::ProofValue as i32,
                stage,
                ..Default::default()
            }],
            num_proof_values: vec![1],
            ..Default::default()
        };
        let mut buf = Vec::new();
        pilout_proto.encode(&mut buf).unwrap();
        buf
    }

    fn setup_opts_for(pilout_path: &str, build_dir: &str) -> SetupOptions {
        SetupOptions {
            airout_path: pilout_path.to_string(),
            build_dir: build_dir.to_string(),
            fixed_dir: None,
            stark_structs_path: None,
            recursive: false,
            recursive_jobs: 1,
            setup_jobs: 1,
            stats_output_path: None,
            hash: proofman_common::hash_family::HashFamily::Blake3,
            agg_arity: 3,
            recursive_n_bits: None,
            compressed_final: true,
            setup_version: None,
            gen_exps: false,
            exps_arch: "auto".to_string(),
            exps_cap: 60000,
            exps_chunk: None,
            exps_stark_src: None,
        }
    }

    // A stage-2 proof value is absorbed into no transcript and bound by no AIR, so setup
    // must reject it, naming the symbol and its stage. A stage-1 (or stageless) proof value
    // is folded into the global challenge and must be accepted.
    #[test]
    fn rejects_non_stage_1_proof_values() {
        for stage in [Some(2u32), Some(0u32)] {
            let tmp = std::env::temp_dir().join(format!("pil2_pv_reject_{}_{}", stage.unwrap(), std::process::id()));
            let _ = std::fs::remove_dir_all(&tmp);
            let build_dir = tmp.join("build");
            std::fs::create_dir_all(&build_dir).unwrap();
            let pilout_path = tmp.join("test.pilout");
            std::fs::write(&pilout_path, pilout_with_proof_value(stage)).unwrap();

            let err = run_setup(&setup_opts_for(pilout_path.to_str().unwrap(), build_dir.to_str().unwrap()))
                .expect_err("stage != 1 proof value must be rejected");
            let msg = format!("{err:#}");
            assert!(msg.contains("pv"), "error must name the symbol: {msg}");
            assert!(msg.contains("stage"), "error must mention the stage: {msg}");
            let _ = std::fs::remove_dir_all(&tmp);
        }
    }

    #[test]
    fn accepts_stage_1_and_stageless_proof_values() {
        for stage in [Some(1u32), None] {
            let tmp = std::env::temp_dir().join(format!("pil2_pv_ok_{:?}_{}", stage, std::process::id()));
            let _ = std::fs::remove_dir_all(&tmp);
            let build_dir = tmp.join("build");
            std::fs::create_dir_all(&build_dir).unwrap();
            let pilout_path = tmp.join("test.pilout");
            std::fs::write(&pilout_path, pilout_with_proof_value(stage)).unwrap();

            // The single air has num_rows 0 and is skipped, so setup reaches completion:
            // the proof-value guard is the only thing that could reject, and it must not.
            let result = run_setup(&setup_opts_for(pilout_path.to_str().unwrap(), build_dir.to_str().unwrap()));
            assert!(result.is_ok(), "stage-1/stageless proof value must be accepted: {:#}", result.unwrap_err());
            let _ = std::fs::remove_dir_all(&tmp);
        }
    }

    // An air whose fixed column has no inline values needs a `.fixed` file; without one setup
    // must fail rather than write a key with no `.const`/verkey for that air.
    #[test]
    fn rejects_air_with_unsourced_fixed_columns() {
        let pilout_proto = pb::PilOut {
            name: Some("fixedtest".to_string()),
            air_groups: vec![pb::AirGroup {
                name: Some("G".to_string()),
                airs: vec![pb::Air {
                    name: Some("A".to_string()),
                    num_rows: Some(4),
                    fixed_cols: vec![pb::FixedCol { values: vec![] }],
                    ..Default::default()
                }],
                ..Default::default()
            }],
            ..Default::default()
        };
        let tmp = std::env::temp_dir().join(format!("pil2_fixed_missing_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let build_dir = tmp.join("build");
        let fixed_dir = tmp.join("fixed");
        std::fs::create_dir_all(&build_dir).unwrap();
        std::fs::create_dir_all(&fixed_dir).unwrap();
        let pilout_path = tmp.join("test.pilout");
        std::fs::write(&pilout_path, pilout_proto.encode_to_vec()).unwrap();

        let mut opts = setup_opts_for(pilout_path.to_str().unwrap(), build_dir.to_str().unwrap());
        let msg = format!("{:#}", run_setup(&opts).expect_err("no --fixed-dir must be rejected"));
        assert!(msg.contains("'A'") && msg.contains("--fixed-dir"), "{msg}");

        opts.fixed_dir = Some(fixed_dir.to_str().unwrap().to_string());
        let msg = format!("{:#}", run_setup(&opts).expect_err("missing .fixed must be rejected"));
        assert!(msg.contains("'A'") && msg.contains("A.fixed"), "{msg}");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_run_setup_writes_global_files_before_airs() {
        let pilout_proto = pb::PilOut {
            name: Some("globaltest".to_string()),
            air_groups: vec![pb::AirGroup {
                name: Some("TestGroup".to_string()),
                airs: vec![pb::Air { name: Some("TestAir".to_string()), num_rows: Some(0), ..Default::default() }],
                ..Default::default()
            }],
            ..Default::default()
        };
        let tmp = std::env::temp_dir().join(format!("pil2_run_setup_global_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let build_dir = tmp.join("build");
        std::fs::create_dir_all(&build_dir).unwrap();
        let pilout_path = tmp.join("test.pilout");
        let mut buf = Vec::new();
        pilout_proto.encode(&mut buf).unwrap();
        std::fs::write(&pilout_path, &buf).unwrap();

        let opts = SetupOptions {
            airout_path: pilout_path.to_str().unwrap().to_string(),
            build_dir: build_dir.to_str().unwrap().to_string(),
            fixed_dir: None,
            stark_structs_path: None,
            recursive: false,
            recursive_jobs: 1,
            setup_jobs: 1,
            stats_output_path: None,
            hash: proofman_common::hash_family::HashFamily::Blake3,
            agg_arity: 3,
            recursive_n_bits: None,
            compressed_final: true,
            setup_version: None,
            gen_exps: false,
            exps_arch: "auto".to_string(),
            exps_cap: 60000,
            exps_chunk: None,
            exps_stark_src: None,
        };
        let result = run_setup(&opts);
        assert!(result.is_ok(), "run_setup should succeed: {:#}", result.unwrap_err());
        let pk = build_dir.join("provingKey");
        assert!(pk.join("pilout.globalInfo.json").exists());
        assert!(pk.join("pilout.globalConstraints.json").exists());
        assert!(pk.join("pilout.globalConstraints.bin").exists());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_run_setup_err_with_global_files_surviving() {
        let pilout_proto = pb::PilOut {
            name: Some("pilout.globalInfo.json".to_string()),
            air_groups: vec![pb::AirGroup {
                name: Some("G".to_string()),
                airs: vec![pb::Air { name: Some("A".to_string()), num_rows: Some(4), ..Default::default() }],
                ..Default::default()
            }],
            ..Default::default()
        };
        let tmp = std::env::temp_dir().join(format!("pil2_err_global_survive_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let build_dir = tmp.join("build");
        std::fs::create_dir_all(&build_dir).unwrap();
        let pilout_path = tmp.join("collision.pilout");
        let mut buf = Vec::new();
        pilout_proto.encode(&mut buf).unwrap();
        std::fs::write(&pilout_path, &buf).unwrap();

        let opts = SetupOptions {
            airout_path: pilout_path.to_str().unwrap().to_string(),
            build_dir: build_dir.to_str().unwrap().to_string(),
            fixed_dir: None,
            stark_structs_path: None,
            recursive: false,
            recursive_jobs: 1,
            setup_jobs: 1,
            stats_output_path: None,
            hash: proofman_common::hash_family::HashFamily::Blake3,
            agg_arity: 3,
            recursive_n_bits: None,
            compressed_final: true,
            setup_version: None,
            gen_exps: false,
            exps_arch: "auto".to_string(),
            exps_cap: 60000,
            exps_chunk: None,
            exps_stark_src: None,
        };
        assert!(run_setup(&opts).is_err());
        let pk = build_dir.join("provingKey");
        assert!(pk.join("pilout.globalInfo.json").exists());
        assert!(pk.join("pilout.globalConstraints.json").exists());
        assert!(pk.join("pilout.globalConstraints.bin").exists());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
