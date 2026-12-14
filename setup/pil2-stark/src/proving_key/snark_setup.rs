//! Final SNARK setup: the pilfflonk key of the final circuit, the BN128 verifier of a blake3 key's
//! recursivef.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;

use crate::commands::compile_pil::{run_compile_pil, CompilePilOptions};
use crate::io::recurser::{
    gen_circom, pil2circom, pil2circom_bn128_blake3, GenCircomInput, GenCircomOptions, Pil2CircomOptions,
};
use pil2_stark_recurser::stark2circom::templates::{gen_solidity, gen_iverifier, SnarkVerifier};
use crate::proving_key::{bctree, recursive::compile_pil};
use crate::io::fixed_cols;
use crate::output::witness_gen::WitnessTracker;
use pil2_pilout::pilout_proxy::PilOutProxy;
use pil2_stark_recurser::plonk2pil::r1cs_types::PlonkOptions;
use pil2_stark_recurser::plonk2pil::setups::blake3_wrap::wrap;
use pil2_stark_recurser::plonk2pil::{self, PlonkResult};
use pilfflonk_setup::command::{DEFAULT_MAX_Q_DEGREE, PROVING_KEY_DIR};
use pilfflonk_setup::solidity::VERIFIER_SOL_FILE;
use pilfflonk_setup::{run_setup_pilfflonk_with_external_fixed, ExternalFixedColumn, SetupPilfflonkOptions};
use proofman_common::hash_family::BLAKE3_WRAP_FAMILY;
use proofman_fields::Bn128 as Fr;

const FIELD_NAME: &str = "bn128";
const CURVE_NAME: &str = "BN128";
use proofman_pilfflonk::{CalldataLayout, FrBytes, JsonFile, PilfflonkGlobalInfo, Vkey};
use crate::types::stark_struct::{generate_stark_struct, StarkSettings};

/// The entries of `provingKeySnark/final/` that rapidsnark's PLONK and FFLONK setups wrote: their
/// zkey, snarkjs's verification key and snarkjs's Solidity verifiers. A pilfflonk setup removes
/// them once its own key is set up ([`set_up_removing_rapidsnark_keys`]).
const RAPIDSNARK_KEY_FILES: [&str; 4] = ["final.zkey", "final.verkey.json", "FflonkVerifier.sol", "PlonkVerifier.sol"];
/// plonk2pil's exec of the pilfflonk wrap's AIR in `provingKeySnark/final/`, beside its
/// `provingKey/` ([`PROVING_KEY_DIR`]).
const WRAP_EXEC_FILE: &str = "final.exec";

/// Configuration for the final SNARK setup.
pub struct SnarkSetupConfig<'a> {
    /// Build directory (must contain provingKey/{name}/vadcop_final/).
    pub build_dir: &'a str,
    /// Circuit name (from globalInfo.name).
    pub name: &'a str,
    /// Hash family (from globalInfo.hash): blake3, the only one with a final SNARK.
    pub hash: &'a str,
    /// Tool paths (same sources as recursive setup).
    pub circom_exec: &'a str,
    /// BN128 circuit library path (node_modules/stark-recurser/src/pil2circom/circuits.bn128).
    pub circuits_bn128_path: &'a str,
    /// Circomlib circuits path (node_modules/circomlib/circuits).
    pub circomlib_path: &'a str,
    pub recurser_circuits_path: &'a str,
    pub std_pil_path: &'a str,
    pub recurser_pil_path: &'a str,
    /// Directory containing BN128 fr.cpp/fr.asm and Makefile for the `final` SNARK witness library.
    /// Corresponds to `final_snark_circom/`
    pub final_snark_circom_helpers_dir: &'a str,
    /// Powers-of-tau (.ptau) file for the final SNARK's setup (required if !only_recursive_final).
    pub powers_of_tau: Option<&'a str>,
    /// What the generated verifier contract's `VERSION()` returns.
    pub contract_version: &'a str,
    /// Optional publics hash info JSON value.
    pub publics_info: Option<Value>,
    /// When true, only run the recursivef step and stop before the final SNARK.
    pub only_recursive_final: bool,
    /// pilfflonk's `--extra-muls`, instead of the wrap family's.
    pub extra_muls: Option<u64>,
    /// pilfflonk: the CUDA arch spec of the wrap's Q kernel (.exps.so).
    pub exps_arch: &'a str,
}

/// Run the final SNARK setup pipeline.
///
/// The recursivef is setup-recursivef's, in `provingKeySnark/recursivef/`; the final circuit verifies
/// it, and its pilfflonk key and Solidity verifiers are set up here.
pub fn gen_snark_setup(
    config: &SnarkSetupConfig<'_>,
    witness_tracker: &WitnessTracker,
    const_root: &[u64; 4],
) -> Result<()> {
    let build_dir = PathBuf::from(config.build_dir);
    let circom_dir = build_dir.join("circom");
    let build_path = build_dir.join("build");
    let pil_dir = build_dir.join("pil");
    let snark_dir = build_dir.join("provingKeySnark");

    fs::create_dir_all(&circom_dir)?;
    fs::create_dir_all(&build_path)?;
    fs::create_dir_all(&pil_dir)?;
    fs::create_dir_all(&snark_dir)?;

    // Write vadcop_final.verkey.json (copy of the incoming constRoot).
    let const_root_json: Vec<u64> = const_root.to_vec();
    fs::write(snark_dir.join("vadcop_final.verkey.json"), serde_json::to_string_pretty(&const_root_json)?)?;

    let recursivef_dir = snark_dir.join("recursivef");
    let path = recursivef_dir.join("recursivef.starkinfo.json");
    let starkinfo_rf_json = fs::read_to_string(&path).with_context(|| {
        format!("the {} key has no recursivef at {}: run `setup-recursivef` first", config.hash, path.display())
    })?;
    let verkey_rf_path = recursivef_dir.join("recursivef.verkey.json");

    if config.only_recursive_final {
        tracing::info!("only_recursive_final=true: skipping final SNARK setup");
        witness_tracker.await_all()?;
        return Ok(());
    }
    gen_final_snark(config, witness_tracker, const_root, &recursivef_dir, &verkey_rf_path, &starkinfo_rf_json)
}

/// The final circuit, the BN128 verifier of the blake3 recursivef at `recursivef_dir`, and its SNARK
/// key.
fn gen_final_snark(
    config: &SnarkSetupConfig<'_>,
    witness_tracker: &WitnessTracker,
    const_root: &[u64; 4],
    recursivef_dir: &Path,
    verkey_rf_path: &Path,
    starkinfo_rf_json: &str,
) -> Result<()> {
    let build_dir = PathBuf::from(config.build_dir);
    let circom_dir = build_dir.join("circom");
    let build_path = build_dir.join("build");
    let pil_dir = build_dir.join("pil");
    let snark_dir = build_dir.join("provingKeySnark");

    // ── Phase 2: final SNARK ──────────────────────────────────────────────────
    let final_dir = snark_dir.join("final");
    fs::create_dir_all(&final_dir)?;

    let rf_const_root_json: Value = serde_json::from_str(
        &fs::read_to_string(verkey_rf_path)
            .with_context(|| format!("Failed to read recursivef.verkey.json: {}", verkey_rf_path.display()))?,
    )?;
    // A Goldilocks root: four u64, which a JSON array may hold as numbers or strings.
    let rf_const_root_str: [String; 4] = rf_const_root_json
        .as_array()
        .filter(|arr| arr.len() == 4)
        .map(|arr| std::array::from_fn(|i| arr[i].to_string().trim_matches('"').to_string()))
        .with_context(|| format!("recursivef.verkey.json is not a root of four elements: {rf_const_root_json}"))?;

    let starkinfo_rf_val: Value = serde_json::from_str(starkinfo_rf_json)?;
    let verifierinfo_json_path = recursivef_dir.join("recursivef.verifierinfo.json");
    let verifierinfo_rf_val: Value =
        serde_json::from_str(&fs::read_to_string(&verifierinfo_json_path).with_context(|| {
            format!("Failed to read recursivef.verifierinfo.json: {}", verifierinfo_json_path.display())
        })?)?;

    // pil2circom: generate recursivef.verifier.circom (verkeyInput=false for final).
    let verifier_name_final = "recursivef.verifier.circom";
    let pil2circom_opts_final = Pil2CircomOptions {
        skip_main: true,
        verkey_input: false,
        enable_input: false,
        input_challenges: false,
        hash: config.hash.to_string(),
    };
    let verifier_circom_final =
        pil2circom_bn128_blake3(&rf_const_root_str, &starkinfo_rf_val, &verifierinfo_rf_val, &pil2circom_opts_final)
            .context("pil2circom failed for final")?;
    fs::write(circom_dir.join(verifier_name_final), &verifier_circom_final)?;

    // gen_circom: generate final.circom using final.circom.ejs template.
    let publics_vec: Vec<Value> =
        if let Some(ref pi) = config.publics_info { vec![pi.clone()] } else { vec![Value::Null] };
    // The snark final circuit wraps a single recursivef proof: the template never reads
    // `agg_arity`, and 0 is rejected outright by `gen_recursive2`.
    let gen_opts_final = GenCircomOptions {
        airgroup_id: None,
        has_compressor: false,
        has_recursion: false,
        is_final: true,
        agg_arity: 0,
        batch_size: 1,
    };
    let gen_input_final = GenCircomInput {
        template_name: "src/recursion/templates/final.circom.ejs",
        stark_infos: std::slice::from_ref(&starkinfo_rf_val),
        vadcop_info: &Value::Null,
        verifier_filenames: &[verifier_name_final.to_string()],
        basic_verification_keys: &[],
        agg_verification_keys: &[],
        publics: &publics_vec,
        options: &gen_opts_final,
    };
    let circom_final = gen_circom(&gen_input_final).context("gen_circom failed for final")?;
    let circom_final_path = circom_dir.join("final.circom");
    fs::write(&circom_final_path, &circom_final)?;

    // Compile final over the curve's Fr (circom's default prime is bn128).
    tracing::info!("Compiling final...");
    let compile_final = std::process::Command::new(config.circom_exec)
        .args([
            "--O1",
            "--prime",
            FIELD_NAME,
            "--r1cs",
            "--inspect",
            "--wasm",
            "--c",
            "--verbose",
            "-l",
            config.recurser_circuits_path,
            "-l",
            config.circuits_bn128_path,
            "-l",
            config.circomlib_path,
        ])
        .arg(circom_final_path.to_str().unwrap())
        .arg("-o")
        .arg(build_path.to_str().unwrap())
        .output()
        .context("Failed to execute circom for final")?;
    if !compile_final.status.success() {
        bail!("Circom compilation failed for final: {}", String::from_utf8_lossy(&compile_final.stderr));
    }

    // Copy .dat file.
    let dat_src_final = build_path.join("final_cpp").join("final.dat");
    if dat_src_final.exists() {
        fs::copy(&dat_src_final, final_dir.join("final.dat"))?;
    }

    let r1cs_final = build_path.join("final.r1cs");
    if !r1cs_final.exists() {
        bail!("final.r1cs not found at {}: circom compilation may have failed", r1cs_final.display());
    }

    // Copies an earlier setup made beside the final circuit, when the recursivef was elsewhere.
    for stale in ["recursivef.starkinfo.json", "recursivef.verkey.json"].map(|f| final_dir.join(f)) {
        if stale.exists() {
            fs::remove_file(stale)?;
        }
    }

    set_up_removing_rapidsnark_keys(&final_dir, || {
        let mut family = WrapFamily::BLAKE3;
        family.extra_muls = config.extra_muls.unwrap_or(family.extra_muls);
        gen_pilfflonk_key(config, witness_tracker, &build_path, &pil_dir, &final_dir, const_root, &family)
    })?;

    // Write publics_info.json if provided.
    if let Some(ref pi) = config.publics_info {
        fs::write(snark_dir.join("publics_info.json"), serde_json::to_string_pretty(pi)?)?;
    }

    tracing::info!("Final SNARK setup complete");
    Ok(())
}

/// The tools and paths [`gen_recursivef_setup`] needs, from setup-snark's or setup-recursivef's.
pub struct RecursivefSetupConfig<'a> {
    pub build_dir: &'a str,
    pub hash: &'a str,
    pub circom_exec: &'a str,
    pub circuits_gl_path: &'a str,
    pub recurser_circuits_path: &'a str,
    pub std_pil_path: &'a str,
    pub recurser_pil_path: &'a str,
    pub circom_helpers_dir: &'a str,
}

/// The recursivef, the STARK that verifies one vadcop_final proof of root `const_root` (an input
/// of the circuit, a public of its proof), set up in `recursivef_dir` with the stark struct of
/// `settings`: its circom verifier, its AIR (plonk2pil's "aggregation", at `blake3_lanes` for a
/// blake3 key, None for the family's default) and every file its prover reads. Returns its
/// starkinfo, as JSON.
#[allow(clippy::too_many_arguments)]
pub fn gen_recursivef_setup(
    config: &RecursivefSetupConfig<'_>,
    witness_tracker: &WitnessTracker,
    const_root: &[u64; 4],
    stark_info: &Value,
    verifier_info: &Value,
    recursivef_dir: &Path,
    settings: &StarkSettings,
    blake3_lanes: Option<usize>,
) -> Result<String> {
    let build_dir = PathBuf::from(config.build_dir);
    let circom_dir = build_dir.join("circom");
    let build_path = build_dir.join("build");
    let pil_dir = build_dir.join("pil");
    fs::create_dir_all(&circom_dir)?;
    fs::create_dir_all(&build_path)?;
    fs::create_dir_all(&pil_dir)?;
    fs::create_dir_all(recursivef_dir)?;

    let const_root_str: [String; 4] =
        [const_root[0].to_string(), const_root[1].to_string(), const_root[2].to_string(), const_root[3].to_string()];

    // pil2circom: generate vadcop_final.verifier.circom
    let verifier_name_rf = "vadcop_final.verifier.circom";
    let pil2circom_opts = Pil2CircomOptions {
        skip_main: true,
        verkey_input: true,
        enable_input: false,
        input_challenges: false,
        hash: config.hash.to_string(),
    };
    let verifier_circom_rf = pil2circom(&const_root_str, stark_info, verifier_info, &pil2circom_opts)
        .context("pil2circom failed for recursivef")?;
    fs::write(circom_dir.join(verifier_name_rf), &verifier_circom_rf)?;

    // gen_circom: generate recursivef.circom using the recursivef.circom.ejs template.
    // basic_vk = [[constRoot]] (one airgroup, one air with the vadcop_final constRoot)
    // recursivef wraps a single proof: the template never reads `agg_arity`, and 0 is
    // rejected outright by `gen_recursive2`.
    let gen_opts_rf = GenCircomOptions {
        airgroup_id: None,
        has_compressor: false,
        has_recursion: false,
        is_final: false,
        agg_arity: 0,
        batch_size: 1,
    };
    let rf_basic_vk: Vec<Vec<Vec<String>>> = vec![vec![const_root_str.to_vec()]];
    let gen_input_rf = GenCircomInput {
        template_name: "src/recursion/templates/recursivef.circom.ejs",
        stark_infos: std::slice::from_ref(stark_info),
        vadcop_info: &Value::Null,
        verifier_filenames: &[verifier_name_rf.to_string()],
        basic_verification_keys: &rf_basic_vk,
        agg_verification_keys: &[],
        publics: &[],
        options: &gen_opts_rf,
    };
    let circom_rf = gen_circom(&gen_input_rf).context("gen_circom failed for recursivef")?;
    let circom_rf_path = circom_dir.join("recursivef.circom");
    fs::write(&circom_rf_path, &circom_rf)?;

    // Compile recursivef with GL circuits (prime goldilocks).
    tracing::info!("Compiling recursivef...");
    let compile_rf = std::process::Command::new(config.circom_exec)
        .args([
            "--O2",
            "--r1cs",
            "--prime",
            "goldilocks",
            "--c",
            "--verbose",
            "-l",
            config.recurser_circuits_path,
            "-l",
            config.circuits_gl_path,
        ])
        .arg(circom_rf_path.to_str().unwrap())
        .arg("-o")
        .arg(build_path.to_str().unwrap())
        .output()
        .context("Failed to execute circom for recursivef")?;
    if !compile_rf.status.success() {
        bail!("Circom compilation failed for recursivef: {}", String::from_utf8_lossy(&compile_rf.stderr));
    }

    // Copy .dat file from build to provingKeySnark/recursivef/.
    let dat_src_rf = build_path.join("recursivef_cpp").join("recursivef.dat");
    if dat_src_rf.exists() {
        fs::copy(&dat_src_rf, recursivef_dir.join("recursivef.dat"))?;
    }

    // Generate witness library (background).
    witness_tracker.run_witness_library_generation(
        config.build_dir,
        recursivef_dir.to_str().unwrap_or(""),
        "recursivef",
        "recursivef",
        config.circom_helpers_dir,
    );

    // plonk2pil → PIL → compile PIL.
    let r1cs_rf = build_path.join("recursivef.r1cs");
    let r1cs_data_rf =
        fs::read(&r1cs_rf).with_context(|| format!("Failed to read recursivef.r1cs: {}", r1cs_rf.display()))?;
    let plonk_opts_rf = PlonkOptions {
        airgroup_name: Some("Recursivef".to_string()),
        // blake3's follows its blowup, as the compressed final's does.
        max_constraint_degree: settings
            .initial_blowup_factor
            .filter(|_| config.hash == "blake3")
            .map(proofman_common::hash_family::max_constraint_degree_for_blowup),
        hash_id: config.hash.to_string(),
        merge_copies: true,
        blake3_lanes,
        min_n_bits: None,
    };
    let _span = tracing::info_span!("stage", t = "recursivef").entered();
    let plonk_rf = plonk2pil::plonk2pil(&r1cs_data_rf, "aggregation", &plonk_opts_rf)
        .context("plonk2pil failed for recursivef")?;

    // Write fixed pols binary.
    let fixed_bin_rf = build_path.join("recursivef.fixed.bin");
    let fixed_info_rf: Vec<(String, Vec<u32>, Vec<u64>)> =
        plonk_rf.fixed_pols.iter().map(|fp| (fp.name.clone(), vec![fp.index as u32], fp.values.clone())).collect();
    fixed_cols::write_fixed_pols_bin(
        fixed_bin_rf.to_str().unwrap(),
        &plonk_rf.airgroup_name,
        &plonk_rf.air_name,
        1u64 << plonk_rf.n_bits,
        &fixed_info_rf,
    )?;

    let pil_rf = pil_dir.join("recursivef.pil");
    fs::write(&pil_rf, &plonk_rf.pil_str)?;

    write_exec(&recursivef_dir.join("recursivef.exec"), &plonk_rf.exec)?;

    let pilout_rf = build_path.join("recursivef.pilout");
    compile_pil(pil_rf.to_str().unwrap(), pilout_rf.to_str().unwrap(), config.std_pil_path, config.recurser_pil_path)?;

    // pil_info with BN128 stark struct.
    let proxy_rf = PilOutProxy::new(pilout_rf.to_str().unwrap_or(""))
        .map_err(|e| anyhow::anyhow!("Failed to load recursivef pilout: {}", e))?;
    let pilout_inner = &proxy_rf.pilout;
    if pilout_inner.air_groups.is_empty() || pilout_inner.air_groups[0].airs.is_empty() {
        bail!("recursivef pilout has no AIR groups");
    }
    let air_rf = &pilout_inner.air_groups[0].airs[0];
    let n_bits_rf = {
        let nr = air_rf.num_rows.unwrap_or(0) as usize;
        if nr > 0 {
            (nr as f64).log2() as usize
        } else {
            plonk_rf.n_bits
        }
    };

    let stark_struct_rf = generate_stark_struct(settings, n_bits_rf, config.hash);

    let pil_result_rf = crate::pil::info::pil_info(pilout_inner, 0, 0, &stark_struct_rf, &Default::default())?;

    // Build starkinfo output.
    let opening_points_rf = crate::output::stark_info::collect_opening_points(&pil_result_rf.setup);
    let ldt = crate::output::stark_info::solve_low_degree_test(
        &stark_struct_rf,
        pil_result_rf.pil_code.fri_batch_size.max(1) as u64,
    );

    let starkinfo_rf = crate::output::stark_info::build_starkinfo_output(
        &pil_result_rf.setup,
        &stark_struct_rf,
        &pil_result_rf.pil_code,
        &opening_points_rf,
        &ldt,
        0,
        0,
        None,
        "Recursivef",
        pil_result_rf.c_exp_id,
        pil_result_rf.deep_exp_id,
        pil_result_rf.q_deg,
    );
    tracing::info!("Circuit 'recursivef' low-degree test: {}", starkinfo_rf.stark_struct.low_degree_test.describe());
    let starkinfo_rf_json = crate::output::json::to_json_string(&starkinfo_rf)?;
    let starkinfo_rf_path = recursivef_dir.join("recursivef.starkinfo.json");
    fs::write(&starkinfo_rf_path, &starkinfo_rf_json)?;

    let verifier_info_rf = &pil_result_rf.pil_code.verifier_info;
    let expressions_info_rf = &pil_result_rf.pil_code.expressions_info;

    fs::write(
        recursivef_dir.join("recursivef.verifierinfo.json"),
        crate::output::json::to_json_string(verifier_info_rf)?,
    )?;
    fs::write(
        recursivef_dir.join("recursivef.expressionsinfo.json"),
        crate::output::json::to_json_string(expressions_info_rf)?,
    )?;

    // Write const file.
    let const_rf = recursivef_dir.join("recursivef.const");
    {
        let plonk_values = fixed_cols::reorder_plonk_pols_for_pilout(&plonk_rf.fixed_pols, &pilout_inner.symbols, 0, 0);
        fixed_cols::write_const_file(const_rf.to_str().unwrap(), air_rf, &plonk_values)?;
    }

    // Compute const tree (bctree) for recursivef.
    tracing::info!("Computing constant tree for recursivef...");
    let verkey_rf_path = recursivef_dir.join("recursivef.verkey.json");
    let rf_const_root = bctree::compute_const_tree(
        const_rf.to_str().unwrap(),
        starkinfo_rf_path.to_str().unwrap(),
        verkey_rf_path.to_str().unwrap(),
    )?;
    let mut verkey_bin_rf = Vec::with_capacity(32);
    for &v in rf_const_root.iter() {
        verkey_bin_rf.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(recursivef_dir.join("recursivef.verkey.bin"), &verkey_bin_rf)?;

    // Write bin files.
    let si_val_rf: Value = serde_json::from_str(&starkinfo_rf_json)?;
    let si_loaded_rf = crate::types::stark_info::StarkInfo::from_json(&si_val_rf)?;
    let ei_rf = crate::types::stark_info::ExpressionsInfo::try_from(expressions_info_rf)?;
    crate::io::bin_file::write_expressions_bin_file(
        recursivef_dir.join("recursivef.bin").to_str().unwrap(),
        &si_loaded_rf,
        &ei_rf,
    )?;
    let vi_rf_loaded = crate::types::stark_info::VerifierInfo::try_from(verifier_info_rf)?;
    crate::io::bin_file::write_verifier_expressions_bin_file(
        recursivef_dir.join("recursivef.verifier.bin").to_str().unwrap(),
        &si_loaded_rf,
        &vi_rf_loaded,
    )?;

    Ok(starkinfo_rf_json)
}

/// Sets the key up in `final_dir`, `provingKeySnark/final/`, with `set_up`, and only once it is
/// set up removes a PLONK or FFLONK setup's key there ([`remove_rapidsnark_keys`]): a setup that
/// fails leaves it as it was.
fn set_up_removing_rapidsnark_keys(final_dir: &Path, set_up: impl FnOnce() -> Result<()>) -> Result<()> {
    set_up()?;
    remove_rapidsnark_keys(final_dir)
}

/// Removes from `final_dir`, `provingKeySnark/final/`, the [`RAPIDSNARK_KEY_FILES`] an earlier PLONK
/// or FFLONK setup wrote, each logged, and nothing else: prove-snark refuses a `final.zkey`
/// (`FinalSnarkKey::find`). A symlink is removed, not what it points to.
fn remove_rapidsnark_keys(final_dir: &Path) -> Result<()> {
    for file in RAPIDSNARK_KEY_FILES {
        let path = final_dir.join(file);
        let is_dir = match fs::symlink_metadata(&path) {
            Ok(metadata) => metadata.is_dir(),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(e).with_context(|| format!("Failed to read {}", path.display())),
        };
        if is_dir { fs::remove_dir_all(&path) } else { fs::remove_file(&path) }
            .with_context(|| format!("Failed to remove {}, of a PLONK or FFLONK setup", path.display()))?;
        tracing::info!("Removed {}, of a PLONK or FFLONK setup", path.display());
    }
    Ok(())
}

/// The pilfflonk key of the final circuit, in `final_dir`, `provingKeySnark/final/`:
///
/// ```text
/// provingKeySnark/final/
/// ├── final.so, final.dat    the circuit's witness calculator
/// ├── final.exec             plonk2pil's BN128 exec (version 3): the AIR's stage-1 columns out of
/// │                          the circuit's witness
/// ├── provingKey/            what `setup-pilfflonk -b provingKeySnark/final --solidity` writes
/// │   │                      (pilfflonk/docs/formats.md#provingkey)
/// │   ├── pilout.globalInfo.json, pilout.globalConstraints.json
/// │   └── final/             the pilout's name
/// │       ├── pilfflonk/     pilfflonk.srs.bin, pilfflonk.vkey.json, pilfflonk.verifier.sol
/// │       └── Wrap/airs/Wrap/air/
/// │                          Wrap.{const, pilfflonkinfo.json, expressionsinfo.json,
/// │                                verifierinfo.json, bin, verkey.json}
/// ├── <Name>Verifier.sol     the project's verifier, which imports pilfflonk.verifier.sol from
/// │                          provingKey/ and extends its PilfflonkVerifier
/// └── I<Name>Verifier.sol    its interface
/// ```
///
/// `final.so`, `final.dat` and `final.exec` are the files `pilfflonk-wrap-witness` computes the
/// wrap's witness from, as `WrapArtifacts::with_stem` names them for the stem
/// `provingKeySnark/final/final`. The AIR's PIL and pilout stay beside the recursivef's, in
/// `pil/final.pil` and `build/final.pilout` ([`set_up_wrap_air`]). The witness library is built
/// while the key is, and `--powers-of-tau` is required; the setup refuses
/// one with fewer powers than the layout needs.
fn gen_pilfflonk_key(
    config: &SnarkSetupConfig<'_>,
    witness_tracker: &WitnessTracker,
    build_path: &Path,
    pil_dir: &Path,
    final_dir: &Path,
    const_root: &[u64; 4],
    family: &WrapFamily,
) -> Result<()> {
    let powers_of_tau = required_powers_of_tau(config)?;
    run_final_witness_library_generation(config, witness_tracker, final_dir);

    let files = WrapAirFiles {
        pil: pil_dir.join("final.pil"),
        pilout: build_path.join("final.pilout"),
        exec: final_dir.join(WRAP_EXEC_FILE),
    };
    let includes = [config.recurser_pil_path.to_string(), config.std_pil_path.to_string()];
    let key = set_up_wrap_air(
        &build_path.join("final.r1cs"),
        &files,
        &includes,
        Path::new(powers_of_tau),
        final_dir,
        family,
    )?;
    gen_wrap_exps(&final_dir.join(PROVING_KEY_DIR), config.exps_arch);
    let verifier = key.snark_verifier()?;

    witness_tracker.await_all()?;
    write_project_verifier(config, final_dir, const_root, &verifier)
}

/// The wrap's Q kernel (`<air>.exps.so`), as `setup --gen-exps` makes the recursion's: without it the
/// GPU interprets Q (measured 0.24 s against 0.12 s a proof on the blake3 wrap).
fn gen_wrap_exps(proving_key: &Path, archspec: &str) {
    if !crate::commands::setup::nvcc_present() {
        tracing::warn!("nvcc not found: the wrap's Q stays on the GPU's interpreter (gen-exps makes its kernel)");
        return;
    }
    match proofman_exps_codegen::generate_all(proving_key, &crate::commands::setup::exps_config(archspec)) {
        Ok(summary) => tracing::info!("the wrap's Q kernel: {summary:?}"),
        Err(e) => tracing::error!("the wrap's Q kernel codegen failed (it stays on the interpreter): {e:#}"),
    }
}

/// The plonk2pil family of the pilfflonk wrap's AIR, and the knobs its pilfflonk setup takes.
struct WrapFamily {
    hash_id: &'static str,
    max_constraint_degree: usize,
    extra_muls: u64,
}

impl WrapFamily {
    /// The final circuit of a blake3 key ([`wrap`]).
    const BLAKE3: Self = Self {
        hash_id: BLAKE3_WRAP_FAMILY,
        max_constraint_degree: wrap::MAX_CONSTRAINT_DEGREE,
        extra_muls: wrap::EXTRA_MULS,
    };
}

/// The files of the pilfflonk wrap of a circuit ([`set_up_wrap_air`]).
struct WrapAirFiles {
    /// plonk2pil's PIL of the AIR.
    pil: PathBuf,
    /// The PIL's pilout. Its stem is the pilout's name, which names the key's directory in
    /// `provingKey/`.
    pilout: PathBuf,
    /// plonk2pil's exec of the AIR, over BN128.
    exec: PathBuf,
}

/// The pilfflonk key [`set_up_wrap_air`] writes: its globalInfo, which names its files, and its
/// vkey.
struct WrapKey {
    global_info: PilfflonkGlobalInfo,
    vkey: Vkey,
}

impl WrapKey {
    /// The key's Solidity verifier, as the project's verifier beside `provingKey/` extends it:
    /// `pilfflonk.verifier.sol` by its path from there, and the words of the proof its `verifyProof`
    /// takes (pilfflonk/docs/formats.md#calldata). The project's verifier hands it one public, the
    /// final circuit's publics hash, and a vkey of any other number is refused.
    fn snark_verifier(&self) -> Result<SnarkVerifier> {
        ensure!(
            self.vkey.n_public == 1,
            "the pilfflonk vkey has {} publics, and the final circuit has one, its publics hash",
            self.vkey.n_public
        );
        let source = self.global_info.backend_dir(Path::new(PROVING_KEY_DIR)).join(VERIFIER_SOL_FILE);
        Ok(SnarkVerifier::Pilfflonk {
            source: format!("./{}", source.display()),
            words: CalldataLayout::of(&self.vkey).words(),
        })
    }
}

/// Sets up the AIR plonk2pil makes of the circuit `r1cs`, over BN128, for pilfflonk, writing
/// `files` and `provingKey/` under `key_dir`:
/// 1. plonk2pil lays out the r1cs in `family` ([`BLAKE3_WRAP_FAMILY`]: blake3 blocks, range
///    checks and PLONK rows), and its PIL and exec are written. The PIL has the std group its buses'
///    terms to the family's degree, [`wrap::MAX_CONSTRAINT_DEGREE`];
/// 2. pil2com compiles the PIL over BN128, with `includes` (plonk2pil's PIL and the std):
///    `--field bn128`, which only a pil2com that has `--field` takes (`PIL2C_EXEC`,
///    pilfflonk/docs/README.md#compile-pil). One that ignores it compiles over Goldilocks, and the
///    setup refuses the pilout, saying so;
/// 3. setup-pilfflonk sets the pilout up with plonk2pil's fixed columns, which the pilout declares
///    `#pragma fixed_external`, at the family's knobs, and writes its Solidity verifier. It refuses
///    a ptau with fewer powers `[τ^i]₁` than the layout's largest degree, saying how many it holds
///    and how many it needs, before it writes any file of the key.
fn set_up_wrap_air(
    r1cs: &Path,
    files: &WrapAirFiles,
    includes: &[String],
    powers_of_tau: &Path,
    key_dir: &Path,
    family: &WrapFamily,
) -> Result<WrapKey> {
    tracing::info!("plonk2pil: the {} wrap of {}...", family.hash_id, r1cs.display());
    let r1cs_data = fs::read(r1cs).with_context(|| format!("Failed to read {}", r1cs.display()))?;
    let options = PlonkOptions { hash_id: family.hash_id.into(), ..Default::default() };
    let PlonkResult::<Fr> { exec, pil_str, fixed_pols, .. } = plonk2pil::plonk2pil(&r1cs_data, "wrap", &options)
        .with_context(|| format!("plonk2pil failed for {}", r1cs.display()))?;
    drop(r1cs_data);
    fs::write(&files.pil, pil_str)?;
    write_exec(&files.exec, &exec)?;
    drop(exec);

    tracing::info!("Compiling {} over {CURVE_NAME}...", files.pil.display());
    run_compile_pil(&CompilePilOptions {
        pil_path: files.pil.to_string_lossy().into_owned(),
        output_path: files.pilout.to_string_lossy().into_owned(),
        include_paths: includes.to_vec(),
        field: Some(FIELD_NAME.to_string()),
        ..Default::default()
    })?;

    tracing::info!("Running the pilfflonk setup of {}...", files.pilout.display());
    let setup = SetupPilfflonkOptions {
        airout_path: files.pilout.clone(),
        build_dir: key_dir.to_path_buf(),
        powers_of_tau: powers_of_tau.to_path_buf(),
        max_constraint_degree: family.max_constraint_degree as u64,
        extra_muls: family.extra_muls,
        max_q_degree: DEFAULT_MAX_Q_DEGREE,
        no_packing: false,
        solidity: true,
    };
    let external = fixed_pols
        .into_iter()
        .map(|p| ExternalFixedColumn {
            name: p.name,
            index: p.index,
            values: p.values.into_iter().map(FrBytes::from).collect(),
        })
        .collect();
    run_setup_pilfflonk_with_external_fixed(&setup, external)?;

    let proving_key = key_dir.join(PROVING_KEY_DIR);
    let global_info = PilfflonkGlobalInfo::from_proving_key(&proving_key)?;
    let vkey = Vkey::read(&global_info.vkey_path(&proving_key))?;
    Ok(WrapKey { global_info, vkey })
}

/// The `--powers-of-tau` of the final SNARK's setup, which every protocol requires, if there is a
/// file there.
fn required_powers_of_tau<'a>(config: &SnarkSetupConfig<'a>) -> Result<&'a str> {
    let powers_of_tau =
        config.powers_of_tau.ok_or_else(|| anyhow::anyhow!("--powers-of-tau is required for final SNARK setup"))?;
    if !Path::new(powers_of_tau).exists() {
        bail!("powers-of-tau file not found: {}", powers_of_tau);
    }
    Ok(powers_of_tau)
}

/// Writes plonk2pil's exec buffer at `path`, its words little-endian
/// (`proofman_common::exec_format`).
fn write_exec(path: &Path, words: &[u64]) -> Result<()> {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    fs::write(path, bytes).with_context(|| format!("Failed to write {}", path.display()))
}

/// The project's Solidity verifier, `<Name>Verifier.sol`, which extends `verifier`, and its
/// interface, `I<Name>Verifier.sol`, in `final_dir` (pure Rust — no Node.js required).
fn write_project_verifier(
    config: &SnarkSetupConfig<'_>,
    final_dir: &Path,
    const_root: &[u64; 4],
    verifier: &SnarkVerifier,
) -> Result<()> {
    tracing::info!("Generating {} Solidity verifier...", config.name);
    let publics_ref = config.publics_info.as_ref();
    let camel = {
        let mut c = config.name.chars();
        match c.next() {
            None => String::new(),
            Some(f) => f.to_uppercase().to_string() + c.as_str(),
        }
    };
    let sol = gen_solidity(config.name, config.contract_version, const_root, publics_ref, verifier);
    let isol = gen_iverifier(config.name, publics_ref, verifier);
    fs::write(final_dir.join(format!("{camel}Verifier.sol")), sol)?;
    fs::write(final_dir.join(format!("I{camel}Verifier.sol")), isol)?;
    Ok(())
}

/// Launch the build of the final circuit's witness library, `final.so`, in the background. The
/// circuit is BN128-based and requires fr.cpp/fr.asm: it takes the dedicated final_snark_circom
/// helpers dir, not the goldilocks circom one.
fn run_final_witness_library_generation(
    config: &SnarkSetupConfig<'_>,
    witness_tracker: &WitnessTracker,
    final_dir: &Path,
) {
    witness_tracker.run_witness_library_generation(
        config.build_dir,
        final_dir.to_str().unwrap_or(""),
        "final",
        "final",
        config.final_snark_circom_helpers_dir,
    );
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::BTreeMap;
    use std::process::Command;

    use pilfflonk_setup::layout::max_degree;
    use proofman_common::exec_format::{
        ExecFile, BLAKE3_WRAP_BLOCK_ROWS, BLAKE3_WRAP_CHUNK_BAND_KIND, BLAKE3_WRAP_NODE_BAND_KIND,
        BLAKE3_WRAP_PARENT_BAND_KIND, BLAKE3_WRAP_RANGE_CHECK_BAND_KIND, EXEC_FORMAT_VERSION_WIDE,
    };
    use proofman_pilfflonk::{AirFile, PilfflonkInfo, SetupParams, WitnessShape};

    use super::*;
    use crate::ptau;

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    /// The exec at `exec` is the blake3 wrap's, over BN128 (version 3): `n_blocks` blake3 blocks
    /// and `n_range_rows` range-check rows its gate bands, in no more rows than the AIR of the key at
    /// `proving_key` has, and in no more columns than its stage 1.
    pub(crate) fn assert_exec_gathers_the_air_columns(
        exec: &Path,
        proving_key: &Path,
        n_blocks: usize,
        n_range_rows: usize,
    ) {
        let exec = ExecFile::<Fr>::read(exec).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(exec.layout.version(), EXEC_FORMAT_VERSION_WIDE);
        assert_eq!(exec.layout.coef_words(), 4);
        assert_eq!(exec.band_aux, BLAKE3_WRAP_BLOCK_ROWS as u64, "the band section's aux word, a block's rows");
        let count = |kinds: &[u64]| exec.bands.iter().filter(|band| kinds.contains(&band.kind)).count();
        let block_kinds = [BLAKE3_WRAP_NODE_BAND_KIND, BLAKE3_WRAP_CHUNK_BAND_KIND, BLAKE3_WRAP_PARENT_BAND_KIND];
        assert_eq!(count(&block_kinds), n_blocks, "blake3 block bands");
        assert_eq!(count(&[BLAKE3_WRAP_RANGE_CHECK_BAND_KIND]), n_range_rows, "range-check bands");
        assert_eq!(exec.bands.len(), n_blocks + n_range_rows, "a gate band of no blake3 wrap kind");
        let global_info = PilfflonkGlobalInfo::from_proving_key(proving_key).unwrap();
        let info_path = global_info.air_file(proving_key, 0, 0, AirFile::PilfflonkInfo).unwrap();
        let info = PilfflonkInfo::read(&info_path).unwrap();
        let shape = WitnessShape::from_proving_key(&global_info, &[&info]).unwrap();
        let air = shape.airs()[0];
        assert!(exec.layout.map_cols() <= air.n_cols, "{} columns of {}", exec.layout.map_cols(), air.n_cols);
        assert!(exec.layout.map_rows() <= 1 << air.n_bits, "{} rows of 2^{}", exec.layout.map_rows(), air.n_bits);
    }

    /// The key whose globalInfo is `global_info` was set up at the blake3 wrap's knobs, as
    /// [`set_up_wrap_air`] sets it up: its degree search up to [`wrap::MAX_CONSTRAINT_DEGREE`],
    /// [`wrap::EXTRA_MULS`], and `Q` whole.
    pub(crate) fn assert_set_up_at_the_family_knobs(global_info: &PilfflonkGlobalInfo) {
        let knobs = SetupParams {
            max_constraint_degree: wrap::MAX_CONSTRAINT_DEGREE as u64,
            extra_muls: wrap::EXTRA_MULS,
            max_q_degree: DEFAULT_MAX_Q_DEGREE,
            packing: true,
        };
        assert_eq!(global_info.setup_params, knobs, "the wrap family's knobs");
    }

    /// A fresh directory `name` under the temporary directory, for this process.
    fn fresh_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Every entry under `dir`, by its path from there, with its text (`None` for a directory).
    fn entries(dir: &Path) -> BTreeMap<PathBuf, Option<String>> {
        let mut entries = BTreeMap::new();
        let mut pending = vec![dir.to_path_buf()];
        while let Some(current) = pending.pop() {
            for entry in fs::read_dir(&current).unwrap() {
                let path = entry.unwrap().path();
                let relative = path.strip_prefix(dir).unwrap().to_path_buf();
                if fs::symlink_metadata(&path).unwrap().is_dir() {
                    entries.insert(relative, None);
                    pending.push(path);
                } else {
                    entries.insert(relative, Some(fs::read_to_string(&path).unwrap()));
                }
            }
        }
        entries
    }

    /// A `provingKeySnark/final/` in `dir` with a pilfflonk key and a PLONK or FFLONK setup's, the
    /// files every setup writes, and files of no setup with names like a key's: each file holds its
    /// name.
    fn write_final_dir_of_every_key(dir: &Path) {
        for subdir in ["provingKey/final/pilfflonk", "provingKey.old"] {
            fs::create_dir_all(dir.join(subdir)).unwrap();
        }
        for file in [
            // FFLONK's and PLONK's keys.
            "final.zkey",
            "final.verkey.json",
            "FflonkVerifier.sol",
            "PlonkVerifier.sol",
            // pilfflonk's.
            "final.exec",
            "provingKey/pilout.globalInfo.json",
            "provingKey/final/pilfflonk/pilfflonk.vkey.json",
            // Every setup's.
            "final.so",
            "final.dat",
            "FibonacciSquareVerifier.sol",
            "IFibonacciSquareVerifier.sol",
            // No setup's.
            "final.zkey.bak",
            "provingKey.old/pilout.globalInfo.json",
            "notes.txt",
        ] {
            fs::write(dir.join(file), file).unwrap();
        }
    }

    /// A setup in a `provingKeySnark/final/` that holds a PLONK or FFLONK setup's key beside its own
    /// removes exactly that key's entries, and leaves every other one as it was: its own key, the
    /// files every setup writes, and files of no setup. Run again, it removes nothing.
    #[test]
    fn a_setup_removes_the_rapidsnark_keys_and_nothing_else() {
        let removed = RAPIDSNARK_KEY_FILES;
        let dir = fresh_dir("snark_setup_rapidsnark_keys");
        write_final_dir_of_every_key(&dir);
        let before = entries(&dir);
        for entry in removed {
            assert!(before.contains_key(Path::new(entry)), "{entry} missing before the setup");
        }
        let kept: BTreeMap<_, _> =
            before.into_iter().filter(|(path, _)| !removed.iter().any(|entry| path.starts_with(entry))).collect();

        remove_rapidsnark_keys(&dir).unwrap();
        assert_eq!(entries(&dir), kept);
        remove_rapidsnark_keys(&dir).unwrap();
        assert_eq!(entries(&dir), kept, "run again");
        fs::remove_dir_all(&dir).unwrap();
    }

    /// A PLONK or FFLONK setup's key goes only once the key is set up: a setup that fails leaves
    /// every entry as it was, and one that succeeds finds them all while it runs.
    #[test]
    fn the_rapidsnark_keys_go_only_once_the_key_is_set_up() {
        let dir = fresh_dir("snark_setup_replacing_keys");
        write_final_dir_of_every_key(&dir);
        let before = entries(&dir);

        let failed = set_up_removing_rapidsnark_keys(&dir, || bail!("the key's setup failed"));
        assert!(format!("{:#}", failed.unwrap_err()).contains("the key's setup failed"));
        assert_eq!(entries(&dir), before, "a failed setup removed entries");

        set_up_removing_rapidsnark_keys(&dir, || {
            assert_eq!(entries(&dir), before, "entries removed before the key was set up");
            Ok(())
        })
        .unwrap();
        assert!(!dir.join("final.zkey").exists(), "the zkey is still there once the key is set up");
        fs::remove_dir_all(&dir).unwrap();
    }

    /// An entry of a PLONK or FFLONK setup's key that is a symlink is unlinked, and what it points to
    /// is kept; one of the pilfflonk key is kept as it is.
    #[cfg(unix)]
    #[test]
    fn a_symlinked_rapidsnark_key_is_unlinked_and_its_target_kept() {
        let dir = fresh_dir("snark_setup_symlinked_keys");
        let (final_dir, elsewhere) = (dir.join("final"), dir.join("elsewhere"));
        fs::create_dir_all(elsewhere.join("provingKey")).unwrap();
        fs::write(elsewhere.join("provingKey/pilout.globalInfo.json"), "{}").unwrap();
        fs::write(elsewhere.join("final.zkey"), "zkey").unwrap();
        fs::create_dir_all(&final_dir).unwrap();
        for entry in ["provingKey", "final.zkey"] {
            std::os::unix::fs::symlink(elsewhere.join(entry), final_dir.join(entry)).unwrap();
        }
        let targets = entries(&elsewhere);
        let is_symlink = |entry: &str| fs::symlink_metadata(final_dir.join(entry)).map(|m| m.is_symlink()).ok();

        remove_rapidsnark_keys(&final_dir).unwrap();
        assert_eq!((is_symlink("provingKey"), is_symlink("final.zkey")), (Some(true), None));
        assert_eq!(entries(&elsewhere), targets);
        fs::remove_dir_all(&dir).unwrap();
    }

    /// `setup/stark-recurser/tests/fixtures/bn128/wrap.circom`: PLONK gates past a block of rows,
    /// and one public. Its r1cs, compiled for BN128 into `dir` with the committed circom.
    fn small_wrap_r1cs(dir: &Path) -> PathBuf {
        let root = repo_root();
        let circom = root.join("setup/circom").join(if cfg!(target_os = "macos") { "circom_mac" } else { "circom" });
        let out = Command::new(&circom)
            .args(["--O1", "--r1cs", "--prime", FIELD_NAME])
            .arg(root.join("setup/stark-recurser/tests/fixtures/bn128/wrap.circom"))
            .arg("-o")
            .arg(dir)
            .output()
            .unwrap_or_else(|e| panic!("run {}: {e}", circom.display()));
        assert!(out.status.success(), "circom failed:\n{}", String::from_utf8_lossy(&out.stderr));
        dir.join("wrap.r1cs")
    }

    /// The blake3 wrap of a small circuit, with no blake3 block nor range check: a ptau with fewer
    /// powers than the layout's largest degree is refused, saying how many it holds and how many it
    /// needs; with enough, the key is set up at the family's knobs, with its vkey, its Solidity
    /// verifier and the exec of its AIR.
    ///
    /// Needs `PIL2C_EXEC`, a pil2com that has `--field` (pilfflonk/docs/README.md#compile-pil);
    /// without it the test says so and passes.
    #[test]
    fn the_wrap_air_refuses_a_ptau_too_small_and_is_set_up_with_enough() {
        if std::env::var_os("PIL2C_EXEC").is_none() {
            eprintln!("skipped: PIL2C_EXEC does not name a pil2com that has `--field`");
            return;
        }
        let dir = std::env::temp_dir().join(format!("snark_setup_wrap_air_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let r1cs = small_wrap_r1cs(&dir);
        let files =
            WrapAirFiles { pil: dir.join("wrap.pil"), pilout: dir.join("wrap.pilout"), exec: dir.join("wrap.exec") };
        let root = repo_root();
        let includes = ["setup/stark-recurser/plonk2pil/pil", "pil2-components/lib/std/pil"]
            .map(|include| root.join(include).to_string_lossy().into_owned());

        // An official ptau cut down to 64 powers: none is that small.
        let small = dir.join("small.ptau");
        ptau::truncated_copy(&ptau::official(64), &small, 64);
        let refused = set_up_wrap_air(&r1cs, &files, &includes, &small, &dir.join("refused"), &WrapFamily::BLAKE3)
            .err()
            .expect("refused");
        let refused = format!("{refused:#}");
        assert!(refused.contains("holds 64 powers [τ^i]₁, fewer than the "), "{refused}");

        // The wrap has 2^17 rows at least: its key needs an official ptau of 2^21, if there is one.
        let needed: usize = refused
            .split("fewer than the ")
            .nth(1)
            .and_then(|rest| rest.split(' ').next())
            .and_then(|n| n.parse().ok())
            .unwrap_or_else(|| panic!("no requested powers in {refused}"));
        let Some(ptau) = (8..=28u32)
            .filter(|&power| ptau::g1_powers(power) >= needed)
            .map(|power| ptau::dir().join(ptau::file_name(power)))
            .find(|path| path.is_file())
        else {
            eprintln!("skipped the key: no official ptau of {needed} powers in {}", ptau::dir().display());
            fs::remove_dir_all(&dir).unwrap();
            return;
        };
        let key_dir = dir.join("key");
        let key = set_up_wrap_air(&r1cs, &files, &includes, &ptau, &key_dir, &WrapFamily::BLAKE3)
            .unwrap_or_else(|e| panic!("{e:#}"));
        assert_eq!(max_degree(&key.vkey.layout), needed as u64, "the degree the refusal named");

        assert_set_up_at_the_family_knobs(&key.global_info);
        assert_exec_gathers_the_air_columns(&files.exec, &key_dir.join(PROVING_KEY_DIR), 0, 0);
        assert_eq!(key.vkey.n_public, 1);
        let source = "./provingKey/wrap/pilfflonk/pilfflonk.verifier.sol";
        let words = CalldataLayout::of(&key.vkey).words();
        assert_eq!(key.snark_verifier().unwrap(), SnarkVerifier::Pilfflonk { source: source.into(), words });
        assert!(key_dir.join(source).is_file(), "{source} missing from {}", key_dir.display());
        fs::remove_dir_all(&dir).unwrap();
    }
}
