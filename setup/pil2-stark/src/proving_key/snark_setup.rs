//! Final SNARK setup: the pilfflonk key of the final circuit, the BN128 verifier of a blake3 key's
//! recursivef.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;

use pil2_stark_recurser::stark2circom::templates::{gen_solidity, gen_iverifier, SnarkVerifier};
use pil2_stark_recurser::stark2circom::{CircomGenOptions, CircuitTemplate, StarkVerifierOptions};
use crate::output::witness_gen::WitnessTracker;
use pil2_stark_recurser::plonk2pil::gen::layouts::{wrap_knobs, WrapKnobs};
use pil2_stark_recurser::plonk2pil::r1cs::types::PlonkOptions;
use pil2_stark_recurser::plonk2pil::{self, PlonkResult, SetupKind};
use pilfflonk_setup::command::{DEFAULT_MAX_Q_DEGREE, PROVING_KEY_DIR};
use pilfflonk_setup::solidity::VERIFIER_SOL_FILE;
use pilfflonk_setup::{run_setup_pilfflonk_with_external_fixed, ExternalFixedColumn, SetupPilfflonkOptions};
use proofman_common::hash_family::HashFamily;
use proofman_pilfflonk::curve::{Fr, FIELD_NAME, NAME as CURVE_NAME};
use proofman_pilfflonk::{CalldataLayout, FrBytes, JsonFile, PilfflonkGlobalInfo, Vkey};
use crate::commands::common::parse_root_strings;
use crate::proving_key::pipeline::steps::{check_plonk_result, compile_plonk_pil, Prime, Step, VerifierGen};
use crate::proving_key::pipeline::{self, kinds, kinds::RecursivefCfg, CircuitInput, PipelineCtx, Tools, VerifierInput};
use crate::types::stark_struct::StarkSettings;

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
    /// The proving key's family (globalInfo.hash): the recursivef must use it.
    pub hash: HashFamily,
    /// The Goldilocks recursion's tools; the final circuit swaps `circuits.gl` for the next two.
    pub tools: &'a Tools,
    /// The BN128 circuit library (`circuits.bn128`).
    pub circuits_bn128_path: &'a str,
    /// Circomlib circuits path (node_modules/circomlib/circuits).
    pub circomlib_path: &'a str,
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
    let build_path = build_dir.join("build");
    let pil_dir = build_dir.join("pil");
    let snark_dir = build_dir.join("provingKeySnark");
    let final_dir = snark_dir.join("final");

    // A Goldilocks root: four limbs.
    let rf_root: Value = serde_json::from_str(
        &fs::read_to_string(verkey_rf_path).with_context(|| format!("reading {}", verkey_rf_path.display()))?,
    )?;
    let rf_const_root = parse_root_strings(&rf_root).context("recursivef.verkey.json")?;
    let vi_path = recursivef_dir.join("recursivef.verifierinfo.json");
    let verifier_info: Value =
        serde_json::from_str(&fs::read_to_string(&vi_path).with_context(|| format!("reading {}", vi_path.display()))?)?;
    let stark_info: Value = serde_json::from_str(starkinfo_rf_json)?;

    // The final circuit: the recursivef's BN128 verifier and the publics hash, over the curve's Fr.
    let opts = StarkVerifierOptions {
        verkey_input: false,
        enable_input: false,
        input_challenges: false,
        fri_queries_batch_size: None,
        hash: config.hash,
    };
    let verifier = VerifierGen::Bn128Blake3(opts);
    let mut ctx = PipelineCtx::new(build_dir.clone(), final_dir.clone(), "final", config.hash);
    ctx.tools = Tools {
        libs: vec![
            config.tools.libs[0].clone(),
            config.circuits_bn128_path.to_string(),
            config.circomlib_path.to_string(),
        ],
        ..config.tools.clone()
    };
    ctx.verifiers = vec![VerifierInput {
        file: "recursivef.verifier.circom".into(),
        const_root: rf_const_root,
        stark_info: stark_info.clone(),
        verifier_info,
    }];
    // A single recursivef proof: the template never reads `agg_arity`.
    ctx.circuit_input = Some(CircuitInput {
        stark_infos: vec![stark_info],
        vadcop_info: Value::Null,
        basic_vk: vec![],
        agg_vk: vec![],
        publics: vec![config.publics_info.clone().unwrap_or(Value::Null)],
        opts: CircomGenOptions {
            airgroup_id: None,
            has_compressor: false,
            has_recursion: false,
            agg_arity: 0,
            batch_size: 1,
        },
    });
    let prologue = Step::CircomPrologue {
        verifier: Some(verifier),
        circom_template: Some(CircuitTemplate::Final),
        prime: Prime::Bn128,
    };
    pipeline::run(&[prologue], &mut ctx).context("the final circuit")?;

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
        let mut family = WrapFamily::of(config.hash);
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
    pub hash: HashFamily,
    pub tools: &'a Tools,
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
    let family = config.hash;
    let const_root_str: [String; 4] = const_root.map(|v| v.to_string());
    let mut ctx = PipelineCtx::new(config.build_dir.into(), recursivef_dir.to_path_buf(), "recursivef", family);
    ctx.tools = config.tools.clone();
    ctx.witness = Some(witness_tracker.clone());
    ctx.verifiers = vec![VerifierInput {
        file: "vadcop_final.verifier.circom".into(),
        const_root: const_root_str.clone(),
        stark_info: stark_info.clone(),
        verifier_info: verifier_info.clone(),
    }];
    // One airgroup, one air: the vadcop_final root. A single proof: the template never reads `agg_arity`.
    ctx.circuit_input = Some(CircuitInput {
        stark_infos: vec![stark_info.clone()],
        vadcop_info: Value::Null,
        basic_vk: vec![vec![const_root_str.to_vec()]],
        agg_vk: vec![],
        publics: vec![],
        opts: CircomGenOptions {
            airgroup_id: None,
            has_compressor: false,
            has_recursion: false,
            agg_arity: 0,
            batch_size: 1,
        },
    });
    ctx.settings = settings.clone();
    ctx.key = crate::pil::stark_setup::KeyIdentity { name: Some("Recursivef".into()), ..Default::default() };
    let _span = tracing::info_span!("stage", t = "recursivef").entered();
    let cfg = RecursivefCfg { family, blowup: settings.initial_blowup_factor, blake3_lanes };
    pipeline::run(&kinds::steps_for_recursivef(&cfg), &mut ctx)?;
    fs::read_to_string(ctx.file("starkinfo.json")).context("recursivef starkinfo")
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
/// ├── final.exec             plonk2pil's wide exec (version 3): the AIR's stage-1 columns out of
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
    let includes = [config.tools.recurser_pil_path.clone(), config.tools.std_pil_path.clone()];
    let key = set_up_wrap_air(
        &build_path.join("final.r1cs"),
        &files,
        &includes,
        Path::new(powers_of_tau),
        final_dir,
        family,
    )?;
    gen_wrap_exps(&final_dir.join(PROVING_KEY_DIR), config.exps_arch)?;
    let verifier = key.snark_verifier()?;

    witness_tracker.await_all()?;
    write_project_verifier(config, final_dir, const_root, &verifier)
}

/// The wrap's Q kernel (`<air>.exps.so`), as `setup --gen-exps` makes the recursion's: without it the
/// GPU interprets Q (measured 0.24 s against 0.12 s a proof on the blake3 wrap). A kernel that does
/// not compile is an error; a skip only a warning.
fn gen_wrap_exps(proving_key: &Path, archspec: &str) -> Result<()> {
    if !crate::commands::setup::nvcc_present() {
        tracing::warn!("nvcc not found: the wrap's Q stays on the GPU's interpreter (gen-exps makes its kernel)");
        return Ok(());
    }
    let cfg = crate::commands::setup::exps_config(archspec);
    proofman_exps_codegen::generate_all_logged(proving_key, &cfg, "the wrap's Q kernel")
        .context("the wrap's Q kernel")?;
    Ok(())
}

/// The hash of the pilfflonk wrap's AIR (blake3), and the knobs its pilfflonk setup takes.
struct WrapFamily {
    hash: HashFamily,
    max_constraint_degree: usize,
    extra_muls: u64,
}

impl WrapFamily {
    fn of(hash: HashFamily) -> Self {
        let WrapKnobs { max_constraint_degree, extra_muls } = wrap_knobs(hash).expect("a wrap family");
        Self { hash, max_constraint_degree, extra_muls }
    }
}

/// The files of the pilfflonk wrap of a circuit ([`set_up_wrap_air`]).
struct WrapAirFiles {
    /// plonk2pil's PIL of the AIR.
    pil: PathBuf,
    /// The PIL's pilout. Its stem is the pilout's name, which names the key's directory in
    /// `provingKey/`.
    pilout: PathBuf,
    /// plonk2pil's exec of the AIR, over the curve's `Fr`.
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

/// Sets up the AIR plonk2pil makes of the circuit `r1cs`, over the curve's `Fr`, for pilfflonk, writing
/// `files` and `provingKey/` under `key_dir`:
/// 1. plonk2pil lays out the r1cs as the wrap of `family.hash` (blake3 blocks, range checks
///    and PLONK rows), and its PIL and exec are written. The PIL has the std group its buses' terms
///    to the family's degree ([`wrap_knobs`]), plonk2pil's by default;
/// 2. pil2com compiles the PIL over the curve's `Fr`, with `includes` (plonk2pil's PIL and the std):
///    `--field <FIELD_NAME>`, which only a pil2com that has `--field` takes (`PIL2C_EXEC`,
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
    tracing::info!("plonk2pil: the {} {CURVE_NAME} wrap of {}...", family.hash, r1cs.display());
    let r1cs_data = fs::read(r1cs).with_context(|| format!("Failed to read {}", r1cs.display()))?;
    let options = PlonkOptions { hash: family.hash, ..Default::default() };
    let res: PlonkResult<Fr> = plonk2pil::plonk2pil(&r1cs_data, SetupKind::Wrap, &options)
        .with_context(|| format!("plonk2pil failed for {}", r1cs.display()))?;
    drop(r1cs_data);
    fs::write(&files.pil, &res.pil_str)?;
    crate::proving_key::pipeline::steps::write_exec(&files.exec, &res.exec)?;

    tracing::info!("Compiling {} over {CURVE_NAME}...", files.pil.display());
    let pilout = compile_plonk_pil("the wrap", &files.pil, &files.pilout, includes, Some(FIELD_NAME))?;
    let r1cs_data = fs::read(r1cs)?; // re-read: peak memory unchanged
    check_plonk_result(&r1cs.display().to_string(), &r1cs_data, &res, &pilout)?;
    drop((r1cs_data, pilout));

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
    let external = res
        .fixed_pols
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
    let sol = gen_solidity(config.name, config.contract_version, const_root, publics_ref, verifier)?;
    let isol = gen_iverifier(config.name, publics_ref, verifier)?;
    fs::write(final_dir.join(format!("{camel}Verifier.sol")), sol)?;
    fs::write(final_dir.join(format!("I{camel}Verifier.sol")), isol)?;
    Ok(())
}

/// Launch the build of the final circuit's witness library, `final.so`, in the background. The
/// circuit is over the curve's Fr and requires its fr.asm: it takes the dedicated final_snark_circom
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

    /// The exec at `exec` is the blake3 wrap's, over the curve's `Fr` (version 3): `n_blocks` blake3 blocks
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
    /// [`set_up_wrap_air`] sets it up: its degree search up to its knobs' degree, their extra muls,
    /// and `Q` whole.
    pub(crate) fn assert_set_up_at_the_family_knobs(global_info: &PilfflonkGlobalInfo) {
        let wrap = WrapFamily::of(HashFamily::Blake3);
        let knobs = SetupParams {
            max_constraint_degree: wrap.max_constraint_degree as u64,
            extra_muls: wrap.extra_muls,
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
    /// and one public. Its r1cs, compiled over the curve's `Fr` into `dir` with the committed circom.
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
        let refused = set_up_wrap_air(
            &r1cs,
            &files,
            &includes,
            &small,
            &dir.join("refused"),
            &WrapFamily::of(HashFamily::Blake3),
        )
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
        let key = set_up_wrap_air(&r1cs, &files, &includes, &ptau, &key_dir, &WrapFamily::of(HashFamily::Blake3))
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
