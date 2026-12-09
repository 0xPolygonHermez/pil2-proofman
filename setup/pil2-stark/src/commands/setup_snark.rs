//! Setup-snark command: orchestrate the final SNARK setup from vadcop_final artifacts.

use std::fs;
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use serde_json::Value;

use crate::output::witness_gen::WitnessTracker;
use crate::proving_key::snark_setup::{gen_snark_setup, SnarkSetupConfig};
use crate::commands::recursive_setup::{resolve_circom_exec, resolve_path_env};
use crate::commands::setup_recursivef::{
    refuse_unless_blake3, run_setup_recursivef, RecursivefGeometry, SetupRecursivefOptions, RECURSIVEF_LANES,
};

/// Options for the setup-snark subcommand.
pub struct SetupSnarkOptions {
    /// Build directory (must contain provingKey/).
    pub build_dir: String,
    /// Powers-of-tau (.ptau) file path.
    pub powers_of_tau: Option<String>,
    /// SNARK type: "pilfflonk", the only one (the CLI's default).
    pub final_snark: String,
    /// Optional path to publics hash info JSON.
    pub publics_info: Option<String>,
    /// Only generate the recursivef step; skip the final SNARK.
    pub only_recursive_final: bool,
    /// pilfflonk's `--extra-muls`, instead of the wrap family's.
    pub extra_muls: Option<u64>,
    /// The CUDA arch spec of the Q kernels: pilfflonk's wrap's, and a blake3 key's recursivef's
    /// when setup-snark sets that up.
    pub exps_arch: String,
    /// What the generated verifier contract's `VERSION()` returns; defaults to this
    /// crate's version. A project versions its own contracts, so it should pass its own.
    pub contract_version: Option<String>,
}

/// Run the setup-snark pipeline.
pub fn run_setup_snark(opts: &SetupSnarkOptions) -> Result<()> {
    match opts.final_snark.as_str() {
        "pilfflonk" => {}
        "fflonk" | "plonk" => {
            bail!(
                "--final-snark {}: PLONK and FFLONK are no longer supported, pilfflonk is the final SNARK",
                opts.final_snark
            )
        }
        other => bail!("unknown --final-snark {other:?}: expected pilfflonk"),
    }
    let build_dir = &opts.build_dir;

    // Read globalInfo to get the name.
    let global_info_path = PathBuf::from(build_dir).join("provingKey").join("pilout.globalInfo.json");

    if !global_info_path.exists() {
        bail!("Global info file not found: {:?}. Run the regular setup first.", global_info_path);
    }

    let global_info: Value = serde_json::from_str(&fs::read_to_string(&global_info_path)?)?;
    let name = global_info.get("name").and_then(|v| v.as_str()).unwrap_or("pilout").to_string();
    let hash = global_info
        .get("hash")
        .and_then(|v| v.as_str())
        .with_context(|| format!("'hash' missing from {:?}; re-run the regular setup", global_info_path))?
        .to_string();
    refuse_unless_blake3(&hash, &global_info_path)?;
    proofman_starks_lib_c::set_hash_family_c(&hash);

    tracing::info!("setup-snark: name='{}', hash='{}', build_dir='{}'", name, hash, build_dir);

    // Read vadcop_final artifacts.
    let vadcop_dir = PathBuf::from(build_dir).join("provingKey").join(&name).join("vadcop_final");

    let const_root_path = vadcop_dir.join("vadcop_final.verkey.json");
    let starkinfo_path = vadcop_dir.join("vadcop_final.starkinfo.json");
    let verifier_info_path = vadcop_dir.join("vadcop_final.verifierinfo.json");

    for p in [&const_root_path, &starkinfo_path, &verifier_info_path] {
        if !p.exists() {
            bail!("Required file not found: {:?}. Make sure you have run the regular setup first.", p);
        }
    }

    set_up_recursivef_if_missing(opts, &hash)?;

    let const_root_json: Value = serde_json::from_str(&fs::read_to_string(&const_root_path)?)?;
    let const_root: [u64; 4] =
        parse_const_root(&const_root_json).context("Failed to parse vadcop_final.verkey.json")?;

    // Read optional publics info.
    let publics_info: Option<Value> = if let Some(ref pi_path) = opts.publics_info {
        let content =
            fs::read_to_string(pi_path).with_context(|| format!("Failed to read publics info: {}", pi_path))?;
        Some(serde_json::from_str(&content)?)
    } else {
        None
    };

    // Resolve tool paths (same logic as recursive_setup).
    let recurser_circuits_path =
        resolve_path_env("RECURSER_CIRCUITS_PATH", "setup/stark-recurser/stark2circom/circom_verifier/helper_circuits");
    let std_pil_path = resolve_path_env("STD_PIL_PATH", "pil2-components/lib/std/pil");
    let recurser_pil_path = resolve_path_env("RECURSER_PIL_PATH", "setup/stark-recurser/plonk2pil/pil");
    let circom_helpers_dir = resolve_path_env("CIRCOM_HELPERS_DIR", "setup/circom");
    let final_snark_circom_helpers_dir = resolve_path_env("FINAL_SNARK_CIRCOM_HELPERS_DIR", "setup/final_snark_circom");
    let goldilocks_src_dir = resolve_path_env("GOLDILOCKS_SRC_DIR", "pil2-stark/src/goldilocks/src");
    let circom_exec = resolve_circom_exec(&circom_helpers_dir);

    // BN128 and circomlib paths.
    let circuits_bn128_path =
        resolve_path_env("CIRCUITS_BN128_PATH", "setup/stark-recurser/stark2circom/circom_verifier/circuits.bn128");
    let circomlib_path =
        crate::proving_key::recursive::ensure_node_module_subpath("CIRCOMLIB_PATH", "circomlib", "circuits");

    // Create provingKeySnark directory.
    let snark_dir = PathBuf::from(build_dir).join("provingKeySnark");
    fs::create_dir_all(&snark_dir)?;

    let witness_tracker = WitnessTracker::with_goldilocks_src(&goldilocks_src_dir);

    let contract_version = opts.contract_version.clone().unwrap_or_else(|| format!("v{}", env!("CARGO_PKG_VERSION")));
    let snark_config = SnarkSetupConfig {
        build_dir,
        name: &name,
        hash: &hash,
        circom_exec: &circom_exec,
        circuits_bn128_path: &circuits_bn128_path,
        circomlib_path: &circomlib_path,
        recurser_circuits_path: &recurser_circuits_path,
        std_pil_path: &std_pil_path,
        recurser_pil_path: &recurser_pil_path,
        final_snark_circom_helpers_dir: &final_snark_circom_helpers_dir,
        powers_of_tau: opts.powers_of_tau.as_deref(),
        contract_version: &contract_version,
        publics_info,
        only_recursive_final: opts.only_recursive_final,
        extra_muls: opts.extra_muls,
        exps_arch: &opts.exps_arch,
    };

    gen_snark_setup(&snark_config, &witness_tracker, &const_root).context("Final SNARK setup failed")?;

    tracing::info!("setup-snark completed successfully");
    Ok(())
}

/// The recursivef of the key, in `provingKeySnark/recursivef/`, which its final circuit
/// verifies: reused if there is one (its `recursivef.starkinfo.json`, which proofman looks for),
/// and otherwise set up by setup-recursivef's step at that command's defaults.
fn set_up_recursivef_if_missing(opts: &SetupSnarkOptions, hash: &str) -> Result<()> {
    let recursivef_dir = PathBuf::from(&opts.build_dir).join("provingKeySnark").join("recursivef");
    if recursivef_dir.join("recursivef.starkinfo.json").exists() {
        tracing::info!("setup-snark: reusing the {hash} key's recursivef in {}", recursivef_dir.display());
        return Ok(());
    }
    tracing::info!(
        "setup-snark: the {hash} key has no recursivef in {}: running setup-recursivef's step at its defaults",
        recursivef_dir.display()
    );
    run_setup_recursivef(&SetupRecursivefOptions {
        build_dir: opts.build_dir.clone(),
        geometry: RecursivefGeometry::default(),
        lanes: RECURSIVEF_LANES,
        exps_arch: opts.exps_arch.clone(),
    })
    .with_context(|| format!("setup-recursivef's step on the {hash} key"))
}

/// Parse a vadcop_final.verkey.json array ([[u64;4]]) into [u64;4].
pub(crate) fn parse_const_root(json: &Value) -> Result<[u64; 4]> {
    let arr = json.as_array().ok_or_else(|| anyhow::anyhow!("verkey.json is not an array"))?;
    if arr.len() < 4 {
        bail!("verkey.json has {} elements, expected 4", arr.len());
    }
    let parse_one = |v: &Value, idx: usize| -> Result<u64> {
        v.as_u64()
            .or_else(|| v.as_str()?.parse::<u64>().ok())
            .ok_or_else(|| anyhow::anyhow!("verkey.json element {} is not a valid u64: {}", idx, v))
    };
    Ok([parse_one(&arr[0], 0)?, parse_one(&arr[1], 1)?, parse_one(&arr[2], 2)?, parse_one(&arr[3], 3)?])
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::Path;

    use pil2_stark_recurser::plonk2pil::r1cs_types::{read_r1cs_from_bytes, CustomGateUse};
    use pilfflonk_setup::command::PROVING_KEY_DIR;
    use pilfflonk_setup::layout::max_degree;
    use pilfflonk_setup::solidity::VERIFIER_SOL_FILE;
    use proofman_pilfflonk::curve::Fr;
    use proofman_pilfflonk::global_info::{GLOBAL_CONSTRAINTS_FILE, GLOBAL_INFO_FILE};
    use proofman_pilfflonk::{AirFile, CalldataLayout, JsonFile, PilfflonkGlobalInfo, Vkey};

    use super::*;
    use crate::proving_key::snark_setup::tests::{assert_exec_gathers_the_air_columns, assert_set_up_at_the_family_knobs};
    use crate::ptau;

    fn options(build_dir: &str, final_snark: &str) -> SetupSnarkOptions {
        SetupSnarkOptions {
            build_dir: build_dir.to_string(),
            powers_of_tau: None,
            final_snark: final_snark.to_string(),
            publics_info: None,
            only_recursive_final: false,
            extra_muls: None,
            exps_arch: "auto".to_string(),
            contract_version: None,
        }
    }

    /// The command takes pilfflonk, and refuses anything else before it reads the build dir: PLONK
    /// and FFLONK as gone, others as unknown.
    #[test]
    fn takes_pilfflonk_and_refuses_others_up_front() {
        let missing = "/nonexistent/setup-snark/build";
        let err = run_setup_snark(&options(missing, "groth16")).unwrap_err().to_string();
        assert!(err.contains("unknown --final-snark \"groth16\": expected pilfflonk"), "{err}");
        for gone in ["fflonk", "plonk"] {
            let err = run_setup_snark(&options(missing, gone)).unwrap_err().to_string();
            assert!(err.contains("no longer supported"), "{gone}: {err}");
        }
        // The one it takes gets as far as the build dir.
        let err = run_setup_snark(&options(missing, "pilfflonk")).unwrap_err().to_string();
        assert!(err.contains("Global info file not found"), "{err}");
    }

    /// The powers `[τ^i]₁` of the ptau of [`pilfflonk_final_circuit`] by default: the official 2^24
    /// one, the fewest the blake3 wrap's `--extra-muls` takes.
    const TEST_PTAU_POWERS: usize = 1 << 24;

    /// setup-snark for pilfflonk on the `vadcop_final` of a real blake3 program: its recursivef, the
    /// final circuit with custom templates, which the
    /// committed circom compiles over BN128, the circuit's witness library, and the pilfflonk key of
    /// the AIR plonk2pil makes of it, every file of `provingKeySnark/final/` as `gen_pilfflonk_key`
    /// lays it out.
    ///
    /// `SETUP_SNARK_BUILD_DIR` names the build dir of a recursive setup (`proofman-setup setup -r`
    /// with `--hash blake3`), and the test writes the
    /// outputs of setup-snark into it, as `setup-snark -b` does. `SETUP_SNARK_PUBLICS_INFO`, if set,
    /// is the `--publics-info`. `SETUP_SNARK_POWERS_OF_TAU` is the `--powers-of-tau`, by default the
    /// official ptau of the tests of [`TEST_PTAU_POWERS`] powers (pilfflonk/docs/README.md#tests).
    /// The PIL of the AIR is compiled over BN128 with `PIL2C_EXEC`, which must have `--field`
    /// (pilfflonk/docs/README.md#compile-pil):
    ///
    /// ```text
    /// SETUP_SNARK_BUILD_DIR=<dir> SETUP_SNARK_PUBLICS_INFO=$PWD/examples/fibonacci-square/src/publics_info.json \
    ///     PIL2C_EXEC=<pil2-compiler>/src/pil.js \
    ///     cargo test --release -p pil2-stark-setup --features proofman-starks-lib-c/cpu-only \
    ///     --lib pilfflonk_final_circuit -- --ignored --nocapture
    /// ```
    #[test]
    #[ignore = "a recursivef and a final circuit, for SETUP_SNARK_BUILD_DIR"]
    fn pilfflonk_final_circuit() {
        let Ok(build_dir) = std::env::var("SETUP_SNARK_BUILD_DIR") else {
            eprintln!("skipped: SETUP_SNARK_BUILD_DIR does not name a recursive setup's build dir");
            return;
        };
        let ptau = std::env::var("SETUP_SNARK_POWERS_OF_TAU")
            .unwrap_or_else(|_| ptau::official(TEST_PTAU_POWERS).display().to_string());
        let opts = SetupSnarkOptions {
            powers_of_tau: Some(ptau),
            publics_info: std::env::var("SETUP_SNARK_PUBLICS_INFO").ok(),
            ..options(&build_dir, "pilfflonk")
        };
        run_setup_snark(&opts).unwrap_or_else(|e| panic!("setup-snark for pilfflonk: {e:#}"));

        let dir = Path::new(&build_dir);
        let starkinfo: Value = serde_json::from_str(
            &fs::read_to_string(dir.join("provingKeySnark/recursivef/recursivef.starkinfo.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(starkinfo["starkStruct"]["merkleTreeCustom"], true);

        let circuit = fs::read_to_string(dir.join("circom/final.circom")).unwrap();
        let head: Vec<&str> = circuit.lines().take(2).collect();
        assert_eq!(head, ["pragma circom 2.1.0;", "pragma custom_templates;"]);

        // read_r1cs_from_bytes refuses an r1cs that is not over BN128. Its custom gates are blake3's,
        // for the hashes, and a Num2Bytes(nBits) per width, for the range checks of the Goldilocks
        // arithmetic.
        let r1cs = read_r1cs_from_bytes::<Fr>(&fs::read(dir.join("build/final.r1cs")).unwrap()).unwrap();
        for gate in &r1cs.custom_gates {
            assert!(
                ["Blake3Node", "Blake3Compress", "Num2Bytes"].contains(&gate.template_name.as_str()),
                "a custom gate {}",
                gate.template_name
            );
        }
        let gate_of = |u: &CustomGateUse| &r1cs.custom_gates[u.id as usize];
        let blocks = r1cs.custom_gates_uses.iter().filter(|u| gate_of(u).template_name != "Num2Bytes").count();
        // The wrap puts three Num2Bytes of the same number of 16-bit chunks in a row.
        let mut by_chunks = BTreeMap::<usize, usize>::new();
        for u in r1cs.custom_gates_uses.iter().filter(|u| gate_of(u).template_name == "Num2Bytes") {
            let bits: usize = Fr::to_string(&gate_of(u).parameters[0]).parse().unwrap();
            *by_chunks.entry(bits.div_ceil(16)).or_default() += 1;
        }
        let range_rows: usize = by_chunks.values().map(|n| n.div_ceil(3)).sum();
        assert!(blocks > 0 && range_rows > 0, "{blocks} blake3 blocks, {range_rows} range-check rows");
        eprintln!(
            "final circuit: {} r1cs constraints, {blocks} blake3 blocks, {range_rows} range-check rows",
            r1cs.header.n_constraints
        );

        // Every file of provingKeySnark/final/, and the key's under provingKey/.
        let final_dir = dir.join("provingKeySnark/final");
        let proving_key = final_dir.join(PROVING_KEY_DIR);
        let global_info = PilfflonkGlobalInfo::from_proving_key(&proving_key).unwrap();
        assert_eq!(global_info.name, "final", "the pilout's name, build/final.pilout's");
        let name: Value =
            serde_json::from_str(&fs::read_to_string(dir.join("provingKey/pilout.globalInfo.json")).unwrap()).unwrap();
        let name = name["name"].as_str().unwrap();
        let contract = format!("{}{}Verifier.sol", name[..1].to_uppercase(), &name[1..]);
        let library = if cfg!(target_os = "macos") { "final.dylib" } else { "final.so" };
        let mut files: Vec<PathBuf> = ["final.dat", library, "final.exec", &contract, &format!("I{contract}")]
            .iter()
            .map(|file| final_dir.join(file))
            .collect();
        files.extend([GLOBAL_INFO_FILE, GLOBAL_CONSTRAINTS_FILE].map(|file| proving_key.join(file)));
        let verifier = global_info.backend_dir(&proving_key).join(VERIFIER_SOL_FILE);
        files.extend([global_info.srs_path(&proving_key), global_info.vkey_path(&proving_key), verifier.clone()]);
        for air_file in [
            AirFile::Const,
            AirFile::PilfflonkInfo,
            AirFile::ExpressionsInfo,
            AirFile::VerifierInfo,
            AirFile::Bin,
            AirFile::Verkey,
        ] {
            files.push(global_info.air_file(&proving_key, 0, 0, air_file).unwrap());
        }
        for file in &files {
            assert!(file.is_file(), "{} missing", file.display());
        }
        assert!(!final_dir.join("final.zkey").exists(), "a rapidsnark zkey for pilfflonk");

        // At the blake3 wrap's knobs.
        assert_set_up_at_the_family_knobs(&global_info);
        let vkey = Vkey::read(&global_info.vkey_path(&proving_key)).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(vkey.n_public, 1, "the final circuit's one public, its publics hash");
        let degree = max_degree(&vkey.layout);
        assert_exec_gathers_the_air_columns(&final_dir.join("final.exec"), &proving_key, blocks, range_rows);

        // The project's verifier extends the key's, from where it is, with a proof of its calldata.
        let words = CalldataLayout::of(&vkey).words();
        let project = fs::read_to_string(final_dir.join(&contract)).unwrap();
        let source = verifier.strip_prefix(&final_dir).unwrap().display().to_string();
        for line in [
            format!("import {{PilfflonkVerifier}} from \"./{source}\";"),
            format!("bytes32[{words}] memory proofDecoded = abi.decode(proofBytes, (bytes32[{words}]));"),
        ] {
            assert!(project.contains(&line), "{line} missing from {contract}");
        }
        eprintln!(
            "pilfflonk key: 2^{} rows, {} f, {degree} powers [τ^i]₁, {words} calldata words",
            vkey.power,
            vkey.layout.0.len()
        );
    }
}
