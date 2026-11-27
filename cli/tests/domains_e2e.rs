//! The domains example end to end: `cargo test --release -p proofman-cli --test domains_e2e [-- --include-ignored]`.

#[path = "../../pilfflonk/tests/data/witness_libraries.rs"]
mod witness_libraries;
#[path = "common/domains.rs"]
mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

use common::{find_file, gpu_lock, gpu_ready, output, repo_root, scratch, TestDir};
use pil2_stark_setup::output::verifier::write_verifier_rust_file;
use pil2_stark_setup::types::stark_info::{StarkInfo, VerifierInfo};
use proofman_common::hash_family::HashFamily;
use serde_json::{json, Value};

/// Each AIR's `(cycleBits, offsets, complement)` domains after everyRow, as setup normalizes and dedups them.
fn expected_domains(air: &str) -> Vec<Value> {
    let d = |c: u64, o: &[u64], complement| json!({"name": "domain", "cycleBits": c, "offsets": o, "complement": complement});
    match air {
        // in the pilout's constraint order: FIRST, !FIRST, LAST, !LAST, EVEN (and EVEN4), LIMITS_16, !Q1
        "DomMain" => vec![
            d(10, &[0], false),
            d(10, &[0], true),
            d(10, &[1023], false),
            d(10, &[1023], true),
            d(1, &[0], false),
            d(4, &[0, 15], false),
            d(2, &[0], true),
        ],
        "DomSmall" | "DomSmallTwin" => vec![d(4, &[0], false), d(4, &[0], true), d(1, &[1], false)],
        _ => unreachable!("{air}"),
    }
}

fn setup(name: &str, recursive: bool) -> PathBuf {
    common::setup(&repo_root().join("examples/domains/pil/build.pilout"), &scratch(name).join("build"), recursive)
}

/// The basic key and the recursive one (`setup -r`), each set up once per test process.
fn key() -> &'static Path {
    static KEY: OnceLock<PathBuf> = OnceLock::new();
    KEY.get_or_init(|| setup("domains_e2e_key", false))
}

fn recursive_key() -> &'static Path {
    static KEY: OnceLock<PathBuf> = OnceLock::new();
    KEY.get_or_init(|| setup("domains_e2e_recursive_key", true))
}

/// `key` with its `.exps.so` (the GPU's Q kernels).
fn with_exps(key: &'static Path) -> &'static Path {
    let arch = common::cuda_arch().expect("gpu_ready checked it");
    assert_ok(&cli(&["gen-exps", "--proving-key", key.to_str().unwrap(), "--arch", &arch], &[]), "gen-exps");
    key
}

fn gpu_key() -> &'static Path {
    static KEY: OnceLock<&Path> = OnceLock::new();
    KEY.get_or_init(|| with_exps(key()))
}

fn recursive_gpu_key() -> &'static Path {
    static KEY: OnceLock<&Path> = OnceLock::new();
    KEY.get_or_init(|| with_exps(recursive_key()))
}

fn json_of(path: &Path) -> Value {
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}

fn witness_lib() -> PathBuf {
    witness_libraries::built_library("domains")
}

/// `proofman-cli <args>` with `DOMAINS_TAMPER` set to `tamper`; GPU commands one at a time.
fn cli(args: &[&str], tamper: &[(&str, &str)]) -> Output {
    let _gpu = (args.contains(&"--gpu") || args.first() == Some(&"gen-exps")).then(gpu_lock);
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_proofman-cli"));
    cmd.args(args).env("NO_COLOR", "1").env_remove("DOMAINS_TAMPER").envs(tamper.iter().copied());
    cmd.output().expect("proofman-cli runs")
}

fn tamper_env(tamper: Option<&str>) -> Vec<(&str, &str)> {
    tamper.map(|t| ("DOMAINS_TAMPER", t)).into_iter().collect()
}

fn assert_ok(out: &Output, what: &str) {
    assert!(out.status.success(), "{what} failed:\n{}", output(out));
}

/// The command failed because the verifier rejected it (`rejection`), not on a panic.
fn assert_rejected(out: &Output, what: &str, rejection: &str) {
    let text = output(out);
    assert!(!out.status.success(), "{what} succeeded, and should not:\n{text}");
    assert!(!text.contains("panicked"), "{what} panicked instead of being rejected:\n{text}");
    assert!(text.contains(rejection), "{what} failed without `{rejection}`:\n{text}");
}

fn verify_constraints(key: &Path, gpu: bool, tamper: Option<&str>) -> Output {
    let (lib, key) = (witness_lib(), key.display().to_string());
    let mut args = vec!["verify-constraints", "--witness-lib", lib.to_str().unwrap(), "--proving-key", &key];
    if gpu {
        args.push("--gpu");
    }
    cli(&args, &tamper_env(tamper))
}

/// `prove --verify-proofs` with `flags`, writing to `out_dir`.
fn prove(key: &Path, out_dir: &Path, flags: &[&str], envs: &[(&str, &str)]) -> Output {
    let (lib, key, out) = (witness_lib(), key.display().to_string(), out_dir.display().to_string());
    let mut args = vec!["prove", "--witness-lib", lib.to_str().unwrap(), "--proving-key", &key];
    args.extend(["--output-dir", &out, "--verify-proofs"]);
    args.extend(flags);
    cli(&args, envs)
}

/// `(tamper, the broken constraint as verify-constraints prints it, its failing rows)`: first and later cycles.
const TAMPER_INSIDE: [(&str, &str, &[u64]); 8] = [
    // the FIRST constraint is promoted whole to an im pol
    ("DomMain:x:0:3", "((x*x)*x)-8 == 0", &[0]),
    ("DomMain:b:1023:5", "b+0 == 0", &[1023]),
    // EVEN4 is EVEN: a constraint routed to another boundary would miss row 1022
    ("DomMain:f:1022:5", "f+0 == 0", &[1022]),
    ("DomMain:s:1008:5", "(s*s)*(1-s) == 0", &[1008]),
    ("DomMain:u:1021:9", "((u-DomMain.PHASE)*(u+alpha))*(b+beta) == 0", &[1021]),
    // a[500] is read by `a' === a + 1` on rows 499 and 500
    ("DomMain:a:500:0", "a'-(a+1) == 0", &[499, 500]),
    // w on row 7 breaks x^3 === w on !FIRST
    ("DomMain:w:7:0", "((x*x)*x)-w == 0", &[7]),
    ("DomSmall:a:7:0", "((a-'a)-1)*((a-'a)-1) == 0", &[7, 8]),
];

/// Cells outside every domain that reads them: changing them must not matter.
const TAMPER_OUTSIDE: [&str; 4] = ["DomMain:e:1:5", "DomMain:s:7:5", "DomMain:u:4:9", "DomMain:w:0:7"];

/// verify-constraints names `constraint` as broken on `rows`, and only those.
fn assert_names_rows(tamper: &str, text: &str, constraint: &str, rows: &[u64]) {
    let header = format!("has {} invalid rows -> ", rows.len());
    let mut lines = text.lines().skip_while(|l| !(l.contains(&header) && l.trim_end().ends_with(constraint)));
    assert!(lines.next().is_some(), "{tamper}: `{constraint}` should fail on {} rows:\n{text}", rows.len());
    let failed: Vec<&str> = lines.take(rows.len()).collect();
    for row in rows {
        let named = failed.iter().any(|l| l.contains(&format!("Failed at row {row} ")));
        assert!(named, "{tamper}: row {row} of `{constraint}` not named:\n{text}");
    }
}

#[test]
fn setup_emits_each_normalized_domain_once() {
    for air in ["DomMain", "DomSmall", "DomSmallTwin"] {
        let info = json_of(&find_file(key(), &format!("{air}.starkinfo.json")).unwrap());
        let boundaries = info["boundaries"].as_array().unwrap();
        assert_eq!(boundaries[0], json!({ "name": "everyRow" }), "{air}");
        assert_eq!(boundaries[1..], expected_domains(air)[..], "{air}");
    }
    // DomSmall has no fixed columns: no constants group, no .const, no verkey
    let small = json_of(&find_file(key(), "DomSmall.starkinfo.json").unwrap());
    assert_eq!(small["nConstants"], 0);
    // qDeg 1 at blowup 2: the generated GPU kernels evaluate its Q on every other extended row (qStepLgFor = 1)
    let ss = &small["starkStruct"];
    assert_eq!(
        (small["qDeg"].as_u64(), ss["nBitsExt"].as_u64().unwrap() - ss["nBits"].as_u64().unwrap()),
        (Some(1), 1)
    );
    for ext in ["const", "verkey.json", "verkey.bin"] {
        assert!(find_file(key(), &format!("DomSmall.{ext}")).is_none(), "DomSmall.{ext}");
    }
}

fn honest_and_tampered(gpu: bool) {
    let key = if gpu { gpu_key() } else { key() };
    let flags: &[&str] = if gpu { &["--gpu"] } else { &[] };
    let dir = TestDir::new(if gpu { "domains_e2e_gpu" } else { "domains_e2e_cpu" });
    assert_ok(&verify_constraints(key, gpu, None), "verify-constraints");
    assert_ok(&prove(key, &dir.path("honest"), flags, &[]), "prove");
    for (tamper, constraint, rows) in TAMPER_INSIDE {
        let out = verify_constraints(key, gpu, Some(tamper));
        assert_rejected(&out, &format!("verify-constraints with {tamper}"), "Constraints were not verified");
        assert_names_rows(tamper, &output(&out), constraint, rows);
        let out = prove(key, &dir.path(tamper), flags, &tamper_env(Some(tamper)));
        assert_rejected(&out, &format!("prove with {tamper}"), "Basic proofs were not verified");
    }
    for tamper in TAMPER_OUTSIDE {
        assert_ok(&verify_constraints(key, gpu, Some(tamper)), &format!("verify-constraints with {tamper}"));
        assert_ok(&prove(key, &dir.path(tamper), flags, &tamper_env(Some(tamper))), &format!("prove with {tamper}"));
    }
}

#[test]
fn cpu_proves_and_catches_tampers_inside_domains_only() {
    honest_and_tampered(false);
}

#[test]
fn gpu_proves_and_catches_tampers_inside_domains_only() {
    if gpu_ready("gpu_proves_and_catches_tampers_inside_domains_only") {
        honest_and_tampered(true);
    }
}

/// CPU, generated-kernel GPU and interpreter GPU basic proofs of the same witness are the same bytes.
#[test]
fn gpu_proofs_are_byte_identical_to_cpu_proofs() {
    if !gpu_ready("gpu_proofs_are_byte_identical_to_cpu_proofs") {
        return;
    }
    let dir = TestDir::new("domains_e2e_bytes");
    let interpreter = dir.path("interpreter");
    copy_without_exps(gpu_key(), &interpreter);
    let mut dumps = Vec::new();
    for (name, key, flags) in
        [("cpu", gpu_key(), &[][..]), ("gpu", gpu_key(), &["--gpu"]), ("interp", &interpreter, &["--gpu"])]
    {
        let dump = dir.path(name);
        fs::create_dir_all(&dump).unwrap();
        let envs = [("PIL2_DUMP_ZKIN", "basic"), ("TMPDIR", dump.to_str().unwrap())];
        assert_ok(&prove(key, &dump, flags, &envs), &format!("prove ({name})"));
        dumps.push(dumped_proofs(&dump));
    }
    assert_eq!(dumps[0].len(), 3, "one basic proof per AIR");
    assert!(dumps[1] == dumps[0] && dumps[2] == dumps[0], "GPU proofs differ from the CPU ones");
}

/// The basic proofs a `PIL2_DUMP_ZKIN=basic` run wrote into `dump`, by file name.
fn dumped_proofs(dump: &Path) -> Vec<(String, Vec<u8>)> {
    let mut proofs: Vec<(String, Vec<u8>)> = fs::read_dir(dump)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.file_name().unwrap().to_string_lossy().ends_with("_tbasic.bin"))
        .map(|p| (p.file_name().unwrap().to_string_lossy().into_owned(), fs::read(&p).unwrap()))
        .collect();
    proofs.sort();
    proofs
}

/// `src` copied to `dst` without its `.exps.so` libraries, so the GPU evaluates Q on the interpreter.
fn copy_without_exps(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for entry in fs::read_dir(src).unwrap() {
        let path = entry.unwrap().path();
        let to = dst.join(path.file_name().unwrap());
        if path.is_dir() {
            copy_without_exps(&path, &to);
        } else if !path.to_string_lossy().ends_with(".exps.so") {
            fs::copy(&path, &to).unwrap();
        }
    }
}

const HARNESS_MAIN: &str = r#"extern crate alloc;
pub use proofman_verifier::*;
#[allow(dead_code)]
mod verifier;

fn words(path: &str) -> Vec<u64> {
    std::fs::read(path).unwrap().chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()
}

fn main() {
    tracing_subscriber::fmt().with_ansi(false).init();
    let args: Vec<String> = std::env::args().collect();
    let ok = verifier::verify_u64(&words(&args[2]), &words(&args[1]));
    println!("native verify: {ok}");
    std::process::exit(if ok { 0 } else { 1 });
}
"#;

/// The emitted native Rust verifier of DomMain on `prove-air` proofs: honest, tampered inside and outside a domain.
#[test]
fn native_verifier_checks_domain_constraints() {
    let dir = TestDir::new("domains_e2e_native");
    let starkinfo = find_file(key(), "DomMain.starkinfo.json").unwrap();
    let stark_info = StarkInfo::from_json(&json_of(&starkinfo)).unwrap();
    let vi = VerifierInfo::from_json(&json_of(&starkinfo.with_file_name("DomMain.verifierinfo.json"))).unwrap();
    let src = dir.path("harness");
    fs::create_dir_all(src.join("src")).unwrap();
    let rs = src.join("src/verifier.rs");
    write_verifier_rust_file(rs.to_str().unwrap(), &stark_info, &vi, HashFamily::DEFAULT).unwrap();
    let harness = common::build_harness(&src, "domains_harness", HARNESS_MAIN, "tracing-subscriber = \"0.3.19\"\n");
    let verkey = find_file(key(), "DomMain.verkey.bin").unwrap();
    let native = |tamper: Option<&str>| {
        let proof = dir.path(&format!("{}.bin", tamper.unwrap_or("honest").replace(':', "_")));
        let lib = witness_lib();
        let mut args = vec!["prove-air", "--witness-lib", lib.to_str().unwrap(), "--air", "DomMain", "--proving-key"];
        let (key, path) = (key().display().to_string(), proof.display().to_string());
        args.extend([key.as_str(), "--save-proof", path.as_str()]);
        // the C++ verifier would refuse to save a tampered proof
        if tamper.is_some() {
            args.push("--no-verify");
        }
        assert_ok(&cli(&args, &tamper_env(tamper)), &format!("prove-air {tamper:?}"));
        Command::new(&harness).arg(&verkey).arg(&proof).output().unwrap()
    };
    assert_ok(&native(None), "the native verifier on an honest proof");
    for (tamper, ..) in TAMPER_INSIDE.iter().filter(|t| t.0.starts_with("DomMain")).take(3) {
        let text = output(&native(Some(tamper)));
        assert!(text.contains("native verify: false"), "{tamper}: not rejected:\n{text}");
    }
    assert_ok(&native(Some(TAMPER_OUTSIDE[0])), "a cell outside every domain");
}

const FINAL_HARNESS_MAIN: &str = r#"extern crate alloc;
pub use proofman_verifier::*;
#[allow(dead_code)]
mod verifier;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let vk: Vec<u64> =
        std::fs::read(&args[1]).unwrap().chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
    let proof = VadcopFinalProof::load(&args[2]).unwrap();
    let ok = verifier::verify(&proof, &vk);
    println!("native verify: {ok}");
    std::process::exit(if ok { 0 } else { 1 });
}
"#;

/// DomSmallTwin is DomSmall's PIL: with no fixed columns, only the circuitType its transcript absorbs tells them apart.
#[test]
fn a_self_contained_proof_does_not_verify_as_its_twin() {
    use proofman_fields::{Goldilocks, PrimeField64};
    let dir = TestDir::new("domains_e2e_twin");
    let (lib, key_s, proof) = (witness_lib(), key().display().to_string(), dir.path("small.bin"));
    let args = ["prove-air", "--witness-lib", lib.to_str().unwrap(), "--air", "DomSmall", "--proving-key", &key_s];
    let mut args = args.to_vec();
    args.extend(["--save-proof", proof.to_str().unwrap()]);
    assert_ok(&cli(&args, &[]), "prove-air DomSmall");
    let words: Vec<u64> = fs::read(&proof).unwrap().as_chunks::<8>().0.iter().map(|c| u64::from_le_bytes(*c)).collect();
    let n = words[0] as usize;
    let publics: Vec<Goldilocks> = words[1..1 + n].iter().map(|&w| Goldilocks::from_u64(w)).collect();
    proofman_starks_lib_c::set_hash_family_c(HashFamily::DEFAULT.ffi_id());
    let verify = |air: &str| {
        let si = find_file(key(), &format!("{air}.starkinfo.json")).unwrap().display().to_string();
        let base = si.strip_suffix(".starkinfo.json").unwrap();
        proofman::verify_proof::<Goldilocks>(&words[1 + n..], base, Some(publics.clone()), None, None)
    };
    assert!(verify("DomSmall"), "DomSmall's proof does not verify");
    assert!(!verify("DomSmallTwin"), "DomSmall's proof verifies as DomSmallTwin's");
}

/// `prove --aggregation`, then `verify-stark` and the native vadcop_final verifier; recursive1 refuses a tamper
/// inside a domain (aggregation skips the basic verifier) and accepts one outside.
fn aggregates(gpu: bool) {
    let key = if gpu { recursive_gpu_key() } else { recursive_key() };
    let dir = TestDir::new(if gpu { "domains_e2e_agg_gpu" } else { "domains_e2e_agg_cpu" });
    let flags: &[&str] = if gpu { &["--gpu", "--aggregation"] } else { &["--aggregation"] };
    let zkin = dir.path("zkin");
    fs::create_dir_all(&zkin).unwrap();
    let dump = [("PIL2_DUMP_ZKIN", "recursive1"), ("TMPDIR", zkin.to_str().unwrap())];
    assert_ok(&prove(key, &dir.path("honest"), flags, &dump), "prove --aggregation");
    let proof = dir.path("honest/vadcop_final_proof.bin");
    let verkey = key.join("build/vadcop_final/vadcop_final.verkey.bin");
    let args = ["verify-stark", "--proof", proof.to_str().unwrap(), "--verkey", verkey.to_str().unwrap()];
    assert_ok(&cli(&args, &[]), "verify-stark");
    let src = dir.path("final_harness");
    fs::create_dir_all(src.join("src")).unwrap();
    fs::copy(key.join("build/vadcop_final/vadcop_final.verifier.rs"), src.join("src/verifier.rs")).unwrap();
    let harness = common::build_harness(&src, "domains_final_harness", FINAL_HARNESS_MAIN, "");
    assert_ok(&Command::new(harness).arg(&verkey).arg(&proof).output().unwrap(), "the native vadcop_final verifier");

    let (tamper, ..) = TAMPER_INSIDE[4];
    let text = output(&prove(key, &dir.path("inside"), flags, &tamper_env(Some(tamper))));
    assert!(text.contains("Failed assert in template/function VerifyEvaluations"), "{tamper}:\n{text}");
    assert!(text.contains("of type Recursive1"), "{tamper}: not rejected by recursive1:\n{text}");
    assert_ok(&prove(key, &dir.path("outside"), flags, &tamper_env(Some(TAMPER_OUTSIDE[2]))), TAMPER_OUTSIDE[2]);
    if !gpu {
        recursive1_rejects_its_twins_input(key, &zkin, &dir);
    }
}

/// DomSmall (air 1) and DomSmallTwin (air 2) share their PIL: each recursive1 takes its own input, not the other's.
fn recursive1_rejects_its_twins_input(key: &Path, zkin: &Path, dir: &TestDir) {
    let input = |air: usize| {
        let name = format!("zkin_ag0_air{air}_i");
        let file = fs::read_dir(zkin).unwrap().map(|e| e.unwrap().path());
        let file = file.into_iter().find(|p| p.file_name().unwrap().to_string_lossy().starts_with(&name));
        fs::read(file.unwrap_or_else(|| panic!("no recursive1 input of air {air}"))).unwrap()
    };
    let run = |from: usize, to: usize| {
        let path = dir.path(&format!("swap{from}{to}")).join(format!("zkin_ag0_air{to}_trecursive1.bin"));
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(&path, input(from)).unwrap();
        cli(&["prove-air", "-p", path.to_str().unwrap(), "-k", key.to_str().unwrap()], &[])
    };
    for air in [1, 2] {
        assert_ok(&run(air, air), &format!("air {air}'s recursive1 on its own input"));
    }
    for (from, to) in [(1, 2), (2, 1)] {
        assert_rejected(
            &run(from, to),
            &format!("air {to}'s recursive1 on air {from}'s input"),
            "Error generating witness",
        );
    }
}

#[test]
#[ignore = "setup -r takes minutes: cargo test --release -p proofman-cli --test domains_e2e -- --ignored"]
fn cpu_aggregated_proof_verifies() {
    aggregates(false);
}

#[test]
#[ignore = "setup -r takes minutes, and a GPU: cargo test --release -p proofman-cli --test domains_e2e -- --ignored"]
fn gpu_aggregated_proof_verifies() {
    if gpu_ready("gpu_aggregated_proof_verifies") {
        aggregates(true);
    }
}
