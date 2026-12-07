//! `prove-snark` and `verify-snark` with pilfflonk as the final SNARK: a `SnarkProof` of protocol
//! pilfflonk (`proofman::PILFFLONK_PROTOCOL_ID`), its bytes pilfflonk's (pilfflonk/docs/formats.md#proof)
//! and its public the final circuit's publics hash, verified by pilfflonk's JS verifier.
//!
//! - `verify_snark_accepts_a_pilfflonk_proof_and_refuses_every_change`: a pilfflonk proof of the
//!   Fibonacci fixture, set up with the official ptau of the tests (pilfflonk/docs/README.md#tests),
//!   in a `snark_proof.bin`: it is read back as it was written, its JSON views are pilfflonk's, and
//!   `verify-snark` (`--snark-publics`) accepts it, and refuses it with a byte of the proof changed,
//!   with a public changed, cut short or extended, and against the vkey of a setup with another `[τ]₂`:
//!   each one an `InvalidProof`, where a verifier that cannot run is an `InvalidConfiguration`. It compiles the
//!   fixture with the compiler `PIL2C_EXEC` names, which must have `--field`, and needs Node.js.
//! - `prove_snark_wraps_a_vadcop_final_proof_in_pilfflonk`: the wrap of a real vadcop_final proof,
//!   `prove-snark` on the `provingKeySnark/` of `setup-snark` with pilfflonk, its default, of a
//!   blake3 key or a poseidon one (CI's), and `verify-snark` on its proof, with the same refusals;
//!   the publics the Solidity verifier hashes are the vadcop_final proof's, as for PLONK and FFLONK.
//!   It takes its inputs from the environment: `PROVE_SNARK_PROVING_KEY`, the `provingKeySnark/`,
//!   beside the key's `provingKey/` (the recursivef's `.consttree` is written in its
//!   `recursivef/` if it is not), and `PROVE_SNARK_PROOF`, the `vadcop_final_proof.bin`.
//!
//! Both are `#[ignore]`d:
//!
//! ```text
//! PIL2C_EXEC=<pil2-compiler>/src/pil.js cargo test --release -p proofman-cli \
//!     --features proofman-starks-lib-c/cpu-only --test snark_pilfflonk \
//!     -- --ignored verify_snark_accepts_a_pilfflonk_proof_and_refuses_every_change
//! PROVE_SNARK_PROVING_KEY=<provingKeySnark> PROVE_SNARK_PROOF=<vadcop_final_proof.bin> \
//!     cargo test --release -p proofman-cli \
//!     --features proofman-starks-lib-c/cpu-only --test snark_pilfflonk \
//!     -- --ignored prove_snark_wraps_a_vadcop_final_proof_in_pilfflonk
//! ```

#[path = "../../pilfflonk/tests/data/fibonacci.rs"]
mod fibonacci;
#[path = "../../pilfflonk/tests/data/ptau.rs"]
mod ptau;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use num_bigint::BigUint;
use pilfflonk_setup::command::{DEFAULT_EXTRA_MULS, DEFAULT_MAX_CONSTRAINT_DEGREE, DEFAULT_MAX_Q_DEGREE, PROVING_KEY_DIR};
use pilfflonk_setup::digest::seal_vkey;
use pilfflonk_setup::{run_setup_pilfflonk, SetupPilfflonkOptions};
use proofman::{get_public_bytes_solidity, verify_snark_proof, SnarkProof, SnarkProtocol, PILFFLONK_PROTOCOL_ID};
use proofman_common::{ProofmanError, PublicsInfo};
use proofman_pilfflonk::{
    prove, FrBytes, JsonFile, PilfflonkGlobalInfo, Proof, ProofJson, ProofNames, ProveOptions, ProvingKey, Vkey,
};
use proofman_verifier::VadcopFinalProof;

/// A fresh directory for the test under the target's temporary directory, removed when dropped.
struct TestDir(PathBuf);

impl TestDir {
    fn new(name: &str) -> Self {
        let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("snark_pilfflonk_{name}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        TestDir(dir)
    }

    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..").canonicalize().unwrap()
}

/// What a command wrote: the CLI logs to stdout, the verifiers to stderr.
fn output(out: &Output) -> String {
    format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr))
}

fn cli(args: &[&str], paths: &[&Path]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_proofman-cli")).args(args).args(paths).output().expect("proofman-cli runs")
}

/// `proofman-cli verify-snark -p <proof> -k <vkey> <statement>`.
fn verify_snark(proof: &Path, vkey: &Path, statement: &[String]) -> Output {
    let args = ["verify-snark", "-p", proof.to_str().unwrap(), "-k", vkey.to_str().unwrap()];
    Command::new(env!("CARGO_BIN_EXE_proofman-cli")).args(args).args(statement).output().expect("proofman-cli runs")
}

/// The statement `--snark-publics <publics>`.
fn publics_statement(publics: &[u8]) -> Vec<String> {
    let hex: String = publics.iter().map(|b| format!("{b:02x}")).collect();
    vec!["--snark-publics".into(), hex]
}

/// Compiles the Fibonacci fixture over BN128 to `pilout` with `PIL2C_EXEC`.
fn compile_fibonacci(pilout: &Path) {
    let compiler = std::env::var("PIL2C_EXEC").expect("PIL2C_EXEC must name a pil2com that has `--field`");
    let out = Command::new(compiler)
        .current_dir(repo_root())
        .arg("pilfflonk/tests/fixtures/fibonacci/fibonacci.pil")
        .args(["-I", "pil2-components/lib/std/pil", "--field", "bn128", "-o"])
        .arg(pilout)
        .output()
        .expect("PIL2C_EXEC runs");
    assert!(out.status.success(), "pil2com: {}", output(&out));
}

/// The pilfflonk key of `pilout` in `build`, set up with the ptau at `ptau`, and its vkey.
fn set_up(pilout: &Path, build: &Path, ptau: &Path) -> (PathBuf, PathBuf) {
    let opts = SetupPilfflonkOptions {
        airout_path: pilout.to_path_buf(),
        build_dir: build.to_path_buf(),
        powers_of_tau: ptau.to_path_buf(),
        max_constraint_degree: DEFAULT_MAX_CONSTRAINT_DEGREE,
        extra_muls: DEFAULT_EXTRA_MULS,
        max_q_degree: DEFAULT_MAX_Q_DEGREE,
        no_packing: false,
        solidity: false,
    };
    run_setup_pilfflonk(&opts).unwrap();
    let proving_key = build.join(PROVING_KEY_DIR);
    let vkey = vkey_of(&proving_key);
    (proving_key, vkey)
}

/// The vkey of a pilfflonk `provingKey/`.
fn vkey_of(proving_key: &Path) -> PathBuf {
    PilfflonkGlobalInfo::from_proving_key(proving_key).unwrap().vkey_path(proving_key)
}

/// `proof` with the last byte of its first evaluation flipped: a scalar still below `r` (unless it
/// was `r − 1`, which gives `r`, a proof the reader refuses), and no longer the proof's.
fn with_an_evaluation_changed(proof: &SnarkProof, vkey: &Vkey) -> SnarkProof {
    let shape = ProofNames::of_vkey(vkey).unwrap().shape();
    let first_evaluation = (shape.n_commitments + 2) * 64;
    let mut changed = proof.clone();
    changed.proof_bytes[first_evaluation + 31] ^= 1;
    changed
}

/// `proof` with the last byte of its first public flipped.
fn with_a_public_changed(proof: &SnarkProof) -> SnarkProof {
    let mut changed = proof.clone();
    changed.public_snark_bytes[31] ^= 1;
    changed
}

/// `proof` with `delta` bytes more, zeros, or fewer: a proof of another length than its vkey's.
fn resized(proof: &SnarkProof, delta: isize) -> SnarkProof {
    let mut changed = proof.clone();
    changed.proof_bytes.resize(proof.proof_bytes.len().checked_add_signed(delta).unwrap(), 0);
    changed
}

/// `verify-snark` refuses `proof` against `vkey` and `statement`, saved in `dir` as `name`: another
/// exit status than 0, and the reason it gives.
fn refused(dir: &TestDir, name: &str, proof: &SnarkProof, vkey: &Path, statement: &[String], reason: &str) {
    let path = dir.file(name);
    proof.save(&path).unwrap();
    let out = verify_snark(&path, vkey, statement);
    assert!(!out.status.success(), "{name}: {}", output(&out));
    assert!(output(&out).contains(reason), "{name}: {}", output(&out));
}

/// `verify_snark_proof` rejects `proof` against `vkey`, an `InvalidProof`, with the reason `reason`.
fn rejected(proof: &SnarkProof, vkey: &Path, reason: &str) {
    match verify_snark_proof(proof, vkey) {
        Err(ProofmanError::InvalidProof(message)) => {
            assert!(message.starts_with("SNARK proof was not verified: ") && message.contains(reason), "{message}")
        }
        other => panic!("{other:?}"),
    }
}

/// What `verify-snark` says of a proof whose public is not the pinned statement's.
const NOT_PINNED: &str = "does not match the expected (pinned) statement";

/// `verify-snark` and `verify_snark_proof` refuse `proof` cut short and extended, by a byte and by a
/// word, before the verifier runs: its bytes are not those of a proof of `vkey`.
fn other_lengths_refused(dir: &TestDir, proof: &SnarkProof, vkey: &Path, statement: &[String]) {
    let not_of_the_vkey = "not those of a proof of the vkey";
    for delta in [-32, -1, 1, 32] {
        let changed = resized(proof, delta);
        refused(dir, &format!("resized{delta}.bin"), &changed, vkey, statement, not_of_the_vkey);
        rejected(&changed, vkey, not_of_the_vkey);
    }
}

/// `verify-snark` does not verify the proof at `proof` when the pilfflonk verifier cannot run, its
/// directory (`PILFFLONK_JS`) one without it: the verification fails, and does not reject the proof.
fn fails_without_its_verifier(dir: &TestDir, proof: &Path, vkey: &Path, statement: &[String]) {
    let out = Command::new(env!("CARGO_BIN_EXE_proofman-cli"))
        .args(["verify-snark", "-p", proof.to_str().unwrap(), "-k", vkey.to_str().unwrap()])
        .args(statement)
        .env("PILFFLONK_JS", &dir.0)
        .output()
        .expect("proofman-cli runs");
    assert!(!out.status.success(), "{}", output(&out));
    let failed = "Invalid configuration: Failed to run the pilfflonk verifier";
    assert!(
        output(&out).contains(failed) && output(&out).contains("is not the pilfflonk verifier"),
        "{}",
        output(&out)
    );
}

#[test]
#[ignore = "needs PIL2C_EXEC and Node.js"]
fn verify_snark_accepts_a_pilfflonk_proof_and_refuses_every_change() {
    let dir = TestDir::new("fibonacci");
    let pilout = dir.file("fibonacci.pilout");
    compile_fibonacci(&pilout);
    // More powers than the Fibonacci's largest degree, grouped by default (pilfflonk_verify.rs).
    let (proving_key, vkey_path) = set_up(&pilout, &dir.file("build"), &ptau::official(1024));
    // The key of a ptau whose [τ]₂ is the official one's [τ²]₂: the same commitments, another X_2.
    let other_ptau = dir.file("other_tau.ptau");
    ptau::with_another_tau_in_g2(&ptau::official(1024), &other_ptau);
    let (_, other_vkey) = set_up(&pilout, &dir.file("other"), &other_ptau);

    let proved = {
        let key = ProvingKey::load(&proving_key).unwrap();
        prove(&key, &fibonacci::witness(8, [1, 2]), &ProveOptions::default()).unwrap()
    };
    let public_snark_bytes = proved.publics.0.iter().flat_map(FrBytes::to_be_bytes).collect();
    let proof = SnarkProof::new(proved.proof.to_bytes(), vec![], public_snark_bytes, PILFFLONK_PROTOCOL_ID);

    // snark_proof.bin is read back as it was written.
    let path = dir.file("snark_proof.bin");
    proof.save(&path).unwrap();
    let back = SnarkProof::load(&path).unwrap();
    assert_eq!(
        (&back.proof_bytes, &back.public_bytes, &back.public_snark_bytes, back.protocol_id),
        (&proof.proof_bytes, &proof.public_bytes, &proof.public_snark_bytes, proof.protocol_id)
    );
    assert!(matches!(SnarkProtocol::from_protocol_id(back.protocol_id), Ok(SnarkProtocol::Pilfflonk)));

    // Its JSON views are the prover's proof.json and publics.json, and give the proof back.
    let vkey = Vkey::read(&vkey_path).unwrap();
    let (proof_json, publics_json) = back.convert_to_json_with_vkey(&vkey_path).unwrap();
    assert_eq!(proof_json, serde_json::to_value(proved.proof_json().unwrap()).unwrap());
    assert_eq!(publics_json, serde_json::to_value(&proved.publics).unwrap());
    let names = ProofNames::of_vkey(&vkey).unwrap();
    let read_json = ProofJson::from_json_str(&proof_json.to_string()).unwrap();
    assert_eq!(Proof::from_json(&read_json, &names).unwrap(), proved.proof);

    let statement = publics_statement(&proof.public_snark_bytes);
    let out = verify_snark(&path, &vkey_path, &statement);
    assert!(out.status.success(), "{}", output(&out));
    assert!(output(&out).contains("SNARK proof was verified"), "{}", output(&out));
    assert!(verify_snark_proof(&back, &vkey_path).is_ok());

    let not_verified = "SNARK proof was not verified";
    let changed = with_a_public_changed(&proof);
    refused(&dir, "evaluation.bin", &with_an_evaluation_changed(&proof, &vkey), &vkey_path, &statement, not_verified);
    refused(&dir, "public.bin", &changed, &vkey_path, &statement, NOT_PINNED);
    let changed_statement = publics_statement(&changed.public_snark_bytes);
    refused(&dir, "public_pinned.bin", &changed, &vkey_path, &changed_statement, not_verified);
    refused(&dir, "other_vkey.bin", &proof, &other_vkey, &statement, not_verified);
    rejected(&with_an_evaluation_changed(&proof, &vkey), &vkey_path, "the pilfflonk verifier rejects it");
    other_lengths_refused(&dir, &proof, &vkey_path, &statement);
    fails_without_its_verifier(&dir, &path, &vkey_path, &statement);
}

/// The vkey at `path` with its first fixed commitment `f0` = (x, y) as (x, q − y), and its digest resealed:
/// a vkey of another key, of the same shape.
fn with_a_fixed_commitment_negated(path: &Path) -> Vkey {
    let q = BigUint::parse_bytes(b"21888242871839275222246405745257275088696311157297823662689037894645226208583", 10)
        .unwrap();
    let mut vkey: serde_json::Value = serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap();
    let y = &mut vkey["f0"][1];
    let negated = &q - BigUint::parse_bytes(y.as_str().unwrap().as_bytes(), 10).unwrap();
    *y = serde_json::Value::String(negated.to_string());
    seal_vkey(serde_json::from_value(vkey).unwrap()).unwrap()
}

/// An environment variable the wrap's test takes its inputs from.
fn env_path(name: &str) -> PathBuf {
    PathBuf::from(std::env::var_os(name).unwrap_or_else(|| panic!("{name} must be set (see the module)")))
}

#[test]
#[ignore = "needs a provingKeySnark/ of pilfflonk, a vadcop_final proof and Node.js (see the module)"]
fn prove_snark_wraps_a_vadcop_final_proof_in_pilfflonk() {
    let proving_key_snark = env_path("PROVE_SNARK_PROVING_KEY");
    let vadcop_final_proof = env_path("PROVE_SNARK_PROOF");
    let dir = TestDir::new("wrap");

    let out = cli(
        &["prove-snark", "-p", vadcop_final_proof.to_str().unwrap(), "-k"],
        &[&proving_key_snark, Path::new("-o"), &dir.0],
    );
    assert!(out.status.success(), "{}", output(&out));
    let path = dir.file("snark_proof.bin");
    let proof = SnarkProof::load(&path).unwrap();
    assert_eq!(proof.protocol_id, PILFFLONK_PROTOCOL_ID);

    // One public, the final circuit's publics hash, and as many bytes as a proof of the key has; the
    // publics the Solidity verifier hashes, as for PLONK and FFLONK.
    let vkey_path = vkey_of(&proving_key_snark.join("final").join(PROVING_KEY_DIR));
    let vkey = Vkey::read(&vkey_path).unwrap();
    assert_eq!(vkey.n_public, 1);
    assert_eq!(proof.public_snark_bytes.len(), 32);
    assert_eq!(proof.proof_bytes.len(), ProofNames::of_vkey(&vkey).unwrap().shape().byte_len());
    let vadcop_publics = VadcopFinalProof::load(&vadcop_final_proof).unwrap().proof_with_publics();
    let publics_info = PublicsInfo::from_folder(&proving_key_snark).unwrap();
    let solidity_publics = &vadcop_publics[1..1 + vadcop_publics[0] as usize];
    assert_eq!(proof.public_bytes, get_public_bytes_solidity(&publics_info, solidity_publics).unwrap());

    // The statement: the key's rootC and, if it commits to one, the program VK.
    let info = proving_key_snark.join("publics_info.json");
    let rootc = proving_key_snark.join("vadcop_final.verkey.json");
    let mut statement = vec!["--publics-info", info.to_str().unwrap(), "--rootc", rootc.to_str().unwrap()];
    let program_vk = serde_json::to_string(&publics_info.program_vk(solidity_publics).unwrap()).unwrap();
    if publics_info.has_program_vk() {
        statement.extend(["--program-vk", &program_vk]);
    }
    let statement: Vec<String> = statement.into_iter().map(String::from).collect();
    let out = verify_snark(&path, &vkey_path, &statement);
    assert!(out.status.success(), "{}", output(&out));

    let not_verified = "SNARK proof was not verified";
    refused(&dir, "evaluation.bin", &with_an_evaluation_changed(&proof, &vkey), &vkey_path, &statement, not_verified);
    refused(&dir, "public.bin", &with_a_public_changed(&proof), &vkey_path, &statement, NOT_PINNED);
    rejected(&with_a_public_changed(&proof), &vkey_path, "the pilfflonk verifier rejects it");
    other_lengths_refused(&dir, &proof, &vkey_path, &statement);
    fails_without_its_verifier(&dir, &path, &vkey_path, &statement);
    // Another key's vkey, of the same shape: its first fixed commitment negated, and resealed.
    let other_vkey = dir.file("other.vkey.json");
    fs::write(&other_vkey, serde_json::to_string_pretty(&with_a_fixed_commitment_negated(&vkey_path)).unwrap())
        .unwrap();
    let other = dir.file("other_vkey.bin");
    proof.save(&other).unwrap();
    let out = verify_snark(&other, &other_vkey, &statement);
    assert!(!out.status.success() && output(&out).contains(not_verified), "{}", output(&out));
}
