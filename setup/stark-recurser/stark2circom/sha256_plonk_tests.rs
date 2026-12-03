//! `Sha256Plonk` (circuits.bn128/sha256_plonk.circom) is a drop-in for circomlib's `Sha256(nBits)`
//! in the publics hash of the BN128 circuits: it must give the same digest, padding and bit order
//! included. Its witness is computed here, compiled by circom (wasm, run by node), for lengths on
//! both sides of the one-block/two-block boundary, and compared with the `sha2` crate.
//!
//! Requires `circom`, `node` and circomlib: `CIRCOMLIB_PATH` as the setup takes it, else
//! `setup/pil2-stark/node_modules` (`npm install` there, as CI does). When one is missing the test
//! prints why and passes, so `cargo test --workspace` still works without them.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use rand::RngExt;
use sha2::{Digest, Sha256};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..").join("..")
}

fn have(cmd: &str) -> bool {
    Command::new(cmd).arg("--version").output().map(|o| o.status.success()).unwrap_or(false)
}

fn circomlib() -> PathBuf {
    match std::env::var("CIRCOMLIB_PATH") {
        Ok(path) if !path.is_empty() => PathBuf::from(path),
        _ => repo_root().join("setup/pil2-stark/node_modules/circomlib/circuits"),
    }
}

fn missing_prerequisite() -> Option<String> {
    for cmd in ["circom", "node"] {
        if !have(cmd) {
            return Some(format!("{cmd} not on PATH"));
        }
    }
    let lib = circomlib();
    (!lib.join("bitify.circom").exists()).then(|| format!("circomlib not at {}", lib.display()))
}

/// The witness values of a `.wtns` file (iden3's format: sections of type 1, the header with the
/// field element size, and 2, the values), as little-endian words of that size.
fn read_wtns(bytes: &[u8]) -> Vec<Vec<u8>> {
    assert_eq!(&bytes[..4], b"wtns", "not a wtns file");
    let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
    let u64_at = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap()) as usize;
    let (mut at, mut n8, mut values) = (12, 0, None);
    for _ in 0..u32_at(8) {
        let (kind, len) = (u32_at(at), u64_at(at + 4));
        let body = at + 12;
        match kind {
            1 => n8 = u32_at(body),
            2 => values = Some(&bytes[body..body + len]),
            _ => {}
        }
        at = body + len;
    }
    values.expect("no values section").chunks(n8).map(|c| c.to_vec()).collect()
}

/// The digest bits `Sha256Plonk(n)` computes on `bits` (each byte most significant bit first).
fn circuit_digest(dir: &std::path::Path, n: usize, bits: &[u8]) -> Vec<u8> {
    let (input, wtns, js) = (dir.join("in.json"), dir.join("w.wtns"), dir.join("c_js"));
    fs::write(&input, serde_json::json!({ "in": bits }).to_string()).unwrap();
    let out = Command::new("node")
        .arg(js.join("generate_witness.js"))
        .arg(js.join("c.wasm"))
        .arg(&input)
        .arg(&wtns)
        .output()
        .expect("failed to run node");
    assert!(out.status.success(), "witness of Sha256Plonk({n}) failed:\n{}", String::from_utf8_lossy(&out.stderr));
    let values = read_wtns(&fs::read(&wtns).unwrap());
    // Wire 0 is the constant 1; the outputs, out[0..256], come next.
    values[1..257]
        .iter()
        .map(|v| {
            assert!(v[1..].iter().all(|&b| b == 0) && v[0] <= 1, "a digest bit that is not a bit");
            v[0]
        })
        .collect()
}

fn reference_digest(bits: &[u8]) -> Vec<u8> {
    let bytes: Vec<u8> = bits.chunks(8).map(|c| c.iter().fold(0u8, |acc, &b| (acc << 1) | b)).collect();
    Sha256::digest(&bytes).iter().flat_map(|byte| (0..8).rev().map(move |i| (byte >> i) & 1)).collect()
}

#[test]
fn sha256_plonk_matches_sha256() {
    if let Some(why) = missing_prerequisite() {
        eprintln!("skipping sha256_plonk_matches_sha256: {why}");
        return;
    }
    let circuits = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("stark2circom/circom_verifier/circuits.bn128");
    let mut rng = rand::rng();
    // One block up to 447 bits (with the 1 bit and the 64-bit length), two from 448; 384 is the
    // publics hash of the unit test's getSha256Inputs.
    for n in [8usize, 384, 440, 448, 512, 1000] {
        let dir = std::env::temp_dir().join(format!("sha256_plonk_{}_{n}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("c.circom"),
            format!("pragma circom 2.1.0;\ninclude \"sha256_plonk.circom\";\ncomponent main = Sha256Plonk({n});\n"),
        )
        .unwrap();
        let out = Command::new("circom")
            .arg(dir.join("c.circom"))
            .args(["--O1", "--wasm", "-o"])
            .arg(&dir)
            .arg("-l")
            .arg(&circuits)
            .arg("-l")
            .arg(circomlib())
            .output()
            .expect("failed to run circom");
        assert!(out.status.success(), "circom failed on Sha256Plonk({n}):\n{}", String::from_utf8_lossy(&out.stderr));

        let random: Vec<u8> = (0..n).map(|_| rng.random_range(0..2u8)).collect();
        for bits in [vec![0u8; n], vec![1u8; n], random] {
            assert_eq!(circuit_digest(&dir, n, &bits), reference_digest(&bits), "Sha256Plonk({n}) on {bits:?}");
        }
        fs::remove_dir_all(&dir).unwrap();
    }
}
