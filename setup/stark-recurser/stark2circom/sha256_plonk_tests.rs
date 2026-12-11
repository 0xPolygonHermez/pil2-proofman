//! `Sha256Plonk` (circuits.bn128/sha256_plonk.circom) is a drop-in for circomlib's `Sha256(nBits)`
//! in the publics hash of the BN128 circuits: it must give the same digest, padding and bit order
//! included. Its witness is computed here, compiled by circom (wasm, run by node), for lengths on
//! both sides of the one-block/two-block boundary and not multiples of 8, checked against the
//! circuit's R1CS and its digest compared with a bit-level SHA-256 on `sha2`'s compression.
//!
//! Requires `circom`, `node` and circomlib: `CIRCOMLIB_PATH` as the setup takes it, else
//! `setup/pil2-stark/node_modules` (`npm install` there, as CI does). When one is missing the test
//! prints why and passes, so `cargo test --workspace` still works without them.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use num_bigint::BigUint;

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

/// The sections of an iden3 binary file (`wtns`, `r1cs`): (type, body).
fn sections<'a>(bytes: &'a [u8], magic: &[u8; 4]) -> Vec<(u32, &'a [u8])> {
    assert_eq!(&bytes[..4], magic, "not a {} file", String::from_utf8_lossy(magic));
    let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
    let u64_at = |at: usize| u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap()) as usize;
    let mut at = 12;
    (0..u32_at(8))
        .map(|_| {
            let (kind, len) = (u32_at(at), u64_at(at + 4));
            at += 12 + len;
            (kind, &bytes[at - len..at])
        })
        .collect()
}

fn section<'a>(all: &[(u32, &'a [u8])], kind: u32) -> &'a [u8] {
    all.iter().find(|(k, _)| *k == kind).unwrap_or_else(|| panic!("no section {kind}")).1
}

fn u32_le(bytes: &[u8], at: usize) -> usize {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize
}

/// The witness values of a `.wtns` file (section 1 the header with the field element size, 2 the
/// values), as little-endian words of that size.
fn read_wtns(bytes: &[u8]) -> Vec<Vec<u8>> {
    let all = sections(bytes, b"wtns");
    let n8 = u32_le(section(&all, 1), 0);
    section(&all, 2).chunks(n8).map(|c| c.to_vec()).collect()
}

/// Asserts that `witness` satisfies every A·B = C of the `.r1cs` file `bytes`.
fn check_r1cs(bytes: &[u8], witness: &[Vec<u8>], n: usize) {
    let all = sections(bytes, b"r1cs");
    let header = section(&all, 1);
    let n8 = u32_le(header, 0);
    let p = BigUint::from_bytes_le(&header[4..4 + n8]);
    let n_constraints = u32_le(header, 4 + n8 + 24);
    let w: Vec<BigUint> = witness.iter().map(|v| BigUint::from_bytes_le(v)).collect();
    let body = section(&all, 2);
    let mut at = 0;
    let mut lc = || {
        let terms = u32_le(body, at);
        at += 4;
        let mut acc = BigUint::default();
        for _ in 0..terms {
            let coef = BigUint::from_bytes_le(&body[at + 4..at + 4 + n8]);
            acc += coef * &w[u32_le(body, at)];
            at += 4 + n8;
        }
        acc % &p
    };
    for i in 0..n_constraints {
        let (a, b, c) = (lc(), lc(), lc());
        assert_eq!((a * b) % &p, c, "Sha256Plonk({n}): constraint {i} not satisfied");
    }
}

/// The digest bits `Sha256Plonk(n)` computes on `bits` (each byte most significant bit first), its
/// witness checked against the circuit's R1CS.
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
    check_r1cs(&fs::read(dir.join("c.r1cs")).unwrap(), &values, n);
    // Wire 0 is the constant 1; the outputs, out[0..256], come next.
    values[1..257]
        .iter()
        .map(|v| {
            assert!(v[1..].iter().all(|&b| b == 0) && v[0] <= 1, "a digest bit that is not a bit");
            v[0]
        })
        .collect()
}

/// SHA-256 of a message of any number of bits, padded here (FIPS 180-4 §5.1.1).
fn reference_digest(bits: &[u8]) -> Vec<u8> {
    let mut padded = bits.to_vec();
    padded.push(1);
    while padded.len() % 512 != 448 {
        padded.push(0);
    }
    padded.extend((0..64).rev().map(|i| ((bits.len() as u64 >> i) & 1) as u8));
    let bytes: Vec<u8> = padded.chunks(8).map(|c| c.iter().fold(0u8, |acc, &b| (acc << 1) | b)).collect();
    let mut state = [0x6a09e667u32, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    for block in bytes.chunks(64) {
        sha2::compress256(&mut state, &[*sha2::digest::generic_array::GenericArray::from_slice(block)]);
    }
    state.iter().flat_map(|word| (0..32).rev().map(move |i| ((word >> i) & 1) as u8)).collect()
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
    // publics hash of the unit test's getSha256Inputs; 1, 447, 455 and 1001 are not whole bytes.
    for n in [1usize, 8, 384, 440, 447, 448, 455, 512, 1000, 1001, 1280] {
        let dir = std::env::temp_dir().join(format!("sha256_plonk_{}_{n}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("c.circom"),
            format!("pragma circom 2.1.0;\ninclude \"sha256_plonk.circom\";\ncomponent main = Sha256Plonk({n});\n"),
        )
        .unwrap();
        let out = Command::new("circom")
            .arg(dir.join("c.circom"))
            .args(["--O1", "--wasm", "--r1cs", "-o"])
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
            if n % 8 == 0 {
                let bytes: Vec<u8> = bits.chunks(8).map(|c| c.iter().fold(0u8, |acc, &b| (acc << 1) | b)).collect();
                let whole: Vec<u8> =
                    Sha256::digest(&bytes).iter().flat_map(|byte| (0..8).rev().map(move |i| (byte >> i) & 1)).collect();
                assert_eq!(reference_digest(&bits), whole, "the bit-level oracle on {n} bits");
            }
            assert_eq!(circuit_digest(&dir, n, &bits), reference_digest(&bits), "Sha256Plonk({n}) on {bits:?}");
        }
        fs::remove_dir_all(&dir).unwrap();
    }
}
