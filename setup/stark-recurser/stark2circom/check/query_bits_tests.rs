//! `QueryBits` against the native query draw: the nonce always feeds the indices, and at 0 bits it must be 0.

use proofman_fields::{query_positions, Blake3Transcript, Goldilocks};

use super::tests::{circom_exec, gl_libs, Scratch};
use super::witness::{compile, Backend, Circom};

#[test]
fn zero_bit_query_bits_are_native_and_need_nonce_zero() {
    let Some(exec) = circom_exec() else { return };
    let (n, bits) = (3u64, 5u64);
    let main = format!(
        "pragma circom 2.1.0;\npragma custom_templates;\ninclude \"hash/blake3/pow.circom\";\n\
         include \"verifier/transcript_blake3.circom\";\ninclude \"verifier/transcript.circom\";\n\
         // main's inputs carry no tags\n\
         template Main() {{\n  signal input challenge[3];\n  signal input nonce;\n  signal input enable;\n\
           signal output queries[{n}][{bits}];\n  enable * (enable - 1) === 0;\n  signal {{binary}} e <== enable;\n\
           queries <== QueryBits({n}, {bits}, 0)(challenge, nonce, e);\n}}\ncomponent main = Main();\n"
    );
    let dir = Scratch::new("query_bits");
    let c =
        compile(&Circom { exec: &exec, libs: &gl_libs() }, &dir.0, "qb", &main, "goldilocks", Backend::Wasm).unwrap();
    let challenge = [11u64, 22, 33];
    let input = |nonce: u64| {
        serde_json::json!({ "challenge": challenge.map(|v| v.to_string()), "nonce": nonce.to_string(), "enable": "1" })
            .to_string()
    };

    let w: Vec<Goldilocks> = c.witness(&input(0), "qb0").unwrap();
    let bit = |q: u64, b: u64| w[c.wire(&format!("queries[{q}][{b}]")).unwrap()];
    let got: Vec<u64> =
        (0..n).map(|q| (0..bits).map(|b| (bit(q, b) == Goldilocks::new(1)) as u64 * (1 << b)).sum()).collect();
    let native = query_positions::<Goldilocks, Blake3Transcript<Goldilocks>>(
        &challenge.map(Goldilocks::new),
        Goldilocks::new(0),
        n,
        bits,
    );
    assert_eq!(got, native);

    assert!(c.witness::<Goldilocks>(&input(1), "qb1").is_err(), "a free nonce would pick the queries");
}
