//! `MlVerifierTranscript` on real multilinear basic proofs: every challenge and query index is `ml_transcript`'s
//! with the global seed, also for keys reshaped to other grinding bits and to no skip round.
//! Run: PIL2_PROVING_KEY=<provingKey> PIL2_BASIC_PROOFS=<basic_proofs.bin> \
//!   cargo test --release -p pil2-stark-recurser ml_transcript -- --ignored

use std::collections::BTreeSet;
use std::path::Path;

use proofman_common::{load_ml_key, GlobalInfo, ProofType, StarkInfo};
use proofman_fields::{Field, Goldilocks, PrimeField64};
use proofman_verifier::multilinear::{
    block_query_bits, boolean_point, challenge_ids_for_stage, eq_eval, fold_schedule, gruen_round, interpolate_at,
    ml_transcript, pow_eval, verifier_sumcheck_round, Ext, Grind, MlGrinding, MlProof, MlSeed, MlVerifierKey, PowSite,
};

use super::basic_values_tests::{env_basic_proofs, BasicProof};
use super::tests::{circom_exec, gl_libs, Scratch};
use super::witness::{compile, Backend, Circom, Compiled};
use crate::stark2circom::circom_verifier::lib_params::{key_functions, KeyData};

/// The template's single-challenge outputs.
const SCALARS: [&str; 6] = ["gkrMu", "alpha", "beta", "skipGamma", "gamma", "delta"];

/// The template's outputs on `proof`, natively: (name, challenges), and the query index bits.
fn native_outputs(vk: &MlVerifierKey, proof: &MlProof, gc: Ext) -> (Vec<(&'static str, Vec<Ext>)>, Vec<u64>) {
    let ch = ml_transcript(vk, proof, MlSeed::Global(gc)).unwrap();
    let gkr = ch.bus.as_ref();
    let steps = || gkr.into_iter().flat_map(|g| &g.steps);
    let whir = &ch.whir.blocks;
    let outs = vec![
        ("ch2", challenge_ids_for_stage(vk, 2).map(|i| ch.stage[i]).collect()),
        ("gkrLambda", steps().map(|s| s.lambda).collect()),
        ("gkrRho", steps().flat_map(|s| s.rho.clone()).collect()),
        ("gkrMus", steps().flat_map(|s| s.mus.clone()).collect()),
        ("gkrMu", vec![gkr.map_or(Ext::ZERO, |g| g.mu)]),
        ("r", ch.r.clone()),
        ("alpha", vec![ch.alpha]),
        ("beta", vec![ch.beta]),
        ("skipGamma", vec![ch.skip_gamma]),
        ("lambdaX", ch.lambda_x.clone()),
        ("gamma", vec![ch.gamma]),
        ("u", ch.u.clone()),
        ("delta", vec![ch.delta]),
        ("whirAlpha", whir.iter().flat_map(|b| b.alphas.clone()).collect()),
        ("whirOod", whir.iter().flat_map(|b| b.ood_point.clone().unwrap_or_default()).collect()),
        ("whirGamma", whir.iter().map(|b| b.gamma).collect()),
        ("tail", ch.whir.tail.clone()),
    ];
    let n = vk.n_bits as usize;
    let (ks, n0) = (fold_schedule(&vk.params, n).unwrap(), vk.params.n0_bits(n));
    let bits = whir.iter().enumerate().flat_map(|(b, blk)| {
        let q_bits = block_query_bits(n0, &ks, b);
        blk.queries.iter().flat_map(move |&q| (0..q_bits).map(move |j| (q >> j) & 1))
    });
    (outs, bits.collect())
}

/// `MlVerifierTranscript(0)` over `vk`, its outputs re-exported by the main (`outs` gives their sizes).
fn transcript_circuit(
    dir: &Path,
    stem: &str,
    vk: &MlVerifierKey,
    outs: &[(&str, Vec<Ext>)],
    n_query_bits: usize,
) -> Compiled {
    let exec = circom_exec().unwrap();
    let mut body = String::new();
    for (name, v) in outs {
        let dims = if SCALARS.contains(name) { String::new() } else { format!("[{}]", v.len().max(1)) };
        body += &format!("    signal output {name}{dims}[3] <== t.{name};\n");
    }
    let key = KeyData::ml(vk).unwrap();
    let main = format!(
        "pragma circom 2.1.0;\npragma custom_templates;\ninclude \"hash/blake3/pow.circom\";\n\
         include \"verifier/transcript_blake3.circom\";\ninclude \"verifier/ml/transcript.circom\";\n{}\
         // main's inputs carry no tags\n\
         template Main() {{\n    signal input proof[key_proofSize(0)];\n    signal input publics[key_nPublics(0)];\n    \
         signal input globalChallenge[3];\n    signal input enable;\n    enable * (enable - 1) === 0;\n    \
         signal {{binary}} e <== enable;\n    component t = MlVerifierTranscript(0);\n    t.proof <== proof;\n    \
         t.publics <== publics;\n    t.globalChallenge <== globalChallenge;\n    t.enable <== e;\n{body}    \
         signal output whirQueries[{n_query_bits}] <== t.whirQueries;\n}}\ncomponent main = Main();\n",
        key_functions(std::slice::from_ref(&key)),
    );
    compile(&Circom { exec: &exec, libs: &gl_libs() }, dir, stem, &main, "goldilocks", Backend::Wasm)
        .unwrap_or_else(|e| panic!("{stem}: {e:#}"))
}

fn input(words: &[u64], publics: &[Goldilocks], gc: Ext) -> String {
    let s = |v: &[u64]| v.iter().map(u64::to_string).collect::<Vec<_>>();
    let publics: Vec<u64> = publics.iter().map(Goldilocks::as_canonical_u64).collect();
    let gc: Vec<u64> = gc.value.iter().map(Goldilocks::as_canonical_u64).collect();
    serde_json::json!({ "proof": s(words), "publics": s(&publics), "globalChallenge": s(&gc), "enable": "1" })
        .to_string()
}

/// The circuit's transcript of `proof` under `vk` is the native one; returns the circuit for further inputs.
fn assert_native(dir: &Path, stem: &str, vk: &MlVerifierKey, proof: &MlProof, gc: Ext) -> Compiled {
    let (outs, bits) = native_outputs(vk, proof, gc);
    let c = transcript_circuit(dir, stem, vk, &outs, bits.len());
    let words = proof.to_flat(vk).unwrap();
    let w: Vec<Goldilocks> = c.witness(&input(&words, &proof.publics, gc), stem).unwrap();
    let at = |name: String| w[c.wire(&name).unwrap_or_else(|| panic!("no output {name}"))].as_canonical_u64();
    for (name, v) in &outs {
        let pad = [Ext::ZERO];
        let v = if v.is_empty() { &pad[..] } else { &v[..] };
        for (i, x) in v.iter().enumerate() {
            let at_e = |e| if SCALARS.contains(name) { format!("{name}[{e}]") } else { format!("{name}[{i}][{e}]") };
            let got: Vec<u64> = (0..3).map(|e| at(at_e(e))).collect();
            let want: Vec<u64> = x.value.iter().map(Goldilocks::as_canonical_u64).collect();
            assert_eq!(got, want, "{stem}: {name}[{i}]");
        }
    }
    let got: Vec<u64> = (0..bits.len()).map(|i| at(format!("whirQueries[{i}]"))).collect();
    assert_eq!(got, bits, "{stem}: whirQueries");
    c
}

/// Every grind of `proof`, in draw order.
fn grinds(vk: &MlVerifierKey, proof: &MlProof, gc: Ext) -> Vec<Grind> {
    let ch = ml_transcript(vk, proof, MlSeed::Global(gc)).unwrap();
    std::iter::once(ch.batching).chain(ch.whir.grinds).collect()
}

/// The nonce of `site` in `p`.
fn nonce(p: &mut MlProof, site: PowSite) -> &mut u64 {
    let blocks = &mut p.opening.blocks;
    match site {
        PowSite::Batching => &mut p.batching_nonce,
        PowSite::Folding { block, round } => &mut blocks[block - 1].folding_nonces[round],
        PowSite::Ood { block } => &mut blocks[block - 1].ood_nonce,
        PowSite::Queries { block } => &mut blocks[block - 1].pow_nonce,
    }
}

/// `vk` with every grind at `bits`, and `proof` with nonces ground for it (at 0 bits, all 0).
fn regrind(vk: &MlVerifierKey, proof: &MlProof, gc: Ext, bits: u32) -> (MlVerifierKey, MlProof) {
    let mut vk = vk.clone();
    let blocks = &proof.opening.blocks;
    vk.params.grinding = MlGrinding {
        batching: bits,
        folding: blocks.iter().map(|b| vec![bits; b.folding_nonces.len()]).collect(),
        ood: vec![bits; blocks.len() - 1],
        queries: vec![bits; blocks.len()],
    };
    let mut p = proof.clone();
    // a grind's challenge depends only on the nonces before it
    while let Some(g) = grinds(&vk, &p, gc).into_iter().find(|g| !g.ok(vk.params.hash)) {
        *nonce(&mut p, g.site) = (0..).find(|&x| Grind { nonce: x, ..g }.ok(vk.params.hash)).unwrap();
    }
    (vk, p)
}

/// Each multilinear air of the set: its proof's transcript; the same proof with every grind at 2 bits (each
/// `VerifyPoW` site) and at 0 bits, where a non-zero nonce is refused at each kind of site (Review Focus 4); with a
/// stage-1 airgroup value, refused padded; and with no skip round (Review Focus 5).
#[test]
#[ignore = "needs PIL2_PROVING_KEY and PIL2_BASIC_PROOFS"]
fn ml_transcript_matches_native() {
    if circom_exec().is_none() {
        return;
    }
    let (pk, proofs) = env_basic_proofs();
    let paths = GlobalInfo::new(Path::new(&pk)).unwrap();
    let gc = Ext::from_array(&proofs.global_challenge.map(Goldilocks::new));
    let publics: Vec<Goldilocks> = proofs.publics.iter().copied().map(Goldilocks::new).collect();
    let dir = Scratch::new("ml_transcript");
    let mut seen = BTreeSet::new();
    for inst in proofs.instances.iter().filter(|i| seen.insert((i.airgroup_id, i.air_id))) {
        let BasicProof::Multilinear(words) = &inst.proof else { continue };
        let (ag, air) = (inst.airgroup_id, inst.air_id);
        let base = paths.get_air_setup_path(ag, air, &ProofType::Basic).display().to_string();
        let read = |ext: &str| std::fs::read_to_string(format!("{base}.{ext}")).unwrap();
        let si = StarkInfo::try_from_value(&serde_json::from_str(&read("starkinfo.json")).unwrap()).unwrap();
        let vk = load_ml_key(&si, &read("mlverifier.json")).unwrap();
        let root_c: [u64; 4] = serde_json::from_str(&read("verkey.json")).unwrap();
        let proof = MlProof::from_flat(&vk, words, &root_c.map(Goldilocks::new), &publics, &[]).unwrap();
        assert_native(&dir.0, &format!("t_{ag}_{air}"), &vk, &proof, gc);

        let (vk2, p) = regrind(&vk, &proof, gc, 2);
        assert_native(&dir.0, &format!("g_{ag}_{air}"), &vk2, &p, gc);

        let (zero, mut p) = regrind(&vk, &proof, gc, 0);
        let c = assert_native(&dir.0, &format!("z_{ag}_{air}"), &zero, &p, gc);
        let sites = [PowSite::Batching, PowSite::Folding { block: 1, round: 0 }, PowSite::Ood { block: 1 }];
        for site in sites.into_iter().filter(|s| !matches!(s, PowSite::Ood { .. }) || p.opening.blocks.len() > 1) {
            let mut bad = p.clone();
            *nonce(&mut bad, site) = 1;
            let bad = input(&bad.to_flat(&zero).unwrap(), &publics, gc);
            assert!(c.witness::<Goldilocks>(&bad, "bad").is_err(), "[{ag}:{air}] {site:?} at 0 bits takes nonce 1");
        }

        // a stage-1 airgroup value is one field element (native `stage1_padded`)
        if !p.airgroup_values.is_empty() {
            let mut stage1 = zero.clone();
            stage1.airgroupvalue_stages[0] = 1;
            let mut ok = p.clone();
            ok.airgroup_values[0] = Ext::from_base(ok.airgroup_values[0].value[0]);
            let c = assert_native(&dir.0, &format!("v_{ag}_{air}"), &stage1, &ok, gc);
            let mut bad = ok.clone();
            bad.airgroup_values[0].value[2] = Goldilocks::ONE;
            let bad = input(&bad.to_flat(&stage1).unwrap(), &publics, gc);
            assert!(c.witness::<Goldilocks>(&bad, "bad").is_err(), "[{ag}:{air}] a padded stage-1 value");
        }

        // grinds at 0 bits: the new transcript breaks the proof's
        let mut no_skip = zero;
        no_skip.params.univariate_skip_bits = 0;
        let n = vk.n_bits as usize;
        let round = |i: usize| Ext::from_array(&[Goldilocks::new(i as u64 + 1), Goldilocks::ONE, Goldilocks::ZERO]);
        p.zerocheck_round_polys = (0..n).map(|j| (0..vk.degree).map(|e| round(j * vk.degree + e)).collect()).collect();
        assert_native(&dir.0, &format!("s_{ag}_{air}"), &no_skip, &p, gc);
        eprintln!("[{ag}:{air}] transcript matches (as is, 2-bit and 0-bit grinds, no skip round)");
    }
}

/// xorshift extension elements, canonical.
struct Rng(u64);

impl Rng {
    fn ext(&mut self) -> Ext {
        Ext::from_array(&std::array::from_fn::<_, 3, _>(|_| {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            Goldilocks::new(self.0 % Goldilocks::ORDER_U64)
        }))
    }

    fn exts(&mut self, n: usize) -> Vec<Ext> {
        (0..n).map(|_| self.ext()).collect()
    }
}

fn ext_json(v: &[Ext]) -> serde_json::Value {
    v.iter().map(|x| x.value.iter().map(|g| g.as_canonical_u64().to_string()).collect::<Vec<_>>()).collect()
}

/// The skip round's left side, as `verify_air` computes it.
fn skip_lhs(v: &[Ext], r_p: &[Ext]) -> Ext {
    let l = r_p.len();
    let d = proofman_verifier::multilinear::d_subgroup(l);
    (d.iter().enumerate())
        .map(|(p, &dp)| eq_eval(&boolean_point(p as u64, l), r_p) * interpolate_at(v, Ext::from_base(dp)))
        .sum()
}

/// `MlInterpolate`, the sumcheck and Gruen rounds, `eq`/`pow` and the skip round against the native functions.
#[test]
fn ml_sumcheck_matches_native() {
    let Some(exec) = circom_exec() else { return };
    let main = "pragma circom 2.1.0;\npragma custom_templates;\ninclude \"verifier/ml/skip.circom\";\n\
        template Main() {\n\
          signal input ie[5][3]; signal input x[3]; signal input claim[3]; signal input r[3]; signal input ch[3];\n\
          signal input se[2][3]; signal input sp[3][2][3]; signal input rs[3][3];\n\
          signal input gs[3][3]; signal input gss[2][3][3]; signal input gr2[2][3]; signal input gch[2][3];\n\
          signal input a[4][3]; signal input b[4][3]; signal input z3[3][3];\n\
          signal input v[10][3]; signal input rp[2][3]; signal input sclaim[3];\n\
          signal input v1[4][3]; signal input rp1[1][3]; signal input sclaim1[3]; signal input enable;\n\
          signal input v4[31][3]; signal input rp4[4][3]; signal input sclaim4[3];\n\
          enable * (enable - 1) === 0;\n  signal {binary} en <== enable;\n\
          signal output interp[3] <== MlInterpolate(5)(ie, x);\n\
          signal output sc[3] <== MlSumcheckRound(2)(claim, se, r);\n\
          signal output scs[3] <== MlSumcheckRounds(3, 2)(claim, sp, rs);\n\
          signal output gr[3] <== MlGruenRound(3)(claim, gs, r, ch);\n\
          signal output grs[3] <== MlGruenRounds(2, 3)(claim, gss, gr2, gch);\n\
          signal output eq[3] <== MlEq(4)(a, b);\n\
          component e0 = MlEq(0);\n  signal output eq0[3] <== e0.out;\n\
          signal output eqb[3] <== MlEqBool(4, 11)(a);\n\
          signal output eqt[8][3] <== MlEqTable(3)(z3);\n\
          signal output pw[3] <== MlPow(4)(x, a);\n\
          component p0 = MlPow(0);\n  p0.z <== x;\n  signal output pw0[3] <== p0.out;\n\
          signal output sk[3] <== MlSkipRound(2, 10)(v, rp, sclaim, x, en);\n\
          signal output sk1[3] <== MlSkipRound(1, 4)(v1, rp1, sclaim1, x, en);\n\
          signal output sk4[3] <== MlSkipRound(4, 31)(v4, rp4, sclaim4, x, en);\n\
        }\ncomponent main = Main();\n";
    let dir = Scratch::new("ml_sumcheck");
    let c = compile(&Circom { exec: &exec, libs: &gl_libs() }, &dir.0, "sc", main, "goldilocks", Backend::Wasm)
        .unwrap_or_else(|e| panic!("{e:#}"));

    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let (ie, x, claim, r, ch) = (rng.exts(5), rng.ext(), rng.ext(), rng.ext(), rng.ext());
    let (se, sp, rs) = (rng.exts(2), [rng.exts(2), rng.exts(2), rng.exts(2)], rng.exts(3));
    let (gs, gss, gr2, gch) = (rng.exts(3), [rng.exts(3), rng.exts(3)], rng.exts(2), rng.exts(2));
    let (a, b, z3) = (rng.exts(4), rng.exts(4), rng.exts(3));
    let (v, rp, v1, rp1, v4, rp4) = (rng.exts(10), rng.exts(2), rng.exts(4), rng.exts(1), rng.exts(31), rng.exts(4));
    let (sclaim, sclaim1, sclaim4) = (skip_lhs(&v, &rp), skip_lhs(&v1, &rp1), skip_lhs(&v4, &rp4));
    let input = |sclaim: Ext, enable: u64| {
        let nested = |vs: &[Vec<Ext>]| vs.iter().map(|v| ext_json(v)).collect::<Vec<_>>();
        let one = |x: Ext| ext_json(&[x])[0].clone();
        serde_json::json!({
            "ie": ext_json(&ie), "x": one(x), "claim": one(claim), "r": one(r), "ch": one(ch),
            "se": ext_json(&se), "sp": nested(&sp), "rs": ext_json(&rs),
            "gs": ext_json(&gs), "gss": nested(&gss), "gr2": ext_json(&gr2), "gch": ext_json(&gch),
            "a": ext_json(&a), "b": ext_json(&b), "z3": ext_json(&z3),
            "v": ext_json(&v), "rp": ext_json(&rp), "sclaim": one(sclaim),
            "v1": ext_json(&v1), "rp1": ext_json(&rp1), "sclaim1": one(sclaim1), "enable": enable.to_string(),
            "v4": ext_json(&v4), "rp4": ext_json(&rp4), "sclaim4": one(sclaim4),
        })
        .to_string()
    };

    let w: Vec<Goldilocks> = c.witness(&input(sclaim, 1), "ok").unwrap();
    let got = |name: &str| {
        Ext::from_array(&std::array::from_fn::<_, 3, _>(|e| {
            w[c.wire(&format!("{name}[{e}]")).unwrap_or_else(|| panic!("{name}"))]
        }))
    };
    let chain = |f: &dyn Fn(Ext, usize) -> Ext, n| (0..n).fold(claim, f);
    let eqt: Vec<Ext> = (0..8).map(|p| eq_eval(&boolean_point(p, 3), &z3)).collect();
    let want = [
        ("interp", interpolate_at(&ie, x)),
        ("sc", verifier_sumcheck_round(claim, &se, r, 0).unwrap()),
        ("scs", chain(&|c, t| verifier_sumcheck_round(c, &sp[t], rs[t], t).unwrap(), 3)),
        ("gr", gruen_round(claim, &gs, r, ch)),
        ("grs", chain(&|c, t| gruen_round(c, &gss[t], gr2[t], gch[t]), 2)),
        ("eq", eq_eval(&a, &b)),
        ("eq0", Ext::ONE),
        ("eqb", eq_eval(&boolean_point(11, 4), &a)),
        ("pw", pow_eval(x, &a)),
        ("pw0", Ext::ONE),
        ("sk", interpolate_at(&v, x)),
        ("sk1", interpolate_at(&v1, x)),
        ("sk4", interpolate_at(&v4, x)),
    ];
    for (name, want) in want {
        assert_eq!(got(name), want, "{name}");
    }
    for (p, want) in eqt.iter().enumerate() {
        assert_eq!(got(&format!("eqt[{p}]")), *want, "eqt[{p}]");
    }

    let wrong = sclaim + Ext::ONE;
    assert!(c.witness::<Goldilocks>(&input(wrong, 1), "bad").is_err(), "a wrong skip claim is refused");
    assert!(c.witness::<Goldilocks>(&input(wrong, 0), "off").is_ok(), "a disabled skip round checks nothing");
}
