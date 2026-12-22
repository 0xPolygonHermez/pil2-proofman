//! `MlVerifierTranscript` on real multilinear basic proofs: every challenge and query index is `ml_transcript`'s
//! with the global seed, also for keys reshaped to other grinding bits and to no skip round.
//! Run: PIL2_PROVING_KEY=<provingKey> PIL2_BASIC_PROOFS=<basic_proofs.bin> \
//!   cargo test --release -p pil2-stark-recurser ml_transcript -- --ignored

use std::collections::BTreeSet;
use std::path::Path;

use constraint_dag::{ConstraintDag, DagBoundary, DagField, DagNode, DagRoot};
use proofman_common::{load_ml_key, GlobalInfo, ProofType, StarkInfo};
use proofman_fields::{Field, Goldilocks, PrimeField64};
use proofman_verifier::multilinear::{
    block_query_bits, boolean_point, domain_point, fold_leaf_query, challenge_ids_for_stage, check_bus_phase, eq_eval,
    fold_schedule, gruen_round, interpolate_at, lagrange_d, layer_f, mle_eval, ml_transcript, pow_eval,
    rot_kernel_eval, skip_kernel_eval, split_claims, verifier_sumcheck_round, verify_air, Ext, Grind, MlGrinding,
    MlProof, MlSeed, MlVerifierKey, PowSite,
};

use super::basic_values_tests::{env_basic_proofs, BasicProof};
use super::tests::{circom_exec, gl_libs, Scratch};
use super::witness::{compile, Backend, Circom, Compiled};
use crate::stark2circom::circom_verifier::lib_params::{key_functions, KeyData, KeyOpts};
use crate::stark2circom::circom_verifier::ml_constraints::{ml_constraint_templates, ml_key_dispatch};

/// `vk`'s data as a key of its own (no suffix, its fixed root and enable not inputs).
fn ml_key(vk: &MlVerifierKey) -> KeyData {
    KeyData::ml(vk, &KeyOpts::default(), String::new()).unwrap()
}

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
    let key = ml_key(vk);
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
/// The set's multilinear airs, one instance each: `(airgroup, air, key, proof)`, with the set's publics and global
/// challenge.
struct MlAirs {
    publics: Vec<Goldilocks>,
    gc: Ext,
    airs: Vec<(usize, usize, MlVerifierKey, MlProof)>,
    /// Per air its starkinfo and `mlverifier.json`, what the constraint templates are generated from.
    sources: Vec<(StarkInfo, serde_json::Value, serde_json::Value)>,
    proof_values: Vec<Ext>,
}

fn env_ml_airs() -> MlAirs {
    let (pk, proofs) = env_basic_proofs();
    let paths = GlobalInfo::new(Path::new(&pk)).unwrap();
    let publics: Vec<Goldilocks> = proofs.publics.iter().copied().map(Goldilocks::new).collect();
    let mut seen = BTreeSet::new();
    let (mut airs, mut sources) = (Vec::new(), Vec::new());
    for inst in proofs.instances.iter().filter(|i| seen.insert((i.airgroup_id, i.air_id))) {
        let BasicProof::Multilinear(words) = &inst.proof else { continue };
        let (ag, air) = (inst.airgroup_id, inst.air_id);
        let base = paths.get_air_setup_path(ag, air, &ProofType::Basic).display().to_string();
        let read = |ext: &str| std::fs::read_to_string(format!("{base}.{ext}")).unwrap();
        let si = StarkInfo::try_from_value(&serde_json::from_str(&read("starkinfo.json")).unwrap()).unwrap();
        let vk = load_ml_key(&si, &read("mlverifier.json")).unwrap();
        let root_c: [u64; 4] = serde_json::from_str(&read("verkey.json")).unwrap();
        let proof = MlProof::from_flat(&vk, words, &root_c.map(Goldilocks::new), &publics, &[]).unwrap();
        airs.push((ag, air, vk, proof));
        let si_json = serde_json::from_str(&read("starkinfo.json")).unwrap();
        sources.push((si, serde_json::from_str(&read("mlverifier.json")).unwrap(), si_json));
    }
    let stages = airs.first().map_or_else(Vec::new, |a| a.2.proofvalue_stages.iter().map(|&s| u64::from(s)).collect());
    let packed: Vec<Goldilocks> = proofs.proof_values.iter().copied().map(Goldilocks::new).collect();
    let proof_values = (proofman_common::packed_values(&packed, stages).unwrap().iter())
        .map(|w| Ext::from_array(&std::array::from_fn::<_, 3, _>(|k| w.get(k).copied().unwrap_or(Goldilocks::ZERO))))
        .collect();
    MlAirs { gc: Ext::from_array(&proofs.global_challenge.map(Goldilocks::new)), publics, airs, sources, proof_values }
}

#[test]
#[ignore = "needs PIL2_PROVING_KEY and PIL2_BASIC_PROOFS"]
fn ml_transcript_matches_native() {
    if circom_exec().is_none() {
        return;
    }
    let MlAirs { publics, gc, airs, .. } = env_ml_airs();
    let dir = Scratch::new("ml_transcript");
    for (ag, air, vk, proof) in airs {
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
          signal output pw[3] <== MlPow(4)(x[0], a);\n\
          signal input m8[8][3];\n  signal output mle3[3] <== MlMle(3)(m8, z3);\n\
          signal output mle1[3] <== MlMle(1)([m8[0], m8[1]], [z3[0]]);\n\
          component m0 = MlMle(0);\n  m0.evals <== [m8[5]];\n  signal output mle0[3] <== m0.out;\n\
          component p0 = MlPow(0);\n  p0.z <== x[0];\n  signal output pw0[3] <== p0.out;\n\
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
    let (a, b, z3, m8) = (rng.exts(4), rng.exts(4), rng.exts(3), rng.exts(8));
    let (v, rp, v1, rp1, v4, rp4) = (rng.exts(10), rng.exts(2), rng.exts(4), rng.exts(1), rng.exts(31), rng.exts(4));
    let (sclaim, sclaim1, sclaim4) = (skip_lhs(&v, &rp), skip_lhs(&v1, &rp1), skip_lhs(&v4, &rp4));
    let input = |sclaim: Ext, enable: u64| {
        let nested = |vs: &[Vec<Ext>]| vs.iter().map(|v| ext_json(v)).collect::<Vec<_>>();
        let one = |x: Ext| ext_json(&[x])[0].clone();
        serde_json::json!({
            "ie": ext_json(&ie), "x": one(x), "claim": one(claim), "r": one(r), "ch": one(ch),
            "se": ext_json(&se), "sp": nested(&sp), "rs": ext_json(&rs),
            "gs": ext_json(&gs), "gss": nested(&gss), "gr2": ext_json(&gr2), "gch": ext_json(&gch),
            "a": ext_json(&a), "b": ext_json(&b), "z3": ext_json(&z3), "m8": ext_json(&m8),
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
        ("pw", pow_eval(Ext::from_base(x.value[0]), &a)),
        ("pw0", Ext::ONE),
        ("mle3", mle_eval(&m8, &z3)),
        ("mle1", mle_eval(&m8[..2], &z3[..1])),
        ("mle0", m8[5]),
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

/// `EvalPol(n)` is Horner for every n ≤ 13, also n ≡ 1 mod 4 (the top gate takes its fifth coefficient) and n = 1.
#[test]
fn evalpol_matches_horner() {
    let Some(exec) = circom_exec() else { return };
    const N: usize = 13;
    let outs: String = (1..=N).map(|n| format!("  signal output o{n}[3] <== Head({n})(pol, x);\n")).collect();
    let main = format!(
        "pragma circom 2.1.0;\npragma custom_templates;\ninclude \"evalpol.circom\";\n\
         template Head(n) {{\n  signal input pol[{N}][3];\n  signal input x[3];\n  signal output out[3];\n  \
         component e = EvalPol(n);\n  for (var i = 0; i < n; i++) {{ e.pol[i] <== pol[i]; }}\n  e.x <== x;\n  \
         out <== e.out;\n}}\ntemplate Main() {{\n  signal input pol[{N}][3];\n  signal input x[3];\n{outs}}}\n\
         component main = Main();\n"
    );
    let dir = Scratch::new("evalpol");
    let c = compile(&Circom { exec: &exec, libs: &gl_libs() }, &dir.0, "ep", &main, "goldilocks", Backend::Wasm)
        .unwrap_or_else(|e| panic!("{e:#}"));
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let (pol, x) = (rng.exts(N), rng.ext());
    let input = serde_json::json!({ "pol": ext_json(&pol), "x": ext_json(&[x])[0] }).to_string();
    let w: Vec<Goldilocks> = c.witness(&input, "ok").unwrap();
    for n in 1..=N {
        let got = Ext::from_array(&std::array::from_fn::<_, 3, _>(|e| w[c.wire(&format!("o{n}[{e}]")).unwrap()]));
        assert_eq!(got, pol[..n].iter().rev().fold(Ext::ZERO, |acc, &p| acc * x + p), "n = {n}");
    }
}

/// `MlLayerF`, `MlSplitClaims` (2 and 4 children) and `MlNonZero` against the native functions.
#[test]
fn ml_gkr_pieces_match_native() {
    let Some(exec) = circom_exec() else { return };
    let main = "pragma circom 2.1.0;\npragma custom_templates;\ninclude \"verifier/ml/gkr_layer.circom\";\n\
        template Main() {\n\
          signal input p2[2][3]; signal input q2[2][3]; signal input p4[4][3]; signal input q4[4][3];\n\
          signal input lambda[3]; signal input mus[2][3]; signal input nz[3]; signal input enable;\n\
          enable * (enable - 1) === 0;\n  signal {binary} en <== enable;\n\
          signal output lf2[3] <== MlLayerF(1)(p2, q2, lambda);\n\
          signal output lf4[3] <== MlLayerF(2)(p4, q4, lambda);\n\
          signal output sp2[3]; signal output sq2[3];\n\
          (sp2, sq2) <== MlSplitClaims(1)([p2[0], p2[1], q2[0], q2[1]], [mus[0]]);\n\
          signal output sp4[3]; signal output sq4[3];\n\
          (sp4, sq4) <== MlSplitClaims(2)([p4[0], p4[1], p4[2], p4[3], q4[0], q4[1], q4[2], q4[3]], mus);\n\
          component z = MlNonZero();\n  z.x <== nz;\n  z.enable <== en;\n\
        }\ncomponent main = Main();\n";
    let dir = Scratch::new("ml_gkr_pieces");
    let c = compile(&Circom { exec: &exec, libs: &gl_libs() }, &dir.0, "gp", main, "goldilocks", Backend::Wasm)
        .unwrap_or_else(|e| panic!("{e:#}"));
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let (p2, q2, p4, q4, lambda, mus, nz) =
        (rng.exts(2), rng.exts(2), rng.exts(4), rng.exts(4), rng.ext(), rng.exts(2), rng.ext());
    let input = |nz: Ext, enable: u64| {
        let one = |x: Ext| ext_json(&[x])[0].clone();
        serde_json::json!({
            "p2": ext_json(&p2), "q2": ext_json(&q2), "p4": ext_json(&p4), "q4": ext_json(&q4),
            "lambda": one(lambda), "mus": ext_json(&mus), "nz": one(nz), "enable": enable.to_string(),
        })
        .to_string()
    };
    let w: Vec<Goldilocks> = c.witness(&input(nz, 1), "ok").unwrap();
    let got =
        |name: &str| Ext::from_array(&std::array::from_fn::<_, 3, _>(|e| w[c.wire(&format!("{name}[{e}]")).unwrap()]));
    let (v2, v4) = ([p2.clone(), q2.clone()].concat(), [p4.clone(), q4.clone()].concat());
    let (sp2, sq2) = split_claims(&v2, &mus[..1]);
    let (sp4, sq4) = split_claims(&v4, &mus);
    let want = [
        ("lf2", layer_f(&p2, &q2, lambda)),
        ("lf4", layer_f(&p4, &q4, lambda)),
        ("sp2", sp2),
        ("sq2", sq2),
        ("sp4", sp4),
        ("sq4", sq4),
    ];
    for (name, want) in want {
        assert_eq!(got(name), want, "{name}");
    }
    assert!(c.witness::<Goldilocks>(&input(Ext::ZERO, 1), "zero").is_err(), "a zero q_out is refused");
    assert!(c.witness::<Goldilocks>(&input(Ext::ZERO, 0), "off").is_ok(), "a disabled walk checks nothing");
}

/// `MlGkr` behind `MlVerifierTranscript` on each multilinear air with a bus: the term weights and target are
/// `check_bus_phase`'s; a changed split value or round message is refused (grinding off, so only by the walk).
#[test]
#[ignore = "needs PIL2_PROVING_KEY and PIL2_BASIC_PROOFS"]
fn ml_gkr_matches_native() {
    let Some(exec) = circom_exec() else { return };
    let MlAirs { publics, gc, airs, .. } = env_ml_airs();
    let dir = Scratch::new("ml_gkr");
    let mut n_bus = 0;
    for (ag, air, vk, proof) in airs {
        let Some(bus) = vk.bus() else { continue };
        n_bus += 1;
        // no grinding: a tampered proof can only fail the walk's own checks
        let (vk, proof) = regrind(&vk, &proof, gc, 0);
        let ch = ml_transcript(&vk, &proof, MlSeed::Global(gc)).unwrap();
        let native = check_bus_phase(bus.n_terms, proof.bus.as_ref().unwrap(), ch.bus.as_ref().unwrap()).unwrap();
        let main = format!(
            "pragma circom 2.1.0;\npragma custom_templates;\ninclude \"hash/blake3/pow.circom\";\n\
             include \"verifier/transcript_blake3.circom\";\ninclude \"verifier/ml/transcript.circom\";\n\
             include \"verifier/ml/gkr.circom\";\n{}\
             template Main() {{\n    signal input proof[key_proofSize(0)];\n    signal input publics[key_nPublics(0)];\n    \
             signal input globalChallenge[3];\n    signal input enable;\n    enable * (enable - 1) === 0;\n    \
             signal {{binary}} e <== enable;\n    component t = MlVerifierTranscript(0);\n    t.proof <== proof;\n    \
             t.publics <== publics;\n    t.globalChallenge <== globalChallenge;\n    t.enable <== e;\n    \
             component g = MlGkr(0);\n    g.proof <== proof;\n    g.gkrLambda <== t.gkrLambda;\n    \
             g.gkrRho <== t.gkrRho;\n    g.gkrMus <== t.gkrMus;\n    g.gkrMu <== t.gkrMu;\n    g.enable <== e;\n    \
             signal output termWeights[{}][3] <== g.termWeights;\n    signal output target[3] <== g.target;\n}}\n\
             component main = Main();\n",
            key_functions(std::slice::from_ref(&ml_key(&vk))),
            bus.n_terms,
        );
        let stem = format!("gkr_{ag}_{air}");
        let c = compile(&Circom { exec: &exec, libs: &gl_libs() }, &dir.0, &stem, &main, "goldilocks", Backend::Wasm)
            .unwrap_or_else(|e| panic!("{stem}: {e:#}"));
        let w: Vec<Goldilocks> = c.witness(&input(&proof.to_flat(&vk).unwrap(), &publics, gc), &stem).unwrap();
        let got = |name: String| {
            Ext::from_array(&std::array::from_fn::<_, 3, _>(|e| w[c.wire(&format!("{name}[{e}]")).unwrap()]))
        };
        for (t, want) in native.term_weights.iter().enumerate() {
            assert_eq!(got(format!("termWeights[{t}]")), *want, "[{ag}:{air}] termWeights[{t}]");
        }
        assert_eq!(got("target".into()), native.target, "[{ag}:{air}] target");

        let mut split = proof.clone();
        let fr = &mut split.bus.as_mut().unwrap().fractional;
        *fr.layer_claims.last_mut().unwrap().first_mut().unwrap() += Ext::ONE;
        let mut round = proof.clone();
        let fr = &mut round.bus.as_mut().unwrap().fractional;
        fr.layer_round_polys.iter_mut().rev().find(|r| !r.is_empty()).unwrap()[0][0] += Ext::ONE;
        for (what, bad) in [("split value", split), ("round message", round)] {
            let bad = input(&bad.to_flat(&vk).unwrap(), &publics, gc);
            assert!(c.witness::<Goldilocks>(&bad, "bad").is_err(), "[{ag}:{air}] a changed {what}");
        }
        eprintln!("[{ag}:{air}] GKR walk matches ({} terms, {} steps)", bus.n_terms, ch.bus.unwrap().steps.len());
    }
    assert!(n_bus > 0, "no multilinear air with a bus");
}

/// `MlRotKernel` (shifts 0, ±1, wrapping and long carries), `MlLagrangeD` (also on D, where it is a unit vector) and
/// `MlSkipKernel` (l = 0, 2) against `rot_kernel_eval`, `lagrange_d` and `skip_kernel_eval`.
#[test]
fn ml_kernels_match_native() {
    let Some(exec) = circom_exec() else { return };
    const ROT: [i64; 7] = [0, 1, -1, 5, 16, 22, -9];
    const SKIP: [i64; 5] = [0, 1, 5, -1, 13];
    let mut body = String::new();
    for (i, s) in ROT.iter().enumerate() {
        body += &format!("  signal output rot{i}[3] <== MlRotKernel(5, {})(lam, z, lz);\n", s.rem_euclid(32));
    }
    for (i, s) in SKIP.iter().enumerate() {
        body += &format!(
            "  signal output sk{i}[3] <== MlSkipKernel(2, 3, {})(lag, eqT, lamX, zX, lzX);\n",
            s.rem_euclid(32)
        );
        body += &format!(
            "  signal output sk0_{i}[3] <== MlSkipKernel(0, 5, {})([[1, 0, 0]], [[1, 0, 0]], lam, z, lz);\n",
            s.rem_euclid(32)
        );
    }
    let main = format!(
        "pragma circom 2.1.0;\npragma custom_templates;\ninclude \"verifier/ml/eq.circom\";\n\
         include \"verifier/ml/kernels.circom\";\n\
         template Main() {{\n  signal input lam[5][3]; signal input z[5][3]; signal input g[3]; signal input w[3];\n\
           signal input lamX[3][3]; signal input zX[3][3]; signal input zP[2][3];\n\
           signal output lag[4][3] <== MlLagrangeD(2)(g);\n  signal output lagW[8][3] <== MlLagrangeD(3)(w);\n\
           signal eqT[4][3] <== MlEqTable(2)(zP);\n\
           signal lz[5][3]; signal lzX[3][3];\n\
           for (var j = 0; j < 5; j++) {{ lz[j] <== CMul()(lam[j], z[j]); }}\n\
           for (var j = 0; j < 3; j++) {{ lzX[j] <== CMul()(lamX[j], zX[j]); }}\n{body}}}\ncomponent main = Main();\n"
    );
    let dir = Scratch::new("ml_kernels");
    let c = compile(&Circom { exec: &exec, libs: &gl_libs() }, &dir.0, "k", &main, "goldilocks", Backend::Wasm)
        .unwrap_or_else(|e| panic!("{e:#}"));
    let mut rng = Rng(0x5851_f42d_4c95_7f2d);
    let (lam, z, g, lam_x, z_x, z_p) = (rng.exts(5), rng.exts(5), rng.ext(), rng.exts(3), rng.exts(3), rng.exts(2));
    // a root of unity of order 8: lagrange_d's unit-vector branch
    let w8 = Ext::from_base(proofman_verifier::multilinear::d_subgroup(3)[5]);
    let one = |x: Ext| ext_json(&[x])[0].clone();
    let input = serde_json::json!({
        "lam": ext_json(&lam), "z": ext_json(&z), "g": one(g), "w": one(w8),
        "lamX": ext_json(&lam_x), "zX": ext_json(&z_x), "zP": ext_json(&z_p),
    });
    let w: Vec<Goldilocks> = c.witness(&input.to_string(), "k").unwrap();
    let got = |name: String| {
        Ext::from_array(&std::array::from_fn::<_, 3, _>(|e| w[c.wire(&format!("{name}[{e}]")).unwrap()]))
    };
    for (i, &s) in ROT.iter().enumerate() {
        assert_eq!(got(format!("rot{i}")), rot_kernel_eval(s, &lam, &z), "rot s = {s}");
    }
    for (p, want) in lagrange_d(2, g).iter().enumerate() {
        assert_eq!(got(format!("lag[{p}]")), *want, "lag[{p}]");
    }
    for (p, want) in lagrange_d(3, w8).iter().enumerate() {
        assert_eq!(got(format!("lagW[{p}]")), *want, "lagW[{p}] on D");
    }
    let z_full: Vec<Ext> = z_p.iter().chain(&z_x).copied().collect();
    for (i, &s) in SKIP.iter().enumerate() {
        assert_eq!(got(format!("sk{i}")), skip_kernel_eval(2, s, g, &lam_x, &z_full), "skip l = 2, s = {s}");
        assert_eq!(got(format!("sk0_{i}")), skip_kernel_eval(0, s, g, &lam, &z), "skip l = 0, s = {s}");
    }
}

/// `MlReduction` behind `MlVerifierTranscript` on each multilinear air (grinding off): the real proof passes; a
/// changed claim, round or column value is refused by the reduction's check.
#[test]
#[ignore = "needs PIL2_PROVING_KEY and PIL2_BASIC_PROOFS"]
fn ml_reduction_matches_native() {
    let Some(exec) = circom_exec() else { return };
    let MlAirs { publics, gc, airs, .. } = env_ml_airs();
    let dir = Scratch::new("ml_reduction");
    for (ag, air, vk, proof) in airs {
        let (vk, proof) = regrind(&vk, &proof, gc, 0);
        let main = format!(
            "pragma circom 2.1.0;\npragma custom_templates;\ninclude \"hash/blake3/pow.circom\";\n\
             include \"verifier/transcript_blake3.circom\";\ninclude \"verifier/ml/transcript.circom\";\n\
             include \"verifier/ml/reduction.circom\";\n{}\
             template Main() {{\n    signal input proof[key_proofSize(0)];\n    signal input publics[key_nPublics(0)];\n    \
             signal input globalChallenge[3];\n    signal input enable;\n    enable * (enable - 1) === 0;\n    \
             signal {{binary}} e <== enable;\n    component t = MlVerifierTranscript(0);\n    t.proof <== proof;\n    \
             t.publics <== publics;\n    t.globalChallenge <== globalChallenge;\n    t.enable <== e;\n    \
             component r = MlReduction(0);\n    r.proof <== proof;\n    r.gamma <== t.gamma;\n    r.u <== t.u;\n    \
             r.skipGamma <== t.skipGamma;\n    r.lambdaX <== t.lambdaX;\n    r.enable <== e;\n}}\n\
             component main = Main();\n",
            key_functions(std::slice::from_ref(&ml_key(&vk))),
        );
        let stem = format!("red_{ag}_{air}");
        let c = compile(&Circom { exec: &exec, libs: &gl_libs() }, &dir.0, &stem, &main, "goldilocks", Backend::Wasm)
            .unwrap_or_else(|e| panic!("{stem}: {e:#}"));
        c.witness::<Goldilocks>(&input(&proof.to_flat(&vk).unwrap(), &publics, gc), &stem)
            .unwrap_or_else(|e| panic!("[{ag}:{air}] the real proof: {e:#}"));

        let mut claim = proof.clone();
        claim.claims[0] += Ext::ONE;
        let mut round = proof.clone();
        round.reduction_round_polys[0][1] += Ext::ONE;
        let mut column = proof.clone();
        column.column_evals[vk.claims[0].0] += Ext::ONE;
        for (what, bad) in [("claim", claim), ("round", round), ("column value", column)] {
            let bad = input(&bad.to_flat(&vk).unwrap(), &publics, gc);
            assert!(c.witness::<Goldilocks>(&bad, "bad").is_err(), "[{ag}:{air}] a changed {what}");
        }
        eprintln!("[{ag}:{air}] reduction matches ({} claims, {} kernels)", vk.claims.len(), vk.kernels().len());
    }
}

/// `MlFinalCheck` behind `MlVerifierTranscript` (and `MlGkr` with a bus), on `checked` while the transcript reads
/// `proof`: a tampered `checked` can only be refused by the final check.
fn final_check_circuit(dir: &Path, stem: &str, si: &StarkInfo, ml: &serde_json::Value, vk: &MlVerifierKey) -> Compiled {
    let exec = circom_exec().unwrap();
    let gkr = if vk.bus().is_some() {
        "    component g = MlGkr(0);\n    g.proof <== proof;\n    g.gkrLambda <== t.gkrLambda;\n    \
         g.gkrRho <== t.gkrRho;\n    g.gkrMus <== t.gkrMus;\n    g.gkrMu <== t.gkrMu;\n    g.enable <== e;\n    \
         f.termWeights <== g.termWeights;\n    f.target <== g.target;\n"
    } else {
        "    f.termWeights <== [[0, 0, 0]];\n    f.target <== [0, 0, 0];\n"
    };
    let main = format!(
        "pragma circom 2.1.0;\npragma custom_templates;\ninclude \"hash/blake3/pow.circom\";\n\
         include \"verifier/transcript_blake3.circom\";\ninclude \"verifier/ml/transcript.circom\";\n\
         include \"verifier/ml/gkr.circom\";\ninclude \"verifier/ml/final_check.circom\";\n{}{}{}\
         template Main() {{\n    signal input proof[key_proofSize(0)];\n    signal input checked[key_proofSize(0)];\n    \
         signal input publics[key_nPublics(0)];\n    signal input proofvalues[nonEmpty(key_nProofValues(0))][3];\n    \
         signal input globalChallenge[3];\n    signal input enable;\n    \
         enable * (enable - 1) === 0;\n    signal {{binary}} e <== enable;\n    component t = MlVerifierTranscript(0);\n    \
         t.proof <== proof;\n    t.publics <== publics;\n    t.globalChallenge <== globalChallenge;\n    \
         t.enable <== e;\n    component f = MlFinalCheck(0);\n    f.proof <== checked;\n    f.publics <== publics;\n    \
         f.proofvalues <== proofvalues;\n    \
         f.ch2 <== t.ch2;\n    f.r <== t.r;\n    f.alpha <== t.alpha;\n    f.beta <== t.beta;\n    \
         f.skipGamma <== t.skipGamma;\n    f.lambdaX <== t.lambdaX;\n    f.gkrMu <== t.gkrMu;\n    f.enable <== e;\n{gkr}}}\n\
         component main = Main();\n",
        key_functions(std::slice::from_ref(&ml_key(vk))),
        ml_constraint_templates("", si, ml, vk).unwrap(),
        ml_key_dispatch(std::slice::from_ref(&ml_key(vk))),
    );
    compile(&Circom { exec: &exec, libs: &gl_libs() }, dir, stem, &main, "goldilocks", Backend::Wasm)
        .unwrap_or_else(|e| panic!("{stem}: {e:#}"))
}

/// The input of [`final_check_circuit`]: the transcript on `proof`, the final check on `checked`.
fn final_check_input(vk: &MlVerifierKey, proof: &MlProof, checked: &MlProof, airs: &MlAirs) -> String {
    let words = proof.to_flat(vk).unwrap();
    let mut v: serde_json::Value = serde_json::from_str(&input(&words, &airs.publics, airs.gc)).unwrap();
    v["checked"] = checked.to_flat(vk).unwrap().iter().map(u64::to_string).collect();
    let pv = if airs.proof_values.is_empty() { vec![Ext::ZERO] } else { airs.proof_values.clone() };
    v["proofvalues"] = ext_json(&pv);
    v.to_string()
}

/// `MlFinalCheck` on each multilinear air: the proof passes; a changed zerocheck round, skip value, claim, bus output
/// or bus result is refused (by the final check alone: the transcript reads the untouched proof).
#[test]
#[ignore = "needs PIL2_PROVING_KEY and PIL2_BASIC_PROOFS"]
fn ml_final_check_matches_native() {
    if circom_exec().is_none() {
        return;
    }
    let env = env_ml_airs();
    let dir = Scratch::new("ml_final_check");
    for ((ag, air, vk, proof), (si, ml, _)) in env.airs.iter().zip(&env.sources) {
        let (vk, proof) = regrind(vk, proof, env.gc, 0);
        let stem = format!("fc_{ag}_{air}");
        let c = final_check_circuit(&dir.0, &stem, si, ml, &vk);
        let with = |checked: &MlProof| final_check_input(&vk, &proof, checked, &env);
        c.witness::<Goldilocks>(&with(&proof), &stem).unwrap_or_else(|e| panic!("[{ag}:{air}] the real proof: {e:#}"));

        let mut bad: Vec<(&str, MlProof)> = Vec::new();
        let mut p = proof.clone();
        p.zerocheck_round_polys.last_mut().unwrap()[0] += Ext::ONE;
        bad.push(("zerocheck round", p));
        let mut p = proof.clone();
        p.claims[0] += Ext::ONE;
        bad.push(("claim", p));
        if vk.params.univariate_skip_bits.min(vk.n_bits as usize) > 0 {
            let mut p = proof.clone();
            p.zerocheck_round_polys[0][0] += Ext::ONE;
            bad.push(("skip value", p));
        }
        let bus = vk.bus();
        if let Some(b) = bus {
            let mut p = proof.clone();
            p.bus.as_mut().unwrap().fractional.p_out += Ext::ONE;
            bad.push(("bus output", p));
            if let Some(idx) = b.result_airgroupvalue {
                let mut p = proof.clone();
                p.airgroup_values[idx as usize] += Ext::ONE;
                bad.push(("bus result", p));
            }
        }
        for (what, p) in &bad {
            assert!(c.witness::<Goldilocks>(&with(p), "bad").is_err(), "[{ag}:{air}] a changed {what}");
        }
        eprintln!(
            "[{ag}:{air}] final check matches ({} constraints, bus {:?}; refused: {})",
            vk.constraints.layout().n_constraints,
            bus.map(|b| (b.n_terms, b.result_airgroupvalue)),
            bad.iter().map(|b| b.0).collect::<Vec<_>>().join(", "),
        );
    }
}

/// `ml` with `terms` appended as scalar bus terms, each `(numerator, denominator)` a constant.
fn with_scalar_terms(ml: &serde_json::Value, terms: &[(u64, u64)]) -> serde_json::Value {
    let mut dag = ConstraintDag::from_verifierinfo(ml, DagField::Goldilocks).unwrap();
    let mut node = |n: DagNode| match dag.nodes.iter().position(|m| *m == n) {
        Some(i) => i as u32,
        None => {
            dag.nodes.push(n);
            dag.nodes.len() as u32 - 1
        }
    };
    let mut roots = Vec::new();
    for (t, &(num, den)) in terms.iter().enumerate() {
        for (v, what) in [(num, "numerator"), (den, "denominator")] {
            let at = node(DagNode::Const { value: v.to_string() });
            roots.push(DagRoot { node: at, boundary: DagBoundary::EveryRow, label: format!("scalar.{t} {what}") });
        }
    }
    dag.roots.extend(roots);
    let mut v = ml.clone();
    v["constraintDag"] = serde_json::to_value(&dag).unwrap();
    v["rootLayout"]["bus"]["nScalarTerms"] = terms.len().into();
    v
}

/// The scalar bus terms in the bus result check, on a key given constant scalar terms: the circuit accepts exactly when
/// `verify_air` does (a zero numerator keeps the proof valid, a non-zero one or a zero denominator does not).
#[test]
#[ignore = "needs PIL2_PROVING_KEY and PIL2_BASIC_PROOFS"]
fn ml_scalar_terms_match_native() {
    if circom_exec().is_none() {
        return;
    }
    let env = env_ml_airs();
    let dir = Scratch::new("ml_scalar_terms");
    let ((ag, air, _, proof), (si, ml, _)) =
        env.airs.iter().zip(&env.sources).find(|((_, _, vk, _), _)| vk.bus().is_some()).expect("an air with a bus");
    // the proof as proven: verify_air also opens WHIR, which a regrind breaks
    let cases: [(&[(u64, u64)], bool); 4] =
        [(&[(0, 3)], true), (&[(0, 3), (0, 5), (0, 7)], true), (&[(0, 3), (1, 5)], false), (&[(0, 3), (0, 0)], false)];
    for (i, (terms, ok)) in cases.into_iter().enumerate() {
        let ml = with_scalar_terms(ml, terms);
        let vk = load_ml_key(si, &ml.to_string()).unwrap();
        let words = proof.to_flat(&vk).unwrap();
        let native =
            verify_air(&vk, &words, &env.publics, &proof.const_root, MlSeed::Global(env.gc), &env.proof_values);
        assert_eq!(native.is_ok(), ok, "[{ag}:{air}] {terms:?}: native ({:?})", native.err());
        let c = final_check_circuit(&dir.0, &format!("sc{i}"), si, &ml, &vk);
        let got = c.witness::<Goldilocks>(&final_check_input(&vk, proof, proof, &env), "w");
        assert_eq!(got.is_ok(), ok, "[{ag}:{air}] {terms:?}: circuit");
    }
}

/// `MlFoldLeaf` is `fold_leaf_query` and its point `domain_point(dom, k, p)`, for k = 1, 3, 4.
#[test]
fn ml_fold_leaf_matches_native() {
    let Some(exec) = circom_exec() else { return };
    const CASES: [(usize, usize, u64); 3] = [(1, 7, 45), (3, 8, 29), (4, 10, 63)];
    let mut main = "pragma circom 2.1.0;\npragma custom_templates;\ninclude \"verifier/ml/fold.circom\";\n\
        template Main() {\n"
        .to_string();
    for (i, (k, dom, _)) in CASES.iter().enumerate() {
        main += &format!(
            "  signal input leaf{i}[{}][3]; signal input p{i}[{}]; signal input a{i}[{k}][3];\n  \
             signal {{binary}} pb{i}[{}];\n  for (var j = 0; j < {}; j++) {{ p{i}[j] * (p{i}[j] - 1) === 0; pb{i}[j] <== p{i}[j]; }}\n  \
             component f{i} = MlFoldLeaf({k}, {dom});\n  f{i}.leaf <== leaf{i};\n  f{i}.pBits <== pb{i};\n  \
             f{i}.alphas <== a{i};\n  signal output out{i}[3] <== f{i}.out;\n  signal output pt{i} <== f{i}.point;\n",
            1 << k,
            dom - k,
            dom - k,
            dom - k,
        );
    }
    main += "}\ncomponent main = Main();\n";
    let dir = Scratch::new("ml_fold_leaf");
    let c = compile(&Circom { exec: &exec, libs: &gl_libs() }, &dir.0, "fl", &main, "goldilocks", Backend::Wasm)
        .unwrap_or_else(|e| panic!("{e:#}"));

    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let mut input = serde_json::Map::new();
    let mut want = Vec::new();
    for (i, &(k, dom, p)) in CASES.iter().enumerate() {
        let (leaf, alphas) = (rng.exts(1 << k), rng.exts(k));
        input.insert(format!("leaf{i}"), ext_json(&leaf));
        input.insert(format!("a{i}"), ext_json(&alphas));
        input.insert(format!("p{i}"), (0..dom - k).map(|j| ((p >> j) & 1).to_string()).collect());
        want.push((fold_leaf_query(&leaf, dom, p, &alphas), domain_point(dom, k, p)));
    }
    let w: Vec<Goldilocks> = c.witness(&serde_json::Value::Object(input).to_string(), "ok").unwrap();
    let at = |name: String| w[c.wire(&name).unwrap_or_else(|| panic!("{name}"))];
    for (i, (out, pt)) in want.into_iter().enumerate() {
        let got = Ext::from_array(&std::array::from_fn::<_, 3, _>(|e| at(format!("out{i}[{e}]"))));
        assert_eq!(got, out, "fold {i}");
        assert_eq!(at(format!("pt{i}")), pt, "point {i}");
    }
}

/// `proof` with Φ's entry at query `q`'s point moved by 1 and a second entry of its fibre moved so the fold value
/// stays, Φ's path, last level and root rebuilt (arity 2) and the other queries' siblings on that path updated:
/// only the check of the entry against the stage rows can refuse it.
fn forge_phi_entry(vk: &MlVerifierKey, proof: &MlProof, gc: Ext, q: usize) -> MlProof {
    use proofman_fields::{partial_merkle_tree, Blake3_8, Hash};
    use proofman_verifier::multilinear::{block_fiber_bits, WhirOracleOpening};
    assert_eq!(vk.params.hash.arity(), 2, "forged for binary trees");
    let ch = ml_transcript(vk, proof, MlSeed::Global(gc)).unwrap();
    let n = vk.n_bits as usize;
    let (ks, n0) = (fold_schedule(&vk.params, n).unwrap(), vk.params.n0_bits(n));
    let fb = block_fiber_bits(n0, &ks, 0);
    let (blk, xs) = (&ch.whir.blocks[0], &ch.whir.blocks[0].queries);
    let (p, e) = (xs[q] & ((1 << fb) - 1), (xs[q] >> fb) as usize);
    let e2 = e ^ 1;
    // the fold is linear in the leaf: move e by 1 and e2 by -c_e/c_e2
    let unit = |t: usize| -> Ext {
        let leaf: Vec<Ext> = (0..1 << ks[0]).map(|i| if i == t { Ext::ONE } else { Ext::ZERO }).collect();
        fold_leaf_query(&leaf, n0, p, &blk.alphas)
    };
    let mut out = proof.clone();
    let WhirOracleOpening::First { phi_leaf, phi_path, .. } = &out.opening.blocks[0].query_openings[q] else {
        unreachable!()
    };
    let mut leaf = phi_leaf.clone();
    let path = phi_path.clone();
    leaf[e] += Ext::ONE;
    leaf[e2] -= unit(e) * unit(e2).inverse();
    // our path's node at every level, from the leaf's hash
    let flat: Vec<Goldilocks> = leaf.iter().flat_map(|v| v.value).collect();
    let mut nodes = vec![<Blake3_8 as Hash<Goldilocks>>::linear_hash(&flat)];
    for (lvl, sib) in path.iter().enumerate() {
        let mut st = [Goldilocks::ZERO; 8];
        let me = ((p >> lvl) & 1) as usize;
        st[me * 4..me * 4 + 4].copy_from_slice(&nodes[lvl]);
        st[(1 - me) * 4..(1 - me) * 4 + 4].copy_from_slice(sib);
        <Blake3_8 as Hash<Goldilocks>>::hash(&mut st);
        nodes.push(st[..4].try_into().unwrap());
    }
    for (j, &x) in xs.iter().enumerate() {
        let WhirOracleOpening::First { phi_leaf, phi_path, .. } = &mut out.opening.blocks[0].query_openings[j] else {
            unreachable!()
        };
        let pj = x & ((1 << fb) - 1);
        if pj == p {
            *phi_leaf = leaf.clone();
        } else if let Some(lvl) = (0..path.len()).find(|&l| (pj >> (l + 1)) == (p >> (l + 1))) {
            phi_path[lvl].copy_from_slice(&nodes[lvl]);
        }
    }
    let levels = path.len();
    let top = nodes[levels];
    let ll = &mut out.opening.phi_last_level;
    if ll.is_empty() {
        out.phi_root = top;
    } else {
        let at = (p >> levels) as usize * 4;
        ll[at..at + 4].copy_from_slice(&top);
        out.phi_root = partial_merkle_tree::<Goldilocks, Blake3_8>(ll, ll.len() as u64 / 4, 2);
    }
    out
}

/// `MlWhirVerify` behind `MlVerifierTranscript` on each multilinear air, on `checked` while the transcript reads the
/// proof as proven (a regrind would move the queries): the proof passes; a changed row, Φ leaf, fold leaf, path,
/// last level, OOD answer, round, tail round or final polynomial is refused.
#[test]
#[ignore = "needs PIL2_PROVING_KEY and PIL2_BASIC_PROOFS"]
fn ml_whir_matches_native() {
    use proofman_verifier::multilinear::WhirOracleOpening;
    let Some(exec) = circom_exec() else { return };
    let env = env_ml_airs();
    let dir = Scratch::new("ml_whir");
    for (ag, air, vk, proof) in &env.airs {
        let main = format!(
            "pragma circom 2.1.0;\npragma custom_templates;\ninclude \"hash/blake3/pow.circom\";\n\
             include \"tree/treeselector4.circom\";\ninclude \"hash/blake3/merklehash.circom\";\n\
             include \"verifier/transcript_blake3.circom\";\ninclude \"verifier/ml/transcript.circom\";\ninclude \"verifier/ml/whir.circom\";\n{}\
             template Main() {{\n    signal input proof[key_proofSize(0)];\n    signal input checked[key_proofSize(0)];\n    \
             signal input publics[key_nPublics(0)];\n    signal input globalChallenge[3];\n    signal input rootC[4];\n    \
             signal input enable;\n    enable * (enable - 1) === 0;\n    signal {{binary}} e <== enable;\n    \
             component t = MlVerifierTranscript(0);\n    t.proof <== proof;\n    t.publics <== publics;\n    \
             t.globalChallenge <== globalChallenge;\n    t.enable <== e;\n    component w = MlWhirVerify(0);\n    \
             w.proof <== checked;\n    w.publics <== publics;\n    w.rootC <== rootC;\n    w.delta <== t.delta;\n    \
             w.u <== t.u;\n    w.whirAlpha <== t.whirAlpha;\n    w.whirOod <== t.whirOod;\n    \
             w.whirQueries <== t.whirQueries;\n    w.whirGamma <== t.whirGamma;\n    w.tail <== t.tail;\n    \
             w.enable <== e;\n}}\ncomponent main = Main();\n",
            key_functions(std::slice::from_ref(&ml_key(vk))),
        );
        let stem = format!("whir_{ag}_{air}");
        let c = compile(&Circom { exec: &exec, libs: &gl_libs() }, &dir.0, &stem, &main, "goldilocks", Backend::Wasm)
            .unwrap_or_else(|e| panic!("{stem}: {e:#}"));
        let with = |checked: &MlProof| {
            let words = proof.to_flat(vk).unwrap();
            let mut v: serde_json::Value = serde_json::from_str(&input(&words, &env.publics, env.gc)).unwrap();
            v["checked"] = checked.to_flat(vk).unwrap().iter().map(u64::to_string).collect();
            v["rootC"] = proof.const_root.iter().map(|g| g.as_canonical_u64().to_string()).collect();
            v.to_string()
        };
        c.witness::<Goldilocks>(&with(proof), &stem).unwrap_or_else(|e| panic!("[{ag}:{air}] the real proof: {e:#}"));

        let one = Goldilocks::ONE;
        let mut bad: Vec<(&str, MlProof)> = Vec::new();
        let mut p = proof.clone();
        if let WhirOracleOpening::First { rows, .. } = &mut p.opening.blocks[0].query_openings[0] {
            *rows.last_mut().unwrap().last_mut().unwrap() += one;
        }
        bad.push(("row", p));
        let mut p = proof.clone();
        if let WhirOracleOpening::First { phi_leaf, .. } = &mut p.opening.blocks[0].query_openings[1] {
            phi_leaf[0] += Ext::ONE;
        }
        bad.push(("Φ leaf", p));
        let mut p = proof.clone();
        if let WhirOracleOpening::First { row_paths, .. } = &mut p.opening.blocks[0].query_openings[2] {
            row_paths[0][0][0] += one;
        }
        bad.push(("row path", p));
        let mut p = proof.clone();
        if let WhirOracleOpening::First { phi_path, .. } = &mut p.opening.blocks[0].query_openings[3] {
            phi_path[0][0] += one;
        }
        bad.push(("Φ path", p));
        if !proof.opening.phi_last_level.is_empty() {
            let mut p = proof.clone();
            p.opening.phi_last_level[0] += one;
            bad.push(("Φ last level", p));
            let mut p = proof.clone();
            p.opening.stage_last_levels[0][5] += one;
            bad.push(("stage last level", p));
        }
        let last = proof.opening.blocks.len() - 1;
        if last > 0 {
            let mut p = proof.clone();
            if let WhirOracleOpening::Fold { leaf, .. } = &mut p.opening.blocks[last].query_openings[0] {
                leaf[1] += Ext::ONE;
            }
            bad.push(("fold leaf", p));
            let mut p = proof.clone();
            if let WhirOracleOpening::Fold { path, .. } = &mut p.opening.blocks[last].query_openings[0] {
                path[0][0] += one;
            }
            bad.push(("fold path", p));
            let mut p = proof.clone();
            *p.opening.blocks[0].ood_answer.as_mut().unwrap() += Ext::ONE;
            bad.push(("OOD answer", p));
        }
        let mut p = proof.clone();
        p.opening.blocks[last].round_polys[0][1] += Ext::ONE;
        bad.push(("round", p));
        if !proof.opening.tail_round_polys.is_empty() {
            let mut p = proof.clone();
            p.opening.tail_round_polys[0][0] += Ext::ONE;
            bad.push(("tail round", p));
        }
        let mut p = proof.clone();
        p.opening.final_poly[0] += Ext::ONE;
        bad.push(("final polynomial", p));
        let mut p = proof.clone();
        p.column_evals[0] += Ext::ONE;
        bad.push(("column value", p));
        bad.push(("Φ entry", forge_phi_entry(vk, proof, env.gc, 0)));
        for (what, p) in &bad {
            assert!(c.witness::<Goldilocks>(&with(p), "bad").is_err(), "[{ag}:{air}] a changed {what}");
        }
        eprintln!(
            "[{ag}:{air}] WHIR matches ({} blocks; refused: {})",
            last + 1,
            bad.iter().map(|b| b.0).collect::<Vec<_>>().join(", ")
        );
    }
}

/// `StarkVerifierMultilinear(0)` as the setup generates it (`gen_stark_verifier_multilinear`, `key_dispatch`), with `StarkVerifierUnivariate`'s
/// inputs: each multilinear air's proof passes, and one word changed in any section of the flat proof is refused, by the
/// circuit and by `verify_air` alike.
#[test]
#[ignore = "needs PIL2_PROVING_KEY and PIL2_BASIC_PROOFS"]
fn ml_verifier_matches_native() {
    use crate::stark2circom::circom_verifier::lib_multilinear::gen_stark_verifier_multilinear;
    use crate::stark2circom::circom_verifier::{key_dispatch, Pil2CircomOptions};
    use proofman_verifier::multilinear::MlProofLayout;
    let Some(exec) = circom_exec() else { return };
    let env = env_ml_airs();
    let dir = Scratch::new("ml_verifier");
    for ((ag, air, vk, proof), (_, ml, si)) in env.airs.iter().zip(&env.sources) {
        let root = proof.const_root.map(|g| g.as_canonical_u64().to_string());
        let v = gen_stark_verifier_multilinear(Some(&root), si, ml, &Pil2CircomOptions::default()).unwrap();
        let main = format!(
            "{}\n{}\ntemplate Main() {{\n    signal input proof[key_proofSize(0)];\n    \
             signal input publics[key_nPublics(0)];\n    signal input proofvalues[key_nProofValues(0)][3];\n    \
             signal input globalChallenge[3];\n    signal output rootC[4];\n    component v = StarkVerifierMultilinear(0);\n    \
             v.proof <== proof;\n    v.publics <== publics;\n    v.proofvalues <== proofvalues;\n    \
             v.globalChallenge <== globalChallenge;\n    rootC <== v.rootC;\n}}\ncomponent main = Main();\n",
            v.circom,
            key_dispatch(std::slice::from_ref(&v.data), true),
        );
        let stem = format!("mlv_{ag}_{air}");
        let c = compile(&Circom { exec: &exec, libs: &gl_libs() }, &dir.0, &stem, &main, "goldilocks", Backend::Wasm)
            .unwrap_or_else(|e| panic!("{stem}: {e:#}"));
        let with = |words: &[u64]| {
            let mut v: serde_json::Value = serde_json::from_str(&input(words, &env.publics, env.gc)).unwrap();
            v.as_object_mut().unwrap().remove("enable");
            if !env.proof_values.is_empty() {
                v["proofvalues"] = ext_json(&env.proof_values);
            }
            v.to_string()
        };
        let native = |words: &[u64]| {
            verify_air(vk, words, &env.publics, &proof.const_root, MlSeed::Global(env.gc), &env.proof_values)
        };
        let words = proof.to_flat(vk).unwrap();
        native(&words).unwrap_or_else(|e| panic!("[{ag}:{air}] native: {e}"));
        let w: Vec<Goldilocks> =
            c.witness(&with(&words), &stem).unwrap_or_else(|e| panic!("[{ag}:{air}] the real proof: {e:#}"));
        for (e, r) in proof.const_root.iter().enumerate() {
            assert_eq!(w[c.wire(&format!("rootC[{e}]")).unwrap()], *r, "[{ag}:{air}] rootC");
        }

        let layout = MlProofLayout::new(vk).unwrap();
        let mut at = 0;
        let mut flipped = Vec::new();
        for s in &layout.sections {
            let n = s.words();
            if n > 0 {
                let mut bad = words.clone();
                // the section's last word: a field element moved by one (kept canonical), a nonce by one
                let i = at + n - 1;
                bad[i] = if s.field { (bad[i] + 1) % Goldilocks::ORDER_U64 } else { bad[i].wrapping_add(1) };
                assert!(native(&bad).is_err(), "[{ag}:{air}] {}: native accepts", s.name);
                assert!(
                    c.witness::<Goldilocks>(&with(&bad), "bad").is_err(),
                    "[{ag}:{air}] {}: circuit accepts",
                    s.name
                );
                flipped.push(s.name.as_str());
            }
            at += n;
        }
        eprintln!(
            "[{ag}:{air}] verifier matches (const {}, custom {}, air values {}; {} sections refused: {})",
            vk.n_const_cols,
            vk.custom_commits.len(),
            vk.airvalue_stages.len(),
            flipped.len(),
            flipped.join(" ")
        );
    }
}
