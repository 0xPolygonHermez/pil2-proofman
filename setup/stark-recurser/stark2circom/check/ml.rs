//! A multilinear key's generated circom: each `MlRoots<sfx><Pass>`, compiled alone, outputs on random claims and
//! scalars the roots the native verifier's `MlConstraints::eval` gives (the pass's roots in `MlRootLayout` order), and
//! the main's `Ml<Pass>RootsAt` dispatches to it. Its data copies the starkinfo, the native `MlProofLayout` and the
//! native WHIR schedule. Trusted on top of the GL check's: `load_ml_key` and the native multilinear verifier.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use anyhow::{anyhow, bail, ensure, Context, Result};
use proofman_common::{load_ml_key, StarkInfo};
use proofman_fields::{Goldilocks, PrimeField64};
use proofman_verifier::multilinear::{
    block_query_counts, challenge_ids_for_stage, fold_schedule, ClaimIndex, Ext, MlProofLayout, MlScalars,
    MlVerifierKey,
};

use super::data::{int, ints, stages};
use super::syntax::{self, Val};
use super::values::{Rng, Signal};
use super::witness::{self, Backend, Circom};
use super::{declarations, generated_blocks, holding_witness, output, program, Key, ROUNDS};

const PASSES: [&str; 2] = ["Constraints", "Scalar"];

pub(super) fn check_ml_key(
    circom: &Circom,
    dir: &Path,
    main: &str,
    key: &Key,
    k: usize,
    key_fns: &BTreeMap<String, syntax::DataFn>,
) -> Result<()> {
    let si = StarkInfo::try_from_value(key.stark_info)?;
    let vk = load_ml_key(&si, &key.verifier_info.to_string()).map_err(|e| anyhow!("{e}"))?;
    super::data::check_key_data(key_fns, k, &expected_ml_data(&si, &vk, key)?)?;

    let src = fs::read_to_string(key.verifier_file).with_context(|| key.verifier_file.display().to_string())?;
    let blocks = generated_blocks(&src, |b| b.starts_with("ConstraintRootsMl") || b.starts_with("MlRoots"))?;
    let lay = *vk.constraints.layout();
    let pair = |r: (usize, usize)| <[usize; 2]>::from(r);
    let roots: [Vec<usize>; 2] = [
        (0..lay.n_constraints).chain((0..lay.n_bus_terms()).flat_map(|t| pair(lay.bus_term(t)))).collect(),
        (0..lay.n_scalar_terms()).flat_map(|t| pair(lay.scalar_term(t))).collect(),
    ];
    let mut rng = Rng::new()?;
    for (pass, which) in PASSES.iter().zip(&roots) {
        let name = blocks
            .iter()
            .map(|b| b.name)
            .find(|n| n.starts_with("MlRoots") && n.ends_with(pass))
            .with_context(|| format!("no template MlRoots<sfx>{pass}"))?;
        check_dispatch(main, pass, name, which.len())?;
        if which.is_empty() {
            continue;
        }
        let inputs = random_inputs(&vk, &mut rng)?;
        let src = format!(
            "{}template CheckedRoots() {{\n{}    signal output roots[{}][3];\n    \
             roots <== {name}()(claims, ch2, publics, proofvalues, airvalues, airgroupvalues);\n}}\n\n\
             component main = CheckedRoots();\n",
            program(&["cmul.circom"], &blocks),
            declarations(&inputs),
            which.len()
        );
        let compiled = witness::compile(circom, &dir.join(pass), "roots", &src, "goldilocks", Backend::Wasm)?;
        let r1cs = compiled.r1cs::<Goldilocks>()?;
        for round in 0..ROUNDS {
            let inputs = if round == 0 { inputs.clone() } else { random_inputs(&vk, &mut rng)? };
            let w = holding_witness(&compiled, &r1cs, &inputs, round)?;
            witness::check_cmul_gates(&r1cs, &w)?;
            for (j, v) in native_roots(&vk, which, &inputs)?.iter().enumerate() {
                let got = (0..3)
                    .map(|l| Ok(output(&compiled, &w, &format!("roots[{j}][{l}]"))?.as_canonical_u64()))
                    .collect::<Result<Vec<u64>>>()?;
                let want: Vec<u64> = v.value.iter().map(|l| l.as_canonical_u64()).collect();
                ensure!(
                    got == want,
                    "{pass} root {j} (DAG root {}) is {got:?}, the native verifier's {want:?}",
                    which[j]
                );
            }
        }
    }
    fs::remove_dir_all(dir).ok();
    Ok(())
}

/// The main's `Ml<Pass>RootsAt(k)` of its one key: `n` roots, all from `name`.
fn check_dispatch(main: &str, pass: &str, name: &str, n: usize) -> Result<()> {
    let at = format!("Ml{pass}RootsAt");
    let blocks = syntax::template_blocks(main)?;
    let [block] = blocks.iter().filter(|b| b.name == at).collect::<Vec<_>>()[..] else {
        bail!("the main has no single {at}");
    };
    let size = match pass {
        "Constraints" => "key_nConstraints(k) + 2 * key_nBusTerms(k)",
        _ => "2 * key_nScalarTerms(k)",
    };
    let want = format!(
        "template {at}(k) {{\n    signal input claims[nonEmpty(key_nClaims(k))][3];\n    \
         signal input ch2[nonEmpty(key_nStage2Challenges(k))][3];\n    \
         signal input publics[nonEmpty(key_nPublics(k))];\n    \
         signal input proofvalues[nonEmpty(key_nProofValues(k))][3];\n    \
         signal input airvalues[nonEmpty(key_nAirValues(k))][3];\n    \
         signal input airgroupvalues[nonEmpty(key_nAirgroupValues(k))][3];\n    \
         signal output roots[{size}][3];\n\n    \
         roots <== {name}()(claims, ch2, publics, proofvalues, airvalues, airgroupvalues);\n}}\n"
    );
    ensure!(block.text == want, "{at} is not the dispatch of its key to {name} ({n} roots):\n{}", block.text);
    Ok(())
}

/// Random claims and stage-2 challenges, and scalars whose stage-1 values are base (the flat proof sends one word).
fn random_inputs(vk: &MlVerifierKey, rng: &mut Rng) -> Result<Vec<Signal>> {
    let one = |n: usize| n.max(1);
    let n_ch2 = challenge_ids_for_stage(vk, 2).count();
    let staged = |name, st: &[u8], rng: &mut Rng| -> Result<Signal> {
        let mut s = Signal::random(name, vec![one(st.len()), 3], rng)?;
        for (i, _) in st.iter().enumerate().filter(|(_, &st)| st == 1) {
            s.values[3 * i + 1] = 0;
            s.values[3 * i + 2] = 0;
        }
        Ok(s)
    };
    Ok(vec![
        Signal::random("claims", vec![one(vk.claims.len()), 3], rng)?,
        Signal::random("ch2", vec![one(n_ch2), 3], rng)?,
        Signal::random("publics", vec![one(vk.n_publics as usize)], rng)?,
        staged("proofvalues", &vk.proofvalue_stages, rng)?,
        staged("airvalues", &vk.airvalue_stages, rng)?,
        staged("airgroupvalues", &vk.airgroupvalue_stages, rng)?,
    ])
}

/// Roots `which` on `inputs`, as `verify_air`'s final check evaluates them.
fn native_roots(vk: &MlVerifierKey, which: &[usize], inputs: &[Signal]) -> Result<Vec<Ext>> {
    let get = |name: &str| inputs.iter().find(|s| s.name == name).with_context(|| format!("no input {name}"));
    let ext = |s: &Signal, n: usize| -> Vec<Ext> {
        (0..n).map(|i| Ext::from_array(&[0, 1, 2].map(|l| Goldilocks::new(s.values[3 * i + l])))).collect()
    };
    let claims = ext(get("claims")?, vk.claims.len());
    let ch2 = ext(get("ch2")?, challenge_ids_for_stage(vk, 2).count());
    let mut challenges = vec![Ext::ZERO; vk.challenge_stages.len()];
    for (j, id) in challenge_ids_for_stage(vk, 2).enumerate() {
        challenges[id] = ch2[j];
    }
    let publics: Vec<Ext> =
        get("publics")?.values[..vk.n_publics as usize].iter().map(|&v| Ext::from_base(Goldilocks::new(v))).collect();
    let (pv, av, agv) = (
        ext(get("proofvalues")?, vk.proofvalue_stages.len()),
        ext(get("airvalues")?, vk.airvalue_stages.len()),
        ext(get("airgroupvalues")?, vk.airgroupvalue_stages.len()),
    );
    let scalars = MlScalars {
        publics: &publics,
        challenges: &challenges,
        air_values: &av,
        airgroup_values: &agv,
        proof_values: &pv,
    };
    let index = ClaimIndex::new(vk.total_cols(), vk.kernels().len(), &vk.claims);
    let at = |c: usize, off: i32| vk.offset_index(off).and_then(|k| index.find(c, k)).map(|i| claims[i]);
    vk.constraints.eval(which, &scalars, at).context("a root reads an opening the key does not claim")
}

/// The data the circuit reads of a multilinear key, from its starkinfo, the native layout and the native WHIR schedule.
fn expected_ml_data(si: &StarkInfo, vk: &MlVerifierKey, key: &Key) -> Result<Vec<(&'static str, Val)>> {
    let layout = MlProofLayout::new(vk).map_err(|e| anyhow!("{e}"))?;
    let at = |name: &str| int(layout.section(name).map_or(-1, |(at, _)| at as i64));
    let nb = vk.n_bits as usize;
    let ks = fold_schedule(&vk.params, nb).map_err(|e| anyhow!("{e}"))?;
    let queries = block_query_counts(&vk.params, ks.len()).map_err(|e| anyhow!("{e}"))?;
    let len = |m: &Option<Vec<proofman_common::PolMap>>| m.as_ref().map_or(0, Vec::len);
    let root_c = match key.const_root {
        Some(r) => Val::List(r.iter().map(|x| Val::decimal(x).context("rootC")).collect::<Result<Vec<_>>>()?),
        None => ints(&[0; 4]),
    };
    Ok(vec![
        ("nBits", int(si.stark_struct.n_bits)),
        ("circuitType", int(si.circuit_type.context("starkinfo has no circuitType")?)),
        ("verkeyInput", int(u64::from(key.const_root.is_none()))),
        ("enableInput", int(u64::from(key.enable_input))),
        ("ROOT_C", root_c),
        ("nPublics", int(si.n_publics)),
        ("nProofValues", int(len(&si.proofvalues_map))),
        ("nAirValues", int(len(&si.airvalues_map))),
        ("nAirgroupValues", int(len(&si.airgroupvalues_map))),
        ("AIR_VALUE_STAGE", ints(&stages(&si.airvalues_map))),
        ("AIRGROUP_VALUE_STAGE", ints(&stages(&si.airgroupvalues_map))),
        ("proofSize", int(layout.words())),
        ("offAirValues", at("air_values")),
        ("offAirgroupValues", at("airgroup_values")),
        ("nClaims", int(vk.claims.len())),
        ("CLAIM_COL", ints(&vk.claims.iter().map(|c| c.0).collect::<Vec<_>>())),
        ("CLAIM_KERNEL", ints(&vk.claims.iter().map(|c| c.1).collect::<Vec<_>>())),
        ("WHIR_K", ints(&ks)),
        ("WHIR_QUERIES", ints(&queries)),
    ])
}
