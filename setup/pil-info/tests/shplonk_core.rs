//! pilfflonk's setup on the core (`shplonk_info`): qDeg with the boundary degree, refusals, and every
//! compiled fixture (`#[ignore]`, needs PIL2C_EXEC):
//!
//! ```text
//! PIL2C_EXEC=<pil2-compiler>/src/pil.js cargo test -p pil-info --test shplonk_core -- --ignored
//! ```

mod common;

use std::path::PathBuf;

use common::*;
use pil2_pilout::pilout as pb;
use pil_info::{shplonk_info, DegreePolicy, PilInfoCfg, ShplonkResult};

fn cfg(max: usize) -> PilInfoCfg {
    PilInfoCfg { degree_policy: DegreePolicy::Search { max }, ..PilInfoCfg::bn128() }
}

fn new(p: &pb::PilOut, cfg: &PilInfoCfg) -> pil_info::error::Result<ShplonkResult> {
    shplonk_info(p, 0, 0, cfg, &Default::default())
}

fn n_im(r: &ShplonkResult) -> usize {
    r.setup.cm_pols_map.iter().filter(|p| p.im_pol).count()
}

/// `w0·w1·w2` (degree 3) under `boundary`, `w0·w1` a named expression.
fn cubic_pilout(boundary: pb::Constraint) -> pb::PilOut {
    pilout(
        &["w0", "w1", "w2"],
        &[],
        vec![mul(witness(0, 0), witness(1, 0)), mul(exp(0), witness(2, 0))],
        vec![boundary],
    )
}

/// pilfflonk proves everyRow constraints only; a domain constraint is refused at ingestion.
#[test]
fn a_domain_constraint_is_refused() {
    let p = |b| pilout(&["a", "b"], &[], vec![sub(witness(0, 0), witness(1, 0))], vec![b]);
    assert_eq!(new(&p(every_row(0)), &cfg(4)).unwrap().q_deg, 0);
    for b in [first_row(0), last_row(0), not_last_row(0)] {
        let e = new(&p(b), &cfg(4)).err().expect("refused");
        assert!(e.to_string().contains("pilfflonk takes only everyRow"), "{e}");
    }
}

/// nImPols + qDeg ties go to the lowest degree (2): everyRow promotes `w0·w1` (root 2, qDeg 1).
#[test]
fn qdeg_of_a_cubic_follows_the_search() {
    for max in [3, 4, 9] {
        let r = new(&cubic_pilout(every_row(1)), &cfg(max)).unwrap();
        assert_eq!((r.q_deg, n_im(&r)), (1, 1), "everyRow max {max}");
    }
}

// ---- degenerate inputs ----

#[test]
fn no_constraints_is_a_clear_error() {
    let e = new(&pilout(&["a"], &[], vec![], vec![]), &cfg(4)).err().expect("refused");
    assert!(e.to_string().contains("no constraint"), "{e}");
}

// ---- compiled fixtures (PIL2C_EXEC) ----

fn fixtures() -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut dirs = vec![repo_root().join("pilfflonk/tests/fixtures")];
    while let Some(d) = dirs.pop() {
        for e in std::fs::read_dir(d).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                dirs.push(p);
            } else if p.extension().is_some_and(|x| x == "pil") {
                out.push(p);
            }
        }
    }
    out.push(repo_root().join("setup/pil-info/tests/fixtures/wide_constants.pil"));
    out.sort();
    out
}

#[test]
#[ignore = "needs PIL2C_EXEC"]
fn every_pilfflonk_fixture_sets_up_deterministically() {
    let all = fixtures();
    assert!(all.len() >= 15, "{all:?}");
    let mut compiled = 0;
    for pil in all {
        let Some(p) = compile_bn128(&pil) else { continue };
        if p.air_groups.len() != 1 || p.air_groups[0].airs.len() != 1 {
            continue;
        }
        compiled += 1;
        for max in [3, 4, 5] {
            let (a, b) = (new(&p, &cfg(max)).unwrap(), new(&p, &cfg(max)).unwrap());
            let json = |r: &ShplonkResult| serde_json::to_string(&r.pil_code.expressions_info).unwrap();
            assert_eq!(json(&a), json(&b), "{} max {max}", pil.display());
        }
    }
    assert!(compiled >= 10, "only {compiled} fixtures compiled");
}
