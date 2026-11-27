//! pilfflonk's `qVerifier` (Opening::Shplonk, BN128) is the lowered constraint DAG:
//! `expression_code(lower_to_code(dag, ctx))`. Its value is guarded by pilfflonk's oracle tests.
//! A STARK DAG's roots carry their constraint's boundary id.

use pil2_pilout::pilout as pb;
use pil_info::core::dag::build::build_dag;
use pil_info::core::dag::format::{ConstraintDag, DagBoundary};
use pil_info::core::dag::lower_code::{lower_to_code, CodeOp, LowerCtx, Operand};
use pil_info::core::ir::Boundary;
use pil_info::core::from_pilout::from_pilout;
use pil_info::core::im::{im_order, ImChoice};
use pil_info::core::layout::{layout, LayoutParams};
use pil_info::core::openings::openings;
use pil_info::emit::verifier::{expression_code, lower_ctx};
use pil_info::search::im::search_im;
use pil_info::{PilInfoCfg, ShplonkResult};

mod common;
use common::*;

/// L1*(a - 1), a*b + a', (b - a)*LLAST, (a' - b)*(1 - LLAST): everyRow selectors, as pilfflonk takes them.
fn selectors_pilout() -> pb::PilOut {
    pilout(
        &["a", "b"],
        &["L1", "LLAST"],
        vec![
            sub(witness(0, 0), constant("1")), // 0
            mul(fixed(0), exp(0)),             // 1
            mul(witness(0, 0), witness(1, 0)), // 2
            add(exp(2), witness(0, 1)),        // 3
            sub(witness(1, 0), witness(0, 0)), // 4
            mul(exp(4), fixed(1)),             // 5
            sub(witness(0, 1), witness(1, 0)), // 6
            sub(constant("1"), fixed(1)),      // 7
            mul(exp(6), exp(7)),               // 8
        ],
        vec![every_row(1), every_row(3), every_row(5), every_row(8)],
    )
}

/// The same constraints on domains: firstRow, everyRow, lastRow, every row but the last.
fn mixed_boundaries_pilout() -> pb::PilOut {
    pilout(
        &["a", "b"],
        &["L1"],
        vec![
            sub(witness(0, 0), constant("1")), // 0
            mul(fixed(0), exp(0)),             // 1
            mul(witness(0, 0), witness(1, 0)), // 2
            add(exp(2), witness(0, 1)),        // 3
            sub(witness(1, 0), witness(0, 0)), // 4
            sub(witness(0, 1), witness(1, 0)), // 5
        ],
        vec![first_row(1), every_row(3), last_row(4), not_last_row(5)],
    )
}

fn cfg() -> PilInfoCfg {
    PilInfoCfg::bn128()
}

fn run(p: &pb::PilOut) -> ShplonkResult {
    pil_info::shplonk_info(p, 0, 0, &cfg(), &Default::default()).unwrap()
}

/// The core's DAG and lowering context of the air, with the search's im choice.
fn dag_and_ctx(p: &pb::PilOut, r: &ShplonkResult) -> (ConstraintDag, LowerCtx) {
    let c = cfg();
    let cs = from_pilout(p, 0, 0, &c.field, c.opening).unwrap();
    let set = search_im(&cs, &c.degree_policy, 1).unwrap();
    let im: ImChoice = im_order(&cs, &set).unwrap();
    let params =
        LayoutParams { im_pols_stages: false, deep_challenges: false, q_deg: r.q_deg as u32, air_name: String::new() };
    let lay = layout(&cs, &im, &params).unwrap();
    let ops = openings(&cs, &im, &lay).unwrap();
    (build_dag(&cs, &im).unwrap(), lower_ctx(&cs, &lay, &ops).unwrap())
}

#[test]
fn shplonk_q_verifier_is_lowered_dag() {
    let p = selectors_pilout();
    let r = run(&p);
    assert_eq!(r.boundaries, vec![Boundary::EveryRow]);
    let want = expression_code(
        &{
            let (d, x) = dag_and_ctx(&p, &r);
            lower_to_code(&d, &x)
        }
        .unwrap(),
    );
    let got = r.pil_code.verifier_info.q_verifier.as_ref().expect("a qVerifier");
    assert_eq!(got.tmp_used, want.tmp_used);
    assert_eq!(serde_json::to_value(&got.code).unwrap(), serde_json::to_value(&want.code).unwrap());
}

// Dimension corruption: a context whose extension degree disagrees with the (BN128, ext 1) DAG.
#[test]
fn shplonk_refuses_dimension_mismatch() {
    let p = selectors_pilout();
    let r = run(&p);
    let (dag, ctx) = dag_and_ctx(&p, &r);
    let mut t = ctx.tables().clone();
    t.ext_dim = 3;
    let ctx = LowerCtx::new(t).unwrap();
    assert!(lower_to_code(&dag, &ctx).is_err());
}

#[test]
fn shplonk_refuses_a_domain_constraint() {
    let e = pil_info::shplonk_info(&mixed_boundaries_pilout(), 0, 0, &cfg(), &Default::default()).err().unwrap();
    assert!(e.to_string().contains("pilfflonk takes only everyRow"), "{e}");
}

/// Each root carries its constraint's boundary id; the lowering multiplies exactly the domain roots by `Zi(b)`.
#[test]
fn a_stark_root_carries_its_boundary_id() {
    let c = PilInfoCfg::goldilocks(2);
    let cs = from_pilout(&mixed_boundaries_pilout(), 0, 0, &c.field, c.opening).unwrap();
    let b = cs.boundaries.clone();
    assert_eq!(b.len(), 4);
    let im = im_order(&cs, &search_im(&cs, &c.degree_policy, 3).unwrap()).unwrap();
    let dag = build_dag(&cs, &im).unwrap();
    let ids: Vec<DagBoundary> = dag.roots.iter().take(4).map(|r| r.boundary.clone()).collect();
    use DagBoundary::{Domain, EveryRow};
    assert_eq!(ids, vec![Domain(1), EveryRow, Domain(2), Domain(3)]);
    assert!(dag.roots[4..].iter().all(|r| r.boundary == EveryRow), "im roots are everyRow");
    let params = LayoutParams { im_pols_stages: false, deep_challenges: true, q_deg: 1, air_name: String::new() };
    let lay = layout(&cs, &im, &params).unwrap();
    let ops = openings(&cs, &im, &lay).unwrap();
    let code = lower_to_code(&dag, &lower_ctx(&cs, &lay, &ops).unwrap()).unwrap();
    let mut zis: Vec<u32> = code
        .code
        .iter()
        .filter(|i| i.op == CodeOp::Mul)
        .flat_map(|i| i.src.iter())
        .filter_map(|s| if let Operand::Zi { boundary } = s.operand { Some(boundary) } else { None })
        .collect();
    zis.sort();
    assert_eq!(zis, vec![0, 1, 2, 3], "one Zi per domain root, then the final everyRow one");
}
