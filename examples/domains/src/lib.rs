#[allow(unused_imports)] // generated for every air shape
mod pil_helpers;
mod component;
mod tamper;

pub use pil_helpers::*;

use proofman_common::ProofmanResult;
use proofman_fields::{Goldilocks, PrimeField64};
use proofman_witness::{witness_library, WitnessLibrary, WitnessManager};

witness_library!(WitnessLib, Goldilocks);

impl<F: PrimeField64> WitnessLibrary<F> for WitnessLib {
    fn register_witness(&mut self, wcm: &WitnessManager<F>) -> ProofmanResult<()> {
        wcm.register_component(dom_main::DomMain::new());
        wcm.register_component(dom_small::DomSmall::new());
        wcm.register_component(dom_small_twin::DomSmallTwin::new());
        Ok(())
    }
}

// Each column breaks its constraint outside the domain: a proof that verifies shows those rows are free.
crate::domain_component!(dom_main, DomMain, DomMainTrace, "DomMain", [x, w, e, f, a, s, u, b], |t| {
    for i in 0..t.num_rows() {
        // x^3 = 8 on FIRST only; w = x^3 off FIRST, 0 on row 0
        let x = if i == 0 { 2 } else { i as u64 + 3 };
        t[i].x = F::from_u64(x);
        t[i].w = F::from_u64(if i == 0 { 0 } else { x * x * x });
        t[i].e = F::from_u64(if i % 2 == 0 { 0 } else { 1 });
        t[i].f = F::from_u64(if i % 2 == 0 { 0 } else { 2 });
        // a' = a + 1 except across the wrap
        t[i].a = F::from_u64(i as u64 + 5);
        // boolean on rows 0 and 15 of each 16 only
        t[i].s = F::from_u64(match i % 16 {
            0 => 0,
            15 => 1,
            _ => 3,
        });
        // u = PHASE = i mod 4 off Q1
        t[i].u = F::from_u64(if i % 4 == 0 { i as u64 } else { i as u64 % 4 });
        t[i].b = F::from_u64(if i == t.num_rows() - 1 { 0 } else { 5 });
    }
});

// a = i + 5: the wrap read on row 0, which !FIRST excludes, breaks a - 'a = 1.
crate::domain_component!(dom_small, DomSmall, DomSmallTrace, "DomSmall", [a], |t| {
    for i in 0..t.num_rows() {
        t[i].a = F::from_u64(i as u64 + 5);
    }
});
crate::domain_component!(dom_small_twin, DomSmallTwin, DomSmallTwinTrace, "DomSmallTwin", [a], |t| {
    for i in 0..t.num_rows() {
        t[i].a = F::from_u64(i as u64 + 5);
    }
});
