//! Global bus terms of one value on both sides balance under the bus debug.

#[test]
fn balanced_global_terms_match() {
    let (sketch, _) = common::run_bus_debug("direct_update", "direct_update.pil", "direct_update")
        .expect("direct_update bus debug failed");
    assert!(sketch.buses.is_empty(), "false mismatch: {:?}", sketch.buses.iter().map(|b| b.opid).collect::<Vec<_>>());
}
