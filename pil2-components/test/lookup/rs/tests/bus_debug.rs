//! Bus debug on a witness with injected faults finds exactly them, and its detail pass locates them.

#[test]
fn bus_debug_finds_injected_faults() {
    std::env::set_var("BUS_FAULT", "3");
    let (sketch, detail) = common::run_bus_debug("lookup", "lookup.pil", "lookup").expect("lookup bus debug failed");

    assert_eq!(sketch.buses.len(), 1, "only the faulty bus is reported");
    let bus = &sketch.buses[0];
    assert!(bus.complete);
    assert_eq!(bus.values.len(), 6);

    let mut assumed: Vec<&str> = bus.values.iter().filter(|v| v.net == -1).map(|v| v.vals[0].as_str()).collect();
    assumed.sort();
    assert_eq!(assumed, ["1000000", "1000001", "1000002"]);
    assert_eq!(bus.values.iter().filter(|v| v.net == 1).count(), 3);

    assert_eq!(detail.buses.len(), 1);
    let mut rows: Vec<usize> = detail.buses[0]
        .values
        .iter()
        .filter(|v| v.num_assumes == Some(1) && v.num_proves == Some(0))
        .flat_map(|v| v.origins.iter().flat_map(|o| o.rows.iter().copied()))
        .collect();
    rows.sort();
    assert_eq!(rows, [3, 10, 17]);
}
