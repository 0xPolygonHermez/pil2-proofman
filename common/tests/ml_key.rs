// Keys written by the setup before the verifier owned them must still load, unchanged.
use proofman_common::{load_ml_key, StarkInfo};
use proofman_verifier::multilinear::MlBusKey;

fn load(name: &str) -> proofman_verifier::multilinear::MlVerifierKey {
    let d = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/ml_key");
    let read = |ext: &str| std::fs::read_to_string(format!("{d}/{name}.{ext}.json")).unwrap();
    let si = StarkInfo::try_from_value(&serde_json::from_str(&read("starkinfo")).unwrap()).unwrap();
    load_ml_key(&si, &read("mlverifier")).unwrap()
}

#[test]
fn loads_a_key_written_before_the_move() {
    let bus = Some(MlBusKey { n_terms: 1, n_scalar_terms: 0, result_airgroupvalue: Some(1) });
    let k = load("FibonacciSquare");
    let claims = [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0), (7, 0), (0, 1), (1, 1), (5, 1), (0, 2)];
    let claims = claims.into_iter().chain([(1, 2), (5, 2), (0, 3), (5, 3)]).collect::<Vec<_>>();
    assert_eq!((k.claims.clone(), k.degree, k.kernels().len(), k.bus()), (claims, 2, 4, bus));
    let k = load("SpecifiedRanges");
    assert_eq!((k.claims.clone(), k.degree, k.kernels().len(), k.bus()), (vec![(0, 0), (1, 0), (2, 0)], 1, 1, bus));
}
