//! Round trips of the flat proof (`proofman_verifier::multilinear::flat`) through the prover.

pub use proofman_verifier::multilinear::{MlProofLayout, MlSection};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hypercube::Ext;
    use crate::prover::MlProof;
    use proofman_fields::{Goldilocks, PrimeField64};
    use crate::evaluator::test_air::{fib_ir, fib_trace, lookup_ir, lookup_trace, test_key};
    use crate::pcs::{MlGrinding, MlParams};
    use crate::prover::{prove_air, MlSeed};
    use crate::verifier::verify_air;
    use crate::ir::AirIr;

    fn params(l: usize, llv: usize) -> MlParams {
        MlParams {
            log_blowup: 2,
            n_queries: 7,
            log_final_poly_len: 2,
            univariate_skip_bits: l,
            last_level_verification: llv,
            grinding: MlGrinding { batching: 4, queries: vec![2; 8], ood: vec![1; 8], ..Default::default() },
            ..MlParams::default()
        }
    }

    fn bytes(p: &MlProof) -> Vec<u8> {
        bincode::serde::encode_to_vec(p, bincode::config::standard()).unwrap()
    }

    /// Flat and back is the identity, fills the layout exactly, and the decoded proof verifies.
    fn round_trip(ir: &AirIr, proof: &MlProof, publics: &[Goldilocks], seed: MlSeed) {
        let vk = test_key(ir);
        let flat = proof.to_flat(&vk).unwrap();
        let layout = MlProofLayout::new(&vk).unwrap();
        assert_eq!(flat.len(), layout.words());
        let back = MlProof::from_flat(&vk, &flat, &proof.const_root, publics, &proof.proof_values).unwrap();
        assert_eq!(bytes(&back), bytes(proof));
        let const_root = if vk.n_const_cols > 0 { proof.const_root } else { [Goldilocks::new(0); 4] };
        verify_air(&vk, &flat, publics, &const_root, seed, &proof.proof_values).expect("the flat proof verifies");

        assert!(MlProof::from_flat(&vk, &flat[1..], &proof.const_root, publics, &[]).is_err(), "a short proof");
        let (at, _) = layout.section("claims").unwrap();
        let mut bad = flat.clone();
        bad[at] = Goldilocks::ORDER_U64;
        assert!(MlProof::from_flat(&vk, &bad, &proof.const_root, publics, &[]).is_err(), "a non-canonical word");
        let mut long = flat.clone();
        long.push(0);
        assert!(MlProof::from_flat(&vk, &long, &proof.const_root, publics, &[]).is_err(), "a long proof");
        let mut short_round = proof.clone();
        short_round.reduction_round_polys[0].pop();
        assert!(short_round.to_flat(&vk).is_err(), "a proof of another shape");
    }

    #[test]
    fn fib_round_trips() {
        for (l, llv) in [(0, 0), (2, 2), (3, 1)] {
            let ir = fib_ir(6, params(l, llv));
            let (witness, consts, publics) = fib_trace(6);
            let seed = MlSeed::SelfContained;
            let proof =
                prove_air(&ir, &test_key(&ir), &witness, &consts, None, &[], None, &publics, seed, &[], &[], &[])
                    .unwrap();
            round_trip(&ir, &proof, &publics, seed);
        }
    }

    #[test]
    fn bus_round_trips() {
        let gc = Ext::from_array(&[Goldilocks::new(3), Goldilocks::new(5), Goldilocks::new(7)]);
        let seed = MlSeed::Global(gc);
        // an odd number of walk variables (a binary first step), and a scalar term with publics and a proof value
        for (n_bits, l, llv, scalar) in [(5, 2, 2, false), (4, 0, 0, true), (6, 1, 3, false)] {
            let mut p = params(l, llv);
            if n_bits == 6 {
                p.whir_fold_schedule = vec![3, 1];
                p.whir_query_schedule = vec![9, 4];
            }
            let ir = lookup_ir(n_bits, p, scalar);
            let (witness, consts) = lookup_trace(n_bits);
            let (publics, pv) = if scalar {
                (vec![Goldilocks::new(5), Goldilocks::new(9)], vec![Ext::from_base(Goldilocks::new(7))])
            } else {
                (vec![], vec![])
            };
            let proof = prove_air(
                &ir,
                &test_key(&ir),
                &witness,
                &consts,
                None,
                &[],
                None,
                &publics,
                seed,
                &[],
                &[Ext::ZERO],
                &pv,
            )
            .unwrap();
            round_trip(&ir, &proof, &publics, seed);
        }
    }
}
