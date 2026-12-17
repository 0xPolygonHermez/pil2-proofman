// BLS12-381's Yul of the verifier (EIP-2537): setup/pilfflonk/src/solidity.rs splices each part into
// verifier_pilfflonk.sol at its "@generated" line of the same name.
// @part checkPoint
            // elements.js, g1FromObject: not the point at infinity (0, 0). Every point of the proof
            // is one of computeP's MSM, and G1MSM refuses one with a coordinate not below the base
            // field's q, off the curve or not in G1 (BLS12-381's cofactor is not 1).
            function checkPoint(p) {
                if iszero(or(or(calldataload(p), calldataload(add(p, 32))), calldataload(add(p, 64)))) {
                    fail()
                }
            }
// @part pointSum
            // The point x‖y of the calldata at pC, 48 bytes each, as EIP-2537's 128 bytes at m.
            function g1FromCalldata(m, pC) {
                mstore(m, 0)
                calldatacopy(add(m, 16), pC, 48)
                mstore(add(m, 64), 0)
                calldatacopy(add(m, 80), add(pC, 48), 48)
            }

            function store4(m, a, b, c, d) {
                mstore(m, a)
                mstore(add(m, 32), b)
                mstore(add(m, 64), c)
                mstore(add(m, 96), d)
            }

            // The terms are the pairs of one G1MSM (0x0c), a point and its scalar (128 + 32 bytes).
            function addC(m, pC, s) -> next {
                g1FromCalldata(m, pC)
                mstore(add(m, 128), s)
                next := add(m, 160)
            }

            function addK(m, a, b, c, d, s) -> next {
                store4(m, a, b, c, d)
                mstore(add(m, 128), s)
                next := add(m, 160)
            }

            function setC(m, pC) -> next {
                next := addC(m, pC, 1)
            }

            function setK(m, a, b, c, d) -> next {
                next := addK(m, a, b, c, d, 1)
            }

            // G1MSM checks every point: canonical, on the curve and in G1. All the gas, as on BN254:
            // a repricing must not make it refuse honest proofs. An invalid point (W', which the
            // transcript does not absorb, reaches it) burns that gas: callers that must not lose
            // theirs bound it.
            function sumP(pP, m) {
                let success := staticcall(sub(gas(), 2000), 0x0c, pP, sub(m, pP), pP, 128)
                if iszero(and(success, eq(returndatasize(), 128))) {
                    precompileFailed()
                }
            }
// @part checkPairing
                // EIP-2537's 0x0f, two pairs of 128 + 256 bytes.
                let m := add(pP, 128)
                store4(m, G2_0, G2_1, G2_2, G2_3)
                store4(add(m, 128), G2_4, G2_5, G2_6, G2_7)
                g1FromCalldata(add(m, 256), pWp)
                store4(add(m, 384), NX2_0, NX2_1, NX2_2, NX2_3)
                store4(add(m, 512), NX2_4, NX2_5, NX2_6, NX2_7)
                let success := staticcall(sub(gas(), 2000), 0x0f, pP, 768, pP, 0x20)
