// BN254's Yul of the verifier (EIP-196/197): setup/pilfflonk/src/solidity.rs splices each part into
// verifier_pilfflonk.sol at its "@generated" line of the same name.
// @part checkPoint
            // elements.js, g1FromObject: a point of G1, affine, its coordinates below the base
            // field's q, not the point at infinity (0, 0), and on y^2 = x^3 + 3, which is G1: its
            // cofactor is 1.
            function checkPoint(p) {
                let x := calldataload(p)
                let y := calldataload(add(p, 32))
                if iszero(and(lt(x, qf), lt(y, qf))) {
                    fail()
                }
                if iszero(or(x, y)) {
                    fail()
                }
                if iszero(eq(mulmod(y, y, qf), addmod(mulmod(x, mulmod(x, x, qf), qf), 3, qf))) {
                    fail()
                }
            }
// @part pointSum
            // Whether a call to the precompile 0x06 or 0x07 succeeded and returned a point: 64 bytes.
            // snarkjs checks success only; on a chain where the precompile is missing, the call
            // succeeds and returns nothing.
            function checkPointResult(success) {
                if iszero(and(success, eq(returndatasize(), 64))) {
                    precompileFailed()
                }
            }

            // P accumulates at m, with ecMul (0x07) and ecAdd (0x06), whose input is after it.
            function addK(m, x, y, s) -> next {
                let mIn := add(m, 64)
                mstore(mIn, x)
                mstore(add(mIn, 32), y)
                mstore(add(mIn, 64), s)
                checkPointResult(staticcall(sub(gas(), 2000), 7, mIn, 96, mIn, 64))
                mstore(add(mIn, 64), mload(m))
                mstore(add(mIn, 96), mload(add(m, 32)))
                checkPointResult(staticcall(sub(gas(), 2000), 6, mIn, 128, m, 64))
                next := m
            }

            function addC(m, pC, s) -> next {
                next := addK(m, calldataload(pC), calldataload(add(pC, 32)), s)
            }

            function setC(m, pC) -> next {
                calldatacopy(m, pC, 64)
                next := m
            }

            function setK(m, x, y) -> next {
                mstore(m, x)
                mstore(add(m, 32), y)
                next := m
            }

            // The accumulator is P.
            function sumP(pP, m) {}
// @part checkPairing
                // 0x08, two pairs of 64 + 128 bytes.
                let m := add(pP, 64)
                mstore(m, G2_0)
                mstore(add(m, 32), G2_1)
                mstore(add(m, 64), G2_2)
                mstore(add(m, 96), G2_3)
                calldatacopy(add(m, 128), pWp, 64)
                mstore(add(m, 192), NX2_0)
                mstore(add(m, 224), NX2_1)
                mstore(add(m, 256), NX2_2)
                mstore(add(m, 288), NX2_3)
                let success := staticcall(sub(gas(), 2000), 8, pP, 384, pP, 0x20)
