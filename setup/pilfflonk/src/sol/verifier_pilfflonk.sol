// SPDX-License-Identifier: MIT OR Apache-2.0
pragma solidity >=0.7.0 <0.9.0;

/// @title PilfflonkVerifier
/// @notice Verifies the pilfflonk proofs of one vkey (its DIGEST below): its pilfflonk.vkey.json,
///         from which `proofman-setup setup-pilfflonk --solidity` or
///         `proofman-setup pilfflonk-solidity` generated it.
/// @dev    It accepts exactly the proofs the JS verifier (pilfflonk/js, verify.js) accepts, and its
///         steps are the JS's. Calldata: `proof` is the proof's bytes (the commitments of the
///         non-fixed f_i, W, W', the evaluations, the Q_i(xi) if Q is split, inv and invZh) as
///         big-endian words, followed by the auxiliary inverses 1/(xi - w^j) of the firstRow and
///         lastRow boundaries, if any; `pubSignals`, the publics. Its structure is snarkjs
///         0.7.6's fflonk verifier (verifier_fflonk.sol.ejs), on the precompiles 0x06, 0x07 and
///         0x08 on BN254; on BLS12-381, EIP-2537's G1MSM (0x0c) and pairing (0x0f), with the
///         opening's points summed in one MSM.
// The static part of the contract: setup/pilfflonk/src/solidity.rs replaces each marker line, the
// tag "generated" and a part's name, with the curve's and the vkey's constants, the curve's Yul
// (sol/bn254.yul, sol/bls12_381.yul) or the straight-line Yul of the vkey's layout and qVerifier.
contract PilfflonkVerifier {
    // @generated constants

    // `proof` has no name: the contract reads its words at the constant offsets above.
    // False for a proof that fails a check; a revert when a precompile refuses its input (a point
    // off the curve or outside G1), which also consumes all the gas forwarded to it.
    // @generated signature
        assembly {
            // The proof is rejected: verifyProof returns false.
            function fail() {
                mstore(0, 0)
                return(0, 0x20)
            }

            // A precompile failed (out of gas, missing, or refusing its input): a revert, not false,
            // so that running out of gas there is no verdict and eth_estimateGas finds the limit.
            function precompileFailed() {
                revert(0, 0)
            }

            // elements.js, frFromObject: every scalar below r. bad is whether one is not, accumulated
            // over them without a branch each.
            function checkFields(bad) {
                if bad {
                    fail()
                }
            }

            // @generated checkPoint

            // transcript.js, addPolCommitment: a point the transcript absorbs has no coordinate
            // whose top 64 bits are 0.
            function checkAbsorbed(p) {
                if or(iszero(shr(192, calldataload(p))), iszero(shr(192, calldataload(add(p, fqBytes))))) {
                    fail()
                }
            }

            // STEPS 1-3 (verify.js; proof.js, fromObjectProof and fromObjectPublics): the
            // commitments, W and W' in G1; the evaluations, the pieces of Q, inv, invZh (and the
            // auxiliary inverses) and the publics in Fr. The lengths are the vkey's, fixed by the
            // types of the arguments; the vkey is this contract's constants.
            function checkInput() {
                // @generated checkInput
            }

            // STEP 4: challenges.js, computeChallenges, the transcript. Its buffer, pT,
            // holds what is absorbed since the last squeeze, which is keccak256 of it mod r and
            // then the buffer's only value (transcript.js, squeeze).
            function computeChallenges() {
                let pT := mload(0x40)
                let c
                // @generated computeChallenges
            }

            // b^e mod r.
            function powMod(b, e) -> result {
                result := 1
                for { } gt(e, 0) { e := shr(1, e) } {
                    if and(e, 1) {
                        result := mulmod(result, b, q)
                    }
                    b := mulmod(b, b, q)
                }
            }

            // STEP 5 (verify.js): xi = xiSeed^powerW, and Z_H(xi) = xi^N - 1 checked against the
            // proof's invZh.
            function computeZh() {
                let xi := powMod(mload(pXiSeed), powerW)
                mstore(pXi, xi)
                let xin := xi
                // @generated computeZh
                mstore(pXiN, xin)
                let zh := addmod(xin, sub(q, 1), q)
                mstore(pZh, zh)
                if iszero(eq(mulmod(zh, calldataload(pInvZh), q), 1)) {
                    fail()
                }
            }

            // STEP 5: qverifier.js, computeZi, Zi(D) at xi for each boundary D:
            // 1/Z_H(xi) for everyRow, Z_H(xi)/Z_D(xi) for the others.
            function computeZi() {
                let xi := mload(pXi)
                let zh := mload(pZh)
                // @generated computeZi
            }

            // STEP 5: verify.js, computeQ, and qverifier.js, executeCode: Q(xi) with the vkey's
            // qVerifier, the STARK's fold of the constraints, over the evaluations.
            function computeQ() {
                // @generated computeQ
            }

            // @generated checkQPieces

            // STEP 6 (verify.js); shplonk.js, computeRoots: the roots T_i of every f_i are, for each
            // offset s, the k-th roots of z_s = xi·w_N^s; the verifier needs only the z_s and y^k
            // (computeInversions, computeR), never the roots.
            function computeZ() {
                let xiSeed := mload(pXiSeed)
                // shplonk.js, checkOpening: xiSeed is not zero.
                if iszero(xiSeed) {
                    fail()
                }
                let xi := mload(pXi)
                let y := mload(pY)
                // @generated computeZ
            }

            // shplonk.js, isValidInverse: inv·A·B = 1, with invB = inv·A.
            function checkInv(invB, b) {
                if iszero(eq(mulmod(invB, b, q), 1)) {
                    fail()
                }
            }

            // The inverses of the len values from pVals, given acc, the inverse of their product:
            // snarkjs's inverseArray without its check, which computeInversions makes.
            function batchInverse(pVals, len, acc) {
                let pAux := mload(0x40)
                let p := mload(pVals)
                mstore(pAux, p)
                for { let i := 1 } lt(i, len) { i := add(i, 1) } {
                    p := mulmod(p, mload(add(pVals, mul(i, 32))), q)
                    mstore(add(pAux, mul(i, 32)), p)
                }
                for { let i := sub(len, 1) } gt(i, 0) { i := sub(i, 1) } {
                    let pV := add(pVals, mul(i, 32))
                    let v := mload(pV)
                    mstore(pV, mulmod(acc, mload(add(pAux, mul(sub(i, 1), 32))), q))
                    acc := mulmod(acc, v, q)
                }
                mstore(pVals, acc)
            }

            // STEP 6 (verify.js): shplonk.js, computeZerofiers and computeInverseDenominators, and
            // isValidInverse. The proof's inv inverts A·B: A = prod_i Z_{T_i}(y), i ≥ 1, with
            // Z_T(y) = prod_s (y^k - z_s), and B the product of every f_i's Lagrange denominators,
            // which has the closed form G·xi^E·prod_i Z_{T_i}(y) (solidity.rs, Context::new): the check
            // inv·A·B = 1 is the JS's. Then 1/A = inv·B gives each 1/Z_{T_i}(y) and, for the sets of
            // several offsets, (1/B)·G·prod_i Z_{T_i}(y) = xi^(-E) gives their CRT factors.
            function computeInversions() {
                let d
                // @generated computeInversions
            }

            // STEP 7 (verify.js, openingEvaluations; shplonk.js, computeR): r_i(y), the polynomial of
            // degree < k·t that f_i is on its roots, at y. On the roots of an offset s, X^k = z_s and
            // f_i(X) = R_s(X) = sum_j p_j(xi·w^s)·X^j, of degree < k: with one offset r_i = R_s, and
            // with several the CRT, r_i = sum_s R_s·L_s. p_j(xi·w^s) are the proof's evaluations and,
            // for Q's f, Q(xi) computed or the proof's Q_i(xi) if Q is split.
            function computeR() {
                let y := mload(pY)
                let v
                // @generated computeR
            }

            // The terms of computeP's sum P = sum_i s_i·[P_i]: setC and setK start it with a point
            // of the calldata or a constant one, addC and addK add s·[P], and sumP leaves P at pP.
            // @generated pointSum

            // STEP 7: shplonk.js, computeQuotients, computeF, computeE and computeJ, and the left
            // point of isValidPairing: q_0 = Z_{T_0}(y), q_i = alpha^i·Z_{T_0}(y)/Z_{T_i}(y) and
            // P = F - E - J + y·[W'] = [f_0] + sum_i q_i·[f_i] - (r_0(y) + sum_i q_i·r_i(y))·[1]_1
            // - q_0·[W] + y·[W'], the negations in the scalars: the contract never negates a point.
            // The fixed [f_i] are the vkey's. P is written at pP, the free memory.
            function computeP() -> pP {
                pP := mload(0x40)
                let alpha := mload(pAlpha)
                let alphaPow := 1
                let quotient
                // @generated computeP
                // -J = -q_0·[W]
                m := addC(m, pW, sub(q, zt0))
                // y·[W']
                m := addC(m, pWp, mload(pY))
                sumP(pP, m)
            }

            // STEP 7: shplonk.js, isValidPairing: e(P, [1]_2)·e([W'], -[x]_2) = 1, from P at pP, two
            // pairs of a G1 and a G2 point.
            function checkPairing(pP) -> isOk {
                // @generated checkPairing
                if iszero(and(success, eq(returndatasize(), 0x20))) {
                    precompileFailed()
                }
                // The precompile's answer, 32 bytes, is 1 (snarkjs takes any non-zero word).
                isOk := eq(mload(pP), 1)
            }

            mstore(0x40, lastMem)

            // STEPS 1-3: the proof and the publics are well-formed
            checkInput()

            // STEP 4: the challenges
            computeChallenges()

            // STEP 5: Z_H(xi), the Zi and Q(xi)
            computeZh()
            computeZi()
            computeQ()
            // @generated checkQPiecesCall

            // STEP 6: the z_s, and inv
            computeZ()
            computeInversions()

            // STEP 7: the SHPLONK opening, with a pairing
            computeR()
            let pP := computeP()
            let isValid := checkPairing(pP)

            mstore(0, isValid)
            return(0, 0x20)
        }
    }
}
