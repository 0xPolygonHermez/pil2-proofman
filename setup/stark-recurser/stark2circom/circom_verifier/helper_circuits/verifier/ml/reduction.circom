pragma circom 2.1.0;
pragma custom_templates;

include "cmul.circom";
include "eq.circom";
include "evalpol.circom";
include "sumcheck.circom";
include "kernels.circom";

// The position of v among A[0..n), n when absent.
function ml_indexOf(n, A, v) {
    for (var i = 0; i < n; i++) {
        if (A[i] == v) {
            return i;
        }
    }
    return n;
}

/*
    The opening reduction of key k (verify_air): σ = Σ_c γ^c·claims[c], n degree-2 rounds over u, then
    claim == Σ_c γ^c·K̃_{kernel c}(u)·column_evals[col c], each kernel's MLE in closed form (a rotation through the skip
    kernel, a corner through eq); both sums in γ by Horner. Reads the claims, rounds and column values from the proof.
*/
template MlReduction(k) {
    var n = key_nBits(k);
    var l = key_skipBits(k);
    var nX = n - l;
    var N = 1 << l;
    var nC = key_nClaims(k);
    var nK = key_nKernels(k);
    var KERNEL_ROT[nK] = key_KERNEL_ROT(k);
    var KERNEL_SHIFT[nK] = key_KERNEL_SHIFT(k);
    var CLAIM_COL[nC] = key_CLAIM_COL(k);
    var CLAIM_KERNEL[nC] = key_CLAIM_KERNEL(k);

    signal input proof[key_proofSize(k)];
    signal input gamma[3];
    signal input u[n][3];
    signal input skipGamma[3];
    signal input lambdaX[nonEmpty(nX)][3];
    signal input {binary} enable;

    var claim[nC][3];
    var colEval[nC][3];
    for (var c = 0; c < nC; c++) {
        for (var e = 0; e < 3; e++) {
            claim[c][e] = proof[key_offClaims(k) + c * 3 + e];
            colEval[c][e] = proof[key_offColumnEvals(k) + CLAIM_COL[c] * 3 + e];
        }
    }

    // σ = Σ_c γ^c·claims[c], by Horner
    component sigma = EvalPol(nC);
    sigma.pol <== claim;
    sigma.x <== gamma;
    component rounds = MlSumcheckRounds(n, 2);
    rounds.claim <== sigma.out;
    for (var t = 0; t < n; t++) {
        for (var i = 0; i < 2; i++) {
            for (var e = 0; e < 3; e++) {
                rounds.polys[t][i][e] <== proof[key_offReductionRounds(k) + (t * 2 + i) * 3 + e];
            }
        }
    }
    rounds.rs <== u;

    // The kernels at u. A rotation by s = sX·2^l + sP is a0[sP]·rot(sX) + a1[sP]·rot(sX + 1) (skip_kernel_eval):
    // the P-block weights per distinct sP and the X-block rotations per distinct shift are shared, as is λ_j·z_j.
    var nSP = 0;
    var SP[nK];
    var KP[nK];
    var nSX = 0;
    var SX[2 * nK];
    var KX[nK][2];
    for (var q = 0; q < nK; q++) {
        if (KERNEL_ROT[q] == 1) {
            var sP = KERNEL_SHIFT[q] % N;
            var sX = KERNEL_SHIFT[q] >> l;
            KP[q] = ml_indexOf(nSP, SP, sP);
            if (KP[q] == nSP) {
                SP[nSP] = sP;
                nSP++;
            }
            // a skip shift of 0 never carries into x
            var nCarry = 2;
            if (sP == 0) {
                nCarry = 1;
            }
            for (var c = 0; c < nCarry; c++) {
                var x = (sX + c) % (1 << nX);
                KX[q][c] = ml_indexOf(nSX, SX, x);
                if (KX[q][c] == nSX) {
                    SX[nSX] = x;
                    nSX++;
                }
            }
        }
    }
    signal lzX[nX][3];
    for (var j = 0; j < nX; j++) {
        lzX[j] <== CMul()(lambdaX[j], u[l + j]);
    }
    component rot[nSX];
    for (var i = 0; i < nSX; i++) {
        rot[i] = MlRotKernel(nX, SX[i]);
        for (var j = 0; j < nX; j++) {
            rot[i].lambda[j] <== lambdaX[j];
            rot[i].z[j] <== u[l + j];
        }
        rot[i].lz <== lzX;
    }
    signal lag[N][3] <== MlLagrangeD(l)(skipGamma);
    component eqZp = MlEqTable(l);
    for (var j = 0; j < l; j++) {
        eqZp.z[j] <== u[j];
    }
    component weights[nSP];
    if (l > 0) {
        for (var i = 0; i < nSP; i++) {
            weights[i] = MlSkipWeights(l, SP[i]);
            weights[i].lag <== lag;
            weights[i].eqZp <== eqZp.out;
        }
    }
    signal kernelAtU[nK][3];
    component mix0[nK];
    component mix1[nK];
    component corner[nK];
    for (var q = 0; q < nK; q++) {
        if (KERNEL_ROT[q] == 0) {
            corner[q] = MlEqBool(n, KERNEL_SHIFT[q]);
            corner[q].z <== u;
            kernelAtU[q] <== corner[q].out;
        } else if (l == 0) {
            kernelAtU[q] <== rot[KX[q][0]].out;
        } else {
            mix0[q] = CMul();
            mix0[q].ina <== rot[KX[q][0]].out;
            mix0[q].inb <== weights[KP[q]].a0;
            if (SP[KP[q]] == 0) {
                kernelAtU[q] <== mix0[q].out;
            } else {
                mix1[q] = CMul();
                mix1[q].ina <== rot[KX[q][1]].out;
                mix1[q].inb <== weights[KP[q]].a1;
                for (var e = 0; e < 3; e++) {
                    kernelAtU[q][e] <== mix0[q].out[e] + mix1[q].out[e];
                }
            }
        }
    }

    // Σ_c γ^c·K̃_{kernel c}(u)·column_evals[col c]: per run r of claims on one kernel (start RS, length RL),
    // K·H_r with H_r = Σ_i γ^i·colEval[RS + i] by Horner, folded back to front as acc = K·H_r + γ^RL·acc
    var nR = 0;
    var RS[nC];
    var RL[nC];
    for (var c = 0; c < nC; c++) {
        var same = 0;
        if (c > 0) {
            if (CLAIM_KERNEL[c] == CLAIM_KERNEL[c - 1]) {
                same = 1;
            }
        }
        if (same == 1) {
            RL[nR - 1]++;
        } else {
            RS[nR] = c;
            RL[nR] = 1;
            nR++;
        }
    }
    var maxLen = 1;
    for (var r = 0; r + 1 < nR; r++) {
        if (RL[r] > maxLen) {
            maxLen = RL[r];
        }
    }
    // gpw[i] = γ^(i + 1)
    signal gpw[maxLen][3];
    gpw[0] <== gamma;
    for (var i = 1; i < maxLen; i++) {
        gpw[i] <== CMul()(gpw[i - 1], gamma);
    }
    component hr[nR];
    signal kh[nR][3];
    signal tail[nonEmpty(nR) - 1][3];
    var acc[3] = [0, 0, 0];
    for (var r = nR - 1; r >= 0; r--) {
        var h[3];
        if (RL[r] == 1) {
            h = colEval[RS[r]];
        } else {
            hr[r] = EvalPol(RL[r]);
            for (var i = 0; i < RL[r]; i++) {
                hr[r].pol[i] <== colEval[RS[r] + i];
            }
            hr[r].x <== gamma;
            h = hr[r].out;
        }
        kh[r] <== CMul()(kernelAtU[CLAIM_KERNEL[RS[r]]], h);
        if (r == nR - 1) {
            acc = kh[r];
        } else {
            tail[r] <== CMul()(gpw[RL[r] - 1], acc);
            for (var e = 0; e < 3; e++) {
                acc[e] = kh[r][e] + tail[r][e];
            }
        }
    }
    signal expected[3] <== acc;
    for (var e = 0; e < 3; e++) {
        enable * (rounds.out[e] - expected[e]) === 0;
    }
}
