pragma circom 2.1.0;
pragma custom_templates;

include "cmul.circom";
include "eq.circom";
include "sumcheck.circom";
include "gkr_layer.circom";

/*
    The bus phase of key k (check_bus_phase): the GKR walk over the proof's rounds and split values, under the
    transcript's gkrLambda, gkrRho, gkrMus (flat, as MlVerifierTranscript outputs them) and gkrMu. Outputs the fused
    zerocheck's input claim: termWeights[t] = eq(bits(t), u_term) and target = p̂ + μ·q̂ − μ·pad. Its row point is the
    transcript's r.
*/
template MlGkr(k) {
    var nT = key_nBusTerms(k);
    var nSteps = key_nGkrSteps(k);
    assert(nT > 0);
    var J[nSteps] = key_GKR_ROUNDS(k);
    var A[nSteps] = key_GKR_ARITY(k);
    var OFF_ROUNDS[nSteps] = key_OFF_GKR_ROUNDS(k);
    var OFF_CLAIMS[nSteps] = key_OFF_GKR_CLAIMS(k);
    var nRho = 0;
    var nMus = 0;
    for (var i = 0; i < nSteps; i++) {
        // step i's point is step i − 1's mus ‖ rho
        if (i == 0) {
            assert(J[0] == 0);
        } else {
            assert(J[i] == J[i - 1] + A[i - 1]);
        }
        nRho += J[i];
        nMus += A[i];
    }
    var nu = 0;
    while ((1 << nu) < nT) {
        nu++;
    }
    var cap = 1 << nu;
    // the input point is the last step's mus ‖ rho
    var nPoint = A[nSteps - 1] + J[nSteps - 1];

    signal input proof[key_proofSize(k)];
    signal input gkrLambda[nSteps][3];
    signal input gkrRho[nRho][3];
    signal input gkrMus[nMus][3];
    signal input gkrMu[3];
    signal input {binary} enable;
    signal output termWeights[nT][3];
    signal output target[3];

    var pOut[3];
    var qOut[3];
    for (var e = 0; e < 3; e++) {
        pOut[e] = proof[key_offGkrPOut(k) + e];
        qOut[e] = proof[key_offGkrQOut(k) + e];
    }
    component qNonZero = MlNonZero();
    qNonZero.x <== qOut;
    qNonZero.enable <== enable;

    // claim[i]: (p, q) before step i; claim[nSteps] at the input point
    signal claimP[nSteps + 1][3];
    signal claimQ[nSteps + 1][3];
    claimP[0] <== pOut;
    claimQ[0] <== qOut;
    // c[rho0 + i + t]: step i's claim after t of its rounds
    signal c[nRho + nSteps][3];
    signal lq[nSteps][3];
    // per step its own arity: components are sized per step, wired element-wise
    component round[nRho];
    component merged[nSteps];
    component split[nSteps];
    var rho0 = 0;
    var mus0 = 0;
    for (var i = 0; i < nSteps; i++) {
        var a = A[i];
        var w = 1 << a;
        var c0 = rho0 + i;
        lq[i] <== CMul()(gkrLambda[i], claimQ[i]);
        c[c0] <== [claimP[i][0] + lq[i][0], claimP[i][1] + lq[i][1], claimP[i][2] + lq[i][2]];
        for (var t = 0; t < J[i]; t++) {
            round[rho0 + t] = MlGruenRound(w);
            round[rho0 + t].claim <== c[c0 + t];
            for (var s = 0; s < w; s++) {
                for (var e = 0; e < 3; e++) {
                    round[rho0 + t].sent[s][e] <== proof[OFF_ROUNDS[i] + (t * w + s) * 3 + e];
                }
            }
            // the step's point is the previous step's mus ‖ rho
            if (t < A[i - 1]) {
                round[rho0 + t].r <== gkrMus[mus0 - A[i - 1] + t];
            } else {
                round[rho0 + t].r <== gkrRho[rho0 - J[i - 1] + t - A[i - 1]];
            }
            round[rho0 + t].ch <== gkrRho[rho0 + t];
            c[c0 + t + 1] <== round[rho0 + t].out;
        }
        merged[i] = MlLayerF(a);
        split[i] = MlSplitClaims(a);
        for (var s = 0; s < w; s++) {
            for (var e = 0; e < 3; e++) {
                merged[i].p[s][e] <== proof[OFF_CLAIMS[i] + s * 3 + e];
                merged[i].q[s][e] <== proof[OFF_CLAIMS[i] + (w + s) * 3 + e];
                split[i].vals[s][e] <== proof[OFF_CLAIMS[i] + s * 3 + e];
                split[i].vals[w + s][e] <== proof[OFF_CLAIMS[i] + (w + s) * 3 + e];
            }
        }
        merged[i].lambda <== gkrLambda[i];
        for (var e = 0; e < 3; e++) {
            enable * (c[c0 + J[i]][e] - merged[i].out[e]) === 0;
        }
        for (var s = 0; s < a; s++) {
            split[i].mus[s] <== gkrMus[mus0 + s];
        }
        claimP[i + 1] <== split[i].p;
        claimQ[i + 1] <== split[i].q;
        rho0 += J[i];
        mus0 += a;
    }

    // u_term: the input point's top nu coordinates
    var uTerm[nu][3];
    for (var t = 0; t < nu; t++) {
        var idx = nPoint - nu + t;
        if (idx < A[nSteps - 1]) {
            uTerm[t] = gkrMus[nMus - A[nSteps - 1] + idx];
        } else {
            uTerm[t] = gkrRho[nRho - J[nSteps - 1] + idx - A[nSteps - 1]];
        }
    }
    signal eqT[cap][3] <== MlEqTable(nu)(uTerm);
    var pad[3] = [0, 0, 0];
    for (var t = nT; t < cap; t++) {
        for (var e = 0; e < 3; e++) {
            pad[e] += eqT[t][e];
        }
    }
    for (var t = 0; t < nT; t++) {
        termWeights[t] <== eqT[t];
    }
    signal muQ[3] <== CMul()(gkrMu, [claimQ[nSteps][0] - pad[0], claimQ[nSteps][1] - pad[1], claimQ[nSteps][2] - pad[2]]);
    target <== [claimP[nSteps][0] + muQ[0], claimP[nSteps][1] + muQ[1], claimP[nSteps][2] + muQ[2]];
}
