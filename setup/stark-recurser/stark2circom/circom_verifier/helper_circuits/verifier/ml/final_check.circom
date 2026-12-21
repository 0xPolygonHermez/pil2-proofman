pragma circom 2.1.0;
pragma custom_templates;

include "cmul.circom";
include "evalpol.circom";
include "sumcheck.circom";
include "skip.circom";
include "gkr_layer.circom";

/*
    The fused zerocheck and the constraints of key k (verify_air): from β·target (0 without a bus), the skip round
    over r[..l] and the Gruen rounds over r[l..] under skipGamma and lambdaX, then claim == Σ_t α^t·C_t +
    β·Σ_t c_t·(Num_t + μ·Den_t) on the claimed openings, and the bus result airgroup value is the output fraction plus
    the scalar terms. The roots are the generated Ml<Pass>RootsAt(k)'s (no boundary constraint: the key has none).
*/
template MlFinalCheck(k) {
    var n = key_nBits(k);
    var l = key_skipBits(k);
    var d = key_degree(k);
    var nC = key_nClaims(k);
    var nP = key_nPublics(k);
    var nPV = key_nProofValues(k);
    var nAV = key_nAirValues(k);
    var nAGV = key_nAirgroupValues(k);
    var nCh2 = key_nStage2Challenges(k);
    var nE = key_nConstraints(k);
    var nT = key_nBusTerms(k);
    var nS = key_nScalarTerms(k);
    var nV = d * ((1 << l) - 1) + 1;

    signal input proof[key_proofSize(k)];
    signal input publics[nP];
    signal input proofvalues[nonEmpty(nPV)][3];
    signal input ch2[nonEmpty(nCh2)][3];
    signal input r[n][3];
    signal input alpha[3];
    signal input beta[3];
    signal input skipGamma[3];
    signal input lambdaX[nonEmpty(n - l)][3];
    signal input termWeights[nonEmpty(nT)][3];
    signal input target[3];
    signal input gkrMu[3];
    signal input {binary} enable;

    // The zerocheck: β·target with a bus, the skip round, then the Gruen rounds.
    signal claim0[3];
    if (nT > 0) {
        claim0 <== CMul()(beta, target);
    } else {
        claim0 <== [0, 0, 0];
    }
    signal afterSkip[3];
    if (l > 0) {
        component skip = MlSkipRound(l, nV);
        for (var p = 0; p < nV; p++) {
            for (var e = 0; e < 3; e++) {
                skip.v[p][e] <== proof[key_offZcSkip(k) + p * 3 + e];
            }
        }
        for (var j = 0; j < l; j++) {
            skip.rP[j] <== r[j];
        }
        skip.claim <== claim0;
        skip.gamma <== skipGamma;
        skip.enable <== enable;
        afterSkip <== skip.out;
    } else {
        afterSkip <== claim0;
    }
    component rounds = MlGruenRounds(n - l, d);
    rounds.claim <== afterSkip;
    for (var t = 0; t < n - l; t++) {
        for (var i = 0; i < d; i++) {
            for (var e = 0; e < 3; e++) {
                rounds.sent[t][i][e] <== proof[key_offZcRounds(k) + (t * d + i) * 3 + e];
            }
        }
        rounds.r[t] <== r[l + t];
        rounds.ch[t] <== lambdaX[t];
    }

    // The roots' inputs: the claims and the values the proof carries, each padded to one entry.
    var claims[nonEmpty(nC)][3];
    var pubs[nonEmpty(nP)];
    var av[nonEmpty(nAV)][3];
    var agv[nonEmpty(nAGV)][3];
    for (var e = 0; e < 3; e++) {
        claims[0][e] = 0;
        av[0][e] = 0;
        agv[0][e] = 0;
        for (var c = 0; c < nC; c++) {
            claims[c][e] = proof[key_offClaims(k) + c * 3 + e];
        }
        for (var a = 0; a < nAV; a++) {
            av[a][e] = proof[key_offAirValues(k) + a * 3 + e];
        }
        for (var a = 0; a < nAGV; a++) {
            agv[a][e] = proof[key_offAirgroupValues(k) + a * 3 + e];
        }
    }
    pubs[0] = 0;
    for (var i = 0; i < nP; i++) {
        pubs[i] = publics[i];
    }

    // claim == Σ_t α^t·C_t (Horner) + β·Σ_t c_t·(Num_t + μ·Den_t)
    component cr = MlConstraintsRootsAt(k);
    cr.claims <== claims;
    cr.ch2 <== ch2;
    cr.publics <== pubs;
    cr.proofvalues <== proofvalues;
    cr.airvalues <== av;
    cr.airgroupvalues <== agv;
    component constraints = EvalPol(nE);
    for (var t = 0; t < nE; t++) {
        constraints.pol[t] <== cr.roots[t];
    }
    constraints.x <== alpha;
    signal muDen[nT][3];
    signal term[nT][3];
    var busSum[3] = [0, 0, 0];
    for (var t = 0; t < nT; t++) {
        muDen[t] <== CMul()(gkrMu, cr.roots[nE + 2 * t + 1]);
        term[t] <== CMul()(termWeights[t], [
            cr.roots[nE + 2 * t][0] + muDen[t][0],
            cr.roots[nE + 2 * t][1] + muDen[t][1],
            cr.roots[nE + 2 * t][2] + muDen[t][2]
        ]);
        for (var e = 0; e < 3; e++) {
            busSum[e] += term[t][e];
        }
    }
    signal betaBus[3];
    if (nT > 0) {
        betaBus <== CMul()(beta, busSum);
    } else {
        betaBus <== [0, 0, 0];
    }
    for (var e = 0; e < 3; e++) {
        enable * (rounds.out[e] - constraints.out[e] - betaBus[e]) === 0;
    }

    // The bus result: (result·q_out − p_out)·sDen == sNum·q_out, sNum/sDen the scalar terms' sum (no zero den).
    if (nT > 0) {
        var pOut[3];
        var qOut[3];
        var result[3] = [0, 0, 0];
        for (var e = 0; e < 3; e++) {
            pOut[e] = proof[key_offGkrPOut(k) + e];
            qOut[e] = proof[key_offGkrQOut(k) + e];
            if (key_busResult(k) >= 0) {
                result[e] = proof[key_offAirgroupValues(k) + key_busResult(k) * 3 + e];
            }
        }
        signal rq[3];
        if (key_busResult(k) >= 0) {
            rq <== CMul()(result, qOut);
        } else {
            rq <== [0, 0, 0];
        }
        if (nS == 0) {
            for (var e = 0; e < 3; e++) {
                enable * (rq[e] - pOut[e]) === 0;
            }
        } else {
            component scalar = MlScalarRootsAt(k);
            scalar.claims <== claims;
            scalar.ch2 <== ch2;
            scalar.publics <== pubs;
            scalar.proofvalues <== proofvalues;
            scalar.airvalues <== av;
            scalar.airgroupvalues <== agv;
            // (sNum, sDen) folded term by term: sNum·den + num·sDen over sDen·den
            component denNonZero[nS];
            signal sNum[nS][3];
            signal sDen[nS][3];
            signal sa[nS - 1][3];
            signal sb[nS - 1][3];
            for (var s = 0; s < nS; s++) {
                denNonZero[s] = MlNonZero();
                denNonZero[s].x <== scalar.roots[2 * s + 1];
                denNonZero[s].enable <== enable;
                if (s == 0) {
                    sNum[0] <== scalar.roots[0];
                    sDen[0] <== scalar.roots[1];
                } else {
                    sa[s - 1] <== CMul()(sNum[s - 1], scalar.roots[2 * s + 1]);
                    sb[s - 1] <== CMul()(scalar.roots[2 * s], sDen[s - 1]);
                    sNum[s] <== [sa[s - 1][0] + sb[s - 1][0], sa[s - 1][1] + sb[s - 1][1], sa[s - 1][2] + sb[s - 1][2]];
                    sDen[s] <== CMul()(sDen[s - 1], scalar.roots[2 * s + 1]);
                }
            }
            signal lhs[3] <== CMul()([rq[0] - pOut[0], rq[1] - pOut[1], rq[2] - pOut[2]], sDen[nS - 1]);
            signal rhs[3] <== CMul()(sNum[nS - 1], qOut);
            for (var e = 0; e < 3; e++) {
                enable * (lhs[e] - rhs[e]) === 0;
            }
        }
    }
}
