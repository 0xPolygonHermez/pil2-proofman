pragma circom 2.1.0;
pragma custom_templates;

include "../transcript.circom";

/*
    The multilinear transcript of key k's flat proof, seeded by the global challenge: `ml_transcript`
    (verifier/src/multilinear/replay.rs) with `MlSeed::Global`. Outputs are `MlChallenges`' fields; the ragged ones
    are flat in draw order: gkrRho by step then round, gkrMus by step, whirAlpha by block then round, whirOod by
    block (nBits - folded points each), whirQueries by block (WHIR_QUERIES[b] indices of ml_queryBits bits).
*/

function ml_sum(n, A) {
    var s = 0;
    for (var i = 0; i < n; i++) { s += A[i]; }
    return s;
}

function ml_nRho(k) { return ml_sum(key_nGkrSteps(k), key_GKR_ROUNDS(k)); }
function ml_nMus(k) { return ml_sum(key_nGkrSteps(k), key_GKR_ARITY(k)); }
function ml_nAlpha(k) { return ml_sum(key_nBlocks(k), key_WHIR_K(k)); }

// Bits of block b's query indices (WHIR_K = K): block 1 queries the n0 rows, block b > 1 the previous fold's fibers.
function ml_queryBits(n0Bits, K, b) {
    if (b == 0) {
        return n0Bits;
    }
    return n0Bits - b - K[b];
}

// Every block but the last samples nBits - folded OOD coordinates.
function ml_nOod(nBits, nBlocks, K) {
    var folded = 0;
    var s = 0;
    for (var b = 0; b + 1 < nBlocks; b++) {
        folded += K[b];
        s += nBits - folded;
    }
    return s;
}

// The query index bits of every block (WHIR_QUERIES = Q).
function ml_nQueryBits(n0Bits, nBlocks, K, Q) {
    var s = 0;
    for (var b = 0; b < nBlocks; b++) { s += Q[b] * ml_queryBits(n0Bits, K, b); }
    return s;
}

template MlVerifierTranscript(k) {
    var n = key_nBits(k);
    var nP = key_nPublics(k);
    var nAV = key_nAirValues(k);
    var nAGV = key_nAirgroupValues(k);
    var nCh2 = key_nStage2Challenges(k);
    var l = key_skipBits(k);
    var d = key_degree(k);
    var nCustom = key_nCustom(k);
    var hasBus = 0;
    if (key_nBusTerms(k) > 0) {
        hasBus = 1;
    }
    var nSteps = key_nGkrSteps(k);
    var nB = key_nBlocks(k);
    var nTail = key_nTail(k);
    var nRho = ml_nRho(k);
    var nMus = ml_nMus(k);
    var nAlpha = ml_nAlpha(k);
    var AIR_VALUE_STAGE[nonEmpty(nAV)] = key_AIR_VALUE_STAGE(k);
    var AIRGROUP_VALUE_STAGE[nonEmpty(nAGV)] = key_AIRGROUP_VALUE_STAGE(k);
    var CUSTOM_ROOT_PUBLICS[nonEmpty(4 * nCustom)] = key_CUSTOM_ROOT_PUBLICS(k);
    var GKR_ROUNDS[nonEmpty(nSteps)] = key_GKR_ROUNDS(k);
    var GKR_ARITY[nonEmpty(nSteps)] = key_GKR_ARITY(k);
    var OFF_GKR_ROUNDS[nonEmpty(nSteps)] = key_OFF_GKR_ROUNDS(k);
    var OFF_GKR_CLAIMS[nonEmpty(nSteps)] = key_OFF_GKR_CLAIMS(k);
    var WHIR_K[nB] = key_WHIR_K(k);
    var WHIR_QUERIES[nB] = key_WHIR_QUERIES(k);
    var FOLD_BITS[nAlpha] = key_FOLD_BITS(k);
    var OOD_BITS[nonEmpty(nB - 1)] = key_OOD_BITS(k);
    var QUERY_BITS[nB] = key_QUERY_BITS(k);
    var nOod = ml_nOod(n, nB, WHIR_K);
    var nQBits = ml_nQueryBits(key_n0Bits(k), nB, WHIR_K, WHIR_QUERIES);
    var OFF_WHIR_ROUNDS[nB] = key_OFF_WHIR_ROUNDS(k);
    var OFF_WHIR_FOLDING_NONCES[nB] = key_OFF_WHIR_FOLDING_NONCES(k);
    var OFF_WHIR_ROOT[nB] = key_OFF_WHIR_ROOT(k);
    var OFF_WHIR_OOD_NONCE[nB] = key_OFF_WHIR_OOD_NONCE(k);
    var OFF_WHIR_OOD_ANSWER[nB] = key_OFF_WHIR_OOD_ANSWER(k);
    var OFF_WHIR_QUERY_NONCE[nB] = key_OFF_WHIR_QUERY_NONCE(k);
    var offAV = key_offAirValues(k);
    var offAGV = key_offAirgroupValues(k);
    var CW = tr_challengeW();
    var D = tr_digestW();

    // only stage 1 is committed (native `verify_air`): no later stage root to absorb
    assert(key_nStages(k) == 1);

    signal input proof[key_proofSize(k)];
    signal input publics[nP];
    signal input globalChallenge[3];
    signal input {binary} enable;

    signal output ch2[nonEmpty(nCh2)][3];
    signal output gkrLambda[nonEmpty(nSteps)][3];
    signal output gkrRho[nonEmpty(nRho)][3];
    signal output gkrMus[nonEmpty(nMus)][3];
    signal output gkrMu[3];
    signal output r[n][3];
    signal output alpha[3];
    signal output beta[3];
    signal output skipGamma[3];
    signal output lambdaX[nonEmpty(n - l)][3];
    signal output gamma[3];
    signal output u[n][3];
    signal output delta[3];
    signal output whirAlpha[nAlpha][3];
    signal output whirOod[nonEmpty(nOod)][3];
    signal output {binary} whirQueries[nQBits];
    signal output whirGamma[nB][3];
    signal output tail[nonEmpty(nTail)][3];

    // A stage-1 value is one field element (native `stage1_padded`, as StarkVerifierTranscript); airgroup ones are absorbed whole.
    for (var a = 0; a < nAV; a++) {
        if (AIR_VALUE_STAGE[a] == 1) {
            proof[offAV + 3 * a + 1] === 0;
            proof[offAV + 3 * a + 2] === 0;
        }
    }
    for (var a = 0; a < nAGV; a++) {
        if (AIRGROUP_VALUE_STAGE[a] == 1) {
            proof[offAGV + 3 * a + 1] === 0;
            proof[offAGV + 3 * a + 2] === 0;
        }
    }

    // The schedule: absorbed words in `src`, engine ops in `ops`, the draw index of each output.
    var MAXSQ = nCh2 + nSteps + nRho + nMus + 3 * n + 8 + 2 * nAlpha + nOod + 3 * nB + nTail;
    // The words the walk below absorbs (it asserts it): sizes `src` exactly.
    var MAXIN = 4 + 4 * nCustom + 3 * nAGV + 3 * d * (n - l) + 3 * key_nClaims(k) + 6 * n + 3 * key_nCols(k) + D + 6 * nTail;
    for (var a = 0; a < nAV; a++) {
        if (AIR_VALUE_STAGE[a] > 1) { MAXIN += 3; }
    }
    if (hasBus == 1) {
        MAXIN += 6;
        for (var s = 0; s < nSteps; s++) { MAXIN += (GKR_ROUNDS[s] + 2) * 3 * (1 << GKR_ARITY[s]); }
    }
    if (l > 0) { MAXIN += 3 * (d * ((1 << l) - 1) + 1); }
    if (key_batchingBits(k) > 0) { MAXIN += 1; }
    for (var b = 0; b < nB; b++) {
        MAXIN += 6 * WHIR_K[b] + 1;
        for (var a = ml_sum(b, WHIR_K); a < ml_sum(b + 1, WHIR_K); a++) {
            if (FOLD_BITS[a] > 0) { MAXIN += 1; }
        }
        if (b + 1 < nB) {
            MAXIN += D + 3;
            if (OOD_BITS[b] > 0) { MAXIN += 1; }
        } else {
            MAXIN += 3 * (1 << nTail);
        }
    }
    var MAXOPS = 3 * MAXSQ + nCustom + nAV + nAGV + 8;
    var src[MAXIN];
    var ops[2 * MAXOPS];
    var nIn = 0;
    var nOps = 0;
    var nSq = 0;
    var iLambda[nonEmpty(nSteps)];
    var iRho[nonEmpty(nRho)];
    var iMus[nonEmpty(nMus)];
    var iMu = 0;
    var iR[n];
    var iAlpha = 0;
    var iBeta = 0;
    var iSkip = 0;
    var iLambdaX[nonEmpty(n - l)];
    var iGamma = 0;
    var iU[n];
    var iDelta = 0;
    var iWhirAlpha[nAlpha];
    var iOod[nonEmpty(nOod)];
    var iWhirGamma[nB];
    var iTail[nonEmpty(nTail)];
    // grinds outside the queries: (draw index, bits, nonce offset); a 0-bit one draws nothing
    var nPow = 0;
    var POW[3 * (nAlpha + nB)];
    // query sites: (draw index, nonce offset)
    var QS[2 * nB];

    // seed, then the custom roots (publics) and the values no seed binds
    for (var i = 0; i < 3; i++) { src[nIn] = globalChallenge[i]; nIn++; }
    src[nIn] = key_circuitType(k); nIn++;
    var SEED[2 * seed_nOps()] = seed_ops(nCh2);
    for (var i = 0; i < 2 * seed_nOps(); i++) { ops[2 * nOps + i] = SEED[i]; }
    nOps += seed_nOps();
    nSq += nCh2;
    for (var c = 0; c < nCustom; c++) {
        for (var i = 0; i < 4; i++) { src[nIn] = publics[CUSTOM_ROOT_PUBLICS[4 * c + i]]; nIn++; }
        ops[2 * nOps] = 0; ops[2 * nOps + 1] = 4; nOps++;
    }
    for (var a = 0; a < nAV; a++) {
        if (AIR_VALUE_STAGE[a] > 1) {
            for (var e = 0; e < 3; e++) { src[nIn] = proof[offAV + 3 * a + e]; nIn++; }
            ops[2 * nOps] = 0; ops[2 * nOps + 1] = 3; nOps++;
        }
    }
    for (var i = 0; i < 3 * nAGV; i++) { src[nIn] = proof[offAGV + i]; nIn++; }
    ops[2 * nOps] = 0; ops[2 * nOps + 1] = 3 * nAGV; nOps++;

    // the bus's GKR walk, whose input point's row coordinates are the zerocheck's; else n challenges
    if (hasBus == 1) {
        for (var i = 0; i < 3; i++) { src[nIn] = proof[key_offGkrPOut(k) + i]; nIn++; }
        for (var i = 0; i < 3; i++) { src[nIn] = proof[key_offGkrQOut(k) + i]; nIn++; }
        ops[2 * nOps] = 0; ops[2 * nOps + 1] = 6; nOps++;
        var rho = 0;
        var mus = 0;
        for (var s = 0; s < nSteps; s++) {
            iLambda[s] = nSq;
            ops[2 * nOps] = 1; ops[2 * nOps + 1] = CW; nOps++; nSq++;
            var w = 3 * (1 << GKR_ARITY[s]);
            for (var j = 0; j < GKR_ROUNDS[s]; j++) {
                for (var i = 0; i < w; i++) { src[nIn] = proof[OFF_GKR_ROUNDS[s] + w * j + i]; nIn++; }
                ops[2 * nOps] = 0; ops[2 * nOps + 1] = w; nOps++;
                iRho[rho] = nSq; rho++;
                ops[2 * nOps] = 1; ops[2 * nOps + 1] = CW; nOps++; nSq++;
            }
            for (var i = 0; i < 2 * w; i++) { src[nIn] = proof[OFF_GKR_CLAIMS[s] + i]; nIn++; }
            ops[2 * nOps] = 0; ops[2 * nOps + 1] = 2 * w; nOps++;
            for (var j = 0; j < GKR_ARITY[s]; j++) { iMus[mus + j] = nSq + j; }
            mus += GKR_ARITY[s];
            ops[2 * nOps] = 1; ops[2 * nOps + 1] = CW * GKR_ARITY[s]; nOps++; nSq += GKR_ARITY[s];
        }
        iMu = nSq;
        ops[2 * nOps] = 1; ops[2 * nOps + 1] = CW; nOps++; nSq++;
        // the last step's point: its mus, then its rounds' challenges
        var aLast = GKR_ARITY[nSteps - 1];
        for (var j = 0; j < n; j++) {
            if (j < aLast) {
                iR[j] = iMus[nMus - aLast + j];
            } else {
                iR[j] = iRho[nRho - GKR_ROUNDS[nSteps - 1] + j - aLast];
            }
        }
    } else {
        for (var j = 0; j < n; j++) { iR[j] = nSq + j; }
        ops[2 * nOps] = 1; ops[2 * nOps + 1] = CW * n; nOps++; nSq += n;
    }
    iAlpha = nSq;
    iBeta = nSq + 1;
    ops[2 * nOps] = 1; ops[2 * nOps + 1] = CW * (1 + hasBus); nOps++; nSq += 1 + hasBus;

    // zerocheck: the skip round, then the Gruen rounds
    if (l > 0) {
        var w = 3 * (d * ((1 << l) - 1) + 1);
        for (var i = 0; i < w; i++) { src[nIn] = proof[key_offZcSkip(k) + i]; nIn++; }
        ops[2 * nOps] = 0; ops[2 * nOps + 1] = w; nOps++;
        iSkip = nSq;
        ops[2 * nOps] = 1; ops[2 * nOps + 1] = CW; nOps++; nSq++;
    }
    for (var j = 0; j < n - l; j++) {
        for (var i = 0; i < 3 * d; i++) { src[nIn] = proof[key_offZcRounds(k) + 3 * d * j + i]; nIn++; }
        ops[2 * nOps] = 0; ops[2 * nOps + 1] = 3 * d; nOps++;
        iLambdaX[j] = nSq;
        ops[2 * nOps] = 1; ops[2 * nOps + 1] = CW; nOps++; nSq++;
    }

    // claims, gamma, the reduction rounds, the column evaluations
    for (var i = 0; i < 3 * key_nClaims(k); i++) { src[nIn] = proof[key_offClaims(k) + i]; nIn++; }
    ops[2 * nOps] = 0; ops[2 * nOps + 1] = 3 * key_nClaims(k); nOps++;
    iGamma = nSq;
    ops[2 * nOps] = 1; ops[2 * nOps + 1] = CW; nOps++; nSq++;
    for (var j = 0; j < n; j++) {
        for (var i = 0; i < 6; i++) { src[nIn] = proof[key_offReductionRounds(k) + 6 * j + i]; nIn++; }
        ops[2 * nOps] = 0; ops[2 * nOps + 1] = 6; nOps++;
        iU[j] = nSq;
        ops[2 * nOps] = 1; ops[2 * nOps + 1] = CW; nOps++; nSq++;
    }
    for (var i = 0; i < 3 * key_nCols(k); i++) { src[nIn] = proof[key_offColumnEvals(k) + i]; nIn++; }
    ops[2 * nOps] = 0; ops[2 * nOps + 1] = 3 * key_nCols(k); nOps++;

    // batching grind, delta, Φ's root
    if (key_batchingBits(k) > 0) {
        POW[3 * nPow] = nSq; POW[3 * nPow + 1] = key_batchingBits(k); POW[3 * nPow + 2] = key_offBatchingNonce(k); nPow++;
        ops[2 * nOps] = 1; ops[2 * nOps + 1] = CW; nOps++; nSq++;
        src[nIn] = proof[key_offBatchingNonce(k)]; nIn++;
        ops[2 * nOps] = 0; ops[2 * nOps + 1] = 1; nOps++;
    } else {
        enable * proof[key_offBatchingNonce(k)] === 0;
    }
    iDelta = nSq;
    ops[2 * nOps] = 1; ops[2 * nOps + 1] = CW; nOps++; nSq++;
    for (var i = 0; i < D; i++) { src[nIn] = proof[key_offPhiRoot(k) + i]; nIn++; }
    ops[2 * nOps] = 0; ops[2 * nOps + 1] = D; nOps++;

    // WHIR, per block: rounds (absorb, grind, alpha); fold root, OOD grind, point, answer (or the final
    // polynomial); query grind and indices; gamma
    var fold = 0;
    var ood = 0;
    for (var b = 0; b < nB; b++) {
        for (var j = 0; j < WHIR_K[b]; j++) {
            for (var i = 0; i < 6; i++) { src[nIn] = proof[OFF_WHIR_ROUNDS[b] + 6 * j + i]; nIn++; }
            ops[2 * nOps] = 0; ops[2 * nOps + 1] = 6; nOps++;
            var nonceOff = OFF_WHIR_FOLDING_NONCES[b] + j;
            if (FOLD_BITS[fold] > 0) {
                POW[3 * nPow] = nSq; POW[3 * nPow + 1] = FOLD_BITS[fold]; POW[3 * nPow + 2] = nonceOff; nPow++;
                ops[2 * nOps] = 1; ops[2 * nOps + 1] = CW; nOps++; nSq++;
                src[nIn] = proof[nonceOff]; nIn++;
                ops[2 * nOps] = 0; ops[2 * nOps + 1] = 1; nOps++;
            } else {
                enable * proof[nonceOff] === 0;
            }
            iWhirAlpha[fold] = nSq; fold++;
            ops[2 * nOps] = 1; ops[2 * nOps + 1] = CW; nOps++; nSq++;
        }
        if (b + 1 < nB) {
            for (var i = 0; i < D; i++) { src[nIn] = proof[OFF_WHIR_ROOT[b] + i]; nIn++; }
            ops[2 * nOps] = 0; ops[2 * nOps + 1] = D; nOps++;
            if (OOD_BITS[b] > 0) {
                POW[3 * nPow] = nSq; POW[3 * nPow + 1] = OOD_BITS[b]; POW[3 * nPow + 2] = OFF_WHIR_OOD_NONCE[b]; nPow++;
                ops[2 * nOps] = 1; ops[2 * nOps + 1] = CW; nOps++; nSq++;
                src[nIn] = proof[OFF_WHIR_OOD_NONCE[b]]; nIn++;
                ops[2 * nOps] = 0; ops[2 * nOps + 1] = 1; nOps++;
            } else {
                enable * proof[OFF_WHIR_OOD_NONCE[b]] === 0;
            }
            for (var j = 0; j < n - fold; j++) { iOod[ood + j] = nSq + j; }
            ood += n - fold;
            ops[2 * nOps] = 1; ops[2 * nOps + 1] = CW * (n - fold); nOps++; nSq += n - fold;
            for (var i = 0; i < 3; i++) { src[nIn] = proof[OFF_WHIR_OOD_ANSWER[b] + i]; nIn++; }
            ops[2 * nOps] = 0; ops[2 * nOps + 1] = 3; nOps++;
        } else {
            for (var i = 0; i < 3 * (1 << nTail); i++) { src[nIn] = proof[key_offFinalPoly(k) + i]; nIn++; }
            ops[2 * nOps] = 0; ops[2 * nOps + 1] = 3 * (1 << nTail); nOps++;
        }
        QS[2 * b] = nSq; QS[2 * b + 1] = OFF_WHIR_QUERY_NONCE[b];
        ops[2 * nOps] = 1; ops[2 * nOps + 1] = CW; nOps++; nSq++;
        src[nIn] = proof[OFF_WHIR_QUERY_NONCE[b]]; nIn++;
        ops[2 * nOps] = 0; ops[2 * nOps + 1] = 1; nOps++;
        iWhirGamma[b] = nSq;
        ops[2 * nOps] = 1; ops[2 * nOps + 1] = CW; nOps++; nSq++;
    }
    for (var j = 0; j < nTail; j++) {
        for (var i = 0; i < 6; i++) { src[nIn] = proof[key_offTailRounds(k) + 6 * j + i]; nIn++; }
        ops[2 * nOps] = 0; ops[2 * nOps + 1] = 6; nOps++;
        iTail[j] = nSq;
        ops[2 * nOps] = 1; ops[2 * nOps + 1] = CW; nOps++; nSq++;
    }
    assert(nSq <= MAXSQ && nOps <= MAXOPS && nIn == MAXIN);

    component sched = TranscriptSchedule(nIn, nSq, nOps, ops);
    for (var i = 0; i < nIn; i++) { sched.in[i] <== src[i]; }

    component pow[nonEmpty(nPow)];
    for (var p = 0; p < nPow; p++) {
        pow[p] = VerifyPoW(POW[3 * p + 1]);
        pow[p].challengeFRIQueries <== sched.challenges[POW[3 * p]];
        pow[p].nonce <== proof[POW[3 * p + 2]];
        pow[p].enable <== enable;
    }
    component qb[nB];
    var q = 0;
    for (var b = 0; b < nB; b++) {
        var bits = ml_queryBits(key_n0Bits(k), WHIR_K, b);
        qb[b] = QueryBits(WHIR_QUERIES[b], bits, QUERY_BITS[b]);
        qb[b].challenge <== sched.challenges[QS[2 * b]];
        qb[b].nonce <== proof[QS[2 * b + 1]];
        qb[b].enable <== enable;
        for (var t = 0; t < WHIR_QUERIES[b]; t++) {
            for (var j = 0; j < bits; j++) { whirQueries[q] <== qb[b].queries[t][j]; q++; }
        }
    }

    // padding entries (nonEmpty) and absent challenges are zero; an unset index is 0, a valid draw
    for (var e = 0; e < 3; e++) {
        for (var i = 0; i < nCh2; i++) { ch2[i][e] <== sched.challenges[i][e]; }
        for (var i = nCh2; i < nonEmpty(nCh2); i++) { ch2[i][e] <== 0; }
        for (var i = 0; i < nSteps; i++) { gkrLambda[i][e] <== sched.challenges[iLambda[i]][e]; }
        for (var i = nSteps; i < nonEmpty(nSteps); i++) { gkrLambda[i][e] <== 0; }
        for (var i = 0; i < nRho; i++) { gkrRho[i][e] <== sched.challenges[iRho[i]][e]; }
        for (var i = nRho; i < nonEmpty(nRho); i++) { gkrRho[i][e] <== 0; }
        for (var i = 0; i < nMus; i++) { gkrMus[i][e] <== sched.challenges[iMus[i]][e]; }
        for (var i = nMus; i < nonEmpty(nMus); i++) { gkrMus[i][e] <== 0; }
        if (hasBus == 1) {
            gkrMu[e] <== sched.challenges[iMu][e];
            beta[e] <== sched.challenges[iBeta][e];
        } else {
            gkrMu[e] <== 0;
            beta[e] <== 0;
        }
        for (var j = 0; j < n; j++) { r[j][e] <== sched.challenges[iR[j]][e]; }
        alpha[e] <== sched.challenges[iAlpha][e];
        if (l > 0) { skipGamma[e] <== sched.challenges[iSkip][e]; } else { skipGamma[e] <== 0; }
        for (var i = 0; i < n - l; i++) { lambdaX[i][e] <== sched.challenges[iLambdaX[i]][e]; }
        for (var i = n - l; i < nonEmpty(n - l); i++) { lambdaX[i][e] <== 0; }
        gamma[e] <== sched.challenges[iGamma][e];
        for (var j = 0; j < n; j++) { u[j][e] <== sched.challenges[iU[j]][e]; }
        delta[e] <== sched.challenges[iDelta][e];
        for (var i = 0; i < nAlpha; i++) { whirAlpha[i][e] <== sched.challenges[iWhirAlpha[i]][e]; }
        for (var i = 0; i < nOod; i++) { whirOod[i][e] <== sched.challenges[iOod[i]][e]; }
        for (var i = nOod; i < nonEmpty(nOod); i++) { whirOod[i][e] <== 0; }
        for (var b = 0; b < nB; b++) { whirGamma[b][e] <== sched.challenges[iWhirGamma[b]][e]; }
        for (var i = 0; i < nTail; i++) { tail[i][e] <== sched.challenges[iTail[i]][e]; }
        for (var i = nTail; i < nonEmpty(nTail); i++) { tail[i][e] <== 0; }
    }
}
