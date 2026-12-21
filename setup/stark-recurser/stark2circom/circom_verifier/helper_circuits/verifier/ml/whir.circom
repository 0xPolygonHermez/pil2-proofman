pragma circom 2.1.0;
pragma custom_templates;

include "cmul.circom";
include "evalpol.circom";
include "../proof_shape.circom";
include "../query_point.circom";
include "../merkle.circom";
include "eq.circom";
include "sumcheck.circom";
include "transcript.circom";
include "fold.circom";

/*
    The WHIR opening of Φ̃(u) = Σ_j δ^j·w̃_j(u) (whir_check, verifier/src/multilinear/whir.rs). Block b (from 0) runs
    K[b] sumcheck rounds, then folds its queried fibres of 2^K[b] points over a domain of n0Bits − b bits. Block 0
    opens the committed matrices' rows at x (n0Bits bits) and Φ's fibre x & mask, whose entry x >> fb must be the
    δ-combination of the rows; block b > 0 opens block b − 1's fold oracle. Each block adds γ·(y_OOD + Σ_q γ^(q+1)·y_q)
    to the claim and the matching eq/pow kernels to the weight W; finally claim == Φ̃_final(rs)·W(rs).
*/

// The batch size of t queries: eight batches, the unit of parallel witness computation.
function ml_batch(t) { return (t + 7) \ 8; }

// Batches of the first nb blocks' queries.
function ml_nBatches(nb, Q) {
    var s = 0;
    for (var b = 0; b < nb; b++) { s += (Q[b] + ml_batch(Q[b]) - 1) \ ml_batch(Q[b]); }
    return s;
}

// One query of a block: its fibre opened at the low fb query bits of a tree over 2^fb leaves, then folded.
template MlWhirFoldQuery(arity, lastLevels, k, domBits, nIn) {
    var fb = domBits - k;
    var ml = merklePathLength(arity, lastLevels, fb);
    signal input {binary} bits[nIn];
    signal input leaf[1 << k][3];
    signal input siblings[nonEmpty(ml)][siblingWords(arity)];
    signal input last[clearLevelNodes(arity, lastLevels)][4];
    signal input root[4];
    signal input alphas[k][3];
    signal input {binary} enable;
    signal output out[3];
    signal output point;

    VerifyTreeOpening(3, 1 << k, arity, lastLevels, ml, fb)(QueryKeys(arity, ml + lastLevels, fb, nIn)(bits), leaf, siblings, last, root, enable);

    signal {binary} pBits[fb];
    for (var i = 0; i < fb; i++) { pBits[i] <== bits[i]; }
    component f = MlFoldLeaf(k, domBits);
    f.leaf <== leaf;
    f.pBits <== pBits;
    f.alphas <== alphas;
    out <== f.out;
    point <== f.point;
}

// n fold queries of one block, the unit of parallel witness computation.
template parallel MlWhirFoldBatch(arity, lastLevels, k, domBits, nIn, n) {
    var ml = merklePathLength(arity, lastLevels, domBits - k);
    signal input {binary} bits[n][nIn];
    signal input leaf[n][1 << k][3];
    signal input siblings[n][nonEmpty(ml)][siblingWords(arity)];
    signal input last[clearLevelNodes(arity, lastLevels)][4];
    signal input root[4];
    signal input alphas[k][3];
    signal input {binary} enable;
    signal output out[n][3];
    signal output point[n];

    for (var q = 0; q < n; q++) {
        (out[q], point[q]) <== MlWhirFoldQuery(arity, lastLevels, k, domBits, nIn)(bits[q], leaf[q], siblings[q], last, root, alphas, enable);
    }
}

// n of block 0's queries: each matrix's row opened at the query, the unit of parallel witness computation.
template parallel MlWhirRowBatch(k, n) {
    var n0 = key_n0Bits(k);
    var arity = key_arity(k);
    var LL = key_lastLevels(k);
    var nM = key_nMatrices(k);
    var nCols = key_nCols(k);
    var MATRIX_COLS[nM] = key_MATRIX_COLS(k);
    var wpl = siblingWords(arity);
    var clear = clearLevelNodes(arity, LL);
    var nBA = log2Arity(arity);
    var mlRow = merklePathLength(arity, LL, n0);

    signal input {binary} bits[n][n0];
    signal input rows[n][nCols];
    signal input siblings[n][nM][nonEmpty(mlRow)][wpl];
    signal input last[nM][clear][4];
    signal input root[nM][4];
    signal input {binary} enable;

    signal {binary} keys[n][mlRow + LL][nBA];
    component open[n * nM];
    for (var q = 0; q < n; q++) {
        keys[q] <== QueryKeys(arity, mlRow + LL, n0, n0)(bits[q]);
        var col = 0;
        for (var m = 0; m < nM; m++) {
            var nc = MATRIX_COLS[m];
            var o = q * nM + m;
            open[o] = VerifyTreeOpening(1, nc, arity, LL, mlRow, n0);
            for (var j = 0; j < mlRow + LL; j++) {
                for (var a = 0; a < nBA; a++) { open[o].keys[j][a] <== keys[q][j][a]; }
            }
            for (var c = 0; c < nc; c++) { open[o].values[c][0] <== rows[q][col + c]; }
            for (var j = 0; j < nonEmpty(mlRow); j++) {
                for (var w = 0; w < wpl; w++) { open[o].siblings[j][w] <== siblings[q][m][j][w]; }
            }
            for (var j = 0; j < clear; j++) {
                for (var w = 0; w < 4; w++) { open[o].last[j][w] <== last[m][j][w]; }
            }
            for (var w = 0; w < 4; w++) { open[o].root[w] <== root[m][w]; }
            open[o].enable <== enable;
            col += nc;
        }
    }
}

/*
    WHIR of key k on the transcript's challenges. Reads the column values, Φ's root, the last levels, the rounds,
    fold roots, OOD answers, openings, final polynomial and tail rounds from the proof; the matrices' roots are
    stage 1's (proof), the fixed one (rootC, when the air has fixed columns) and the custom ones (publics).
*/
template MlWhirVerify(k) {
    var n = key_nBits(k);
    var n0 = key_n0Bits(k);
    var arity = key_arity(k);
    var LL = key_lastLevels(k);
    var nB = key_nBlocks(k);
    var nTail = key_nTail(k);
    var nCols = key_nCols(k);
    var nM = key_nMatrices(k);
    var nCustom = key_nCustom(k);
    var nP = key_nPublics(k);
    var K[nB] = key_WHIR_K(k);
    var Q[nB] = key_WHIR_QUERIES(k);
    var MATRIX_COLS[nM] = key_MATRIX_COLS(k);
    var CUSTOM_ROOT_PUBLICS[nonEmpty(4 * nCustom)] = key_CUSTOM_ROOT_PUBLICS(k);
    var OFF_STAGE_ROOT[key_nStages(k) + 1] = key_OFF_STAGE_ROOT(k);
    var OFF_LAST_LEVEL[nM] = key_OFF_LAST_LEVEL(k);
    var OFF_WHIR_ROUNDS[nB] = key_OFF_WHIR_ROUNDS(k);
    var OFF_WHIR_ROOT[nB] = key_OFF_WHIR_ROOT(k);
    var OFF_WHIR_LAST_LEVEL[nB] = key_OFF_WHIR_LAST_LEVEL(k);
    var OFF_WHIR_OOD_ANSWER[nB] = key_OFF_WHIR_OOD_ANSWER(k);
    var OFF_WHIR1_ROWS[nM] = key_OFF_WHIR1_ROWS(k);
    var OFF_WHIR1_ROW_PATHS[nM] = key_OFF_WHIR1_ROW_PATHS(k);
    var OFF_WHIR_LEAVES[nB] = key_OFF_WHIR_LEAVES(k);
    var OFF_WHIR_PATHS[nB] = key_OFF_WHIR_PATHS(k);
    var nAlpha = ml_nAlpha(k);
    var nOod = ml_nOod(n, nB, K);
    var nQBits = ml_nQueryBits(n0, nB, K, Q);
    var nQ = ml_sum(nB, Q);
    var foldVars = ml_sum(nB, K);
    var hasConst = nM - 1 - nCustom;
    var wpl = siblingWords(arity);
    var clear = clearLevelNodes(arity, LL);
    var nBA = log2Arity(arity);
    var Q0 = Q[0];
    var K0 = 1 << K[0];
    var fb0 = n0 - K[0];
    var mlRow = merklePathLength(arity, LL, n0);

    signal input proof[key_proofSize(k)];
    signal input publics[nP];
    signal input rootC[4];
    signal input delta[3];
    signal input u[n][3];
    signal input whirAlpha[nAlpha][3];
    signal input whirOod[nonEmpty(nOod)][3];
    signal input {binary} whirQueries[nQBits];
    signal input whirGamma[nB][3];
    signal input tail[nonEmpty(nTail)][3];
    signal input {binary} enable;

    assert(hasConst == 0 || hasConst == 1);

    // The matrices' roots and last levels, Φ's, and each fold oracle's (blocks but the last).
    signal mRoot[nM][4];
    signal mLast[nM][clear][4];
    signal phiRoot[4];
    signal phiLast[clear][4];
    signal foldRoot[nB][4];
    signal foldLast[nB][clear][4];
    for (var i = 0; i < 4; i++) {
        mRoot[0][i] <== proof[OFF_STAGE_ROOT[0] + i];
        if (hasConst == 1) { mRoot[1][i] <== rootC[i]; }
        for (var c = 0; c < nCustom; c++) { mRoot[1 + hasConst + c][i] <== publics[CUSTOM_ROOT_PUBLICS[4 * c + i]]; }
        phiRoot[i] <== proof[key_offPhiRoot(k) + i];
        for (var b = 0; b < nB; b++) {
            if (b + 1 < nB) { foldRoot[b][i] <== proof[OFF_WHIR_ROOT[b] + i]; } else { foldRoot[b][i] <== 0; }
        }
        for (var j = 0; j < clear; j++) {
            if (LL > 0) {
                for (var m = 0; m < nM; m++) { mLast[m][j][i] <== proof[OFF_LAST_LEVEL[m] + 4 * j + i]; }
                phiLast[j][i] <== proof[key_offPhiLastLevel(k) + 4 * j + i];
            } else {
                for (var m = 0; m < nM; m++) { mLast[m][j][i] <== 0; }
                phiLast[j][i] <== 0;
            }
            for (var b = 0; b < nB; b++) {
                if (LL > 0 && b + 1 < nB) {
                    foldLast[b][j][i] <== proof[OFF_WHIR_LAST_LEVEL[b] + 4 * j + i];
                } else {
                    foldLast[b][j][i] <== 0;
                }
            }
        }
    }
    if (LL > 0) {
        for (var m = 0; m < nM; m++) { VerifyMerkleRoot(LL, arity, 1 << n0)(mLast[m], mRoot[m], enable); }
        VerifyMerkleRoot(LL, arity, 1 << fb0)(phiLast, phiRoot, enable);
        for (var b = 0; b + 1 < nB; b++) {
            VerifyMerkleRoot(LL, arity, 1 << (n0 - b - 1 - K[b + 1]))(foldLast[b], foldRoot[b], enable);
        }
    }

    // rs: every block's alphas, then the tail's.
    signal rs[n][3];
    for (var i = 0; i < nAlpha; i++) { rs[i] <== whirAlpha[i]; }
    for (var i = 0; i < nTail; i++) { rs[nAlpha + i] <== tail[i]; }

    // σ = Φ̃(u) from the column values.
    signal colEvals[nCols][3];
    for (var c = 0; c < nCols; c++) {
        for (var e = 0; e < 3; e++) { colEvals[c][e] <== proof[key_offColumnEvals(k) + 3 * c + e]; }
    }
    signal sigma[3] <== EvalPol(nCols)(colEvals, delta);

    // Block 0's rows: each matrix's opening at x, their δ-combination is Φ's entry x >> fb0.
    signal {binary} bits0[Q0][n0];
    signal rows[Q0][nCols];
    signal rowSib[Q0][nM][nonEmpty(mlRow)][wpl];
    for (var q = 0; q < Q0; q++) {
        for (var i = 0; i < n0; i++) { bits0[q][i] <== whirQueries[q * n0 + i]; }
        var col = 0;
        for (var m = 0; m < nM; m++) {
            var nc = MATRIX_COLS[m];
            for (var c = 0; c < nc; c++) { rows[q][col + c] <== proof[OFF_WHIR1_ROWS[m] + q * nc + c]; }
            for (var j = 0; j < mlRow; j++) {
                for (var w = 0; w < wpl; w++) { rowSib[q][m][j][w] <== proof[OFF_WHIR1_ROW_PATHS[m] + (q * mlRow + j) * wpl + w]; }
            }
            // VERIFY-CONSTRAINTS: the unused path of an Empty tree is wired to constants.
            if (mlRow == 0) { for (var w = 0; w < wpl; w++) { rowSib[q][m][0][w] <== 0; } }
            col += nc;
        }
    }
    // The queries in batches of ml_batch(Q0), the rest in a smaller last one (a mixed array: wired element-wise).
    var rb = ml_batch(Q0);
    var nRb = (Q0 + rb - 1) \ rb;
    component rowBatch[nRb];
    for (var bi = 0; bi < nRb; bi++) {
        var q0 = bi * rb;
        var nq = Q0 - q0;
        if (nq > rb) { nq = rb; }
        rowBatch[bi] = MlWhirRowBatch(k, nq);
        for (var q = 0; q < nq; q++) {
            for (var i = 0; i < n0; i++) { rowBatch[bi].bits[q][i] <== bits0[q0 + q][i]; }
            for (var c = 0; c < nCols; c++) { rowBatch[bi].rows[q][c] <== rows[q0 + q][c]; }
            for (var m = 0; m < nM; m++) {
                for (var j = 0; j < nonEmpty(mlRow); j++) {
                    for (var w = 0; w < wpl; w++) { rowBatch[bi].siblings[q][m][j][w] <== rowSib[q0 + q][m][j][w]; }
                }
            }
        }
        for (var m = 0; m < nM; m++) {
            for (var w = 0; w < 4; w++) {
                rowBatch[bi].root[m][w] <== mRoot[m][w];
                for (var j = 0; j < clear; j++) { rowBatch[bi].last[m][j][w] <== mLast[m][j][w]; }
            }
        }
        rowBatch[bi].enable <== enable;
    }
    // δ^j once; per query Σ_j δ^j·row_j, three base products per column (as deep.circom's base columns)
    signal deltaPow[nCols][3];
    deltaPow[0] <== [1, 0, 0];
    for (var j = 1; j < nCols; j++) { deltaPow[j] <== CMul()(deltaPow[j - 1], delta); }
    signal rowMul[Q0][nonEmpty(nCols - 1)][3];
    signal combo[Q0][3];
    signal {binary} hiBits[Q0][K[0]];
    signal phiLeaf[Q0][K0][3];
    signal entry[Q0][3];
    for (var q = 0; q < Q0; q++) {
        var acc[3] = [rows[q][0], 0, 0];
        for (var j = 1; j < nCols; j++) {
            for (var e = 0; e < 3; e++) {
                rowMul[q][j - 1][e] <== deltaPow[j][e] * rows[q][j];
                acc[e] += rowMul[q][j - 1][e];
            }
        }
        combo[q] <== acc;
        for (var i = 0; i < K[0]; i++) { hiBits[q][i] <== bits0[q][fb0 + i]; }
        for (var j = 0; j < K0; j++) {
            for (var e = 0; e < 3; e++) { phiLeaf[q][j][e] <== proof[key_offWhir1PhiLeaves(k) + (q * K0 + j) * 3 + e]; }
        }
        entry[q] <== TreeSelector(K[0], 3)(phiLeaf[q], hiBits[q]);
        for (var e = 0; e < 3; e++) { enable * (entry[q][e] - combo[q][e]) === 0; }
    }

    // Per block: rounds, then the opened fibres folded; claim += γ·(y_OOD + Σ_q γ^(q+1)·y_q) by Horner in γ, and
    // the weight's kernels (eq at the OOD point, pow at each folded point) likewise.
    component rounds[nB];
    component foldBatch[ml_nBatches(nB, Q)];
    component pw[nQ];
    component eqOod[nonEmpty(nB - 1)];
    component yH[nB];
    component wH[nB];
    signal claim[nB + 1][3];
    signal yTerm[nB][3];
    signal wTerm[nB][3];
    claim[0] <== sigma;
    for (var b = 0; b < nB; b++) {
        var kb = K[b];
        var t = Q[b];
        var dom = n0 - b;
        var fb = dom - kb;
        var aOff = ml_sum(b, K);
        var folded = aOff + kb;
        var qOff = ml_sum(b, Q);
        var bOff = ml_nQueryBits(n0, b, K, Q);
        var qBits = ml_queryBits(n0, K, b);
        var ml = merklePathLength(arity, LL, fb);

        rounds[b] = MlSumcheckRounds(kb, 2);
        for (var e = 0; e < 3; e++) { rounds[b].claim[e] <== claim[b][e]; }
        for (var r = 0; r < kb; r++) {
            for (var i = 0; i < 2; i++) {
                for (var e = 0; e < 3; e++) { rounds[b].polys[r][i][e] <== proof[OFF_WHIR_ROUNDS[b] + (r * 2 + i) * 3 + e]; }
            }
            for (var e = 0; e < 3; e++) { rounds[b].rs[r][e] <== whirAlpha[aOff + r][e]; }
        }

        yH[b] = EvalPol(t + 1);
        wH[b] = EvalPol(t + 1);
        if (b + 1 < nB) {
            var oOff = ml_nOod(n, b + 1, K);
            eqOod[b] = MlEq(n - folded);
            for (var i = 0; i < n - folded; i++) {
                for (var e = 0; e < 3; e++) {
                    eqOod[b].a[i][e] <== whirOod[oOff + i][e];
                    eqOod[b].b[i][e] <== rs[folded + i][e];
                }
            }
            for (var e = 0; e < 3; e++) {
                yH[b].pol[0][e] <== proof[OFF_WHIR_OOD_ANSWER[b] + e];
                wH[b].pol[0][e] <== eqOod[b].out[e];
            }
        } else {
            for (var e = 0; e < 3; e++) {
                yH[b].pol[0][e] <== 0;
                wH[b].pol[0][e] <== 0;
            }
        }

        // The block's queries in batches of ml_batch(t), the last one smaller (a mixed array: wired element-wise).
        var fbs = ml_batch(t);
        var fbOff = ml_nBatches(b, Q);
        for (var bi = 0; bi * fbs < t; bi++) {
            var nq = t - bi * fbs;
            if (nq > fbs) { nq = fbs; }
            var fc = fbOff + bi;
            foldBatch[fc] = MlWhirFoldBatch(arity, LL, kb, dom, qBits, nq);
            for (var w = 0; w < 4; w++) {
                if (b == 0) {
                    foldBatch[fc].root[w] <== phiRoot[w];
                    for (var j = 0; j < clear; j++) { foldBatch[fc].last[j][w] <== phiLast[j][w]; }
                } else {
                    foldBatch[fc].root[w] <== foldRoot[b - 1][w];
                    for (var j = 0; j < clear; j++) { foldBatch[fc].last[j][w] <== foldLast[b - 1][j][w]; }
                }
            }
            for (var r = 0; r < kb; r++) {
                for (var e = 0; e < 3; e++) { foldBatch[fc].alphas[r][e] <== whirAlpha[aOff + r][e]; }
            }
            foldBatch[fc].enable <== enable;
        }

        for (var q = 0; q < t; q++) {
            var fi = qOff + q;
            var fc = fbOff + q \ fbs;
            var fj = q % fbs;
            for (var i = 0; i < qBits; i++) { foldBatch[fc].bits[fj][i] <== whirQueries[bOff + q * qBits + i]; }
            var lOff = OFF_WHIR_LEAVES[b];
            var pOff = OFF_WHIR_PATHS[b];
            if (b == 0) {
                lOff = key_offWhir1PhiLeaves(k);
                pOff = key_offWhir1PhiPaths(k);
            }
            for (var j = 0; j < 1 << kb; j++) {
                for (var e = 0; e < 3; e++) { foldBatch[fc].leaf[fj][j][e] <== proof[lOff + (q * (1 << kb) + j) * 3 + e]; }
            }
            for (var j = 0; j < ml; j++) {
                for (var w = 0; w < wpl; w++) { foldBatch[fc].siblings[fj][j][w] <== proof[pOff + (q * ml + j) * wpl + w]; }
            }
            if (ml == 0) { for (var w = 0; w < wpl; w++) { foldBatch[fc].siblings[fj][0][w] <== 0; } }
        }
        for (var q = 0; q < t; q++) {
            var fi = qOff + q;
            var fc = fbOff + q \ fbs;
            var fj = q % fbs;
            pw[fi] = MlPow(n - folded);
            pw[fi].z <== foldBatch[fc].point[fj];
            for (var i = 0; i < n - folded; i++) {
                for (var e = 0; e < 3; e++) { pw[fi].rs[i][e] <== rs[folded + i][e]; }
            }
            for (var e = 0; e < 3; e++) {
                yH[b].pol[1 + q][e] <== foldBatch[fc].out[fj][e];
                wH[b].pol[1 + q][e] <== pw[fi].out[e];
            }
        }
        for (var e = 0; e < 3; e++) {
            yH[b].x[e] <== whirGamma[b][e];
            wH[b].x[e] <== whirGamma[b][e];
        }
        yTerm[b] <== CMul()(whirGamma[b], yH[b].out);
        wTerm[b] <== CMul()(whirGamma[b], wH[b].out);
        for (var e = 0; e < 3; e++) { claim[b + 1][e] <== rounds[b].out[e] + yTerm[b][e]; }
    }

    // Tail rounds, then claim == Φ̃_final(rs[foldVars..])·W(rs).
    signal tailPolys[nTail][2][3];
    signal tailRs[nTail][3];
    for (var r = 0; r < nTail; r++) {
        for (var i = 0; i < 2; i++) {
            for (var e = 0; e < 3; e++) { tailPolys[r][i][e] <== proof[key_offTailRounds(k) + (r * 2 + i) * 3 + e]; }
        }
        tailRs[r] <== tail[r];
    }
    signal claimEnd[3] <== MlSumcheckRounds(nTail, 2)(claim[nB], tailPolys, tailRs);

    signal finalPoly[1 << nTail][3];
    for (var i = 0; i < 1 << nTail; i++) {
        for (var e = 0; e < 3; e++) { finalPoly[i][e] <== proof[key_offFinalPoly(k) + 3 * i + e]; }
    }
    signal phiFinal[3] <== MlMle(nTail)(finalPoly, tailRs);

    signal eqU[3] <== MlEq(n)(u, rs);
    var wSum[3] = eqU;
    for (var b = 0; b < nB; b++) {
        for (var e = 0; e < 3; e++) { wSum[e] += wTerm[b][e]; }
    }
    signal weight[3] <== wSum;
    signal rhs[3] <== CMul()(phiFinal, weight);
    for (var e = 0; e < 3; e++) { enable * (claimEnd[e] - rhs[e]) === 0; }
}
