pragma circom 2.1.0;
pragma custom_templates;

include "cmul.circom";
include "cinv.circom";
include "evalpol.circom";

// Coefficients of the polynomial through (j, evals[j]), j < n: linear in the evals.
template MlCoefs(n) {
    signal input evals[n][3];
    signal output coefs[n][3];

    // M[k][i]: the coefficient of X^k in L_i(X) = Π_{j≠i} (X − j)/(i − j).
    var M[n][n];
    for (var i = 0; i < n; i++) {
        var p[n];
        for (var k = 0; k < n; k++) {
            p[k] = 0;
        }
        p[0] = 1;
        var deg = 0;
        var den = 1;
        for (var j = 0; j < n; j++) {
            if (j != i) {
                for (var k = deg + 1; k > 0; k--) {
                    p[k] = p[k - 1] - j * p[k];
                }
                p[0] = -j * p[0];
                deg++;
                den *= i - j;
            }
        }
        for (var k = 0; k < n; k++) {
            M[k][i] = p[k] / den;
        }
    }
    for (var k = 0; k < n; k++) {
        for (var e = 0; e < 3; e++) {
            var acc = 0;
            for (var i = 0; i < n; i++) {
                acc += M[k][i] * evals[i][e];
            }
            coefs[k][e] <== acc;
        }
    }
}

// The polynomial through (j, evals[j]), j < n, at x, as `interpolate_at`.
template MlInterpolate(n) {
    signal input evals[n][3];
    signal input x[3];
    signal output out[3];

    out <== EvalPol(n)(MlCoefs(n)(evals), x);
}

// g(x) of the round polynomial g of degree d through [g0, sent[0..d]] at 0..d.
template MlRoundAt(d) {
    signal input g0[3];
    signal input sent[d][3];
    signal input x[3];
    signal output out[3];

    component g = MlInterpolate(d + 1);
    g.evals[0] <== g0;
    for (var i = 0; i < d; i++) {
        g.evals[i + 1] <== sent[i];
    }
    g.x <== x;
    out <== g.out;
}

// One sumcheck round, as `verifier_sumcheck_round`: g(0) = claim − g(1); returns g(r).
template MlSumcheckRound(d) {
    signal input claim[3];
    signal input evals[d][3];
    signal input r[3];
    signal output out[3];

    signal g0[3];
    for (var e = 0; e < 3; e++) {
        g0[e] <== claim[e] - evals[0][e];
    }
    out <== MlRoundAt(d)(g0, evals, r);
}

// n chained sumcheck rounds of degree d.
template MlSumcheckRounds(n, d) {
    signal input claim[3];
    signal input polys[n][d][3];
    signal input rs[n][3];
    signal output out[3];

    signal c[n + 1][3];
    c[0] <== claim;
    for (var t = 0; t < n; t++) {
        c[t + 1] <== MlSumcheckRound(d)(c[t], polys[t], rs[t]);
    }
    out <== c[n];
}

// One Gruen round, as `gruen_round`: g(0) = (claim − r·g(1))/(1 − r); returns g(ch).
template MlGruenRound(d) {
    signal input claim[3];
    signal input sent[d][3];
    signal input r[3];
    signal input ch[3];
    signal output out[3];

    var one[3] = [1, 0, 0];
    signal rs0[3] <== CMul()(r, sent[0]);
    component g0 = CDiv();
    for (var e = 0; e < 3; e++) {
        g0.a[e] <== claim[e] - rs0[e];
        g0.b[e] <== one[e] - r[e];
    }
    out <== MlRoundAt(d)(g0.out, sent, ch);
}

// n chained Gruen rounds of degree d, round t over r[t] drawing ch[t].
template MlGruenRounds(n, d) {
    signal input claim[3];
    signal input sent[n][d][3];
    signal input r[n][3];
    signal input ch[n][3];
    signal output out[3];

    signal c[n + 1][3];
    c[0] <== claim;
    for (var t = 0; t < n; t++) {
        c[t + 1] <== MlGruenRound(d)(c[t], sent[t], r[t], ch[t]);
    }
    out <== c[n];
}
