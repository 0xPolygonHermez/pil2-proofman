pragma circom 2.1.0;
pragma custom_templates;

include "cmul.circom";
include "fft.circom";
include "eq.circom";
include "sumcheck.circom";

// The univariate-skip round of the zerocheck (verify_air): v holds v(Z) at Z = 0..nV−1; checks
// Σ_p eq(p, rP)·v(ω^p) == claim over the 2^l-th roots ω^p, and outputs v(gamma).
template MlSkipRound(l, nV) {
    var N = 1 << l;
    signal input v[nV][3];
    signal input rP[l][3];
    signal input claim[3];
    signal input gamma[3];
    signal input {binary} enable;
    signal output out[3];

    signal coefs[nV][3] <== MlCoefs(nV)(v);
    signal eqT[N][3] <== MlEqTable(l)(rP);
    signal term[N][3];
    var lhs[3] = [0, 0, 0];
    var x = 1;
    for (var p = 0; p < N; p++) {
        // v(ω^p) = Σ_k coefs[k]·ω^(pk), linear: ω^p is a constant
        var vx[3] = [0, 0, 0];
        var xk = 1;
        for (var k = 0; k < nV; k++) {
            for (var e = 0; e < 3; e++) {
                vx[e] += xk * coefs[k][e];
            }
            xk *= x;
        }
        term[p] <== CMul()(eqT[p], vx);
        for (var e = 0; e < 3; e++) {
            lhs[e] += term[p][e];
        }
        x *= roots(l);
    }
    for (var e = 0; e < 3; e++) {
        enable * (lhs[e] - claim[e]) === 0;
    }
    out <== EvalPol(nV)(coefs, gamma);
}
