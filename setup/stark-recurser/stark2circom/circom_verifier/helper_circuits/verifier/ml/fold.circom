pragma circom 2.1.0;
pragma custom_templates;

include "cmul.circom";
include "../proof_shape.circom";
include "../query_point.circom";

// One fibre of 2^k values, member t at c·ω_{2^k}^t with c = shift·ω_dom^p, folded by the k alphas as
// `fold_leaf_query`: per level (a, b) = (f(x), f(−x)) → (a + b)/2 + r·((a − b)/x − (a + b))/2. Also the folded
// point c^(2^k) (`domain_point(domBits, k, p)`).
template MlFoldLeaf(k, domBits) {
    var fb = domBits - k;
    var half = 1 / 2;
    signal input leaf[1 << k][3];
    signal input {binary} pBits[fb];
    signal input alphas[k][3];
    signal output out[3];
    signal output point;

    // c^(2^j) for j ≤ k, and c^(-2^j) for j < k
    signal c[k + 1];
    signal cInv[nonEmpty(k)];
    c[0] <== QueryPoint(fb, domBits, domainShift(), 0, fb)(pBits);
    for (var j = 1; j <= k; j++) { c[j] <== c[j - 1] * c[j - 1]; }
    if (k > 0) {
        cInv[0] <-- 1 / c[0];
        cInv[0] * c[0] === 1;
        for (var j = 1; j < k; j++) { cInv[j] <== cInv[j - 1] * cInv[j - 1]; }
    }

    // level lvl, pair t: x^-1 = c^(-2^lvl)·ω_{2^(k−lvl)}^(-t); pairs of all levels in order
    signal dd[(1 << k) - 1][3];
    signal m[(1 << k) - 1][3];
    var cur[1 << k][3] = leaf;
    var o = 0;
    for (var lvl = 0; lvl < k; lvl++) {
        var h = 1 << (k - lvl - 1);
        for (var t = 0; t < h; t++) {
            var w = invroots(k - lvl) ** t;
            for (var e = 0; e < 3; e++) {
                dd[o + t][e] <== cInv[lvl] * (w * (cur[t][e] - cur[t + h][e]));
            }
            m[o + t] <== CMul()(alphas[lvl], [
                dd[o + t][0] - cur[t][0] - cur[t + h][0],
                dd[o + t][1] - cur[t][1] - cur[t + h][1],
                dd[o + t][2] - cur[t][2] - cur[t + h][2]
            ]);
            for (var e = 0; e < 3; e++) {
                cur[t][e] = (cur[t][e] + cur[t + h][e] + m[o + t][e]) * half;
            }
        }
        o += h;
    }
    out <== cur[0];
    point <== c[k];
}
