pragma circom 2.1.0;
pragma custom_templates;

include "cmul.circom";

// Π_j f[j]; 1 when n = 0.
template MlProd(n) {
    signal input f[n][3];
    signal output out[3];

    if (n == 0) {
        out <== [1, 0, 0];
    } else {
        signal acc[n][3];
        acc[0] <== f[0];
        for (var j = 1; j < n; j++) {
            acc[j] <== CMul()(acc[j - 1], f[j]);
        }
        out <== acc[n - 1];
    }
}

// eq(a, b) = Π_j (1 − a_j − b_j + 2·a_j·b_j), as `eq_eval`.
template MlEq(n) {
    signal input a[n][3];
    signal input b[n][3];
    signal output out[3];

    signal ab[n][3];
    component prod = MlProd(n);
    for (var j = 0; j < n; j++) {
        ab[j] <== CMul()(a[j], b[j]);
        for (var e = 0; e < 3; e++) {
            prod.f[j][e] <== (e == 0 ? 1 : 0) - a[j][e] - b[j][e] + 2 * ab[j][e];
        }
    }
    out <== prod.out;
}

// eq(boolean_point(row, n), z) = Π_j (z_j if bit j of row, else 1 − z_j).
template MlEqBool(n, row) {
    signal input z[n][3];
    signal output out[3];

    component prod = MlProd(n);
    for (var j = 0; j < n; j++) {
        var bit = (row >> j) & 1;
        for (var e = 0; e < 3; e++) {
            prod.f[j][e] <== bit == 1 ? z[j][e] : (e == 0 ? 1 : 0) - z[j][e];
        }
    }
    out <== prod.out;
}

// out[p] = eq(boolean_point(p, n), z) for every p < 2^n: one CMul per entry, the other half by difference.
template MlEqTable(n) {
    var N = 1 << n;
    signal input z[n][3];
    signal output out[N][3];

    signal hi[N - 1][3];
    var t[N][3];
    t[0] = [1, 0, 0];
    for (var j = 0; j < n; j++) {
        var h = 1 << j;
        for (var p = 0; p < h; p++) {
            hi[h + p - 1] <== CMul()(t[p], z[j]);
            for (var e = 0; e < 3; e++) {
                t[p][e] = t[p][e] - hi[h + p - 1][e];
                t[p + h][e] = hi[h + p - 1][e];
            }
        }
    }
    out <== t;
}

// Π_d (1 − rs_d + rs_d·z^(2^d)), as `pow_eval`.
template MlPow(n) {
    signal input z[3];
    signal input rs[n][3];
    signal output out[3];

    signal zp[n][3];
    signal rz[n][3];
    component prod = MlProd(n);
    for (var d = 0; d < n; d++) {
        if (d == 0) {
            zp[0] <== z;
        } else {
            zp[d] <== CMul()(zp[d - 1], zp[d - 1]);
        }
        rz[d] <== CMul()(rs[d], zp[d]);
        for (var e = 0; e < 3; e++) {
            prod.f[d][e] <== (e == 0 ? 1 : 0) - rs[d][e] + rz[d][e];
        }
    }
    out <== prod.out;
}
