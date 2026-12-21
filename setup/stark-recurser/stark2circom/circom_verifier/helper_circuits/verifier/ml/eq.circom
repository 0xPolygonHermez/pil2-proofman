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

    var one[3] = [1, 0, 0];
    signal ab[n][3];
    component prod = MlProd(n);
    for (var j = 0; j < n; j++) {
        ab[j] <== CMul()(a[j], b[j]);
        for (var e = 0; e < 3; e++) {
            prod.f[j][e] <== one[e] - a[j][e] - b[j][e] + 2 * ab[j][e];
        }
    }
    out <== prod.out;
}

// eq(boolean_point(row, n), z) = Π_j (z_j if bit j of row, else 1 − z_j).
template MlEqBool(n, row) {
    signal input z[n][3];
    signal output out[3];

    var one[3] = [1, 0, 0];
    component prod = MlProd(n);
    for (var j = 0; j < n; j++) {
        for (var e = 0; e < 3; e++) {
            if ((row >> j) & 1) {
                prod.f[j][e] <== z[j][e];
            } else {
                prod.f[j][e] <== one[e] - z[j][e];
            }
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
            // t[0] is 1 on the first level
            if (j == 0) {
                hi[0] <== z[0];
            } else {
                hi[h + p - 1] <== CMul()(t[p], z[j]);
            }
            for (var e = 0; e < 3; e++) {
                t[p][e] = t[p][e] - hi[h + p - 1][e];
                t[p + h][e] = hi[h + p - 1][e];
            }
        }
    }
    out <== t;
}

// The multilinear through evals[s], s < 2^n, at point (bit j of s ↔ point[j]), as `mle_eval`: folds the low bit
// first, 2^n − 1 CMuls.
template MlMle(n) {
    var N = 1 << n;
    signal input evals[N][3];
    signal input point[n][3];
    signal output out[3];

    // level j holds N >> j values; diff[o + i] = point[j]·(odd − even) of pair i, o = Σ_{<j} N >> (j + 1)
    signal diff[N - 1][3];
    var t[N][3] = evals;
    var o = 0;
    for (var j = 0; j < n; j++) {
        var h = N >> (j + 1);
        for (var i = 0; i < h; i++) {
            var d[3];
            for (var e = 0; e < 3; e++) {
                d[e] = t[2 * i + 1][e] - t[2 * i][e];
            }
            diff[o + i] <== CMul()(point[j], d);
            for (var e = 0; e < 3; e++) {
                t[i][e] = t[2 * i][e] + diff[o + i][e];
            }
        }
        o += h;
    }
    out <== t[0];
}

// Π_d (1 − rs_d + rs_d·z^(2^d)), as `pow_eval`, for z in the base field (WHIR's domain points).
template MlPow(n) {
    signal input z;
    signal input rs[n][3];
    signal output out[3];

    var one[3] = [1, 0, 0];
    signal zp[n];
    signal rz[n][3];
    component prod = MlProd(n);
    for (var d = 0; d < n; d++) {
        if (d == 0) {
            zp[0] <== z;
        } else {
            zp[d] <== zp[d - 1] * zp[d - 1];
        }
        for (var e = 0; e < 3; e++) {
            rz[d][e] <== rs[d][e] * zp[d];
            prod.f[d][e] <== one[e] - rs[d][e] + rz[d][e];
        }
    }
    out <== prod.out;
}
