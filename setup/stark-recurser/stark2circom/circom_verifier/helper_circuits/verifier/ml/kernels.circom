pragma circom 2.1.0;
pragma custom_templates;

include "cmul.circom";
include "fft.circom";

// CMuls of MlRotKernel(n, s) past lz: per bit after the first, 1 or 2 while acc1 = 0 (no carry yet), 3 after.
function ml_rotMuls(n, s) {
    var count = 0;
    var noCarry = 1;
    for (var j = 0; j < n; j++) {
        var sj = (s >> j) & 1;
        if (j > 0) {
            if (noCarry == 0) {
                count += 3;
            } else {
                count += 1 + sj;
            }
        }
        if (sj == 1) {
            noCarry = 0;
        }
    }
    return count;
}

/*
    The MLE of y ↦ eq((y − s) mod 2^n, lambda) at z, s in [0, 2^n), as `rot_kernel_eval`: bit by bit over the carry
    of x + s, acc[c] for carry c. With P_xy = (x ? λ_j : 1 − λ_j)·(y ? z_j : 1 − z_j), all linear in lz = λ_j·z_j
    (same = P00 + P11):
      s_j = 0: acc0' = acc0·(P00 + P11) + acc1·P01, acc1' = acc1·P10
      s_j = 1: acc0' = acc0·P01,                    acc1' = acc0·P10 + acc1·(P00 + P11)
*/
template MlRotKernel(n, s) {
    signal input lambda[n][3];
    signal input z[n][3];
    // lz[j] = λ_j·z_j, shared by every shift
    signal input lz[n][3];
    signal output out[3];

    var one[3] = [1, 0, 0];
    if (n == 0) {
        out <== one;
    } else {
        signal m[ml_rotMuls(n, s)][3];
        var acc0[3];
        var acc1[3];
        var noCarry = 1;
        var im = 0;
        for (var j = 0; j < n; j++) {
            var sj = (s >> j) & 1;
            var p10[3];
            var p01[3];
            var same[3];
            for (var e = 0; e < 3; e++) {
                p10[e] = lambda[j][e] - lz[j][e];
                p01[e] = z[j][e] - lz[j][e];
                same[e] = one[e] - lambda[j][e] - z[j][e] + 2 * lz[j][e];
            }
            if (j == 0) {
                // acc = [1, 0]
                if (sj == 0) {
                    acc0 = same;
                    acc1 = [0, 0, 0];
                } else {
                    acc0 = p01;
                    acc1 = p10;
                }
            } else if (noCarry == 1) {
                // acc1 = 0
                if (sj == 0) {
                    m[im] <== CMul()(acc0, same);
                    acc0 = m[im];
                } else {
                    m[im] <== CMul()(acc0, p01);
                    m[im + 1] <== CMul()(acc0, p10);
                    acc0 = m[im];
                    acc1 = m[im + 1];
                }
                im += 1 + sj;
            } else {
                if (sj == 0) {
                    m[im] <== CMul()(acc0, same);
                    m[im + 1] <== CMul()(acc1, p01);
                    m[im + 2] <== CMul()(acc1, p10);
                    for (var e = 0; e < 3; e++) {
                        acc0[e] = m[im][e] + m[im + 1][e];
                        acc1[e] = m[im + 2][e];
                    }
                } else {
                    m[im] <== CMul()(acc0, p01);
                    m[im + 1] <== CMul()(acc0, p10);
                    m[im + 2] <== CMul()(acc1, same);
                    for (var e = 0; e < 3; e++) {
                        acc0[e] = m[im][e];
                        acc1[e] = m[im + 1][e] + m[im + 2][e];
                    }
                }
                im += 3;
            }
            if (sj == 1) {
                noCarry = 0;
            }
        }
        out <== [acc0[0] + acc1[0], acc0[1] + acc1[1], acc0[2] + acc1[2]];
    }
}

// The Lagrange basis of D = <ω>, |D| = 2^l, at gamma, as `lagrange_d`: L_p(X) = (1/N)·Σ_k (X·ω^-p)^k, linear in the
// powers of gamma and exact everywhere (the unit vector on D).
template MlLagrangeD(l) {
    var N = 1 << l;
    signal input gamma[3];
    signal output out[N][3];

    signal pw[N][3];
    pw[0] <== [1, 0, 0];
    for (var k = 1; k < N; k++) {
        if (k == 1) {
            pw[1] <== gamma;
        } else {
            pw[k] <== CMul()(pw[k - 1], gamma);
        }
    }
    var wInv = 1 / roots(l);
    var wp = 1;
    for (var p = 0; p < N; p++) {
        var acc[3] = [0, 0, 0];
        var c = 1 / N;
        for (var k = 0; k < N; k++) {
            for (var e = 0; e < 3; e++) {
                acc[e] += c * pw[k][e];
            }
            c *= wp;
        }
        out[p] <== acc;
        wp *= wInv;
    }
}

// The skip kernel's P-block weights for shift sP: a0 = Σ_{p + sP < N} lag_p·eqZp[p + sP], a1 the wrapping rest
// (0 when sP = 0), from lag = MlLagrangeD(l)(γ) and eqZp = MlEqTable(l)(zP).
template MlSkipWeights(l, sP) {
    var N = 1 << l;
    signal input lag[N][3];
    signal input eqZp[N][3];
    signal output a0[3];
    signal output a1[3];

    signal t[N][3];
    var s0[3] = [0, 0, 0];
    var s1[3] = [0, 0, 0];
    for (var p = 0; p < N; p++) {
        t[p] <== CMul()(lag[p], eqZp[(p + sP) % N]);
        for (var e = 0; e < 3; e++) {
            if (p + sP < N) {
                s0[e] += t[p][e];
            } else {
                s1[e] += t[p][e];
            }
        }
    }
    a0 <== s0;
    a1 <== s1;
}

// The shifted skip kernel at z = zP ‖ zX, as `skip_kernel_eval`: a0·rot(sX) + a1·rot(sX + 1) (MlSkipWeights), with
// s = sX·2^l + sP. MlReduction shares its pieces across kernels; this is their composition.
template MlSkipKernel(l, nX, s) {
    var N = 1 << l;
    var sP = s % N;
    var sX = s >> l;
    signal input lag[N][3];
    signal input eqZp[N][3];
    signal input lambdaX[nX][3];
    signal input zX[nX][3];
    signal input lzX[nX][3];
    signal output out[3];

    signal rot0[3] <== MlRotKernel(nX, sX)(lambdaX, zX, lzX);
    signal rot1[3] <== MlRotKernel(nX, (sX + 1) % (1 << nX))(lambdaX, zX, lzX);
    component w = MlSkipWeights(l, sP);
    w.lag <== lag;
    w.eqZp <== eqZp;
    signal r0[3] <== CMul()(rot0, w.a0);
    signal r1[3] <== CMul()(rot1, w.a1);
    out <== [r0[0] + r1[0], r0[1] + r1[1], r0[2] + r1[2]];
}
