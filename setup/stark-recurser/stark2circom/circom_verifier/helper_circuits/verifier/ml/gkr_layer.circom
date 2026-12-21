pragma circom 2.1.0;
pragma custom_templates;

include "cmul.circom";
include "eq.circom";

// x ≠ 0 when enabled: x times a hinted inverse is 1.
template MlNonZero() {
    signal input x[3];
    signal input {binary} enable;

    var aa = x[0] * x[0];
    var ac = x[0] * x[2];
    var ba = x[1] * x[0];
    var bb = x[1] * x[1];
    var bc = x[1] * x[2];
    var cc = x[2] * x[2];
    var t = -aa * x[0] - 2 * aa * x[2] + 3 * bc * x[0] + ba * x[1] - ac * x[2] - bb * x[1] + bc * x[2] - cc * x[2];
    var tinv = 0;
    if (t != 0) {
        tinv = 1 / t;
    }
    signal inv[3];
    inv[0] <-- (-aa - 2 * ac + bc + bb - cc) * tinv;
    inv[1] <-- (ba - cc) * tinv;
    inv[2] <-- (-bb + ac + cc) * tinv;
    signal one[3] <== CMul()(x, inv);
    enable * (one[0] - 1) === 0;
    enable * one[1] === 0;
    enable * one[2] === 0;
}

// The merged children p + λ·q of one node with 2^a children, as `layer_f`.
template MlLayerF(a) {
    var w = 1 << a;
    signal input p[w][3];
    signal input q[w][3];
    signal input lambda[3];
    signal output out[3];

    signal num[3];
    signal den[3];
    if (a == 1) {
        signal x[3] <== CMul()(q[1], p[0]);
        signal y[3] <== CMul()(q[0], p[1]);
        num <== [x[0] + y[0], x[1] + y[1], x[2] + y[2]];
        den <== CMul()(q[0], q[1]);
    } else {
        signal x[4][3];
        x[0] <== CMul()(q[1], p[0]);
        x[1] <== CMul()(q[0], p[1]);
        x[2] <== CMul()(q[3], p[2]);
        x[3] <== CMul()(q[2], p[3]);
        signal q01[3] <== CMul()(q[0], q[1]);
        signal q23[3] <== CMul()(q[2], q[3]);
        signal n01q23[3] <== CMul()([x[0][0] + x[1][0], x[0][1] + x[1][1], x[0][2] + x[1][2]], q23);
        signal n23q01[3] <== CMul()([x[2][0] + x[3][0], x[2][1] + x[3][1], x[2][2] + x[3][2]], q01);
        num <== [n01q23[0] + n23q01[0], n01q23[1] + n23q01[1], n01q23[2] + n23q01[2]];
        den <== CMul()(q01, q23);
    }
    signal lden[3] <== CMul()(lambda, den);
    out <== [num[0] + lden[0], num[1] + lden[1], num[2] + lden[2]];
}

// (p(μ), q(μ)) = Σ_s eq(bits(s), μ)·(p_s, q_s) over vals = [p_0..p_{w−1}, q_0..q_{w−1}], as `split_claims`.
template MlSplitClaims(a) {
    var w = 1 << a;
    signal input vals[2 * w][3];
    signal input mus[a][3];
    signal output p[3];
    signal output q[3];

    component mp = MlMle(a);
    component mq = MlMle(a);
    for (var s = 0; s < w; s++) {
        mp.evals[s] <== vals[s];
        mq.evals[s] <== vals[w + s];
    }
    mp.point <== mus;
    mq.point <== mus;
    p <== mp.out;
    q <== mq.out;
}
