pragma circom 2.1.0;
pragma custom_templates;

include "cmul.circom";

// The inverse of a = a + bX + cX² in Fp³ mod (X³ − X − 1), 0 for a = 0:
// ( (-a² - 2ac + bc + b² + c²) + (ab - c²)X + (-b² + ca + c²)X² ) * 1/(-a³ + ab² - b³ - 2a²c - 3abc - ac² + bc² - c³)
function CInvF(in) {
    var aa = in[0] * in[0];
    var ac = in[0] * in[2];
    var ba = in[1] * in[0];
    var bb = in[1] * in[1];
    var bc = in[1] * in[2];
    var cc = in[2] * in[2];
    var t = -aa * in[0] - 2 * aa * in[2] + 3 * bc * in[0] + ba * in[1] - ac * in[2] - bb * in[1] + bc * in[2] - cc * in[2];
    var tinv = 0;
    if (t != 0) {
        tinv = 1 / t;
    }
    return [(-aa - 2 * ac + bc + bb - cc) * tinv, (ba - cc) * tinv, (-bb + ac + cc) * tinv];
}

// The inverse of in, checked with a single CMul (in must be nonzero).
template CInv() {
    signal input in[3];
    signal output out[3];

    out <-- CInvF(in);
    signal check[3] <== CMul()(in, out);
    check === [1,0,0];
}

// a / b in Fp³: the quotient is a hint, checked with a single CMul (b must be nonzero).
template CDiv() {
    signal input a[3];
    signal input b[3];
    signal output out[3];

    var inv[3] = CInvF(b);
    var A = (a[0] + a[1]) * (inv[0] + inv[1]);
    var B = (a[0] + a[2]) * (inv[0] + inv[2]);
    var C = (a[1] + a[2]) * (inv[1] + inv[2]);
    var D = a[0] * inv[0];
    var E = a[1] * inv[1];
    var F = a[2] * inv[2];
    out[0] <-- C + D - E - F;
    out[1] <-- A + C - E - E - D;
    out[2] <-- B - D + E;

    signal check[3] <== CMul()(out, b);
    check === a;
}
