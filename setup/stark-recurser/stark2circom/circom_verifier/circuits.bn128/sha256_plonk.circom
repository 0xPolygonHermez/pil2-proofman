pragma circom 2.1.0;

include "bitify.circom";

/*
    SHA-256 laid out for PLONK, with circomlib's Sha256(nBits) interface: `in` the message bits,
    each byte most significant bit first; `out` the digest, each word most significant bit first.

    A word is held both as its bits, least significant first, for the bitwise functions, and as its
    value, for the sums. A XOR is one multiplication in the +-1 encoding,
    (2x - 1)(2y - 1) = 1 - 2(x ^ y), and so one PLONK gate. A sum is decomposed into bits once: a round
    decomposes only the new `a` and `e`, and never T1 or T2; `d`, `h` and `w` enter the sums as the
    values their decompositions already produced.
*/

function sha256PlonkK(i) {
    var k[64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
    ];
    return k[i];
}

function sha256PlonkH(i) {
    var h[8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    return h[i];
}

/* `in` < 2^n, n >= 32: its low 32 bits, least significant first, and their value. */
template Sha256Unpack(n) {
    signal input in;
    signal output bits[32];
    signal output value;

    signal all[n] <== Num2Bits(n)(in);
    var high = 0;
    for (var i = 0; i < n; i++) {
        if (i < 32) {
            bits[i] <== all[i];
        } else {
            high += all[i] * (1 << i);
        }
    }
    value <== in - high;
}

/* w_t = sigma1(w_{t-2}) + w_{t-7} + sigma0(w_{t-15}) + w_{t-16} mod 2^32. */
template Sha256Schedule() {
    signal input w2[32];
    signal input w15[32];
    signal input w7v;
    signal input w16v;
    signal output bits[32];
    signal output value;

    // sigma0 = ROTR7 ^ ROTR18 ^ SHR3, sigma1 = ROTR17 ^ ROTR19 ^ SHR10
    signal s0x[32];
    signal s0[32];
    signal s1x[32];
    signal s1[32];
    var sum = w7v + w16v;
    for (var i = 0; i < 32; i++) {
        s0x[i] <== (1 - (2 * w15[(i + 7) % 32] - 1) * (2 * w15[(i + 18) % 32] - 1)) / 2;
        if (i + 3 < 32) {
            s0[i] <== (1 - (2 * s0x[i] - 1) * (2 * w15[i + 3] - 1)) / 2;
        } else {
            s0[i] <== s0x[i];
        }
        s1x[i] <== (1 - (2 * w2[(i + 17) % 32] - 1) * (2 * w2[(i + 19) % 32] - 1)) / 2;
        if (i + 10 < 32) {
            s1[i] <== (1 - (2 * s1x[i] - 1) * (2 * w2[i + 10] - 1)) / 2;
        } else {
            s1[i] <== s1x[i];
        }
        sum += (s0[i] + s1[i]) * (1 << i);
    }
    component u = Sha256Unpack(34);
    u.in <== sum;
    bits <== u.bits;
    value <== u.value;
}

/* Round t: the new a and e from a, b, c, d (value), e, f, g, h (value) and w_t (value). */
template Sha256Round(t) {
    signal input a[32];
    signal input b[32];
    signal input c[32];
    signal input dv;
    signal input e[32];
    signal input f[32];
    signal input g[32];
    signal input hv;
    signal input wv;
    signal output an[32];
    signal output av;
    signal output en[32];
    signal output ev;

    // Sigma1 = ROTR6 ^ ROTR11 ^ ROTR25 of e, Sigma0 = ROTR2 ^ ROTR13 ^ ROTR22 of a
    signal S1x[32];
    signal S1[32];
    signal S0x[32];
    signal S0[32];
    signal ch[32];
    signal mab[32];
    signal maj[32];
    var t1 = hv + wv + sha256PlonkK(t);
    var t2 = 0;
    for (var i = 0; i < 32; i++) {
        S1x[i] <== (1 - (2 * e[(i + 6) % 32] - 1) * (2 * e[(i + 11) % 32] - 1)) / 2;
        S1[i] <== (1 - (2 * S1x[i] - 1) * (2 * e[(i + 25) % 32] - 1)) / 2;
        S0x[i] <== (1 - (2 * a[(i + 2) % 32] - 1) * (2 * a[(i + 13) % 32] - 1)) / 2;
        S0[i] <== (1 - (2 * S0x[i] - 1) * (2 * a[(i + 22) % 32] - 1)) / 2;
        // Ch = (e & f) ^ (~e & g), Maj = (a & b) ^ (a & c) ^ (b & c)
        ch[i] <== e[i] * (f[i] - g[i]) + g[i];
        mab[i] <== a[i] * b[i];
        maj[i] <== mab[i] + c[i] * (a[i] + b[i] - 2 * mab[i]);
        t1 += (S1[i] + ch[i]) * (1 << i);
        t2 += (S0[i] + maj[i]) * (1 << i);
    }
    // T1 < 5·2^32 and T2 < 2·2^32
    signal T1 <== t1;
    component ua = Sha256Unpack(35);
    ua.in <== T1 + t2;
    an <== ua.bits;
    av <== ua.value;
    component ue = Sha256Unpack(35);
    ue.in <== dv + T1;
    en <== ue.bits;
    ev <== ue.value;
}

template Sha256CompressionPlonk() {
    signal input hin[8][32];
    signal input hinv[8];
    signal input inp[512];
    signal output hout[8][32];
    signal output houtv[8];

    // The message schedule
    signal w[64][32];
    signal wv[64];
    component sched[48];
    for (var t = 0; t < 64; t++) {
        if (t < 16) {
            var acc = 0;
            for (var k = 0; k < 32; k++) {
                w[t][k] <== inp[t * 32 + 31 - k];
                acc += w[t][k] * (1 << k);
            }
            wv[t] <== acc;
        } else {
            sched[t - 16] = Sha256Schedule();
            sched[t - 16].w2 <== w[t - 2];
            sched[t - 16].w15 <== w[t - 15];
            sched[t - 16].w7v <== wv[t - 7];
            sched[t - 16].w16v <== wv[t - 16];
            w[t] <== sched[t - 16].bits;
            wv[t] <== sched[t - 16].value;
        }
    }

    // a_t = A[t + 3], b_t = A[t + 2], c_t = A[t + 1], d_t = A[t]; e..h likewise from E.
    signal A[68][32];
    signal AV[68];
    signal E[68][32];
    signal EV[68];
    for (var j = 0; j < 4; j++) {
        A[j] <== hin[3 - j];
        AV[j] <== hinv[3 - j];
        E[j] <== hin[7 - j];
        EV[j] <== hinv[7 - j];
    }
    component round[64];
    for (var t = 0; t < 64; t++) {
        round[t] = Sha256Round(t);
        round[t].a <== A[t + 3];
        round[t].b <== A[t + 2];
        round[t].c <== A[t + 1];
        round[t].dv <== AV[t];
        round[t].e <== E[t + 3];
        round[t].f <== E[t + 2];
        round[t].g <== E[t + 1];
        round[t].hv <== EV[t];
        round[t].wv <== wv[t];
        A[t + 4] <== round[t].an;
        AV[t + 4] <== round[t].av;
        E[t + 4] <== round[t].en;
        EV[t + 4] <== round[t].ev;
    }

    // H_j += the j-th register
    component fin[8];
    for (var j = 0; j < 8; j++) {
        fin[j] = Sha256Unpack(33);
        if (j < 4) {
            fin[j].in <== hinv[j] + AV[67 - j];
        } else {
            fin[j].in <== hinv[j] + EV[67 - (j - 4)];
        }
        hout[j] <== fin[j].bits;
        houtv[j] <== fin[j].value;
    }
}

template Sha256Plonk(nBits) {
    signal input in[nBits];
    signal output out[256];

    var nBlocks = ((nBits + 64) \ 512) + 1;
    signal paddedIn[nBlocks * 512];
    for (var k = 0; k < nBits; k++) {
        paddedIn[k] <== in[k];
    }
    paddedIn[nBits] <== 1;
    for (var k = nBits + 1; k < nBlocks * 512 - 64; k++) {
        paddedIn[k] <== 0;
    }
    for (var k = 0; k < 64; k++) {
        paddedIn[nBlocks * 512 - k - 1] <== (nBits >> k) & 1;
    }

    signal h0[8][32];
    signal h0v[8];
    for (var j = 0; j < 8; j++) {
        for (var k = 0; k < 32; k++) {
            h0[j][k] <== (sha256PlonkH(j) >> k) & 1;
        }
        h0v[j] <== sha256PlonkH(j);
    }

    component comp[nBlocks];
    for (var i = 0; i < nBlocks; i++) {
        comp[i] = Sha256CompressionPlonk();
        if (i == 0) {
            comp[i].hin <== h0;
            comp[i].hinv <== h0v;
        } else {
            comp[i].hin <== comp[i - 1].hout;
            comp[i].hinv <== comp[i - 1].houtv;
        }
        for (var k = 0; k < 512; k++) {
            comp[i].inp[k] <== paddedIn[i * 512 + k];
        }
    }
    for (var j = 0; j < 8; j++) {
        for (var k = 0; k < 32; k++) {
            out[32 * j + 31 - k] <== comp[nBlocks - 1].hout[j][k];
        }
    }
}
