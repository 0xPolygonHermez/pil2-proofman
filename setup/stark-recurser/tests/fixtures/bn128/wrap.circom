pragma circom 2.1.0;

// The circuit of snark_setup.rs's wrap-air test: multiplications, additions and copies, as the final
// circuit has them, past one block of rows, and one public. No custom gates.
template Wrap() {
    signal input a;
    signal input b;
    signal input x[4];
    signal output out;

    signal ab <== a * b;
    signal s <== ab + 3 * a + 7;
    signal sq <== s * s;

    signal acc[120];
    acc[0] <== sq * x[0];
    for (var i = 1; i < 120; i++) {
        if (i % 2 == 1) {
            acc[i] <== acc[i - 1] * x[i % 4];
        } else {
            acc[i] <== acc[i - 1] + 3 * x[i % 4] + i;
        }
    }
    out <== acc[119] - 5 * sq;
}

component main = Wrap();
