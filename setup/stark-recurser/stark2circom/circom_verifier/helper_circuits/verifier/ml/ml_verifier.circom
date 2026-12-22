pragma circom 2.1.0;
pragma custom_templates;

include "transcript.circom";
include "gkr.circom";
include "final_check.circom";
include "reduction.circom";
include "whir.circom";

/*
    One multilinear proof of key k (verify_air), from its flat proof (MlProof::to_flat; offsets in the data), with
    StarkVerifierUnivariate(k)'s inputs and output. One transcript feeds every check: the bus GKR (with a bus), the fused
    zerocheck and constraints, the opening reduction and WHIR. The constraints come from the key's MlRoots through the
    compilation's Ml<Pass>RootsAt(k).
*/
template StarkVerifierMultilinear(k) {
    var nP = key_nPublics(k);
    var nPV = key_nProofValues(k);
    var nT = key_nBusTerms(k);
    var verkeyInput = key_verkeyInput(k);
    var enableInput = key_enableInput(k);

    signal input proof[key_proofSize(k)];
    signal input publics[nP];
    signal input proofvalues[nPV][3];
    signal input globalChallenge[3];
    signal input rootCIn[4 * verkeyInput];
    signal input enable[enableInput];
    signal output rootC[4];

    if (verkeyInput == 1) { rootC <== rootCIn; } else { rootC <== key_ROOT_C(k); }
    signal {binary} enabled;
    if (enableInput == 1) {
        enable[0] * (enable[0] - 1) === 0;
        enabled <== enable[0];
    } else {
        enabled <== 1;
    }
    signal pv[nonEmpty(nPV)][3];
    for (var i = 0; i < nPV; i++) { pv[i] <== proofvalues[i]; }
    if (nPV == 0) { pv[0] <== [0, 0, 0]; }

    component t = MlVerifierTranscript(k);
    t.proof <== proof;
    t.publics <== publics;
    t.globalChallenge <== globalChallenge;
    t.enable <== enabled;

    component f = MlFinalCheck(k);
    f.proof <== proof;
    f.publics <== publics;
    f.proofvalues <== pv;
    f.ch2 <== t.ch2;
    f.r <== t.r;
    f.alpha <== t.alpha;
    f.beta <== t.beta;
    f.skipGamma <== t.skipGamma;
    f.lambdaX <== t.lambdaX;
    f.gkrMu <== t.gkrMu;
    f.enable <== enabled;
    if (nT > 0) {
        component g = MlGkr(k);
        g.proof <== proof;
        g.gkrLambda <== t.gkrLambda;
        g.gkrRho <== t.gkrRho;
        g.gkrMus <== t.gkrMus;
        g.gkrMu <== t.gkrMu;
        g.enable <== enabled;
        f.termWeights <== g.termWeights;
        f.target <== g.target;
    } else {
        f.termWeights <== [[0, 0, 0]];
        f.target <== [0, 0, 0];
    }

    component r = MlReduction(k);
    r.proof <== proof;
    r.gamma <== t.gamma;
    r.u <== t.u;
    r.skipGamma <== t.skipGamma;
    r.lambdaX <== t.lambdaX;
    r.enable <== enabled;

    component w = MlWhirVerify(k);
    w.proof <== proof;
    w.publics <== publics;
    w.rootC <== rootC;
    w.delta <== t.delta;
    w.u <== t.u;
    w.whirAlpha <== t.whirAlpha;
    w.whirOod <== t.whirOod;
    w.whirQueries <== t.whirQueries;
    w.whirGamma <== t.whirGamma;
    w.tail <== t.tail;
    w.enable <== enabled;
}
