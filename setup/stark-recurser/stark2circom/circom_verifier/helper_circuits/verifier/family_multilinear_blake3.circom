pragma circom 2.1.0;
pragma custom_templates;

// The multilinear verifier of a blake3 key, the one include of its generated verifier: its hash, tree selector and
// transcript files and StarkVerifierMultilinear (family_univariate_blake3.circom's, without the univariate library).
include "hash/blake3/pow.circom";
include "tree/treeselector4.circom";
include "hash/blake3/merklehash.circom";
include "transcript_blake3.circom";
include "ml/ml_verifier.circom";

// Key k's verifier under the name the mains call, as the univariate family names its own.
template KeyVerifier(k) {
    signal input proof[key_proofSize(k)];
    signal input publics[key_nPublics(k)];
    signal input proofvalues[key_nProofValues(k)][3];
    signal input globalChallenge[3];
    signal input rootCIn[4 * key_verkeyInput(k)];
    signal input enable[key_enableInput(k)];
    signal output rootC[4];
    rootC <== StarkVerifierMultilinear(k)(proof, publics, proofvalues, globalChallenge, rootCIn, enable);
}
