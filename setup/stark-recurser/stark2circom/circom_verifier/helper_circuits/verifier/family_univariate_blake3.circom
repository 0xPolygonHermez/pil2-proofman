pragma circom 2.1.0;
pragma custom_templates;

// The univariate verifier of a blake3 key, the one include of its generated verifier: its hash, tree
// selector and transcript files and the library, which calls them by family-neutral names.
// TreeSelector selects by FRI fold bits, not Merkle arity: blake3 reuses the arity-4 one.
include "hash/blake3/pow.circom";
include "tree/treeselector4.circom";
include "hash/blake3/merklehash.circom";
include "transcript_blake3.circom";
include "stark_verifier.circom";

// Key k's verifier under the name the mains call, as the multilinear family names its own.
template KeyVerifier(k) {
    var inCh = 0;
    if (key_circuitType(k) > 0) { inCh = 1; }
    signal input proof[key_proofSize(k)];
    signal input publics[key_nPublics(k)];
    signal input proofvalues[key_nProofValues(k)][3];
    signal input globalChallenge[3 * inCh];
    signal input rootCIn[4 * key_verkeyInput(k)];
    signal input enable[key_enableInput(k)];
    signal output rootC[4];
    rootC <== StarkVerifierUnivariate(k)(proof, publics, proofvalues, globalChallenge, rootCIn, enable);
}
