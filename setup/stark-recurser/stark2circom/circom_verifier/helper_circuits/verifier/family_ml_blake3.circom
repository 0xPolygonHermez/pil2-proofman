pragma circom 2.1.0;
pragma custom_templates;

// The multilinear verifier of a blake3 key, the one include of its generated verifier: its hash, tree selector and
// transcript files and StarkVerifierML (family_blake3.circom's, without the univariate library).
include "hash/blake3/pow.circom";
include "tree/treeselector4.circom";
include "hash/blake3/merklehash.circom";
include "transcript_blake3.circom";
include "ml/ml_verifier.circom";
