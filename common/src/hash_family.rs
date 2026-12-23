//! Hash-family registry.

use serde::{Deserialize, Serialize};
use HashFamily::Blake3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GateRole {
    TreeSelector,
    CMul,
    Fft4,
    EvPol4,
    SelectValArity4,
    SelectValArity2,
    Blake3Node,
    Blake3Compress,
    /// circom's `Num2Bytes(nBits)`: its input `in` as `⌈nBits/16⌉` chunks of 16 bits, `out`, least
    /// significant first, so that `in < 2^(16·⌈nBits/16⌉)`. The range check of the final SNARK
    /// wraps, of any hash, which look every chunk up in a table of `[0, 2^16)`.
    RangeCheck,
}

/// The hash family of a recursion chain, all over Goldilocks: the hash its circuits verify, which decides
/// the recursion setup (lanes, gates, aggregation). Each STARK of the chain commits with a
/// [`CommitmentHash`], its own family's unless its key names another. Parsing is case-sensitive
/// (`blake3`); serde reads and writes the same name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "&'static str")]
pub enum HashFamily {
    Blake3,
}

/// Families proofman no longer supports: Poseidon1 and Poseidon2, deprecated in 1.5.0. Named only so
/// that a key, proof or `--hash` naming one is refused as deprecated rather than as unknown.
pub const DEPRECATED_FAMILIES: &[&str] = &["Poseidon1", "Poseidon2"];

/// Why `name` is not a hash family proofman supports: deprecated, or unknown.
fn family_refusal(name: &str) -> String {
    let valid: Vec<_> = HashFamily::ALL.iter().map(|f| f.as_str()).collect();
    if DEPRECATED_FAMILIES.contains(&name) {
        format!(
            "the {name} hash is deprecated and no longer supported since 1.5.0: rebuild the key with --hash {}",
            valid.join(" or --hash ")
        )
    } else {
        format!("unknown hash family '{name}'; valid (case-sensitive): {}", valid.join(", "))
    }
}

impl HashFamily {
    pub const ALL: [HashFamily; 1] = [Blake3];

    /// What every `--hash` default, every `Default` carrying a family and a `globalInfo.json` without `hash` take.
    pub const DEFAULT: HashFamily = Blake3;

    pub fn is_blake3(self) -> bool {
        self == Blake3
    }

    /// The hash the chain's STARKs commit with by default.
    pub const fn commitment_hash(self) -> CommitmentHash {
        match self {
            Blake3 => CommitmentHash::Blake3,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Blake3 => "blake3",
        }
    }
}

impl std::fmt::Display for HashFamily {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for HashFamily {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        Self::ALL.into_iter().find(|f| f.as_str() == s).ok_or_else(|| family_refusal(s))
    }
}

impl TryFrom<String> for HashFamily {
    type Error = String;
    fn try_from(s: String) -> Result<Self, String> {
        s.parse()
    }
}

impl From<HashFamily> for &'static str {
    fn from(f: HashFamily) -> Self {
        f.as_str()
    }
}

/// The hash a STARK commits with: its Merkle trees, its Fiat-Shamir transcript and its grinding. The
/// prover and the verifiers read it; the recursion setup reads the chain's [`HashFamily`] instead.
/// A starkinfo names it as `starkStruct.commitmentHash` (GL keys only; absent on older keys, where it
/// is the chain's family). A family's hash carries the family's name.
///
/// SHA-256 (FIPS 180-4) and Keccak-256 (Ethereum's padding) belong to no family: no recursion circuit
/// verifies them, so only a key outside a chain commits with one, and the C++ verifier checks its proofs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(try_from = "String", into = "&'static str")]
pub enum CommitmentHash {
    Blake3,
    Sha256,
    Keccak256,
}

impl CommitmentHash {
    pub const ALL: [CommitmentHash; 3] = [CommitmentHash::Blake3, CommitmentHash::Sha256, CommitmentHash::Keccak256];

    /// The id `set_hash_family_c` takes (C++ `HashFamily` in hash_family.hpp, the process's commitment hash).
    pub const fn ffi_id(self) -> u8 {
        match self {
            CommitmentHash::Blake3 => 3,
            CommitmentHash::Sha256 => 4,
            CommitmentHash::Keccak256 => 5,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            CommitmentHash::Blake3 => "blake3",
            CommitmentHash::Sha256 => "sha256",
            CommitmentHash::Keccak256 => "keccak256",
        }
    }
}

impl std::fmt::Display for CommitmentHash {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::str::FromStr for CommitmentHash {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        Self::ALL.into_iter().find(|h| h.as_str() == s).ok_or_else(|| {
            if DEPRECATED_FAMILIES.contains(&s) {
                return family_refusal(s);
            }
            let valid: Vec<_> = Self::ALL.iter().map(|h| h.as_str()).collect();
            format!("unknown commitment hash '{s}'; valid (case-sensitive): {}", valid.join(", "))
        })
    }
}

impl TryFrom<String> for CommitmentHash {
    type Error = String;
    fn try_from(s: String) -> Result<Self, String> {
        s.parse()
    }
}

impl From<CommitmentHash> for &'static str {
    fn from(h: CommitmentHash) -> Self {
        h.as_str()
    }
}

/// Merkle-tree arity of `hash`'s commitment trees over Goldilocks digests
pub fn merkle_tree_arity(hash: CommitmentHash) -> u64 {
    match hash {
        CommitmentHash::Blake3 | CommitmentHash::Sha256 => 2,
        // Four digests are 16 elements, under the 17 of the rate: one permutation per node.
        CommitmentHash::Keccak256 => 4,
    }
}

/// Rows, as log2, that a recursive1 circuit may reach before the setup inserts a compressor
/// between it and the basic proof.
///
/// It is the family's natural recursion size, not a universal limit: a recursive1 that lands at or
/// under it needs no compressor, and everything in the airgroup is then padded to one shared size.
/// blake3's is 2^19, because its verification is dominated by arity-2 Merkle path hashing at 56 AIR
/// rows a compression; each compressor is a whole extra proof.
pub fn recursive_bits_threshold(family: HashFamily) -> usize {
    match family {
        Blake3 => 19,
    }
}

/// Whether the family's FRI schedule is solved for rather than folded at a fixed rate.
///
/// Worth it wherever a Merkle path is priced in whole compressions, which is every hash here: no
/// uniform folding factor expresses the trade between leaf width and path length. The solver takes
/// the tree's arity, so a shorter path only moves its optimum. See `stark_struct::optimal_fri_steps`.
pub fn uses_optimal_fri_schedule(hash: CommitmentHash) -> bool {
    match hash {
        CommitmentHash::Blake3 | CommitmentHash::Sha256 | CommitmentHash::Keccak256 => true,
    }
}

/// Field elements one compression of `hash` absorbs: a BLAKE3 or SHA-256 block is 64 bytes, so 8
/// Goldilocks elements, and Keccak-256's rate is 136 bytes, 17 elements. A leaf of `w` elements costs
/// `ceil(w / this)` (SHA-256 and Keccak-256 pay one more when their padding does not fit the last block).
pub fn compression_block_elements(hash: CommitmentHash) -> usize {
    match hash {
        CommitmentHash::Blake3 | CommitmentHash::Sha256 => 8,
        CommitmentHash::Keccak256 => 17,
    }
}

/// The FRI layer the recursion stops folding at, as the log2 of its committed DOMAIN.
///
/// Everything below the terminal is sent in the clear, and the verifier evaluates it at every query
/// -- which is `2^terminal` extension multiplications a query, arithmetic rather than hashing. Above
/// 7 that arithmetic outgrows the room the BLAKE3 block interiors leave for it.
pub fn fri_terminal_degree(family: HashFamily) -> usize {
    match family {
        Blake3 => 7,
    }
}

/// Merkle levels the proof carries outright, for a recursion layer, or `None` to take the size-based
/// default.
///
/// Each level kept is one compression a query does not do, on every tree -- and it is bought with
/// `SelectValue` gates, `arity^llv - 1` of them per opening, which double for every level added. The
/// trade is worth taking exactly where paths are expensive and the gates are not: with a binary tree
/// the paths are twice as long, and since the BLAKE3 block interiors host the gates for free, a gate
/// row costs nothing the air was not already paying for.
///
/// blake3 takes one level above the size-based default (which is 4 at arity 2, from
/// `LAST_LEVEL_NODES = 16`). The blake3 COMPRESSOR takes one more still,
/// and that is a per-template call rather than a per-family one -- see
/// `proving_key::recursive::recursive_last_level_verification`.
pub fn recursive_last_level_verification(family: HashFamily) -> Option<usize> {
    match family {
        Blake3 => Some(5),
    }
}

/// Proof-of-work bits the FINAL stage grinds for.
///
/// Its own function rather than `recursive_grinding_bits`: blake3 grinds 27 here, not 24: at blowup 2^4 a query is worth ~2 bits, and the exact solver gives
/// 52 queries at 26, 51 at 27 and 28. The compressed final that verifies this proof sits at ~99% of
/// its hash blocks, so that one query is the difference between 2^18 and 2^19 rows there.
pub fn final_grinding_bits(family: HashFamily) -> usize {
    match family {
        Blake3 => 27,
    }
}

/// Rows the `vadcop_final` air is pinned to, as log2, or `None` to let it size itself.
///
/// Pinned so the airgroup count does not move blake3's final air, which the compressed final verifies
/// at ~99% of its hash blocks.
pub fn final_n_bits(family: HashFamily) -> Option<usize> {
    match family {
        Blake3 => Some(18),
    }
}

/// Blowup the final air is built at.
///
/// Blowup buys queries and costs memory, and the exchange rate is brutal: each step doubles the
/// extended domain -- every extended column and every Merkle node with it -- while the query count
/// only falls as `(128 - grinding) / log2(1/rate)`. Dropping one blowup therefore roughly halves the
/// prover's memory while adding a fraction to the query count and the proof with it. Halving memory
/// for a fraction more proof is the right side of that trade for a
/// family whose final air already sits at 99% of its BLAKE3 block capacity.
///
/// blake3 takes 4 at 2^18 rows: the same extended domain as 2^19 at blowup 2, half the queries,
/// and degree-8 constraints with no intermediate polynomials. Its proof is what the compressed final
/// verifies, so fewer queries is what lets that layer fit 2^18 at two lanes.
pub fn final_blowup_factor(family: HashFamily) -> usize {
    match family {
        Blake3 => 4,
    }
}

/// The highest constraint degree a blowup of `2^blowup` can carry.
///
/// A blowup of `2^b` lets the quotient span `2^b` chunks, so constraints may reach `2^b + 1`.
/// Compiling below that wastes the headroom -- and it is not free headroom: `std_sum` packs
/// `maxDeg - 1` bus terms behind each `im` pol, so a higher degree is directly fewer stage-2
/// columns -- on the final air the difference between the floor and the cap is close to half of them.
///
/// Capped at 8, which is the repo's own convention -- `Compressor.pil` pins
/// `set_max_constraint_degree(8)`. Blowup 3 and up could carry 9, worth about six more columns,
/// but nothing in the tree has been compiled there.
pub fn max_constraint_degree_for_blowup(blowup: usize) -> usize {
    const CAP: usize = 8;
    (2usize.pow(blowup as u32) + 1).min(CAP)
}

/// Blowup the `vadcop_final_compressed` air is built at, as log2.
///
/// blake3's compressed proof is the one that ships, so it trades prover memory (~2x per step) for
/// proof size; it is proven once per block, so the memory is not held next to anything else.
pub fn compressed_final_blowup_factor(family: HashFamily) -> usize {
    match family {
        Blake3 => 5,
    }
}

/// Proof-of-work bits the `vadcop_final_compressed` stage grinds for.
///
/// blake3: at blowup 2^5 a query is worth ~2.5 bits, so the count only moves every few bits of
/// grinding: the exact solver gives 42 queries at 26, 41 at 27 and 28. 27 is the cheapest grind for 41.
pub fn compressed_final_grinding_bits(family: HashFamily) -> usize {
    match family {
        Blake3 => 27,
    }
}

/// Whether proofman has a multiproof codec for `hash` at this tree and transcript arity
/// (`proofman::compressed_proof`, which dispatches on exactly this).
pub fn has_multiproof_codec(hash: CommitmentHash, merkle_arity: u64, transcript_arity: u64) -> bool {
    use CommitmentHash as C;
    matches!((hash, merkle_arity, transcript_arity), (C::Blake3, 2, _))
}

/// The FRI terminal domain of the `vadcop_final_compressed` proof where no folds are pinned.
pub fn compressed_final_fri_terminal_degree(family: HashFamily) -> usize {
    match family {
        Blake3 => 8,
    }
}

/// FRI folds of the `vadcop_final_compressed` proof, picked for multiproof size at the (air size,
/// blowup) given; under other parameters, or `None`, the solver's schedule. blake3 at 2^18: 272,927 B mean against
/// 277,812 for [4,4,4,3].
pub fn compressed_final_fri_folds(family: HashFamily) -> Option<((usize, usize), Vec<usize>)> {
    match family {
        Blake3 => Some(((18, 5), vec![4, 3, 3, 3, 3])),
    }
}

/// ((air size, blowup) measured at, folds, per-round grinding).
pub type StirSchedule = ((usize, usize), Vec<usize>, Vec<usize>);

/// Folds and per-round grinding of the `vadcop_final_compressed` proof when it is built with STIR
/// (`setup-compressed-final --low-degree-test STIR`), or `None` for the generic schedule.
///
/// blake3, measured on fibonacci over nine schedules: [4,3,3] (degree 2^18 to 2^8) is the smallest,
/// against 277,015 B for the generic [4,4,4,3] and 295,511 for FRI. Round 2 keeps 26 queries from 26
/// to 29 bits. Round 3 grinds 23: 22 queries, 264,935 B (27 bits would keep it at 21, 264,359 B).
/// The first entry is the (air size, blowup) it was measured at; under others the generic one is used.
pub fn compressed_final_stir_schedule(family: HashFamily) -> Option<StirSchedule> {
    match family {
        Blake3 => Some(((18, 5), vec![4, 3, 3], vec![27, 26, 23])),
    }
}

/// blake3 lanes of the `vadcop_final_compressed` air, or `None` for the air's default.
///
/// It verifies one proof rather than the final air's two, so half the lanes hold it at 2^18.
pub fn compressed_final_blake3_lanes(family: HashFamily) -> Option<usize> {
    match family {
        Blake3 => Some(2),
    }
}

/// Proofs one recursive2 circuit aggregates, by family.
///
/// Every extra proof aggregated multiplies the verification work recursive2 does, and for blake3
/// that work is almost entirely hashing: on a fibonacci recursion, recursive2's BLAKE3 gate count is
/// exactly `arity` times recursive1's, and it alone decides the air's size. Callers may override.
pub fn default_aggregation_arity(family: HashFamily) -> usize {
    match family {
        Blake3 => 2,
    }
}

/// Proof-of-work bits the query phase grinds for. Per family because the prover searches `2^bits`,
/// so what one affords tracks how fast it hashes; the bits come off the query count.
pub fn default_grinding_bits(family: HashFamily) -> usize {
    match family {
        Blake3 => 24,
    }
}

/// Proof-of-work bits every recursion layer grinds for.
///
/// Distinct from `default_grinding_bits`, which is the basic airs' figure: recursion grinds harder
/// because the bits come off the query count, and a query is far more expensive to verify inside a
/// circuit than outside one. In the fibonacci recursion one query costs ~179 BLAKE3 compressions
/// per proof verified, while the grinding itself costs the verifier a single hash -- it checks the
/// nonce, and the 2^bits is all prover work.
///
/// blake3 takes its own family default of 24.
///
/// Changing this changes the proof shape, and with it every proving key already built.
pub fn recursive_grinding_bits(family: HashFamily) -> usize {
    match family {
        Blake3 => 24,
    }
}

/// Fiat-Shamir transcript arity: the transcript squeezes through the same
/// sponge/compression as the trees, so it shares the Merkle arity.
pub fn transcript_arity(hash: CommitmentHash) -> u64 {
    merkle_tree_arity(hash)
}

/// Elements in one digest (`nFieldElements` in the C++ trees).
pub const DIGEST_SIZE: u64 = 4;

/// True when the hash's kernels support exactly one tree geometry
pub fn has_forced_tree_geometry(hash: CommitmentHash) -> bool {
    match hash {
        CommitmentHash::Blake3 | CommitmentHash::Sha256 | CommitmentHash::Keccak256 => true,
    }
}

// (gate template name, role, owning family). `None` for family-agnostic gates.
const GATES: &[(&str, GateRole, Option<HashFamily>)] = &[
    // TreeSelector's number is the gate's RADIX, not a hash arity: TreeSelector(nLevels, eSize)
    // selects one of 2^nLevels values by nLevels BINARY key bits, and TreeSelector4/8 just collapse
    // two or three levels of that binary tree into one gate. eSize is 3 -- extension elements, for
    // FRI -- so it has nothing to do with merkle_tree_arity. Which radix an air uses is a layout
    // choice (17 cells in one row vs 30 in two), so these are family-agnostic; the family is
    // identified by its hash gates, and an r1cs carrying both radices still trips the duplicate-role
    // check in to_plonk. Tagging them by family would make a blake3 r1cs that uses either radix look
    // like it mixed two families.
    ("TreeSelector8", GateRole::TreeSelector, None),
    ("TreeSelector4", GateRole::TreeSelector, None),
    ("CMul", GateRole::CMul, None),
    ("FFT4", GateRole::Fft4, None),
    ("EvPol4", GateRole::EvPol4, None),
    ("SelectValueArity4", GateRole::SelectValArity4, None),
    ("SelectValueArity2", GateRole::SelectValArity2, None),
    ("Blake3Node", GateRole::Blake3Node, Some(Blake3)),
    ("Blake3Compress", GateRole::Blake3Compress, Some(Blake3)),
    // `Num2Bytes(nBits)`: one gate id per nBits, as for FFT4's parameters. Of no family: the wraps of every
    // hash range-check with it.
    ("Num2Bytes", GateRole::RangeCheck, None),
];

pub fn lookup_gate(name: &str) -> Option<(GateRole, Option<HashFamily>)> {
    GATES.iter().find(|(n, _, _)| *n == name).map(|(_, r, f)| (*r, *f))
}

pub fn rust_hash_type(hash: CommitmentHash, arity: u64) -> &'static str {
    match (hash, arity * 4) {
        // BLAKE3 has one width and it is the block, not a sponge width: eight field elements is a
        // 64-byte block, and at arity 2 a node is exactly two four-element digests. The arity is
        // still checked, because any other would mean a node the block cannot hold.
        (CommitmentHash::Blake3, 8) => "Blake3_8",
        (fam, width) => panic!("Unsupported hash type: {fam}_{width} (arity {arity})"),
    }
}

/// The Rust TRANSCRIPT type for a family, which is not always a sponge over a hash.
///
/// `rust_hash_type` answers "which hash", and for the Merkle and grinding slots that is the whole
/// answer. The transcript slot is different: BLAKE3's absorbs eight words per compression with the
/// state in the chaining value, so it is not a sponge over the hash, and this returns the construction.
pub fn rust_transcript_type(hash: CommitmentHash) -> String {
    match hash {
        CommitmentHash::Blake3 => "Blake3Transcript<Goldilocks>".to_string(),
        h => panic!("no Rust verifier for {h}"),
    }
}

/// Type names `rust_transcript_type` needs imported, so the generator does not have to parse it.
pub fn rust_transcript_imports(hash: CommitmentHash) -> Vec<&'static str> {
    match hash {
        CommitmentHash::Blake3 => vec!["Blake3Transcript"],
        h => panic!("no Rust verifier for {h}"),
    }
}

pub fn rust_grinding_type(hash: CommitmentHash) -> &'static str {
    match hash {
        CommitmentHash::Blake3 => "Blake3_8",
        h => panic!("no Rust verifier for {h}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Per-family knobs every key is built with, pinned: moving one invalidates every key of the family.
    #[test]
    fn per_family_knobs_are_pinned() {
        let f = Blake3;
        assert_eq!(f.commitment_hash().ffi_id(), 3);
        // grinding basic <= recursive <= final
        assert_eq!((default_grinding_bits(f), recursive_grinding_bits(f), final_grinding_bits(f)), (24, 24, 27));
        assert_eq!((compressed_final_blowup_factor(f), compressed_final_grinding_bits(f)), (5, 27));
        assert_eq!((recursive_bits_threshold(f), final_n_bits(f)), (19, Some(18)));
    }

    /// The final blowup must carry degree 5, the floor of the final air's own constraints.
    #[test]
    fn final_blowup_carries_the_degree() {
        assert_eq!(final_blowup_factor(Blake3), 4);
        for f in HashFamily::ALL {
            let b = final_blowup_factor(f);
            assert!(max_constraint_degree_for_blowup(b) >= 5, "{f} at blowup {b} cannot carry degree 5");
        }
    }

    #[test]
    fn max_constraint_degree_follows_the_blowup() {
        let degrees = [1, 2, 3, 4, 10].map(max_constraint_degree_for_blowup);
        assert_eq!(degrees, [3, 5, 8, 8, 8], "capped at 8");
    }

    #[test]
    fn default_aggregation_arity_is_valid_and_pinned() {
        assert_eq!(default_aggregation_arity(Blake3), 2);
        assert!(crate::global_info::is_valid_aggregation_arity(2));
    }

    /// Hash gates each own one family and every other gate is family-agnostic, so a gate set can only
    /// mix families by mixing hash gates (`to_plonk` panics on that).
    #[test]
    fn gates_are_owned_by_their_hash_family_or_by_none() {
        for name in ["Blake3Node", "Blake3Compress"] {
            assert_eq!(lookup_gate(name).map(|(_, f)| f), Some(Some(Blake3)), "{name}");
        }
        // TreeSelector4/8 are radices, not arities: tagging them made blake3 r1cs look mixed
        for name in [
            "TreeSelector4",
            "TreeSelector8",
            "CMul",
            "FFT4",
            "EvPol4",
            "SelectValueArity2",
            "SelectValueArity4",
            "Num2Bytes",
        ] {
            assert_eq!(lookup_gate(name).map(|(_, f)| f), Some(None), "{name}");
        }
        for name in ["Nope", "Poseidon2_16", "CustPoseidon1_16", "PoseidonT"] {
            assert_eq!(lookup_gate(name), None, "{name}");
        }
    }

    /// `lookup_gate` takes the first entry of a name, so a duplicate would hide the other.
    #[test]
    fn gate_names_are_unique() {
        let names: std::collections::HashSet<_> = GATES.iter().map(|(name, ..)| name).collect();
        assert_eq!(names.len(), GATES.len());
    }

    #[test]
    fn rust_types_of_blake3() {
        let c = Blake3.commitment_hash();
        assert_eq!((rust_hash_type(c, 2), rust_grinding_type(c)), ("Blake3_8", "Blake3_8"));
        assert_eq!(rust_transcript_type(c), "Blake3Transcript<Goldilocks>");
    }

    /// Names parse exactly (unknown or differently-cased ones are refused) and serde uses the same names.
    #[test]
    fn parses_exact_names_only() {
        for f in HashFamily::ALL {
            let json = format!("\"{}\"", f.as_str());
            assert_eq!(f.as_str().parse::<HashFamily>().unwrap(), f);
            assert!(f.is_blake3());
            assert_eq!(serde_json::to_string(&f).unwrap(), json);
            assert_eq!(serde_json::from_str::<HashFamily>(&json).unwrap(), f);
        }
        for bad in ["Blake3", "poseidon1", "POSEIDON2", "", "sha2", "Keccak"] {
            let e = bad.parse::<HashFamily>().unwrap_err();
            assert!(e.contains("unknown") && e.contains("blake3"), "error must list valid names: {e}");
            assert!(serde_json::from_str::<HashFamily>(&format!("\"{bad}\"")).is_err(), "{bad}");
        }
    }

    /// Poseidon is refused as deprecated, by name and in a serialized key or proof.
    #[test]
    fn poseidon_is_refused_as_deprecated() {
        for name in DEPRECATED_FAMILIES {
            for e in [
                name.parse::<HashFamily>().unwrap_err(),
                name.parse::<CommitmentHash>().unwrap_err(),
                serde_json::from_str::<HashFamily>(&format!("\"{name}\"")).unwrap_err().to_string(),
            ] {
                assert!(e.contains("deprecated") && e.contains("--hash blake3"), "{e}");
            }
        }
    }

    /// Each family commits with its own hash, under the family's name and FFI id.
    #[test]
    fn commitment_hash_names_and_ids() {
        for f in HashFamily::ALL {
            let c = f.commitment_hash();
            assert_eq!((c.as_str(), c.ffi_id()), (f.as_str(), 3));
            assert_eq!(c.as_str().parse::<CommitmentHash>().unwrap(), c);
            assert_eq!(serde_json::from_str::<CommitmentHash>(&serde_json::to_string(&c).unwrap()).unwrap(), c);
        }
        assert!("Keccak".parse::<CommitmentHash>().is_err());
    }

    /// SHA-256 and Keccak-256 are commitment hashes of no family: `--hash` refuses them, and the
    /// multiproof codec is blake3's alone.
    #[test]
    fn the_hashes_of_no_family() {
        use CommitmentHash as C;
        let check = |h: C, name: &str, id: u8, arity: u64, block: usize| {
            assert_eq!((h.as_str(), h.ffi_id()), (name, id));
            assert_eq!(name.parse::<C>().unwrap(), h);
            assert!(name.parse::<HashFamily>().is_err());
            assert_eq!(
                (merkle_tree_arity(h), transcript_arity(h), compression_block_elements(h)),
                (arity, arity, block)
            );
            assert!(uses_optimal_fri_schedule(h) && has_forced_tree_geometry(h));
            assert!(!has_multiproof_codec(h, arity, arity));
        };
        check(C::Sha256, "sha256", 4, 2, 8);
        check(C::Keccak256, "keccak256", 5, 4, 17);
        let e = "sha3".parse::<C>().unwrap_err();
        assert!(e.contains("unknown commitment hash") && e.contains("keccak256"), "{e}");
    }
}
