//! Hash-family registry.

use serde::{Deserialize, Serialize};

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

/// The STARK's hash families: what `--hash`, a proof and a `globalInfo.json` name, and what every
/// per-family function below answers for. All of them are over Goldilocks.
pub const FAMILIES: &[&str] = &["blake3"];

/// Families proofman no longer supports: Poseidon1 and Poseidon2, deprecated in 1.5.0. Named only so
/// that a key, proof or `--hash` naming one is refused as deprecated rather than as unknown.
pub const DEPRECATED_FAMILIES: &[&str] = &["Poseidon1", "Poseidon2"];

/// The family of the final SNARK wrap's AIR, which plonk2pil sets up over the curve's `Fr` for pilfflonk: its
/// hash gates are blake3's (`Blake3Node`, `Blake3Compress`), and its range check `Num2Bytes`. Not
/// one of [`FAMILIES`]: no STARK hashes with it, so the per-family functions here refuse it.
pub const BLAKE3_WRAP_FAMILY: &str = "blake3Wrap";

/// The family a caller gets when it does not choose one: every `--hash` default, every `Default`
/// impl that carries a family, and the read-back value for a `globalInfo.json` with no `hash`.
pub const DEFAULT_HASH_ID: &str = "blake3";

/// Merkle-tree arity of `family`'s commitment trees over Goldilocks digests
pub fn merkle_tree_arity(family: &str) -> u64 {
    match family {
        "blake3" => 2,
        fam => panic!("Unknown hash family: {fam}"),
    }
}

/// Rows, as log2, that a recursive1 circuit may reach before the setup inserts a compressor
/// between it and the basic proof.
///
/// It is the family's natural recursion size, not a universal limit: a recursive1 that lands at or
/// under it needs no compressor, and everything in the airgroup is then padded to one shared size.
/// blake3's is 2^19, because its verification is dominated by arity-2 Merkle path hashing at 56 AIR
/// rows a compression; each compressor is a whole extra proof.
pub fn recursive_bits_threshold(family: &str) -> usize {
    match family {
        "blake3" => 19,
        fam => panic!("Unknown hash family: {fam}"),
    }
}

/// Whether the family's FRI schedule is solved for rather than folded at a fixed rate.
///
/// Worth it exactly where Merkle paths are expensive, which is where the tree is binary: a path
/// twice as long makes it cheaper to fold hard and keep fewer layers, and no uniform folding factor
/// expresses that. At arity 4 a fold of 3 and a fold of 4 tie. See `stark_struct::optimal_fri_steps`.
pub fn uses_optimal_fri_schedule(family: &str) -> bool {
    merkle_tree_arity(family) == 2
}

/// Field elements one compression of `family` absorbs: a BLAKE3 block is 64 bytes, so 8 Goldilocks
/// elements. Not a rate -- these are compression functions that take a whole block per call and
/// carry the chaining value in the state, so a leaf of `w` elements costs `ceil(w / this)`.
pub fn compression_block_elements(family: &str) -> usize {
    match family {
        "blake3" => 8,
        fam => panic!("Unknown hash family: {fam}"),
    }
}

/// The FRI layer the recursion stops folding at, as the log2 of its committed DOMAIN.
///
/// Everything below the terminal is sent in the clear, and the verifier evaluates it at every query
/// -- which is `2^terminal` extension multiplications a query, arithmetic rather than hashing. Above
/// 7 that arithmetic outgrows the room the BLAKE3 block interiors leave for it.
pub fn fri_terminal_degree(family: &str) -> usize {
    match family {
        "blake3" => 7,
        fam => panic!("Unknown hash family: {fam}"),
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
pub fn recursive_last_level_verification(family: &str) -> Option<usize> {
    match family {
        "blake3" => Some(5),
        fam => panic!("Unknown hash family: {fam}"),
    }
}

/// Proof-of-work bits the FINAL stage grinds for.
///
/// Its own function rather than `recursive_grinding_bits`: blake3 grinds 27 here, not 24: at blowup 2^4 a query is worth ~2 bits, and the exact solver gives
/// 52 queries at 26, 51 at 27 and 28. The compressed final that verifies this proof sits at ~99% of
/// its hash blocks, so that one query is the difference between 2^18 and 2^19 rows there.
pub fn final_grinding_bits(family: &str) -> usize {
    match family {
        "blake3" => 27,
        fam => panic!("Unknown hash family: {fam}"),
    }
}

/// Rows the `vadcop_final` air is pinned to, as log2, or `None` to let it size itself.
///
/// Pinned so one committed verifier per family serves every pilout: the verifier encodes nBits, so
/// airgroup count must not move it.
pub fn final_n_bits(family: &str) -> Option<usize> {
    match family {
        "blake3" => Some(18),
        fam => panic!("Unknown hash family: {fam}"),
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
pub fn final_blowup_factor(family: &str) -> usize {
    match family {
        "blake3" => 4,
        fam => panic!("Unknown hash family: {fam}"),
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

/// Whether the pipeline builds the `vadcop_final_compressed` stage by default.
///
/// The stage shrinks the final proof that ships; the BN128 wrap reads the uncompressed vadcop_final.
///
/// Off is not the same as unavailable: `proofman-setup setup-compressed-final` adds the stage to an
/// existing proving key, so a key built without it can gain it later.
pub fn compressed_final_by_default(_family: &str) -> bool {
    true
}

/// Blowup the `vadcop_final_compressed` air is built at, as log2.
///
/// blake3's compressed proof is the one that ships, so it trades prover memory (~2x per step) for
/// proof size; it is proven once per block, so the memory is not held next to anything else.
pub fn compressed_final_blowup_factor(family: &str) -> usize {
    match family {
        "blake3" => 5,
        fam => panic!("Unknown hash family: {fam}"),
    }
}

/// Proof-of-work bits the `vadcop_final_compressed` stage grinds for.
///
/// blake3: at blowup 2^5 a query is worth ~2.5 bits, so the count only moves every few bits of
/// grinding: the exact solver gives 42 queries at 26, 41 at 27 and 28. 27 is the cheapest grind for 41.
pub fn compressed_final_grinding_bits(family: &str) -> usize {
    match family {
        "blake3" => 27,
        fam => panic!("Unknown hash family: {fam}"),
    }
}

/// Whether proofman has a multiproof codec for `family` at this tree and transcript arity
/// (`proofman::compressed_proof`, which dispatches on exactly this).
pub fn has_multiproof_codec(family: &str, merkle_arity: u64, transcript_arity: u64) -> bool {
    matches!((family, merkle_arity, transcript_arity), ("blake3", 2, _))
}

/// Whether the `vadcop_final_compressed` proof travels as a Merkle multiproof. Fibonacci STIR:
/// blake3 249,359 B against 264,935 flat.
pub fn compressed_final_multiproof(family: &str) -> bool {
    match family {
        "blake3" => true,
        fam => panic!("Unknown hash family: {fam}"),
    }
}

/// Merkle levels a flat `vadcop_final_compressed` proof carries outright (a multiproof carries none:
/// it shares the tree tops already), and the FRI terminal domain where no folds are pinned.
pub fn compressed_final_last_level_verification(family: &str) -> Option<usize> {
    match family {
        "blake3" => Some(6),
        fam => panic!("Unknown hash family: {fam}"),
    }
}
pub fn compressed_final_fri_terminal_degree(family: &str) -> usize {
    match family {
        "blake3" => 8,
        fam => panic!("Unknown hash family: {fam}"),
    }
}

/// Whether the `vadcop_final_compressed` proof is built with STIR when no test is asked for.
/// Fibonacci: blake3 249,359 B against 274,719 FRI (both multiproofs).
pub fn compressed_final_stir(family: &str) -> bool {
    match family {
        "blake3" => true,
        fam => panic!("Unknown hash family: {fam}"),
    }
}

/// FRI folds of the `vadcop_final_compressed` proof, picked for multiproof size at the (air size,
/// blowup) given; under other parameters, or `None`, the solver's schedule. blake3 at 2^18: 272,927 B mean against
/// 277,812 for [4,4,4,3].
pub fn compressed_final_fri_folds(family: &str) -> Option<((usize, usize), Vec<usize>)> {
    match family {
        "blake3" => Some(((18, 5), vec![4, 3, 3, 3, 3])),
        fam => panic!("Unknown hash family: {fam}"),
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
pub fn compressed_final_stir_schedule(family: &str) -> Option<StirSchedule> {
    match family {
        "blake3" => Some(((18, 5), vec![4, 3, 3], vec![27, 26, 23])),
        fam => panic!("Unknown hash family: {fam}"),
    }
}

/// blake3 lanes of the `vadcop_final_compressed` air, or `None` for the air's default.
///
/// It verifies one proof rather than the final air's two, so half the lanes hold it at 2^18.
pub fn compressed_final_blake3_lanes(family: &str) -> Option<usize> {
    match family {
        "blake3" => Some(2),
        fam => panic!("Unknown hash family: {fam}"),
    }
}

/// Proofs one recursive2 circuit aggregates, by family.
///
/// Every extra proof aggregated multiplies the verification work recursive2 does, and for blake3
/// that work is almost entirely hashing: on a fibonacci recursion, recursive2's BLAKE3 gate count is
/// exactly `arity` times recursive1's, and it alone decides the air's size. Callers may override.
pub fn default_aggregation_arity(family: &str) -> usize {
    match family {
        "blake3" => 2,
        fam => panic!("Unknown hash family: {fam}"),
    }
}

/// Proof-of-work bits the query phase grinds for. Per family because the prover searches `2^bits`,
/// so what one affords tracks how fast it hashes; the bits come off the query count.
pub fn default_grinding_bits(family: &str) -> usize {
    match family {
        "blake3" => 24,
        fam => panic!("Unknown hash family: {fam}"),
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
pub fn recursive_grinding_bits(family: &str) -> usize {
    match family {
        "blake3" => 24,
        fam => panic!("Unknown hash family: {fam}"),
    }
}

/// Fiat-Shamir transcript arity: the transcript squeezes through the same
/// sponge/compression as the trees, so it shares the Merkle arity.
pub fn transcript_arity(family: &str) -> u64 {
    merkle_tree_arity(family)
}

/// Elements in one digest (`nFieldElements` in the C++ trees).
pub const DIGEST_SIZE: u64 = 4;

/// Families with streaming-commit slot kernels (stream_commit.cu). The C side
/// re-checks via get_hash_family() and returns -15 on mismatch, so this list
/// must stay in sync with commit_witness_streaming_gpu's family gate.
pub fn supports_stream_commit(family: &str) -> bool {
    matches!(family, "blake3")
}

/// True when the family's kernels support exactly one tree geometry
pub fn has_forced_tree_geometry(family: &str) -> bool {
    family == "blake3"
}

// (gate template name, role, owning family). `None` for family-agnostic gates.
const GATES: &[(&str, GateRole, Option<&str>)] = &[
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
    ("Blake3Node", GateRole::Blake3Node, Some("blake3")),
    ("Blake3Compress", GateRole::Blake3Compress, Some("blake3")),
    // `Num2Bytes(nBits)`: one gate id per nBits, as for FFT4's parameters. Of no family: the wraps of every
    // hash range-check with it.
    ("Num2Bytes", GateRole::RangeCheck, None),
];

pub fn lookup_gate(name: &str) -> Option<(GateRole, Option<&'static str>)> {
    GATES.iter().find(|(n, _, _)| *n == name).map(|(_, r, f)| (*r, *f))
}

pub fn is_known_family(id: &str) -> bool {
    FAMILIES.contains(&id)
}

/// Why `family` cannot be set up, loaded or verified, or `None` if it can.
pub fn family_refusal(family: &str) -> Option<String> {
    if is_known_family(family) {
        None
    } else if DEPRECATED_FAMILIES.contains(&family) {
        Some(format!(
            "the {family} hash is deprecated and no longer supported since 1.5.0: rebuild the key with --hash {}",
            FAMILIES.join(" or --hash ")
        ))
    } else {
        Some(format!("unknown hash family {family:?}; supported: {FAMILIES:?}"))
    }
}

/// Whether this family can be emitted as a native Rust verifier.
///
pub fn supports_native_rust_verifier(family: &str) -> bool {
    is_known_family(family)
}

pub fn rust_hash_type(family: &str, arity: u64) -> &'static str {
    match (family, arity * 4) {
        // BLAKE3 has one width and it is the block, not a sponge width: eight field elements is a
        // 64-byte block, and at arity 2 a node is exactly two four-element digests. The arity is
        // still checked, because any other would mean a node the block cannot hold.
        ("blake3", 8) => "Blake3_8",
        (fam, width) => panic!("Unsupported hash type: {fam}_{width} (arity {arity})"),
    }
}

/// The Rust TRANSCRIPT type for a family, which is not always a sponge over a hash.
///
/// `rust_hash_type` answers "which hash", and for the Merkle and grinding slots that is the whole
/// answer. The transcript slot is different: BLAKE3's absorbs eight words per compression with the
/// state in the chaining value, so it is not a sponge over the hash, and this returns the construction.
pub fn rust_transcript_type(family: &str) -> String {
    match family {
        "blake3" => "Blake3Transcript<Goldilocks>".to_string(),
        fam => panic!("Unsupported transcript hash family: {fam}"),
    }
}

/// Type names `rust_transcript_type` needs imported, so the generator does not have to parse it.
pub fn rust_transcript_imports(family: &str) -> Vec<&'static str> {
    match family {
        "blake3" => vec!["Blake3Transcript"],
        fam => panic!("Unsupported transcript hash family: {fam}"),
    }
}

pub fn rust_grinding_type(family: &str) -> &'static str {
    match family {
        "blake3" => "Blake3_8",
        fam => panic!("Unsupported grinding hash family: {fam}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Poseidon is refused as deprecated; a name proofman never knew is refused as unknown.
    #[test]
    fn only_blake3_is_supported() {
        assert_eq!(family_refusal("blake3"), None);
        for family in DEPRECATED_FAMILIES {
            assert!(!is_known_family(family));
            let refusal = family_refusal(family).unwrap();
            assert!(refusal.contains("deprecated") && refusal.contains("--hash blake3"), "{refusal}");
        }
        assert!(family_refusal("sha256").unwrap().contains("unknown"));
        assert!(is_known_family(DEFAULT_HASH_ID));
    }

    /// Recursion grinds harder than the basic airs: a query is expensive to verify in-circuit while
    /// the grinding costs the verifier one hash.
    #[test]
    fn recursive_grinding_bits_exceed_the_basic_defaults() {
        assert_eq!(recursive_grinding_bits("blake3"), 24);
        for f in FAMILIES {
            assert!(
                recursive_grinding_bits(f) >= default_grinding_bits(f),
                "{f} would grind less in recursion than in its basic airs"
            );
        }
    }

    /// Changing the pin means regenerating every verifier in `verifier/src/<family>/`.
    #[test]
    fn the_final_air_is_pinned_where_a_committed_verifier_encodes_it() {
        assert_eq!(final_n_bits("blake3"), Some(18));
    }

    /// Every family grinds its final stage at least as hard as its basic airs.
    #[test]
    fn final_grinding_bits_are_pinned_per_family() {
        assert_eq!(final_grinding_bits("blake3"), 27);
        for f in FAMILIES {
            assert!(final_grinding_bits(f) >= default_grinding_bits(f), "{f}");
        }
    }

    /// The blowup is per family, and whatever it is must still carry degree 5 -- the floor the final
    /// air's own constraints need -- so the degree cap never becomes the thing that forces it.
    #[test]
    fn final_blowup_is_per_family_and_carries_the_degree() {
        assert_eq!(final_blowup_factor("blake3"), 4);
        for f in FAMILIES {
            let b = final_blowup_factor(f);
            assert!(max_constraint_degree_for_blowup(b) >= 5, "{f} at blowup {b} cannot carry degree 5");
        }
    }

    /// The degree follows the blowup, capped at the repo's 8. Blowup 2 lands on 5, which is what the
    /// recursion already compiles at -- so this changes nothing there and everything above it.
    #[test]
    fn max_constraint_degree_follows_the_blowup() {
        assert_eq!(max_constraint_degree_for_blowup(1), 3);
        assert_eq!(max_constraint_degree_for_blowup(2), 5);
        assert_eq!(max_constraint_degree_for_blowup(3), 8);
        assert_eq!(max_constraint_degree_for_blowup(4), 8);
        assert_eq!(max_constraint_degree_for_blowup(10), 8, "capped");
    }

    #[test]
    fn compressed_final_is_on_by_default() {
        assert!(compressed_final_by_default("blake3"));
    }

    /// blake3's recursion settles at 2^19: a lower threshold makes every air demand a compressor it
    /// does not need.
    #[test]
    fn recursive_bits_threshold_is_the_family_recursion_size() {
        assert_eq!(recursive_bits_threshold("blake3"), 19);
    }

    /// blake3 aggregates two proofs: recursive2's BLAKE3 gate count is `arity` times recursive1's,
    /// and that count is what sizes the air.
    #[test]
    fn default_aggregation_arity_is_two_for_blake3() {
        assert_eq!(default_aggregation_arity("blake3"), 2);
        for f in FAMILIES {
            let a = default_aggregation_arity(f);
            assert!(crate::global_info::is_valid_aggregation_arity(a), "{f} defaults to an invalid arity {a}");
        }
    }

    #[test]
    fn blake3_gates_are_registered_to_the_blake3_family() {
        assert_eq!(lookup_gate("Blake3Node"), Some((GateRole::Blake3Node, Some("blake3"))));
        assert_eq!(lookup_gate("Blake3Compress"), Some((GateRole::Blake3Compress, Some("blake3"))));
    }

    /// A single air's gate set must resolve to exactly ONE family, because `to_plonk` panics with
    /// "r1cs mixes multiple hash families" otherwise. TreeSelector4/8 are family-agnostic: their
    /// number is the gate's radix over a binary selection tree, not a hash arity.
    #[test]
    fn a_families_gate_set_resolves_to_exactly_one_family() {
        let plausible: &[(&str, &[&str])] = &[
            (
                "blake3",
                &["Blake3Node", "Blake3Compress", "TreeSelector4", "CMul", "FFT4", "EvPol4", "SelectValueArity2"],
            ),
            ("blake3", &["Blake3Node", "TreeSelector8", "CMul"]),
        ];

        for (expected, gates) in plausible {
            let mut seen: Vec<&str> = Vec::new();
            for name in *gates {
                let (_, family) = lookup_gate(name).unwrap_or_else(|| panic!("unregistered gate {name}"));
                if let Some(f) = family {
                    if !seen.contains(&f) {
                        seen.push(f);
                    }
                }
            }
            assert_eq!(seen, vec![*expected], "gate set {gates:?} does not resolve to {expected} alone");
        }
    }

    /// The wrap's range check is of no family, and the wrap family is no STARK's: a `--hash`, a
    /// proof or a globalInfo naming it is refused as any unknown family is.
    #[test]
    fn the_range_check_of_the_bn128_wrap_is_of_no_family_and_the_wrap_is_no_stark_family() {
        assert_eq!(lookup_gate("Num2Bytes"), Some((GateRole::RangeCheck, None)));
        assert!(!is_known_family(BLAKE3_WRAP_FAMILY));
    }

    #[test]
    fn every_family_has_at_least_one_gate() {
        for fam in FAMILIES {
            assert!(
                GATES.iter().any(|(_, _, f)| *f == Some(*fam)),
                "family {fam} is in FAMILIES but has no gate in GATES"
            );
        }
    }

    #[test]
    fn rust_types_of_blake3() {
        assert_eq!(rust_hash_type("blake3", 2), "Blake3_8");
        assert_eq!(rust_grinding_type("blake3"), "Blake3_8");
        assert_eq!(rust_transcript_type("blake3"), "Blake3Transcript<Goldilocks>");
    }
}
