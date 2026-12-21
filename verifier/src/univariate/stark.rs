//! The STARK verifier, FRI or STIR: the shared prefix (publics, stage roots, evals, stage-tree openings), the
//! low-degree test's claims about f₀, the DEEP check against them and the quotient check.

use alloc::vec;
use alloc::vec::Vec;

use proofman_fields::{verify_mt, CubicExtensionField, Field, Goldilocks, Hash, PrimeField64, TranscriptLike};

use super::constraints::AirConstraints;
use super::deep::{deep_denominators_inv, DeepQueryConsts};
use super::fri::{fri_verify, parse_fri_section, FriSection};
use super::info::{expected_proof_size_bytes, LdtInfo, VerifierInfo};
use super::layout::{last_level_ok, last_level_words, merkle_proof_levels, sibling_words, Reader};
use super::multiproof::{expand_checked, Proven};
use super::replay::{fri_transcript, prefix_transcript, stir_transcript, LdtTranscript};
use super::stir::{read_stir_section, stir_f0_claims, StirSection};

type E3 = CubicExtensionField<Goldilocks>;

/// Verify `proof` = `[n_publics, publics…, flat proof]` against `vk`, the 4-limb constant root, and the air's
/// constraint DAG.
pub fn stark_verify<LeafHash, CompressionHash, TranscriptT, GrindingHash>(
    proof: &[u64],
    vk: &[u64],
    info: &VerifierInfo,
    constraints: &AirConstraints,
) -> bool
where
    LeafHash: Hash<Goldilocks>,
    CompressionHash: Hash<Goldilocks>,
    TranscriptT: TranscriptLike<Goldilocks>,
    GrindingHash: Hash<Goldilocks>,
{
    verify_impl::<LeafHash, CompressionHash, TranscriptT, GrindingHash>(proof, vk, info, constraints, None)
}

/// [`stark_verify`] of a multiproof (`wire`, as [`crate::prune_proof`] writes it): the expansion checks every
/// tree's openings against its root once, sharing the nodes the queries' paths have in common.
pub fn verify_multiproof<LeafHash, CompressionHash, TranscriptT, GrindingHash>(
    wire: &[u64],
    vk: &[u64],
    info: &VerifierInfo,
    constraints: &AirConstraints,
) -> bool
where
    LeafHash: Hash<Goldilocks>,
    CompressionHash: Hash<Goldilocks>,
    TranscriptT: TranscriptLike<Goldilocks>,
    GrindingHash: Hash<Goldilocks>,
{
    let Some((flat, proven)) = expand_checked::<LeafHash, CompressionHash, TranscriptT>(wire, vk, &info.proof_layout())
    else {
        return false;
    };
    verify_impl::<LeafHash, CompressionHash, TranscriptT, GrindingHash>(&flat, vk, info, constraints, Some(&proven))
}

/// The low-degree test's part of a flat proof.
enum LdtSection {
    Fri(FriSection),
    Stir(StirSection),
}

/// The low-degree test's transcript after the shared prefix.
fn ldt_transcript<T: TranscriptLike<Goldilocks>>(t: &mut T, ldt: &LdtInfo, section: &LdtSection) -> LdtTranscript {
    match (ldt, section) {
        (LdtInfo::Fri(f), LdtSection::Fri(s)) => {
            LdtTranscript::Fri(fri_transcript(t, &s.roots, &s.final_pol, s.nonce, &f.steps, f.n_queries))
        }
        (LdtInfo::Stir(p), LdtSection::Stir(s)) => LdtTranscript::Stir(stir_transcript(
            t,
            p,
            &s.roots,
            &s.betas,
            &s.ans_coeffs,
            &s.shake_coeffs,
            &s.final_pol,
            &s.nonces,
        )),
        _ => unreachable!("the section is parsed from `ldt`"),
    }
}

/// Codegen-time data a corrupted build could get wrong; refused rather than mis-verified.
fn geometry_ok(info: &VerifierInfo) -> bool {
    // FRI writes its folds and query challenge after the 6 stage challenges.
    let ldt_ok = match &info.ldt {
        LdtInfo::Fri(f) => {
            f.steps.first() == Some(&info.n_bits_ext) && info.n_challenges_total == 6 + f.steps.len() as u64
        }
        LdtInfo::Stir(s) => s.validate() && s.log_domain_sizes[0] == info.n_bits_ext,
    };
    if !ldt_ok {
        v_error!("the low-degree test does not match the STARK geometry");
        return false;
    }
    // The transcript replay is laid out for a 2-stage AIR with 6 stage challenges: else a root goes unabsorbed
    // or xi/vf1/vf2 read zero.
    if info.n_stages != 2 || info.n_challenges != 6 || info.n_challenges_total < 6 || info.num_vals.len() < 3 {
        v_error!(
            "verifier only supports 2-stage AIRs with 6 stage challenges, got n_stages = {}, n_challenges = {}",
            info.n_stages,
            info.n_challenges
        );
        return false;
    }
    true
}

/// `proven`: what a multiproof check already did — each tree's leaves checked against its root, and the transcript
/// replayed from the same words this parses.
fn verify_impl<LeafHash, CompressionHash, TranscriptT, GrindingHash>(
    proof: &[u64],
    vk: &[u64],
    info: &VerifierInfo,
    constraints: &AirConstraints,
    proven: Option<&Proven>,
) -> bool
where
    LeafHash: Hash<Goldilocks>,
    CompressionHash: Hash<Goldilocks>,
    TranscriptT: TranscriptLike<Goldilocks>,
    GrindingHash: Hash<Goldilocks>,
{
    if proof.is_empty() || vk.len() < 4 || !geometry_ok(info) {
        return false;
    }
    let (arity, llv) = (info.ldt.arity(), info.ldt.last_level_verification());
    let root_c: [Goldilocks; 4] = core::array::from_fn(|i| Goldilocks::new(vk[i]));

    // `try_from`, not `as`: on a 32-bit target a count of 2^32 + k would truncate to k.
    let Ok(n_publics) = usize::try_from(proof[0]) else {
        return false;
    };
    let Some(expected_total) =
        1usize.checked_add(n_publics).and_then(|s| s.checked_add(expected_proof_size_bytes(info) / 8))
    else {
        return false;
    };
    if proof.len() != expected_total {
        return false;
    }
    let mut r = Reader::new(proof, 1);

    // Pin the publics to one encoding: verification only ever compares field elements, so `x` and `x + p` pass
    // identically, but a caller reading the raw words back as outputs would see two different values.
    let mut publics = Vec::with_capacity(n_publics);
    for i in 0..n_publics {
        let word = r.word();
        if word >= Goldilocks::ORDER_U64 {
            v_error!("Public {i} is not a canonical Goldilocks element: {word} >= {}", Goldilocks::ORDER_U64);
            return false;
        }
        publics.push(Goldilocks::new(word));
    }
    let roots = r.roots(info.n_stages as usize + 1);
    let evals = r.e3s(info.n_evals as usize);

    // The stage trees (constants, then cm1 … cm{n_stages+1}), opened at the same t₀ rows: `vals[q][tree]`.
    let n_queries = info.ldt.n_queries() as usize;
    let n_stage_trees = info.n_stages as usize + 2;
    let path_words = merkle_proof_levels(info.n_bits_ext, arity, llv) * sibling_words(arity);
    let mut vals: Vec<Vec<Vec<Goldilocks>>> = vec![Vec::new(); n_queries];
    let mut paths: Vec<Vec<Vec<Goldilocks>>> = vec![Vec::new(); n_queries];
    let mut last_levels = Vec::with_capacity(n_stage_trees);
    for width in core::iter::once(info.n_constants).chain(info.num_vals[..n_stage_trees - 1].iter().copied()) {
        for (q, leaf) in r.blocks(n_queries, width as usize, true).into_iter().enumerate() {
            vals[q].push(leaf);
        }
        for (q, path) in r.blocks(n_queries, path_words, proven.is_none()).into_iter().enumerate() {
            paths[q].push(path);
        }
        last_levels.push(r.gl(last_level_words(arity, llv)));
    }

    // The low-degree test's section and transcript; it owns the transcript after the shared prefix.
    let section = match &info.ldt {
        LdtInfo::Fri(fri) => LdtSection::Fri(parse_fri_section(&mut r, fri, proven.is_none())),
        LdtInfo::Stir(params) => LdtSection::Stir(read_stir_section(&mut r, params, proven.is_none())),
    };
    let replayed;
    let (prefix, tr) = match proven {
        Some(p) => (p.prefix, &p.ldt),
        None => {
            let (mut t, prefix) =
                prefix_transcript::<TranscriptT>(&root_c, &publics, &[roots[0], roots[1], roots[2]], &evals);
            replayed = ldt_transcript(&mut t, &info.ldt, &section);
            (prefix, &replayed)
        }
    };
    let ldt_proven = match proven {
        Some(p) if p.leaves.len() < n_stage_trees => return false,
        Some(p) => Some(&p.leaves[n_stage_trees..]),
        None => None,
    };
    let mut challenges = vec![E3::ZERO; info.n_challenges_total as usize];
    challenges[..prefix.len()].copy_from_slice(&prefix);
    let ldt_claims = match (&info.ldt, &section, tr) {
        (LdtInfo::Fri(fri), LdtSection::Fri(section), LdtTranscript::Fri(tr)) => {
            // Every declared slot is written (`geometry_ok`): an unwritten one stays zero, which the prover can predict.
            challenges[prefix.len()..].copy_from_slice(&[tr.folds.as_slice(), &[tr.query]].concat());
            let f0 = fri_verify::<LeafHash, CompressionHash, GrindingHash>(
                section,
                fri,
                info.n_bits,
                info.n_bits_ext,
                tr,
                ldt_proven,
            );
            f0.map(|f0| (tr.queries.clone(), f0))
        }
        (LdtInfo::Stir(params), LdtSection::Stir(section), LdtTranscript::Stir(tr)) => {
            stir_f0_claims::<LeafHash, CompressionHash, GrindingHash>(section, params, tr, ldt_proven)
        }
        _ => None,
    };
    let Some((queries, f0_claims)) = ldt_claims else {
        return false;
    };

    // The multiproof check opened the stage trees at its own round-1 indices: pin them to ours.
    if proven.is_some_and(|p| p.leaves[..n_stage_trees].iter().any(|ix| *ix != queries)) {
        v_error!("multiproof expansion opened the stage trees at other rows");
        return false;
    }

    let xi = challenges[info.xi_idx as usize];
    let Some(xdivxsub) = deep_denominators_inv(&queries, &info.opening_points, xi, info.n_bits, info.n_bits_ext) else {
        v_error!("DEEP denominator x - xi * w^o is zero");
        return false;
    };
    let deep = DeepQueryConsts::new(&info.fri_ev_groups, (info.vf1_idx, info.vf2_idx), &challenges, &evals);

    let stage_root = |t: usize| if t == 0 { &root_c } else { &roots[t - 1] };
    for (q, &query) in queries.iter().enumerate() {
        if proven.is_none() {
            for t in 0..n_stage_trees {
                if !verify_mt::<Goldilocks, LeafHash, CompressionHash>(
                    stage_root(t),
                    &last_levels[t],
                    &paths[q][t],
                    query,
                    &vals[q][t],
                    arity,
                    llv,
                ) {
                    v_error!("Stage tree {} MT verification failed for query {}", t, q);
                    return false;
                }
            }
        }
        // The recomputed DEEP polynomial must equal what the low-degree test claims for f₀ at this row.
        if deep.eval(&info.fri_ev_groups, &vals[q], &xdivxsub[q]) != f0_claims[q] {
            v_error!("DEEP/f_0 consistency check failed for query {}", q);
            return false;
        }
    }
    for (t, level) in last_levels.iter().enumerate() {
        if !last_level_ok::<CompressionHash>(stage_root(t), level, 1 << info.n_bits_ext, arity, llv) {
            v_error!("Stage tree {} Merkle root recomputation failed", t);
            return false;
        }
    }

    // Q(xi) = Σ_i xi^{N·i}·Q_i(xi) against the constraints at xi; the only STARK zerofier is everyRow.
    let x_n = xi.pow(1 << info.n_bits);
    let zi = (x_n - Goldilocks::ONE).inverse();
    let mut q = E3::ZERO;
    let mut x_acc = E3::ONE;
    for i in 0..info.q_deg {
        q += x_acc * evals[(info.q_index + i) as usize];
        x_acc *= x_n;
    }
    let Some(q_val) = constraints.eval(&challenges, &evals, &publics, zi) else {
        v_error!("the constraints read past the proof's evaluations, challenges or publics");
        return false;
    };
    if q_val != q {
        v_error!("Quotient polynomial verification failed");
        return false;
    }
    v_debug!("Proof verification succeeded");
    true
}
