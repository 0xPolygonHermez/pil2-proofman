//! The STARK verifier, FRI or STIR: the shared prefix (values, stage roots, evals, stage and custom tree openings),
//! the low-degree test's claims about f₀, the DEEP check against them and the quotient check. A proof is verified
//! against its key (a final proof: `[n_publics, publics…, flat proof]`) or, a basic one, against a global challenge.

use alloc::vec;
use alloc::vec::Vec;

use proofman_fields::{verify_mt, CubicExtensionField, Field, Goldilocks, Hash, PrimeField64, TranscriptLike};

use super::constraints::{AirConstraints, DagValues};
use super::deep::{deep_denominators_inv, DeepQueryConsts};
use super::fri::{fri_verify, parse_fri_section, FriSection};
use super::info::{expected_proof_size_bytes, LdtInfo, VerifierInfo};
use super::layout::{last_level_ok, last_level_words, merkle_proof_levels, sibling_words, Reader};
use super::multiproof::{expand_checked, Proven, MULTIPROOF_CHALLENGE_STAGES};
use super::replay::{fri_transcript, prefix_transcript, stir_transcript, LdtTranscript, Seed};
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
    let Some((root_c, publics, flat)) = split_publics(proof, vk) else {
        return false;
    };
    let input = Input { root_c: &root_c, publics: &publics, global: None, proof_values: &[] };
    verify_impl::<LeafHash, CompressionHash, TranscriptT, GrindingHash>(flat, input, info, constraints, None).is_some()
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
    if info.challenge_stages != MULTIPROOF_CHALLENGE_STAGES {
        v_error!("a multiproof replays a 2-stage final proof's six challenges");
        return false;
    }
    let Some((flat, proven)) = expand_checked::<LeafHash, CompressionHash, TranscriptT>(wire, vk, &info.proof_layout())
    else {
        return false;
    };
    let Some((root_c, publics, flat)) = split_publics(&flat, vk) else {
        return false;
    };
    let input = Input { root_c: &root_c, publics: &publics, global: None, proof_values: &[] };
    verify_impl::<LeafHash, CompressionHash, TranscriptT, GrindingHash>(flat, input, info, constraints, Some(&proven))
        .is_some()
}

/// Verify a basic proof's flat `words` under the set's global `challenge`, publics and proof values, against its air's
/// constant root; its airgroup values (a stage-1 one in its first limb) on success.
#[allow(clippy::too_many_arguments)]
pub fn stark_verify_basic<LeafHash, CompressionHash, TranscriptT, GrindingHash>(
    words: &[u64],
    publics: &[Goldilocks],
    root_c: &[Goldilocks; 4],
    proof_values: &[E3],
    challenge: &[Goldilocks; 3],
    info: &VerifierInfo,
    constraints: &AirConstraints,
) -> Option<Vec<E3>>
where
    LeafHash: Hash<Goldilocks>,
    CompressionHash: Hash<Goldilocks>,
    TranscriptT: TranscriptLike<Goldilocks>,
    GrindingHash: Hash<Goldilocks>,
{
    let input = Input { root_c, publics, global: Some(E3 { value: *challenge }), proof_values };
    verify_impl::<LeafHash, CompressionHash, TranscriptT, GrindingHash>(words, input, info, constraints, None)
}

/// A final proof's constant root, publics and flat proof; `None` on a short `vk` or a malformed header.
fn split_publics<'a>(proof: &'a [u64], vk: &[u64]) -> Option<([Goldilocks; 4], Vec<Goldilocks>, &'a [u64])> {
    let root_c = core::array::from_fn(|i| Goldilocks::new(vk.get(i).copied().unwrap_or(0)));
    // `try_from`, not `as`: on a 32-bit target a count of 2^32 + k would truncate to k.
    let n_publics = usize::try_from(*proof.first()?).ok()?;
    if vk.len() < 4 || proof.len() - 1 < n_publics {
        return None;
    }
    let (publics, flat) = proof[1..].split_at(n_publics);
    // Pin the publics to one encoding: verification only ever compares field elements, so `x` and `x + p` pass
    // identically, but a caller reading the raw words back as outputs would see two different values.
    if let Some(i) = publics.iter().position(|&w| w >= Goldilocks::ORDER_U64) {
        v_error!("Public {i} is not a canonical Goldilocks element: {} >= {}", publics[i], Goldilocks::ORDER_U64);
        return None;
    }
    Some((root_c, publics.iter().map(|&w| Goldilocks::new(w)).collect(), flat))
}

/// What a flat proof is verified against: its key's constant root and publics, and for a basic proof the set's
/// global challenge and proof values.
struct Input<'a> {
    root_c: &'a [Goldilocks; 4],
    publics: &'a [Goldilocks],
    global: Option<E3>,
    proof_values: &'a [E3],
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
fn geometry_ok(info: &VerifierInfo, global: bool) -> bool {
    let n_challenges = info.challenge_stages.len() as u64;
    let ldt_ok = match &info.ldt {
        // FRI writes its folds and query challenge after the stage challenges.
        LdtInfo::Fri(f) => {
            f.steps.first() == Some(&info.n_bits_ext) && info.n_challenges_total == n_challenges + f.steps.len() as u64
        }
        LdtInfo::Stir(s) => s.validate() && s.log_domain_sizes[0] == info.n_bits_ext,
    };
    if !ldt_ok {
        v_error!("the low-degree test does not match the STARK geometry");
        return false;
    }
    // The transcript draws the challenges stage by stage, xi alone and vf1/vf2 together after the evals (as C++).
    let n = info.n_stages;
    let stages_ok = info.challenge_stages.windows(2).all(|w| w[0] <= w[1])
        && info.challenge_stages.iter().all(|s| (2..=n + 3).contains(s))
        && info.n_challenges_at(n + 2) == 1
        && info.n_challenges_at(n + 3) == 2;
    let idx_ok = [info.xi_idx, info.vf1_idx, info.vf2_idx].iter().all(|&i| i < n_challenges);
    if n == 0 || info.num_vals.len() <= n as usize || !stages_ok || !idx_ok || info.n_challenges_total < n_challenges {
        v_error!("the stages and challenges do not match the transcript the verifier replays");
        return false;
    }
    // A basic proof absorbs its circuit type after the stage-2 challenges.
    if global && (info.circuit_type.is_none() || n < 2) {
        v_error!("a basic proof needs a circuit type and a stage 2");
        return false;
    }
    true
}

/// `proven`: what a multiproof check already did — each tree's leaves checked against its root, and the transcript
/// replayed from the same words this parses. The airgroup values on success.
fn verify_impl<LeafHash, CompressionHash, TranscriptT, GrindingHash>(
    proof: &[u64],
    input: Input,
    info: &VerifierInfo,
    constraints: &AirConstraints,
    proven: Option<&Proven>,
) -> Option<Vec<E3>>
where
    LeafHash: Hash<Goldilocks>,
    CompressionHash: Hash<Goldilocks>,
    TranscriptT: TranscriptLike<Goldilocks>,
    GrindingHash: Hash<Goldilocks>,
{
    if !geometry_ok(info, input.global.is_some()) || proof.len() != expected_proof_size_bytes(info) / 8 {
        return None;
    }
    let (arity, llv) = (info.ldt.arity(), info.ldt.last_level_verification());
    let n_stages = info.n_stages as usize;
    let mut r = Reader::new(proof, 0);

    // A stage-1 value is one field element: its padding limbs are zero, one encoding per proof.
    let airgroup_values = r.e3s(info.airgroup_values_stage.len());
    let air_values = r.e3s(info.air_values_stage.len());
    let padded = |vals: &[E3], stages: &[u32]| {
        vals.iter()
            .zip(stages)
            .any(|(v, &st)| st == 1 && (v.value[1] != Goldilocks::ZERO || v.value[2] != Goldilocks::ZERO))
    };
    if padded(&airgroup_values, &info.airgroup_values_stage) || padded(&air_values, &info.air_values_stage) {
        v_error!("a stage-1 value has a non-zero padding limb");
        return None;
    }
    let roots = r.roots(n_stages + 1);
    let evals = r.e3s(info.n_evals as usize);
    // A custom commit's root is the publics it names.
    let mut custom_roots = Vec::with_capacity(info.custom_commits.len());
    for cc in &info.custom_commits {
        let Some(root) =
            cc.public_values.iter().map(|&k| input.publics.get(k as usize).copied()).collect::<Option<Vec<_>>>()
        else {
            v_error!("a custom commit's root names a public past the publics");
            return None;
        };
        custom_roots.push([root[0], root[1], root[2], root[3]]);
    }

    // The trees opened at the same t₀ rows, in the proof's order: constants, custom commits, cm1 … cm{n_stages+1};
    // kept by bucket (constants 0, stage s, custom c at n_stages + 2 + c) as the DEEP groups read them.
    let n_queries = info.ldt.n_queries() as usize;
    let n_trees = n_stages + 2 + info.custom_commits.len();
    let path_words = merkle_proof_levels(info.n_bits_ext, arity, llv) * sibling_words(arity);
    let mut vals: Vec<Vec<Vec<Goldilocks>>> = vec![vec![Vec::new(); n_trees]; n_queries];
    let mut paths: Vec<Vec<Vec<Goldilocks>>> = vec![vec![Vec::new(); n_trees]; n_queries];
    let mut last_levels = vec![Vec::new(); n_trees];
    let custom = info.custom_commits.iter().enumerate().map(|(c, cc)| (n_stages + 2 + c, cc.n_cols));
    let stages = (1..=n_stages + 1).map(|s| (s, info.num_vals[s - 1]));
    for (bucket, width) in core::iter::once((0, info.n_constants)).chain(custom).chain(stages) {
        for (q, leaf) in r.blocks(n_queries, width as usize, true).into_iter().enumerate() {
            vals[q][bucket] = leaf;
        }
        for (q, path) in r.blocks(n_queries, path_words, proven.is_none()).into_iter().enumerate() {
            paths[q][bucket] = path;
        }
        last_levels[bucket] = r.gl(last_level_words(arity, llv));
    }

    // The low-degree test's section and transcript; it owns the transcript after the shared prefix.
    let section = match &info.ldt {
        LdtInfo::Fri(fri) => LdtSection::Fri(parse_fri_section(&mut r, fri, proven.is_none())),
        LdtInfo::Stir(params) => LdtSection::Stir(read_stir_section(&mut r, params, proven.is_none())),
    };
    let replayed;
    let (prefix, tr) = match proven {
        Some(p) => (p.prefix.as_slice(), &p.ldt),
        None => {
            // after root s: its air values, then its airgroup values (a stage-1 one in round 2, one word)
            let mut stage_values: Vec<(u32, &[Goldilocks])> = Vec::new();
            for (v, &st) in air_values.iter().zip(&info.air_values_stage).filter(|(_, &st)| st != 1) {
                stage_values.push((st, &v.value));
            }
            for (v, &st) in airgroup_values.iter().zip(&info.airgroup_values_stage) {
                stage_values.push((st.max(2), &v.value[..if st == 1 { 1 } else { 3 }]));
            }
            let seed = match input.global {
                Some(challenge) => Seed::Global { challenge, circuit_type: info.circuit_type? },
                None => Seed::Key { root_c: input.root_c, publics: input.publics },
            };
            let (mut t, prefix) =
                prefix_transcript::<TranscriptT>(seed, &info.challenge_stages, &roots, &stage_values, &evals);
            replayed = (prefix, ldt_transcript(&mut t, &info.ldt, &section));
            (replayed.0.as_slice(), &replayed.1)
        }
    };
    let ldt_proven = match proven {
        Some(p) if p.leaves.len() < n_trees => return None,
        Some(p) => Some(&p.leaves[n_trees..]),
        None => None,
    };
    let mut challenges = vec![E3::ZERO; info.n_challenges_total as usize];
    challenges[..prefix.len()].copy_from_slice(prefix);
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
    let (queries, f0_claims) = ldt_claims?;

    // The multiproof check opened the stage trees at its own round-1 indices: pin them to ours.
    if proven.is_some_and(|p| p.leaves[..n_trees].iter().any(|ix| *ix != queries)) {
        v_error!("multiproof expansion opened the stage trees at other rows");
        return None;
    }

    let xi = challenges[info.xi_idx as usize];
    let Some(xdivxsub) = deep_denominators_inv(&queries, &info.opening_points, xi, info.n_bits, info.n_bits_ext) else {
        v_error!("DEEP denominator x - xi * w^o is zero");
        return None;
    };
    let deep = DeepQueryConsts::new(&info.fri_ev_groups, (info.vf1_idx, info.vf2_idx), &challenges, &evals);

    let tree_root = |t: usize| match t {
        0 => input.root_c,
        t if t <= n_stages + 1 => &roots[t - 1],
        t => &custom_roots[t - n_stages - 2],
    };
    for (q, &query) in queries.iter().enumerate() {
        if proven.is_none() {
            for t in 0..n_trees {
                if !verify_mt::<Goldilocks, LeafHash, CompressionHash>(
                    tree_root(t),
                    &last_levels[t],
                    &paths[q][t],
                    query,
                    &vals[q][t],
                    arity,
                    llv,
                ) {
                    v_error!("Tree {} MT verification failed for query {}", t, q);
                    return None;
                }
            }
        }
        // The recomputed DEEP polynomial must equal what the low-degree test claims for f₀ at this row.
        if deep.eval(&info.fri_ev_groups, &vals[q], &xdivxsub[q]) != f0_claims[q] {
            v_error!("DEEP/f_0 consistency check failed for query {}", q);
            return None;
        }
    }
    for (t, level) in last_levels.iter().enumerate() {
        if !last_level_ok::<CompressionHash>(tree_root(t), level, 1 << info.n_bits_ext, arity, llv) {
            v_error!("Tree {} Merkle root recomputation failed", t);
            return None;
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
    let values =
        DagValues { proof_values: input.proof_values, air_values: &air_values, airgroup_values: &airgroup_values };
    let Some(q_val) = constraints.eval(&challenges, &evals, input.publics, values, zi) else {
        v_error!("the constraints read past the proof's evaluations, challenges, publics or values");
        return None;
    };
    if q_val != q {
        v_error!("Quotient polynomial verification failed");
        return None;
    }
    v_debug!("Proof verification succeeded");
    Some(airgroup_values)
}
