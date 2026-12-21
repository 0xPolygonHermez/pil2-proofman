//! The flat proof: an [`MlProof`] as `u64` words, in the order the verifier reads them. [`MlProofLayout`] names
//! each section and its shape; the native verifier, the recursive circuit's inputs and their checker all read it.
//! One walk over the proof defines it: the layout, the encoder and the decoder are its three modes.
//!
//! The publics and the proof values are not in it (they are the proof's, shared by every instance).

use proofman_fields::{last_level_nodes, merkle_path_levels, Goldilocks, PrimeField64};

use crate::error::MlError;
use crate::hypercube::Ext;
use crate::constraints::MlVerifierKey;
use crate::logup_gkr::gkr_steps;
use crate::pcs::{block_query_counts, fold_schedule, WhirBlock, WhirOracleOpening};
use crate::prover::MlProof;

/// A section of the flat proof: `dims` row-major, the last one the words of an element (3 for an extension
/// element, 4 for a digest, 1 for a base element or a nonce).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MlSection {
    pub name: String,
    pub dims: Vec<usize>,
    /// Field elements (canonical below the prime); `false` for proof-of-work nonces, any `u64`.
    pub field: bool,
}

impl MlSection {
    pub fn words(&self) -> usize {
        self.dims.iter().product()
    }
}

/// The sections of an air's flat proof, in order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MlProofLayout {
    pub sections: Vec<MlSection>,
}

impl MlProofLayout {
    pub fn new(vk: &MlVerifierKey) -> Result<Self, MlError> {
        let mut w = Walker { mode: Mode::Layout, words: Vec::new(), pos: 0, sections: Vec::new() };
        walk(vk, &mut empty_proof(vk, &[], &[]), &mut w)?;
        Ok(Self { sections: w.sections })
    }

    pub fn words(&self) -> usize {
        self.sections.iter().map(MlSection::words).sum()
    }

    /// Where section `name` starts, and the section.
    pub fn section(&self, name: &str) -> Option<(usize, &MlSection)> {
        let mut at = 0;
        for s in &self.sections {
            if s.name == name {
                return Some((at, s));
            }
            at += s.words();
        }
        None
    }
}

impl MlProof {
    /// The flat proof of `self`, an instance of `vk`; an error when its shape is not `vk`'s.
    pub fn to_flat(&self, vk: &MlVerifierKey) -> Result<Vec<u64>, MlError> {
        let mut w = Walker { mode: Mode::Encode, words: Vec::new(), pos: 0, sections: Vec::new() };
        walk(vk, &mut self.clone(), &mut w)?;
        Ok(w.words)
    }

    /// The proof `words` (`to_flat`) of an instance of `vk`, with the proof's `publics` and `proof_values`.
    pub fn from_flat(
        vk: &MlVerifierKey,
        words: &[u64],
        publics: &[Goldilocks],
        proof_values: &[Ext],
    ) -> Result<Self, MlError> {
        let mut w = Walker { mode: Mode::Decode, words: words.to_vec(), pos: 0, sections: Vec::new() };
        let mut proof = empty_proof(vk, publics, proof_values);
        walk(vk, &mut proof, &mut w)?;
        if w.pos != words.len() {
            return Err(MlError::Malformed(format!("flat proof of {} words, the layout {}", words.len(), w.pos)));
        }
        Ok(proof)
    }
}

/// An element of the flat proof.
trait Word: Copy + Default {
    const WORDS: usize;
    /// Canonical field elements, checked on decoding; a nonce is any `u64`.
    const FIELD: bool = true;
    fn put(&self, out: &mut Vec<u64>);
    fn get(w: &[u64]) -> Self;
}

impl Word for u64 {
    const WORDS: usize = 1;
    const FIELD: bool = false;
    fn put(&self, out: &mut Vec<u64>) {
        out.push(*self);
    }
    fn get(w: &[u64]) -> Self {
        w[0]
    }
}

impl Word for Goldilocks {
    const WORDS: usize = 1;
    fn put(&self, out: &mut Vec<u64>) {
        out.push(self.as_canonical_u64());
    }
    fn get(w: &[u64]) -> Self {
        Goldilocks::new(w[0])
    }
}

impl<T: Word, const N: usize> Word for [T; N]
where
    [T; N]: Default,
{
    const WORDS: usize = N * T::WORDS;
    fn put(&self, out: &mut Vec<u64>) {
        self.iter().for_each(|x| x.put(out));
    }
    fn get(w: &[u64]) -> Self {
        std::array::from_fn(|i| T::get(&w[i * T::WORDS..]))
    }
}

impl Word for Ext {
    const WORDS: usize = 3;
    fn put(&self, out: &mut Vec<u64>) {
        self.value.put(out);
    }
    fn get(w: &[u64]) -> Self {
        Ext::from_array(&<[Goldilocks; 3]>::get(w))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// Records the sections, shaping the (empty) proof as it goes.
    Layout,
    /// Checks the proof's shape and writes its words.
    Encode,
    /// Shapes the proof and reads its words.
    Decode,
}

struct Walker {
    mode: Mode,
    words: Vec<u64>,
    pos: usize,
    sections: Vec<MlSection>,
}

impl Walker {
    fn shape_err(name: &str) -> MlError {
        MlError::Malformed(format!("{name}: the proof's shape is not its air's"))
    }

    /// `v` has `n` entries: checked when encoding, else made so with `make`.
    fn fit<X>(&self, v: &mut Vec<X>, n: usize, make: impl FnMut() -> X) -> Result<(), MlError> {
        match self.mode {
            Mode::Encode if v.len() != n => Err(MlError::Malformed(format!("{} entries, the air's {n}", v.len()))),
            Mode::Encode => Ok(()),
            _ => {
                v.clear();
                v.resize_with(n, make);
                Ok(())
            }
        }
    }

    /// `o`'s value: required when encoding, else made.
    fn some<'a, X: Default>(&self, o: &'a mut Option<X>) -> Result<&'a mut X, MlError> {
        match self.mode {
            Mode::Encode => o.as_mut().ok_or_else(|| MlError::Malformed("a value the air sends is missing".into())),
            _ => Ok(o.insert(X::default())),
        }
    }

    /// Section `name` of shape `dims`: `items`, together its elements.
    fn sec<'a, T: Word + 'a>(
        &mut self,
        name: impl Into<String>,
        dims: Vec<usize>,
        items: impl IntoIterator<Item = &'a mut Vec<T>>,
    ) -> Result<(), MlError> {
        let s = MlSection { name: name.into(), dims, field: T::FIELD };
        let mut items: Vec<&mut Vec<T>> = items.into_iter().collect();
        let per = s.words() / (T::WORDS * items.len().max(1));
        if per * T::WORDS * items.len() != s.words() {
            return Err(Self::shape_err(&s.name));
        }
        for v in &mut items {
            match self.mode {
                Mode::Encode if v.len() != per => return Err(Self::shape_err(&s.name)),
                Mode::Encode => v.iter().for_each(|x| x.put(&mut self.words)),
                Mode::Layout => v.resize(per, T::default()),
                Mode::Decode => {
                    let w =
                        self.words.get(self.pos..self.pos + per * T::WORDS).ok_or_else(|| Self::shape_err(&s.name))?;
                    if T::FIELD && w.iter().any(|&x| x >= Goldilocks::ORDER_U64) {
                        return Err(MlError::Malformed(format!("{}: a word is not a canonical field element", s.name)));
                    }
                    **v = w.chunks(T::WORDS).map(T::get).collect();
                    self.pos += per * T::WORDS;
                }
            }
        }
        self.sections.push(s);
        Ok(())
    }

    /// Section `name`: one element.
    fn one<T: Word>(&mut self, name: impl Into<String>, x: &mut T) -> Result<(), MlError> {
        let mut v = vec![*x];
        self.sec(name, vec![T::WORDS], [&mut v])?;
        *x = v[0];
        Ok(())
    }
}

/// An instance of `vk` with nothing proven yet: what the decoder fills.
fn empty_proof(vk: &MlVerifierKey, publics: &[Goldilocks], proof_values: &[Ext]) -> MlProof {
    let (publics, proof_values) = (publics.to_vec(), proof_values.to_vec());
    MlProof {
        airgroup_id: vk.airgroup_id,
        air_id: vk.air_id,
        n_bits: vk.n_bits,
        publics,
        proof_values,
        ..Default::default()
    }
}

/// The proof's sections in order, in `w`'s mode.
fn walk(vk: &MlVerifierKey, p: &mut MlProof, w: &mut Walker) -> Result<(), MlError> {
    let n = vk.n_bits as usize;
    let params = &vk.params;
    let l = params.univariate_skip_bits.min(n);
    let d = vk.degree;
    let (arity, llv) = (params.hash.arity(), params.last_level_verification);
    let sib = (arity as usize - 1) * 4;
    // (path levels, last-level words) of a tree over 2^bits leaves
    let tree = |bits: usize| {
        let n_leaves = 1u64 << bits;
        let levels = merkle_path_levels(n_leaves, arity, llv as u64);
        (levels, last_level_nodes(n_leaves, arity, llv as u64) as usize * 4)
    };
    let committed = vk.cols_per_stage.iter().filter(|&&c| c > 0).map(|&c| c as usize);
    let has_const = vk.n_const_cols > 0;
    // the committed matrices in the opening's order: stages, the fixed one, the custom ones
    let matrices: Vec<usize> = committed
        .clone()
        .chain(has_const.then_some(vk.n_const_cols as usize))
        .chain(vk.custom_commits.iter().map(|c| c.n_cols as usize))
        .collect();

    w.sec("airgroup_values", vec![vk.airgroupvalue_stages.len(), 3], [&mut p.airgroup_values])?;
    w.sec("air_values", vec![vk.airvalue_stages.len(), 3], [&mut p.air_values])?;
    w.sec("stage_roots", vec![committed.count(), 4], [&mut p.stage_roots])?;
    if has_const {
        w.one("const_root", &mut p.const_root)?;
    }
    w.sec("custom_roots", vec![vk.custom_commits.len(), 4], [&mut p.custom_roots])?;

    if vk.bus().is_none() && p.bus.is_some() {
        return Err(MlError::Malformed("a bus phase for an air without a bus".into()));
    }
    if let Some(bus) = &vk.bus() {
        let fr = &mut w.some(&mut p.bus)?.fractional;
        w.one("gkr_p_out", &mut fr.p_out)?;
        w.one("gkr_q_out", &mut fr.q_out)?;
        let steps = gkr_steps(bus.term_bits() + n);
        w.fit(&mut fr.layer_round_polys, steps.len(), Vec::new)?;
        w.fit(&mut fr.layer_claims, steps.len(), Vec::new)?;
        let layers = fr.layer_round_polys.iter_mut().zip(&mut fr.layer_claims);
        for (i, (&(j, a), (rounds, claims))) in steps.iter().zip(layers).enumerate() {
            w.fit(rounds, j, Vec::new)?;
            w.sec(format!("gkr{i}_rounds"), vec![j, 1 << a, 3], rounds)?;
            w.sec(format!("gkr{i}_claims"), vec![2 << a, 3], [claims])?;
        }
    }

    let skip = usize::from(l > 0);
    w.fit(&mut p.zerocheck_round_polys, skip + n - l, Vec::new)?;
    let (skip_poly, rounds) = p.zerocheck_round_polys.split_at_mut(skip);
    w.sec("zc_skip", vec![skip, d * ((1 << l) - 1) + 1, 3], skip_poly)?;
    w.sec("zc_rounds", vec![n - l, d, 3], rounds)?;
    w.sec("claims", vec![vk.claims.len(), 3], [&mut p.claims])?;
    w.fit(&mut p.reduction_round_polys, n, Vec::new)?;
    w.sec("reduction_rounds", vec![n, 2, 3], &mut p.reduction_round_polys)?;
    w.sec("column_evals", vec![vk.total_cols(), 3], [&mut p.column_evals])?;
    w.one("batching_nonce", &mut p.batching_nonce)?;
    w.one("phi_root", &mut p.phi_root)?;

    let n0_bits = params.n0_bits(n);
    let ks = fold_schedule(params, n)?;
    let queries = block_query_counts(params, ks.len())?;
    let o = &mut p.opening;
    let (row_levels, row_last) = tree(n0_bits);
    let (phi_levels, phi_last) = tree(n0_bits - ks[0]);
    w.fit(&mut o.stage_last_levels, matrices.len(), Vec::new)?;
    for (m, ll) in o.stage_last_levels.iter_mut().enumerate() {
        w.sec(format!("last_level{m}"), vec![row_last], [ll])?;
    }
    w.sec("phi_last_level", vec![phi_last], [&mut o.phi_last_level])?;

    w.fit(&mut o.blocks, ks.len(), WhirBlock::default)?;
    let mut dom_bits = n0_bits;
    for (b, (&k, blk)) in ks.iter().zip(&mut o.blocks).enumerate() {
        let (i, t) = (b + 1, queries[b]);
        w.sec(format!("whir{i}_rounds"), vec![k, 2, 3], [&mut blk.round_polys])?;
        w.sec(format!("whir{i}_folding_nonces"), vec![k], [&mut blk.folding_nonces])?;
        if i < ks.len() {
            w.one(format!("whir{i}_root"), w.some(&mut blk.fold_root)?)?;
            w.sec(format!("whir{i}_last_level"), vec![tree(n0_bits - i - ks[i]).1], [&mut blk.fold_last_level])?;
            w.one(format!("whir{i}_ood_nonce"), &mut blk.ood_nonce)?;
            w.one(format!("whir{i}_ood_answer"), w.some(&mut blk.ood_answer)?)?;
        } else {
            w.sec("final_poly", vec![1 << (n - ks.iter().sum::<usize>()), 3], [&mut o.final_poly])?;
        }
        w.one(format!("whir{i}_query_nonce"), &mut blk.pow_nonce)?;

        let first = || WhirOracleOpening::First { rows: vec![], row_paths: vec![], phi_leaf: vec![], phi_path: vec![] };
        let fold = || WhirOracleOpening::Fold { leaf: vec![], path: vec![] };
        w.fit(&mut blk.query_openings, t, if i == 1 { first } else { fold })?;
        let kind = || Walker::shape_err(&format!("whir{i} queries"));
        if i == 1 {
            let mut qs = Vec::with_capacity(t);
            for q in &mut blk.query_openings {
                let WhirOracleOpening::First { rows, row_paths, phi_leaf, phi_path } = q else { return Err(kind()) };
                w.fit(rows, matrices.len(), Vec::new)?;
                w.fit(row_paths, matrices.len(), Vec::new)?;
                for path in row_paths.iter_mut() {
                    w.fit(path, row_levels, Vec::new)?;
                }
                w.fit(phi_path, phi_levels, Vec::new)?;
                qs.push((rows, row_paths, phi_leaf, phi_path));
            }
            for (m, &cols) in matrices.iter().enumerate() {
                w.sec(format!("whir1_rows{m}"), vec![t, cols], qs.iter_mut().map(|q| &mut q.0[m]))?;
                let paths = qs.iter_mut().flat_map(|q| q.1[m].iter_mut());
                w.sec(format!("whir1_row_paths{m}"), vec![t, row_levels, sib], paths)?;
            }
            w.sec("whir1_phi_leaves", vec![t, 1 << k, 3], qs.iter_mut().map(|q| &mut *q.2))?;
            w.sec("whir1_phi_paths", vec![t, phi_levels, sib], qs.iter_mut().flat_map(|q| q.3.iter_mut()))?;
        } else {
            let levels = tree(dom_bits - k).0;
            let mut qs = Vec::with_capacity(t);
            for q in &mut blk.query_openings {
                let WhirOracleOpening::Fold { leaf, path } = q else { return Err(kind()) };
                w.fit(path, levels, Vec::new)?;
                qs.push((leaf, path));
            }
            w.sec(format!("whir{i}_leaves"), vec![t, 1 << k, 3], qs.iter_mut().map(|q| &mut *q.0))?;
            w.sec(format!("whir{i}_paths"), vec![t, levels, sib], qs.iter_mut().flat_map(|q| q.1.iter_mut()))?;
        }
        if i < ks.len() {
            dom_bits = n0_bits - i;
        }
    }
    let tail = n - ks.iter().sum::<usize>();
    w.sec("tail_rounds", vec![tail, 2, 3], [&mut o.tail_round_polys])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evaluator::test_air::{fib_ir, fib_trace, lookup_ir, lookup_trace, test_key};
    use crate::pcs::{MlGrinding, MlParams};
    use crate::prover::{prove_air, MlSeed};
    use crate::verifier::verify_air;
    use crate::ir::AirIr;

    fn params(l: usize, llv: usize) -> MlParams {
        MlParams {
            log_blowup: 2,
            n_queries: 7,
            log_final_poly_len: 2,
            univariate_skip_bits: l,
            last_level_verification: llv,
            grinding: MlGrinding { batching: 4, queries: vec![2; 8], ood: vec![1; 8], ..Default::default() },
            ..MlParams::default()
        }
    }

    fn bytes(p: &MlProof) -> Vec<u8> {
        bincode::serde::encode_to_vec(p, bincode::config::standard()).unwrap()
    }

    /// Flat and back is the identity, fills the layout exactly, and the decoded proof verifies.
    fn round_trip(ir: &AirIr, proof: &MlProof, publics: &[Goldilocks], seed: MlSeed) {
        let vk = test_key(ir);
        let flat = proof.to_flat(&vk).unwrap();
        let layout = MlProofLayout::new(&vk).unwrap();
        assert_eq!(flat.len(), layout.words());
        let back = MlProof::from_flat(&vk, &flat, publics, &proof.proof_values).unwrap();
        assert_eq!(bytes(&back), bytes(proof));
        let pv = Some(&proof.proof_values[..]);
        verify_air(&vk, &back, publics, None, seed, pv).expect("the decoded proof verifies");

        assert!(MlProof::from_flat(&vk, &flat[1..], publics, &[]).is_err(), "a short proof");
        let (at, _) = layout.section("claims").unwrap();
        let mut bad = flat.clone();
        bad[at] = Goldilocks::ORDER_U64;
        assert!(MlProof::from_flat(&vk, &bad, publics, &[]).is_err(), "a non-canonical word");
        let mut long = flat.clone();
        long.push(0);
        assert!(MlProof::from_flat(&vk, &long, publics, &[]).is_err(), "a long proof");
        let mut short_round = proof.clone();
        short_round.reduction_round_polys[0].pop();
        assert!(short_round.to_flat(&vk).is_err(), "a proof of another shape");
    }

    #[test]
    fn fib_round_trips() {
        for (l, llv) in [(0, 0), (2, 2), (3, 1)] {
            let ir = fib_ir(6, params(l, llv));
            let (witness, consts, publics) = fib_trace(6);
            let seed = MlSeed::SelfContained;
            let proof =
                prove_air(&ir, &test_key(&ir), &witness, &consts, None, &[], None, &publics, seed, &[], &[], &[])
                    .unwrap();
            round_trip(&ir, &proof, &publics, seed);
        }
    }

    #[test]
    fn bus_round_trips() {
        let gc = Ext::from_array(&[Goldilocks::new(3), Goldilocks::new(5), Goldilocks::new(7)]);
        let seed = MlSeed::Global(gc);
        // an odd number of walk variables (a binary first step), and a scalar term with publics and a proof value
        for (n_bits, l, llv, scalar) in [(5, 2, 2, false), (4, 0, 0, true), (6, 1, 3, false)] {
            let mut p = params(l, llv);
            if n_bits == 6 {
                p.whir_fold_schedule = vec![3, 1];
                p.whir_query_schedule = vec![9, 4];
            }
            let ir = lookup_ir(n_bits, p, scalar);
            let (witness, consts) = lookup_trace(n_bits);
            let (publics, pv) = if scalar {
                (vec![Goldilocks::new(5), Goldilocks::new(9)], vec![Ext::from_base(Goldilocks::new(7))])
            } else {
                (vec![], vec![])
            };
            let proof = prove_air(
                &ir,
                &test_key(&ir),
                &witness,
                &consts,
                None,
                &[],
                None,
                &publics,
                seed,
                &[],
                &[Ext::ZERO],
                &pv,
            )
            .unwrap();
            round_trip(&ir, &proof, &publics, seed);
        }
    }
}
