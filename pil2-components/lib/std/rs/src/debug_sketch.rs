//! Invertible Bloom lookup table over bus values. Every value adds `c = ±multiplicity` times its
//! hash and tuple to one cell in each of three partitions, so matched values cancel exactly and
//! only the unmatched ones remain; a cell holding a single value is read back as `sum / count`.
//! Sampled levels keep a decodable random sample when there are too many unmatched values.

use std::collections::HashSet;

use proofman_common::{sketch_sampled_capacity, SKETCH_LEVELS, SKETCH_LEVEL_SKIP};
use proofman_fields::{CubicExtensionField, PrimeField64};
use proofman_hints::HintFieldOutput;

use crate::hash_vals;

const N_PARTITIONS: usize = 3;
const SEEDS: [u64; N_PARTITIONS] = [0x9e37_79b9_7f4a_7c15, 0xc2b2_ae3d_27d4_eb4f, 0x1656_67b1_9e37_79f9];
/// Must match BUS_LEVEL_SEED in bus_sketch.cu.
const LEVEL_SEED: u64 = 0x5851_f42d_4c95_7f2d;

#[inline(always)]
fn mix(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// The deepest sampled level a value belongs to: it is in levels 0..=this.
#[inline(always)]
fn sample_level(hash: u64) -> usize {
    (mix(hash ^ LEVEL_SEED).leading_zeros() as usize).saturating_sub(SKETCH_LEVEL_SKIP).min(SKETCH_LEVELS)
}

/// One cell per partition of `m` cells, so a value's three cells are always distinct.
#[inline(always)]
fn cell_indices(hash: u64, m: usize) -> [usize; N_PARTITIONS] {
    std::array::from_fn(|k| k * m + (mix(hash ^ SEEDS[k]) % m as u64) as usize)
}

#[derive(Clone, Default)]
struct Cell<F> {
    count: F,
    hash: F,
    /// Number of tuple entries; tuples are trailing-zero normalized so it varies within an opid.
    len: F,
    /// Bit i set when entry i is an extension element.
    ext_mask: F,
    vals: Vec<F>,
}

impl<F: PrimeField64> Cell<F> {
    fn is_zero(&self) -> bool {
        self.count.is_zero()
            && self.hash.is_zero()
            && self.len.is_zero()
            && self.ext_mask.is_zero()
            && self.vals.iter().all(|v| v.is_zero())
    }

    #[inline(always)]
    fn add(&mut self, c: F, hash: F, len: F, ext_mask: F, vals: &[HintFieldOutput<F>]) {
        self.count += c;
        self.hash += c * hash;
        self.len += c * len;
        self.ext_mask += c * ext_mask;
        let mut i = 0;
        for v in vals {
            match v {
                HintFieldOutput::Field(x) => {
                    self.add_val(i, c * *x);
                    i += 1;
                }
                HintFieldOutput::FieldExtended(e) => {
                    for x in &e.value {
                        self.add_val(i, c * *x);
                        i += 1;
                    }
                }
            }
        }
    }

    #[inline(always)]
    fn add_val(&mut self, i: usize, v: F) {
        if i >= self.vals.len() {
            self.vals.resize(i + 1, F::ZERO);
        }
        self.vals[i] += v;
    }

    /// The single value this cell holds, if it holds exactly one.
    fn try_read(&self, idx: usize, m: usize) -> Option<(Vec<HintFieldOutput<F>>, u64, F)> {
        let inv = self.count.try_inverse()?;
        let len = (self.len * inv).as_canonical_u64();
        let ext_mask = (self.ext_mask * inv).as_canonical_u64();
        if len == 0 || len > 64 || (len < 64 && ext_mask >> len != 0) {
            return None;
        }
        let n_elems = len as usize + 2 * ext_mask.count_ones() as usize;
        if n_elems > self.vals.len() || self.vals[n_elems..].iter().any(|v| !v.is_zero()) {
            return None;
        }

        let mut elems = self.vals[..n_elems].iter().map(|v| *v * inv);
        let vals: Vec<HintFieldOutput<F>> = (0..len)
            .map(|i| {
                if ext_mask >> i & 1 == 1 {
                    let value = [elems.next().unwrap(), elems.next().unwrap(), elems.next().unwrap()];
                    HintFieldOutput::FieldExtended(CubicExtensionField { value })
                } else {
                    HintFieldOutput::Field(elems.next().unwrap())
                }
            })
            .collect();

        let hash = hash_vals(&vals);
        if self.count * F::from_u64(hash) != self.hash || !cell_indices(hash, m).contains(&idx) {
            return None;
        }
        Some((vals, hash, self.count))
    }
}

fn shape<F: PrimeField64>(vals: &[HintFieldOutput<F>]) -> (F, F) {
    let ext_mask = vals
        .iter()
        .enumerate()
        .filter(|(_, v)| matches!(v, HintFieldOutput::FieldExtended(_)))
        .fold(0u64, |m, (i, _)| m | 1 << i);
    (F::from_u64(vals.len() as u64), F::from_u64(ext_mask))
}

pub struct RecoveredValue<F: PrimeField64> {
    pub vals: Vec<HintFieldOutput<F>>,
    pub hash: u64,
    /// Proves minus assumes, as a field element.
    pub net: F,
}

impl<F: PrimeField64> RecoveredValue<F> {
    /// Proves minus assumes as a signed integer.
    pub fn net_signed(&self) -> i128 {
        let v = self.net.as_canonical_u64();
        if v > F::ORDER_U64 / 2 {
            -((F::ORDER_U64 - v) as i128)
        } else {
            v as i128
        }
    }
}

/// What a sketch recovers.
pub struct SketchDecode<F: PrimeField64> {
    /// Exact unmatched values: all of them when `complete`, else a sample.
    pub values: Vec<RecoveredValue<F>>,
    pub complete: bool,
    /// When not complete: the number of unmatched values estimated from the sampled level that
    /// decoded, or None when none did.
    pub estimated_total: Option<u64>,
}

/// One IBLT of `m` cells per partition, allocated on first use.
#[derive(Clone)]
struct Table<F> {
    m: usize,
    cells: Vec<Cell<F>>,
}

impl<F: PrimeField64> Table<F> {
    fn ensure_cells(&mut self) {
        if self.cells.is_empty() {
            self.cells = vec![Cell::default(); N_PARTITIONS * self.m];
        }
    }

    #[inline(always)]
    fn add(&mut self, vals: &[HintFieldOutput<F>], hash: u64, hash_f: F, len: F, ext_mask: F, c: F) {
        self.ensure_cells();
        for idx in cell_indices(hash, self.m) {
            self.cells[idx].add(c, hash_f, len, ext_mask, vals);
        }
    }

    fn merge_into(&self, other: &mut Table<F>) {
        if self.cells.is_empty() {
            return;
        }
        other.ensure_cells();
        for (dst, src) in other.cells.iter_mut().zip(&self.cells) {
            dst.count += src.count;
            dst.hash += src.hash;
            dst.len += src.len;
            dst.ext_mask += src.ext_mask;
            if dst.vals.len() < src.vals.len() {
                dst.vals.resize(src.vals.len(), F::ZERO);
            }
            for (d, s) in dst.vals.iter_mut().zip(&src.vals) {
                *d += *s;
            }
        }
    }

    fn is_zero(&self) -> bool {
        self.cells.iter().all(|c| c.is_zero())
    }

    fn n_cells(&self) -> usize {
        N_PARTITIONS * self.m
    }

    fn merge_flat(&mut self, cells: &[u64], width: usize, header: usize) {
        self.ensure_cells();
        for (dst, src) in self.cells.iter_mut().zip(cells.chunks_exact(width)) {
            dst.count += F::from_u64(src[0]);
            dst.hash += F::from_u64(src[1]);
            dst.len += F::from_u64(src[2]);
            if header == 4 {
                dst.ext_mask += F::from_u64(src[3]);
            }
            for (i, &v) in src[header..].iter().enumerate() {
                if v != 0 {
                    dst.add_val(i, F::from_u64(v));
                }
            }
        }
    }

    fn to_raw_into(&self, width: usize, out: &mut Vec<u64>) {
        if self.cells.is_empty() {
            out.resize(out.len() + self.n_cells() * width, 0);
            return;
        }
        for c in &self.cells {
            out.extend([c.count, c.hash, c.len, c.ext_mask].map(|x| x.as_canonical_u64()));
            out.extend(c.vals.iter().map(|x| x.as_canonical_u64()));
            out.resize(out.len() + width - 4 - c.vals.len(), 0);
        }
    }

    /// Peels the table; the flag is false when some unmatched values could not be separated.
    fn decode(mut self) -> (Vec<RecoveredValue<F>>, bool) {
        let mut recovered = Vec::new();
        let mut pending: Vec<usize> = (0..self.cells.len()).collect();
        while let Some(idx) = pending.pop() {
            let Some((vals, hash, count)) = self.cells[idx].try_read(idx, self.m) else { continue };
            let (len, ext_mask) = shape(&vals);
            let hash_f = F::from_u64(hash);
            for j in cell_indices(hash, self.m) {
                self.cells[j].add(-count, hash_f, len, ext_mask, &vals);
                pending.push(j);
            }
            recovered.push(RecoveredValue { vals, hash, net: count });
        }
        let complete = self.cells.iter().all(|c| c.is_zero());
        (recovered, complete)
    }
}

/// One opid's sketch: level 0 takes every value, sampled level k only those with
/// `sample_level(hash) >= k`, i.e. a 2^-(k + SKETCH_LEVEL_SKIP) fraction. Flat layouts (device, MPI) put the levels in
/// order, level 0 first.
#[derive(Clone)]
pub struct OpidSketch<F> {
    levels: Vec<Table<F>>,
}

impl<F: PrimeField64> OpidSketch<F> {
    /// `m` cells per partition at level 0; the sampled levels get `sketch_sampled_capacity(m)`.
    pub fn new(m: usize) -> Self {
        assert!(m > 0, "sketch capacity must be > 0");
        let ms = sketch_sampled_capacity(m);
        let levels = (0..=SKETCH_LEVELS).map(|k| Table { m: if k == 0 { m } else { ms }, cells: Vec::new() }).collect();
        Self { levels }
    }

    #[inline(always)]
    pub fn add(&mut self, vals: &[HintFieldOutput<F>], hash: u64, c: F) {
        let (len, ext_mask) = shape(vals);
        let hash_f = F::from_u64(hash);
        for table in &mut self.levels[..=sample_level(hash)] {
            table.add(vals, hash, hash_f, len, ext_mask, c);
        }
    }

    pub fn merge_into(&self, other: &mut OpidSketch<F>) {
        assert_eq!(self.levels[0].m, other.levels[0].m, "merging bus sketches of different capacity");
        for (src, dst) in self.levels.iter().zip(&mut other.levels) {
            src.merge_into(dst);
        }
    }

    /// Zero exactly when the bus balances: every unmatched value is in level 0.
    pub fn is_zero(&self) -> bool {
        self.levels[0].is_zero()
    }

    /// Adds a device sketch of the same capacity: per cell `width` elements, (count, hash, len,
    /// tuple...), all base field (bus_sketch.cu evaluates dim1 fields only).
    pub fn merge_device(&mut self, cells: &[u64], width: usize) {
        self.merge_flat(cells, width, 3);
    }

    /// The cells flattened as (count, hash, len, ext_mask, tuple...) per cell, with that width; None
    /// when nothing was added. `merge_raw` reads it back, on another rank for instance.
    pub fn to_raw(&self) -> Option<(usize, Vec<u64>)> {
        if self.levels[0].cells.is_empty() {
            return None;
        }
        let width = 4 + self.levels.iter().flat_map(|t| t.cells.iter().map(|c| c.vals.len())).max().unwrap_or(0);
        let mut out = Vec::with_capacity(self.levels.iter().map(|t| t.n_cells()).sum::<usize>() * width);
        for table in &self.levels {
            table.to_raw_into(width, &mut out);
        }
        Some((width, out))
    }

    pub fn merge_raw(&mut self, cells: &[u64], width: usize) {
        self.merge_flat(cells, width, 4);
    }

    fn merge_flat(&mut self, cells: &[u64], width: usize, header: usize) {
        let total: usize = self.levels.iter().map(|t| t.n_cells()).sum();
        assert_eq!(cells.len(), total * width, "bus sketch of another capacity");
        let mut rest = cells;
        for table in &mut self.levels {
            let (mine, tail) = rest.split_at(table.n_cells() * width);
            table.merge_flat(mine, width, header);
            rest = tail;
        }
    }

    /// Everything when level 0 decodes; otherwise its partial result plus the sample of the
    /// shallowest sampled level that decodes, which also gives the estimate.
    pub fn decode(self) -> SketchDecode<F> {
        let mut levels = self.levels.into_iter();
        let (mut values, complete) = levels.next().unwrap().decode();
        if complete {
            return SketchDecode { values, complete, estimated_total: None };
        }
        for (k, table) in levels.enumerate().map(|(i, t)| (i + 1, t)) {
            let (sample, ok) = table.decode();
            // Level 0 failed, so there are unmatched values: an empty sample estimates nothing.
            if ok && !sample.is_empty() {
                let estimated_total = Some((sample.len() as u64) << (k + SKETCH_LEVEL_SKIP));
                let seen: HashSet<u64> = values.iter().map(|v| v.hash).collect();
                values.extend(sample.into_iter().filter(|v| !seen.contains(&v.hash)));
                return SketchDecode { values, complete, estimated_total };
            }
        }
        SketchDecode { values, complete, estimated_total: None }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proofman_fields::{Field, Goldilocks};

    type F = Goldilocks;
    const M: usize = 4096;

    fn val(xs: &[u64]) -> Vec<HintFieldOutput<F>> {
        xs.iter().map(|x| HintFieldOutput::Field(F::from_u64(*x))).collect()
    }

    fn put(s: &mut OpidSketch<F>, xs: &[u64], c: i64) {
        let v = val(xs);
        let c = if c < 0 { -F::from_u64((-c) as u64) } else { F::from_u64(c as u64) };
        s.add(&v, hash_vals(&v), c);
    }

    #[test]
    fn matched_values_cancel() {
        let mut s = OpidSketch::<F>::new(M);
        for i in 0..100_000u64 {
            put(&mut s, &[i, i * 7, 3], 2);
            put(&mut s, &[i, i * 7, 3], -2);
        }
        let SketchDecode { values: rec, complete, .. } = s.decode();
        assert!(complete);
        assert!(rec.is_empty());
    }

    #[test]
    fn recovers_unmatched_values_among_many_matched() {
        let mut s = OpidSketch::<F>::new(M);
        for i in 0..100_000u64 {
            put(&mut s, &[i, 1], 1);
            put(&mut s, &[i, 1], -1);
        }
        put(&mut s, &[5, 9], -1);
        put(&mut s, &[42], 3);
        put(&mut s, &[42], -1);
        let SketchDecode { values: mut rec, complete, .. } = s.decode();
        assert!(complete);
        rec.sort_by_key(|r| r.net_signed());
        assert_eq!(rec.len(), 2);
        assert_eq!(rec[0].vals, val(&[5, 9]));
        assert_eq!(rec[0].net_signed(), -1);
        assert_eq!(rec[1].vals, val(&[42]));
        assert_eq!(rec[1].net_signed(), 2);
    }

    #[test]
    fn recovers_extension_entries() {
        let mut s = OpidSketch::<F>::new(M);
        let e = CubicExtensionField { value: [F::from_u64(1), F::from_u64(2), F::from_u64(3)] };
        let v = vec![HintFieldOutput::Field(F::from_u64(7)), HintFieldOutput::FieldExtended(e)];
        s.add(&v, hash_vals(&v), F::ONE);
        let SketchDecode { values: rec, complete, .. } = s.decode();
        assert!(complete);
        assert_eq!(rec[0].vals, v);
    }

    #[test]
    fn many_unmatched_values_up_to_capacity() {
        let mut s = OpidSketch::<F>::new(M);
        let n = (M * N_PARTITIONS * 3 / 4) as u64;
        for i in 0..n {
            put(&mut s, &[i, 1000 + i], -1);
        }
        let SketchDecode { values: rec, complete, .. } = s.decode();
        assert!(complete);
        assert_eq!(rec.len() as u64, n);
    }

    #[test]
    fn just_over_capacity_still_estimates() {
        // Level 0 (3 x 256 cells) cannot hold 1000 values; the first sampled level must.
        let (m, n) = (256usize, 1000u64);
        let mut s = OpidSketch::<F>::new(m);
        for i in 0..n {
            put(&mut s, &[i, 3], 1);
        }
        let SketchDecode { complete, estimated_total, .. } = s.decode();
        assert!(!complete);
        let est = estimated_total.expect("a sampled level decodes") as f64;
        assert!((est / n as f64 - 1.0).abs() < 0.5, "estimate {est} for {n}");
    }

    #[test]
    fn over_capacity_estimates_from_a_sample() {
        let (m, n) = (256usize, 40_000u64);
        let mut s = OpidSketch::<F>::new(m);
        for i in 0..n {
            put(&mut s, &[i, 7], -2);
            put(&mut s, &[n + i], 1);
            put(&mut s, &[n + i], -1);
        }
        let SketchDecode { values, complete, estimated_total } = s.decode();
        assert!(!complete);
        let est = estimated_total.expect("a sampled level decodes") as f64;
        assert!((est / n as f64 - 1.0).abs() < 0.25, "estimate {est} for {n}");
        assert!(!values.is_empty());
        for v in &values {
            assert_eq!(v.net_signed(), -2);
            let x = match v.vals[0] {
                HintFieldOutput::Field(x) => x.as_canonical_u64(),
                _ => unreachable!(),
            };
            assert!(x < n);
            assert_eq!(v.vals, val(&[x, 7]));
        }
    }

    #[test]
    fn raw_round_trip_merges() {
        let (mut a, mut b) = (OpidSketch::<F>::new(M), OpidSketch::<F>::new(M));
        put(&mut a, &[1, 2, 3], 1);
        put(&mut b, &[1, 2, 3], -1);
        put(&mut b, &[9], -1);
        let (width, raw) = a.to_raw().unwrap();
        b.merge_raw(&raw, width);
        let SketchDecode { values: rec, complete, .. } = b.decode();
        assert!(complete);
        assert_eq!(rec.len(), 1);
        assert_eq!(rec[0].vals, val(&[9]));
        assert!(OpidSketch::<F>::new(M).to_raw().is_none());
    }

    #[test]
    fn merge_equals_single_sketch() {
        let (mut a, mut b, mut all) = (OpidSketch::<F>::new(M), OpidSketch::new(M), OpidSketch::new(M));
        put(&mut a, &[1, 2], 1);
        put(&mut all, &[1, 2], 1);
        put(&mut b, &[1, 2], -1);
        put(&mut all, &[1, 2], -1);
        put(&mut b, &[9], -1);
        put(&mut all, &[9], -1);
        let mut merged = OpidSketch::new(M);
        a.merge_into(&mut merged);
        b.merge_into(&mut merged);
        let r1 = merged.decode().values;
        let r2 = all.decode().values;
        assert_eq!(r1.len(), 1);
        assert_eq!(r1[0].vals, r2[0].vals);
    }
}
