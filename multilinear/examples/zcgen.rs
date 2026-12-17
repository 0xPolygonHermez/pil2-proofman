//! Prototype: emit CUDA for one AIR's zerocheck, straight from its `.mlinfo.bin` IR, the way
//! exps-codegen emits the univariate quotient. Two device functions:
//!   zc_eval_base  univariate-skip round: every leaf (column, row offset) is lifted inline from the
//!                 base trace at `row + offset` over the block's 2^l rows (no materialized tables),
//!                 and the IR runs in the base field
//!   zc_eval_ext   a later round: leaves are interpolated at X from their folded extension tables
//! Both return sum_i w_i * C_i over the EveryRow constraints. Usage:
//!   cargo run --release -p proofman-multilinear --example zcgen -- <air.mlinfo.bin> <out.cuh> [chunk]
//! ZC_SMEM=1 makes zc_eval_base read each chunk's leaves from shared memory (`ZS(slot)`, staged
//! by the harness from `ZC4_LEAF`).
use std::collections::HashMap;
use std::fmt::Write;

use proofman_multilinear::{global_col, global_const_col, referenced_leaves, AirIr, Boundary, Op, Operand, SrcKind};

#[derive(Clone, Copy, PartialEq)]
enum Ty {
    B,
    E,
}

struct Gen<'a> {
    ir: &'a AirIr,
    ext_mode: bool,
    leaf_ix: HashMap<(SrcKind, u32, i32), usize>,
    leaf_col: Vec<(usize, i32)>,
    emitted: Vec<bool>,
    temp_ty: Vec<Ty>,
    out: String,
    /// Base leaves come from the CTA's shared-memory staging (`ZS(slot)`), not inline lifts.
    smem: bool,
    chunk_leaves: Vec<usize>,
}

impl Gen<'_> {
    fn leaf(&mut self, o: &Operand) -> (String, Ty) {
        let key = (o.kind, o.idx, o.row_offset);
        let j = *self.leaf_ix.get(&key).unwrap_or_else(|| panic!("unreferenced leaf {key:?}"));
        if !self.emitted[j] {
            self.emitted[j] = true;
            let (c, off) = self.leaf_col[j];
            if self.ext_mode {
                writeln!(self.out, "    E L{j} = ZC_INTERP({j});").unwrap();
            } else if self.smem {
                self.chunk_leaves.push(j);
                writeln!(self.out, "    gl64_t L{j} = ZS({});", self.chunk_leaves.len() - 1).unwrap();
            } else {
                writeln!(self.out, "    gl64_t L{j} = ZC_LIFT({c}, {off}, {j});").unwrap();
            }
        }
        (format!("L{j}"), if self.ext_mode { Ty::E } else { Ty::B })
    }

    fn operand(&mut self, o: &Operand) -> (String, Ty) {
        match o.kind {
            SrcKind::Witness { .. } | SrcKind::Const => self.leaf(o),
            SrcKind::Custom { .. } => panic!("custom commits are not supported by this prototype"),
            SrcKind::Public => (format!("pubs[{}]", o.idx), Ty::B),
            SrcKind::Challenge => (format!("chal[{}]", o.idx), Ty::E),
            SrcKind::AirValue => (format!("airv[{}]", o.idx), Ty::E),
            SrcKind::AirGroupValue => (format!("agv[{}]", o.idx), Ty::E),
            SrcKind::ProofValue => (format!("pv[{}]", o.idx), Ty::E),
            SrcKind::Number => (format!("gl64_t({}ul)", self.ir.numbers[o.idx as usize]), Ty::B),
            SrcKind::Temp => (format!("t{}", o.idx), self.temp_ty[o.idx as usize]),
        }
    }

    /// One function per `chunk` live instructions, so nvcc optimizes small pieces: `__noinline__`,
    /// except with `smem` (the staged skip kernel), where the calls spilled ~7 KB/thread to local memory.
    /// Temps used past their chunk live in per-thread slot arrays (slots reused after the last use);
    /// leaves are re-lifted in every chunk that reads them; roots accumulate where they are defined.
    /// With `smem`, also emits each chunk's leaf list and `ZC4_BODY`, which stages a chunk's
    /// leaves in shared memory before calling it.
    #[allow(clippy::too_many_arguments)]
    fn function(
        mut self,
        name: &str,
        sig: &str,
        args: &str,
        live: &[bool],
        roots: &[Operand],
        lin: &[Operand],
        chunk: usize,
    ) -> String {
        let ir = self.ir;
        let instrs: Vec<_> = ir.instrs.iter().filter(|ins| live[ins.dst as usize]).collect();
        let n_chunks = instrs.len().div_ceil(chunk).max(1);
        let nt = ir.n_temps as usize + 1;
        let leaf_ty = if self.ext_mode { Ty::E } else { Ty::B };
        let mut def = vec![usize::MAX; nt];
        let mut last = vec![0usize; nt];
        for (k, ins) in instrs.iter().enumerate() {
            let c = k / chunk;
            def[ins.dst as usize] = c;
            last[ins.dst as usize] = c;
            let ta = match ins.a.kind {
                SrcKind::Temp => self.temp_ty[ins.a.idx as usize],
                SrcKind::Witness { .. } | SrcKind::Const => leaf_ty,
                SrcKind::Public | SrcKind::Number => Ty::B,
                _ => Ty::E,
            };
            let tb = if ins.op == Op::Neg {
                Ty::B
            } else {
                match ins.b.kind {
                    SrcKind::Temp => self.temp_ty[ins.b.idx as usize],
                    SrcKind::Witness { .. } | SrcKind::Const => leaf_ty,
                    SrcKind::Public | SrcKind::Number => Ty::B,
                    _ => Ty::E,
                }
            };
            self.temp_ty[ins.dst as usize] = if ta == Ty::E || tb == Ty::E { Ty::E } else { Ty::B };
            for o in [&ins.a, &ins.b] {
                if o.kind == SrcKind::Temp && ins.op != Op::Neg || (o.kind == SrcKind::Temp && std::ptr::eq(o, &ins.a))
                {
                    last[o.idx as usize] = last[o.idx as usize].max(c);
                }
            }
        }
        // slot allocation for temps that cross a chunk boundary
        let mut slot = vec![usize::MAX; nt];
        let (mut free_b, mut free_e): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
        let (mut nb, mut ne) = (0usize, 0usize);
        let mut release: Vec<Vec<usize>> = vec![Vec::new(); n_chunks + 1];
        let mut out = String::new();
        let mut calls = String::new();
        let mut leaves_per_chunk: Vec<Vec<usize>> = Vec::new();
        for c in 0..n_chunks {
            self.chunk_leaves.clear();
            for &t in &release[c] {
                if self.temp_ty[t] == Ty::E {
                    free_e.push(slot[t])
                } else {
                    free_b.push(slot[t])
                }
            }
            self.out = String::new();
            self.emitted = vec![false; self.emitted.len()];
            if c == 0 {
                // Linear bus terms collapsed to one weight per leaf: w[ZC_N_ROOTS + k].
                for (k, o) in lin.iter().enumerate() {
                    let (v, t) = self.operand(o);
                    let term = if t == Ty::E {
                        format!("emul(w[ZC_N_ROOTS + {k}], {v})")
                    } else {
                        format!("emulb(w[ZC_N_ROOTS + {k}], {v})")
                    };
                    writeln!(self.out, "    acc = eadd(acc, {term});").unwrap();
                }
                for (i, r) in roots.iter().enumerate().filter(|(_, r)| r.kind != SrcKind::Temp) {
                    let (v, t) = self.operand(r);
                    let term = if t == Ty::E { format!("emul(w[{i}], {v})") } else { format!("emulb(w[{i}], {v})") };
                    writeln!(self.out, "    acc = eadd(acc, {term});").unwrap();
                }
            }
            for ins in &instrs[c * chunk..((c + 1) * chunk).min(instrs.len())] {
                let (a, ta) = self.operand_in(&ins.a, c, &def, &slot);
                let (b, tb) =
                    if ins.op == Op::Neg { (String::new(), Ty::B) } else { self.operand_in(&ins.b, c, &def, &slot) };
                let ty = self.temp_ty[ins.dst as usize];
                let e = |s: &str, t: Ty| if t == Ty::E { s.to_string() } else { format!("EB({s})") };
                let rhs = match (ins.op, ta, tb) {
                    (Op::Neg, Ty::B, _) => format!("gl64_t(0ul) - {a}"),
                    (Op::Neg, Ty::E, _) => format!("esub(EZ, {a})"),
                    (Op::Add, Ty::B, Ty::B) => format!("{a} + {b}"),
                    (Op::Sub, Ty::B, Ty::B) => format!("{a} - {b}"),
                    (Op::Mul, Ty::B, Ty::B) => format!("{a} * {b}"),
                    (Op::Add, _, _) => format!("eadd({}, {})", e(&a, ta), e(&b, tb)),
                    (Op::Sub, _, _) => format!("esub({}, {})", e(&a, ta), e(&b, tb)),
                    (Op::Mul, Ty::E, Ty::B) => format!("emulb({a}, {b})"),
                    (Op::Mul, Ty::B, Ty::E) => format!("emulb({b}, {a})"),
                    (Op::Mul, Ty::E, Ty::E) => format!("emul({a}, {b})"),
                };
                let d = ins.dst as usize;
                let decl = if ty == Ty::E { "E" } else { "gl64_t" };
                writeln!(self.out, "    {decl} t{d} = {rhs};").unwrap();
                if last[d] > c {
                    let sl = if ty == Ty::E {
                        free_e.pop().unwrap_or_else(|| {
                            ne += 1;
                            ne - 1
                        })
                    } else {
                        free_b.pop().unwrap_or_else(|| {
                            nb += 1;
                            nb - 1
                        })
                    };
                    slot[d] = sl;
                    release[last[d] + 1].push(d);
                    writeln!(self.out, "    {}[{sl}] = t{d};", if ty == Ty::E { "XE" } else { "XB" }).unwrap();
                }
                for (i, r) in roots.iter().enumerate().filter(|(_, r)| r.kind == SrcKind::Temp && r.idx as usize == d) {
                    let term = if ty == Ty::E { format!("emul(w[{i}], t{d})") } else { format!("emulb(w[{i}], t{d})") };
                    let _ = r;
                    writeln!(self.out, "    acc = eadd(acc, {term});").unwrap();
                }
            }
            let inline = if self.smem { "__forceinline__" } else { "__noinline__" };
            writeln!(out, "__device__ {inline} void {name}_c{c}({sig}, gl64_t* __restrict__ XB, E* __restrict__ XE, E& acc) {{\n{}}}", self.out).unwrap();
            writeln!(calls, "    {name}_c{c}({args}, XB, XE, acc);").unwrap();
            leaves_per_chunk.push(std::mem::take(&mut self.chunk_leaves));
        }
        if self.smem {
            let maxl = leaves_per_chunk.iter().map(|l| l.len()).max().unwrap_or(0).max(1);
            let n: Vec<String> = leaves_per_chunk.iter().map(|l| l.len().to_string()).collect();
            let rows: Vec<String> = leaves_per_chunk
                .iter()
                .map(|l| {
                    if l.is_empty() {
                        "{0}".into()
                    } else {
                        format!("{{{}}}", l.iter().map(|j| j.to_string()).collect::<Vec<_>>().join(","))
                    }
                })
                .collect();
            let sargs = args.replace(", lag,", ", lagS,");
            let body: String = (0..n_chunks)
                .map(|c| format!(" __syncthreads(); zc4_stage(cols, mask, x0, {c}, S); __syncthreads(); {name}_c{c}({sargs}, XB, XE, acc);"))
                .collect();
            writeln!(
                out,
                "#define ZC4_NCH {n_chunks}\n#define ZC4_MAXL {maxl}\n#define ZC4_XB {}\n#define ZC4_XE {}\n__constant__ int ZC4_N[] = {{{}}};\n__constant__ short ZC4_LEAF[][ZC4_MAXL] = {{{}}};\n#define ZC4_BODY{body}",
                nb.max(1),
                ne.max(1),
                n.join(","),
                rows.join(",")
            )
            .unwrap();
        }
        format!(
            "{out}__device__ __forceinline__ E {name}({sig}) {{\n    gl64_t XB[{}]; E XE[{}]; E acc = EZ;\n{calls}    return acc;\n}}\n// {name}: {n_chunks} chunks, slots {nb} base + {ne} ext\n",
            nb.max(1),
            ne.max(1)
        )
    }

    fn operand_in(&mut self, o: &Operand, c: usize, def: &[usize], slot: &[usize]) -> (String, Ty) {
        if o.kind == SrcKind::Temp && def[o.idx as usize] != c {
            let t = self.temp_ty[o.idx as usize];
            let arr = if t == Ty::E { "XE" } else { "XB" };
            return (format!("{arr}[{}]", slot[o.idx as usize]), t);
        }
        self.operand(o)
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut ir = AirIr::load(std::path::Path::new(&args[1])).expect("load mlinfo");
    let mut leaf_set = referenced_leaves(&ir);
    if let Some(bus) = &ir.bus {
        for t in &bus.terms {
            for o in [&t.num, &t.den] {
                if matches!(o.kind, SrcKind::Witness { .. } | SrcKind::Const) {
                    leaf_set.insert((o.kind, o.idx, o.row_offset));
                }
            }
        }
    }
    let mut leaves: Vec<(SrcKind, u32, i32)> = leaf_set.into_iter().collect();
    leaves.sort_by_key(|&(k, i, o)| (format!("{k:?}"), i, o));
    let leaf_ix: HashMap<_, _> = leaves.iter().enumerate().map(|(j, &l)| (l, j)).collect();
    let leaf_col: Vec<(usize, i32)> = leaves
        .iter()
        .map(|&(k, i, o)| match k {
            SrcKind::Witness { stage } => (global_col(&ir, stage, i), o),
            SrcKind::Const => (global_const_col(&ir, i), o),
            other => panic!("leaf kind {other:?}"),
        })
        .collect();
    // Option-A fused sumcheck: EveryRow constraints plus the bus terms' num/den (GKR input layer).
    let croots: Vec<Operand> =
        ir.constraints.iter().filter(|c| c.boundary == Boundary::EveryRow).map(|c| c.root).collect();
    // Affine terms (num and den affine in the columns) fold into per-leaf weights (ZC_LIN=1).
    let def: HashMap<u32, usize> = ir.instrs.iter().enumerate().map(|(i, x)| (x.dst, i)).collect();
    if std::env::var("ZC_TERMS").is_ok() {
        fn show(ir: &AirIr, def: &HashMap<u32, usize>, o: &Operand) -> String {
            if o.kind != SrcKind::Temp {
                return format!("{:?}#{}@{}", o.kind, o.idx, o.row_offset);
            }
            let ins = &ir.instrs[def[&o.idx]];
            if ins.op == Op::Neg {
                return format!("-({})", show(ir, def, &ins.a));
            }
            format!("({:?} {} {})", ins.op, show(ir, def, &ins.a), show(ir, def, &ins.b))
        }
        let mut dens: HashMap<String, Vec<usize>> = HashMap::new();
        for (t, term) in ir.bus.iter().flat_map(|b| b.terms.iter()).enumerate() {
            let d = show(&ir, &def, &term.den);
            println!("T{t} deg={} num={} | den={}", term.degree, show(&ir, &def, &term.num), d);
            dens.entry(d).or_default().push(t);
        }
        println!("distinct denominators: {} of {}", dens.len(), ir.bus.as_ref().map_or(0, |b| b.terms.len()));
        for (_, v) in dens.iter().filter(|(_, v)| v.len() > 1) {
            println!("shared den: {v:?}");
        }
        return;
    }
    fn is_col(o: &Operand) -> bool {
        matches!(o.kind, SrcKind::Witness { .. } | SrcKind::Const | SrcKind::Custom { .. })
    }
    // (affine, constant) of an operand
    fn aff(ir: &AirIr, def: &HashMap<u32, usize>, o: &Operand, cols: &mut Vec<Operand>) -> (bool, bool) {
        if is_col(o) {
            cols.push(*o);
            return (true, false);
        }
        if o.kind != SrcKind::Temp {
            return (true, true);
        }
        let ins = &ir.instrs[def[&o.idx]];
        let (aa, ac) = aff(ir, def, &ins.a, cols);
        if ins.op == Op::Neg {
            return (aa, ac);
        }
        let (ba, bc) = aff(ir, def, &ins.b, cols);
        match ins.op {
            Op::Add | Op::Sub => (aa && ba, ac && bc),
            _ => (aa && ba && (ac || bc), ac && bc),
        }
    }
    // Challenge-power folding (ZC_FOLD=1): a root linear in the ext constants becomes
    // Σ coef_m · base_m; each base operand is its own base root, coefficients precomputed.
    fn is_extc(k: SrcKind) -> bool {
        matches!(k, SrcKind::Challenge | SrcKind::AirValue | SrcKind::AirGroupValue | SrcKind::ProofValue)
    }
    fn has_ext(ir: &AirIr, def: &HashMap<u32, usize>, o: &Operand) -> bool {
        if is_extc(o.kind) {
            return true;
        }
        if o.kind != SrcKind::Temp {
            return false;
        }
        let ins = &ir.instrs[def[&o.idx]];
        has_ext(ir, def, &ins.a) || (ins.op != Op::Neg && has_ext(ir, def, &ins.b))
    }
    // (monomial, base factor: None = 1); signs only change coefficients, so they are dropped.
    type Lf = Vec<(Vec<(String, u32)>, Option<Operand>)>;
    fn linform(
        ir: &AirIr,
        def: &HashMap<u32, usize>,
        o: &Operand,
        extra: &mut Vec<(Operand, Operand)>,
        next: &mut u32,
    ) -> Lf {
        if !has_ext(ir, def, o) {
            return vec![(vec![], Some(*o))];
        }
        if is_extc(o.kind) {
            return vec![(vec![(format!("{:?}", o.kind), o.idx)], None)];
        }
        let ins = ir.instrs[def[&o.idx]];
        let a = linform(ir, def, &ins.a, extra, next);
        if ins.op == Op::Neg {
            return a;
        }
        let b = linform(ir, def, &ins.b, extra, next);
        match ins.op {
            Op::Add | Op::Sub => a.into_iter().chain(b).collect(),
            _ => {
                let mut out = Vec::new();
                for (ma, ba) in &a {
                    for (mb, bb) in &b {
                        let mut m: Vec<_> = ma.iter().chain(mb.iter()).cloned().collect();
                        m.sort();
                        let base = match (ba, bb) {
                            (None, x) | (x, None) => *x,
                            // a constant factor only scales the coefficient
                            (Some(x), Some(y)) if matches!(x.kind, SrcKind::Number | SrcKind::Public) => Some(*y),
                            (Some(x), Some(y)) if matches!(y.kind, SrcKind::Number | SrcKind::Public) => Some(*x),
                            (Some(x), Some(y)) => {
                                extra.push((*x, *y));
                                *next += 1;
                                Some(Operand::temp(*next))
                            }
                        };
                        out.push((m, base));
                    }
                }
                out
            }
        }
    }
    let use_fold = std::env::var("ZC_FOLD").is_ok();
    let mut fold_extra: Vec<(Operand, Operand)> = Vec::new();
    let mut fold_next = ir.n_temps;
    let mut fold_set: std::collections::BTreeSet<(String, u32, i32)> = Default::default();
    let mut fold_one = false;
    let mut n_fold_in = 0usize;
    let use_lin = std::env::var("ZC_LIN").is_ok();
    let mut broots: Vec<Operand> = Vec::new();
    let mut lin_set: std::collections::BTreeSet<(String, u32, i32)> = Default::default();
    let mut lin: Vec<Operand> = Vec::new();
    let mut n_lin_terms = 0;
    let no_bus = std::env::var("ZC_NOBUS").is_ok();
    for t in ir.bus.iter().flat_map(|b| b.terms.iter()).filter(|_| !no_bus) {
        let mut cols = Vec::new();
        let ok = aff(&ir, &def, &t.num, &mut cols).0 && aff(&ir, &def, &t.den, &mut cols).0;
        if use_lin && ok {
            n_lin_terms += 1;
            for c in cols {
                if lin_set.insert((format!("{:?}", c.kind), c.idx, c.row_offset)) {
                    lin.push(Operand { dim: 1, ..c });
                }
            }
        } else if use_fold {
            for r in [t.num, t.den] {
                n_fold_in += 1;
                for (_, base) in linform(&ir, &def, &r, &mut fold_extra, &mut fold_next) {
                    match base {
                        None => fold_one = true,
                        Some(b) => {
                            // affine base parts join the weighted leaves; only products stay evaluated
                            let mut cols = Vec::new();
                            let fresh = b.kind == SrcKind::Temp && !def.contains_key(&b.idx); // new product
                            let (is_aff, is_const) = if fresh { (false, false) } else { aff(&ir, &def, &b, &mut cols) };
                            if is_const {
                                fold_one = true;
                            } else if is_aff && std::env::var("ZC_FOLD_LIN").is_ok() {
                                for c in cols {
                                    if lin_set.insert((format!("{:?}", c.kind), c.idx, c.row_offset)) {
                                        lin.push(Operand { dim: 1, ..c });
                                    }
                                }
                            } else if fold_set.insert((format!("{:?}", b.kind), b.idx, b.row_offset)) {
                                broots.push(Operand { dim: 1, ..b });
                            }
                        }
                    }
                }
            }
        } else {
            broots.extend([t.num, t.den]);
        }
    }
    if use_fold {
        // new base products, then the constant term as one root
        for (k, (a, b)) in fold_extra.iter().enumerate() {
            ir.instrs.push(proofman_multilinear::Instr { op: Op::Mul, dst: ir.n_temps + 1 + k as u32, a: *a, b: *b });
        }
        ir.n_temps = fold_next;
        if fold_one {
            let one = ir.numbers.iter().position(|&v| v == 1).unwrap_or_else(|| {
                ir.numbers.push(1);
                ir.numbers.len() - 1
            });
            broots.push(Operand { kind: SrcKind::Number, idx: one as u32, row_offset: 0, dim: 1 });
        }
        eprintln!(
            "{}: folded {n_fold_in} bus roots -> {} base roots ({} new products)",
            ir.name,
            broots.len(),
            fold_extra.len()
        );
    }
    eprintln!(
        "{}: {} of {} bus terms affine -> {} weighted leaves",
        ir.name,
        n_lin_terms,
        ir.bus.as_ref().map_or(0, |b| b.terms.len()),
        lin.len()
    );
    let cone = |roots: &[Operand]| {
        let mut live = vec![false; ir.n_temps as usize + 1];
        for r in roots.iter().filter(|r| r.kind == SrcKind::Temp) {
            live[r.idx as usize] = true;
        }
        for ins in ir.instrs.iter().rev() {
            if live[ins.dst as usize] {
                for o in [&ins.a, &ins.b] {
                    if o.kind == SrcKind::Temp {
                        live[o.idx as usize] = true;
                    }
                }
            }
        }
        live
    };
    let all_roots: Vec<Operand> = croots.iter().chain(broots.iter()).copied().collect();
    let live = cone(&all_roots);
    // ZC_DEGSPLIT: the skip round's extra nodes evaluate the constraints only; the bus (lower
    // degree) runs on its own node set in zc_eval_bus_base.
    let split = std::env::var("ZC_DEGSPLIT").is_ok();
    let live_c = cone(&croots);
    let live_bus = cone(&broots);
    let n_live = ir.instrs.iter().filter(|ins| live[ins.dst as usize]).count();
    let n_cols = ir.total_cols();
    let n_roots = all_roots.len();
    let bus_deg = ir.bus.iter().flat_map(|b| b.terms.iter().map(|t| t.degree)).max().unwrap_or(0);
    let deg = ir.max_constraint_degree.max(bus_deg);
    let mk = |ext_mode| Gen {
        ir: &ir,
        ext_mode,
        leaf_ix: leaf_ix.clone(),
        leaf_col: leaf_col.clone(),
        emitted: vec![false; leaves.len()],
        temp_ty: vec![Ty::B; ir.n_temps as usize + 1],
        out: String::new(),
        smem: false,
        chunk_leaves: Vec::new(),
    };
    let common = "const gl64_t* __restrict__ pubs, const E* __restrict__ chal, const E* __restrict__ airv, \
                  const E* __restrict__ agv, const E* __restrict__ pv, const E* __restrict__ w";
    let mut src = String::new();
    writeln!(
        src,
        "// generated by zcgen from {} ({} instrs, {} leaves, {} roots)",
        ir.name,
        ir.instrs.len(),
        leaves.len(),
        n_roots
    )
    .unwrap();
    writeln!(src, "#define ZC_N_COLS {n_cols}\n#define ZC_N_LEAVES {}\n#define ZC_N_ROOTS {n_roots}\n#define ZC_N_BITS {}\n#define ZC_DEG {deg}\n#define ZC_N_BUS {}\n#define ZC_N_LIN {}",
             leaves.len(), ir.n_bits, broots.len() + lin.len(), lin.len()).unwrap();
    let lc: Vec<String> = leaf_col.iter().map(|(c, _)| c.to_string()).collect();
    let lo: Vec<String> = leaf_col.iter().map(|(_, o)| o.to_string()).collect();
    // Leaves the evaluated cones read (constraints + non-affine bus): the tables the later rounds need.
    let mut cl: std::collections::BTreeSet<usize> = Default::default();
    for ins in ir.instrs.iter().filter(|ins| live[ins.dst as usize]) {
        for o in [&ins.a, &ins.b] {
            if matches!(o.kind, SrcKind::Witness { .. } | SrcKind::Const) {
                cl.insert(leaf_ix[&(o.kind, o.idx, o.row_offset)]);
            }
        }
    }
    for r in all_roots.iter().filter(|r| matches!(r.kind, SrcKind::Witness { .. } | SrcKind::Const)) {
        cl.insert(leaf_ix[&(r.kind, r.idx, r.row_offset)]);
    }
    let cls: Vec<String> = cl.iter().map(|j| j.to_string()).collect();
    writeln!(src, "#define ZC_N_CLEAF {}\nstatic const int ZC_CLEAF[] = {{{}}};", cl.len(), cls.join(",")).unwrap();
    let li: Vec<String> = lin.iter().map(|o| leaf_ix[&(o.kind, o.idx, o.row_offset)].to_string()).collect();
    writeln!(
        src,
        "static const int ZC_LIN_LEAF[] = {{{}}};",
        if li.is_empty() { "0".to_string() } else { li.join(",") }
    )
    .unwrap();
    writeln!(
        src,
        "static const int ZC_LEAF_COL[] = {{{}}};\nstatic const int ZC_LEAF_OFF[] = {{{}}};",
        lc.join(","),
        lo.join(",")
    )
    .unwrap();
    let chunk: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(1500);
    let common_args = "pubs, chal, airv, agv, pv, w";
    let smem = std::env::var("ZC_SMEM").is_ok();
    src += &Gen { smem, ..mk(false) }.function(
        "zc_eval_base",
        &format!(
            "const gl64_t* __restrict__ const* cols, long row0, long mask, const gl64_t* __restrict__ lag, {common}"
        ),
        &format!("cols, row0, mask, lag, {common_args}"),
        if split { &live_c } else { &live },
        if split { &croots } else { &all_roots },
        &[],
        chunk,
    );
    // Constraints only, base mode: extra nodes past the bus degree's need (ZC_DEGSPLIT2).
    if std::env::var("ZC_DEGSPLIT2").is_ok() {
        src += &mk(false).function(
            "zc_eval_cons",
            &format!("const gl64_t* __restrict__ const* cols, long row0, long mask, const gl64_t* __restrict__ lag, {common}"),
            &format!("cols, row0, mask, lag, {common_args}"),
            &live_c,
            &croots,
            &[],
            chunk,
        );
    }
    // Bus roots only, base mode: the skip round's D nodes (constraints vanish there, the bus does not).
    let w_bus = "const gl64_t* __restrict__ pubs, const E* __restrict__ chal, const E* __restrict__ airv, \
                 const E* __restrict__ agv, const E* __restrict__ pv, const E* __restrict__ w";
    src += &mk(false).function(
        "zc_eval_bus_base",
        &format!(
            "const gl64_t* __restrict__ const* cols, long row0, long mask, const gl64_t* __restrict__ lag, {w_bus}"
        ),
        &format!("cols, row0, mask, lag, {common_args}"),
        &live_bus,
        &broots,
        &[],
        chunk,
    );
    src += &mk(true).function(
        "zc_eval_ext",
        &format!("const E* __restrict__ const* tabs, long i, gl64_t X, {common}"),
        &format!("tabs, i, X, {common_args}"),
        &live,
        &all_roots,
        &[],
        chunk,
    );
    std::fs::write(&args[2], src).expect("write");
    eprintln!("{}: {n_live} of {} instrs live for the zerocheck", ir.name, ir.instrs.len());
    eprintln!(
        "{}: {} instrs, {} leaves, {} cols, {} roots -> {}",
        ir.name,
        ir.instrs.len(),
        leaves.len(),
        n_cols,
        n_roots,
        args[2]
    );
}
