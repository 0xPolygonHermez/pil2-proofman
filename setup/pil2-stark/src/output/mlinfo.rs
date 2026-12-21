//! Lowering of an air's constraint system into the multilinear prover's IR (`<AIR>.mlinfo.bin`, a
//! bincode-serialized [`proofman_multilinear::AirIr`]), and the fixed-column commitment `<AIR>.mlconst.bin`.
//!
//! The input is what the STARK tail decided: the pilout's `ConstraintSystem`, the im choice and the column
//! layout, so both provers read the same witness trace. Expression refs are memoized, so shared subexpressions
//! become shared temps; a promoted ref reads its im column, and each im adds `im - e` as an everyRow
//! constraint. An air the multilinear prover cannot take gets no artifact.

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::Path;

use anyhow::{anyhow, bail, ensure, Context, Result};
use pil_info::core::im::{im_column_id, ImChoice};
use pil_info::core::dag::build::build_dag_with;
use pil_info::core::ir::{
    value_dim, Boundary as CsBoundary, ColType, ConstraintSystem, Expr, ExprId, Hint, HintField, HintValue,
};
use pil_info::core::layout::Layout;
use proofman_fields::{Goldilocks, PrimeField64};
use proofman_multilinear::{
    AirIr, MlBusKey, MlShape, MlVerifierKey, Boundary, BusIr, BusTerm, ConstraintIr, Instr, MlCustomCommit,
    MlHashFamily, MlParams, MlRootLayout, Op, Operand, SrcKind,
};

use crate::proving_key::pipeline::PipelineCtx;
use crate::types::security;
use crate::types::stark_struct::StarkStruct;

/// (operand, degree, row offsets in its cone).
type Lowered = (Operand, u32, BTreeSet<i32>);

struct Compiler<'a> {
    cs: &'a ConstraintSystem,
    lay: &'a Layout,
    /// Promoted expression id → its im column's witness id.
    im_cols: HashMap<ExprId, u32>,
    instrs: Vec<Instr>,
    numbers: Vec<u64>,
    memo: HashMap<ExprId, Lowered>,
    offsets: BTreeSet<i32>,
}

impl Compiler<'_> {
    fn number(&mut self, v: u64) -> Operand {
        let idx = self.numbers.iter().position(|&n| n == v).unwrap_or_else(|| {
            self.numbers.push(v);
            self.numbers.len() - 1
        });
        Operand { kind: SrcKind::Number, idx: idx as u32, row_offset: 0, dim: 1 }
    }

    fn emit(&mut self, op: Op, a: Operand, b: Operand) -> Operand {
        let dst = self.instrs.len() as u32;
        self.instrs.push(Instr { op, dst, a, b });
        Operand { kind: SrcKind::Temp, idx: dst, row_offset: 0, dim: 1 }
    }

    fn scalar(kind: SrcKind, idx: u32, dim: u32) -> Lowered {
        (Operand { kind, idx, row_offset: 0, dim: dim as u8 }, 0, BTreeSet::new())
    }

    fn column(&mut self, kind: SrcKind, idx: u32, offset: i64, dim: u32) -> Result<Lowered> {
        let s = i32::try_from(offset).map_err(|_| anyhow!("row offset {offset} out of range"))?;
        self.offsets.insert(s);
        Ok((Operand { kind, idx, row_offset: s, dim: dim as u8 }, 1, BTreeSet::from([s])))
    }

    fn witness(&mut self, id: u32, offset: i64) -> Result<Lowered> {
        let pm = self.lay.cm_pols_map.get(id as usize).ok_or_else(|| anyhow!("witness column {id} out of range"))?;
        if pm.stage == 0 || pm.stage > self.cs.n_stages {
            bail!("witness column of stage {} (the quotient stage is univariate-only)", pm.stage);
        }
        self.column(SrcKind::Witness { stage: pm.stage as u8 }, pm.stage_pos, offset, pm.dim)
    }

    /// A `Ref`: the im column when promoted, else the memoized lowering of its expression.
    fn lower_ref(&mut self, id: ExprId) -> Result<Lowered> {
        if let Some(&col) = self.im_cols.get(&id) {
            return self.witness(col, 0);
        }
        if let Some(hit) = self.memo.get(&id) {
            return Ok(hit.clone());
        }
        let e = self.cs.exprs.get(id as usize).ok_or_else(|| anyhow!("expression {id} out of range"))?;
        let result = self.lower(e)?;
        self.memo.insert(id, result.clone());
        Ok(result)
    }

    fn binary(&mut self, op: Op, a: &Expr, b: &Expr) -> Result<Lowered> {
        let (a, da, mut offs) = self.lower(a)?;
        let (b, db, offs_b) = self.lower(b)?;
        offs.extend(offs_b);
        let deg = if op == Op::Mul { da + db } else { da.max(db) };
        Ok((self.emit(op, a, b), deg, offs))
    }

    fn lower(&mut self, e: &Expr) -> Result<Lowered> {
        let ext = self.cs.field.ext_dim();
        let value_dim_of = |v: &[pil_info::core::ir::NamedValue], i: u32, what: &str| {
            v.get(i as usize).map(|v| value_dim(v.stage, ext) as u32).ok_or_else(|| anyhow!("{what} {i} out of range"))
        };
        match e {
            Expr::Add(a, b) => self.binary(Op::Add, a, b),
            Expr::Sub(a, b) => self.binary(Op::Sub, a, b),
            Expr::Mul(a, b) => self.binary(Op::Mul, a, b),
            Expr::Neg(a) => {
                let (a, d, offs) = self.lower(a)?;
                Ok((self.emit(Op::Neg, a, a), d, offs))
            }
            Expr::Const(c) => {
                let v = u64::try_from(c).map_err(|_| anyhow!("constant {c} is not a field element"))?;
                Ok((self.number(v % Goldilocks::ORDER_U64), 0, BTreeSet::new()))
            }
            Expr::Col { col: ColType::Witness, id, offset, .. } => self.witness(*id, *offset),
            Expr::Col { col: ColType::Fixed, id, offset, .. } => self.column(SrcKind::Const, *id, *offset, 1),
            Expr::Col { col: ColType::Custom, commit_id, id, offset } => {
                let commit = commit_id.ok_or_else(|| anyhow!("custom column without a commit"))?;
                let pm = self
                    .lay
                    .custom_pols_map
                    .get(commit as usize)
                    .and_then(|m| m.get(*id as usize))
                    .ok_or_else(|| anyhow!("custom column ({commit},{id}) out of range"))?;
                // ingestion rejects custom columns of a stage other than 0
                self.column(SrcKind::Custom { commit: commit as u8 }, pm.stage_pos, *offset, pm.dim.max(1))
            }
            Expr::Challenge { stage, stage_id } => {
                let idx = self
                    .lay
                    .challenges_map
                    .iter()
                    .position(|c| c.stage == *stage && c.stage_id == *stage_id)
                    .ok_or_else(|| anyhow!("challenge ({stage},{stage_id}) not in the layout"))?;
                Ok(Self::scalar(SrcKind::Challenge, idx as u32, ext as u32))
            }
            Expr::Public(i) => Ok(Self::scalar(SrcKind::Public, *i, 1)),
            Expr::ProofValue(i) => {
                Ok(Self::scalar(SrcKind::ProofValue, *i, value_dim_of(&self.cs.proof_values, *i, "proof value")?))
            }
            Expr::AirValue(i) => {
                Ok(Self::scalar(SrcKind::AirValue, *i, value_dim_of(&self.cs.air_values, *i, "air value")?))
            }
            Expr::AirgroupValue { airgroup: None, id } => Ok(Self::scalar(
                SrcKind::AirGroupValue,
                *id,
                value_dim_of(&self.cs.airgroup_values, *id, "airgroup value")?,
            )),
            Expr::AirgroupValue { airgroup: Some(g), .. } => bail!("another airgroup's ({g}) value in an air"),
            Expr::Ref(id) => self.lower_ref(*id),
        }
    }
}

/// The single expression of hint field `name`.
fn hint_expr<'h>(fields: &'h [HintField], hint: &str, name: &str) -> Result<&'h Expr> {
    let f = fields
        .iter()
        .find(|f| f.name.as_deref() == Some(name))
        .ok_or_else(|| anyhow!("hint '{hint}' missing field '{name}'"))?;
    match &f.value {
        HintValue::Expr(e) => Ok(e),
        _ => bail!("hint '{hint}' field '{name}' is not a single expression"),
    }
}

/// The LogUp-GKR bus hints the STD emits in GKR mode (`@gkr_sum_bus` marker, one `@gkr_sum_term` per row
/// fraction, one `@gkr_sum_direct_term` per instance-level fraction): the marker, then each kind's
/// (numerator, denominator) in hint order; `None` without a bus. The IR and the verifiers' DAG both read this.
type BusHints<'a> = (&'a Hint, Vec<(&'a Expr, &'a Expr)>, Vec<(&'a Expr, &'a Expr)>);

fn bus_hints(cs: &ConstraintSystem) -> Result<Option<BusHints<'_>>> {
    let marker = match cs.hints.iter().filter(|h| h.name == "gkr_sum_bus").collect::<Vec<_>>().as_slice() {
        [] => return Ok(None),
        [one] => *one,
        _ => bail!("multiple @gkr_sum_bus hints in one AIR"),
    };
    fn fraction(h: &Hint) -> Result<(&Expr, &Expr)> {
        Ok((hint_expr(&h.fields, &h.name, "numerator")?, hint_expr(&h.fields, &h.name, "denominator")?))
    }
    let of = |name: &str| cs.hints.iter().filter(|h| h.name == name).map(fraction).collect::<Result<Vec<_>>>();
    let terms = of("gkr_sum_term")?;
    if terms.is_empty() {
        bail!("@gkr_sum_bus without @gkr_sum_term hints");
    }
    Ok(Some((marker, terms, of("gkr_sum_direct_term")?)))
}

/// The bus terms' numerators and denominators, which the verifier reads beside the constraints.
pub fn bus_term_exprs(cs: &ConstraintSystem) -> Result<Vec<&Expr>> {
    let Some((_, terms, direct)) = bus_hints(cs)? else { return Ok(Vec::new()) };
    Ok(terms.into_iter().chain(direct).flat_map(|(n, d)| [n, d]).collect())
}

/// Lower the bus hints ([`bus_hints`]) into a [`BusIr`]; `None` without a bus.
fn lower_bus(c: &mut Compiler) -> Result<Option<BusIr>> {
    let cs = c.cs;
    let Some((marker, row_terms, direct_terms)) = bus_hints(cs)? else {
        return Ok(None);
    };

    let mut terms = Vec::new();
    let mut max_term_degree = 1u32;
    for (num, den) in row_terms {
        let (num, deg_num, _) = c.lower(num)?;
        let (den, deg_den, _) = c.lower(den)?;
        let degree = deg_num.max(deg_den);
        max_term_degree = max_term_degree.max(degree);
        terms.push(BusTerm { num, den, degree });
    }

    let mut scalar_terms = Vec::new();
    for (num, den) in direct_terms {
        let (num, deg_num, offs_num) = c.lower(num)?;
        let (den, deg_den, offs_den) = c.lower(den)?;
        if deg_num.max(deg_den) > 0 || !offs_num.is_empty() || !offs_den.is_empty() {
            bail!("@gkr_sum_direct_term references columns (scalar terms must be scalar-only)");
        }
        scalar_terms.push(BusTerm { num, den, degree: 0 });
    }

    // the `gsum_result` airgroup value, or the literal 0 in one-instance mode (the contribution must vanish)
    let result = hint_expr(&marker.fields, &marker.name, "result")?;
    let result_airgroupvalue = bus_result(cs, result)?;

    Ok(Some(BusIr { terms, scalar_terms, result_airgroupvalue, max_term_degree }))
}

/// `<AIR>.mlverifier.json`: the constraint DAG the verifiers evaluate (constraints and im roots, then each bus
/// term's numerator and denominator, then each scalar term's) and its root layout.
pub fn ml_verifier_json(cs: &ConstraintSystem, im: &ImChoice) -> Result<serde_json::Value> {
    let (marker, terms, scalars) = match bus_hints(cs)? {
        Some((m, t, s)) => (Some(m), t, s),
        None => (None, vec![], vec![]),
    };
    let mut extra = Vec::with_capacity(2 * (terms.len() + scalars.len()));
    for (kind, list) in [("bus", &terms), ("scalar", &scalars)] {
        for (t, (num, den)) in list.iter().enumerate() {
            extra.push((*num, format!("{kind}.{t} numerator")));
            extra.push((*den, format!("{kind}.{t} denominator")));
        }
    }
    let dag = build_dag_with(cs, im, &extra).map_err(|e| anyhow!("constraint DAG: {e:?}"))?;
    let bus = match marker {
        Some(m) => Some(MlBusKey {
            n_terms: terms.len(),
            n_scalar_terms: scalars.len(),
            result_airgroupvalue: bus_result(cs, hint_expr(&m.fields, &m.name, "result")?)?,
        }),
        None => None,
    };
    let layout = MlRootLayout { n_constraints: cs.constraints.len() + im.exprs.len(), bus };
    Ok(serde_json::json!({ "constraintDag": dag, "rootLayout": layout }))
}

/// The airgroup value `@gkr_sum_bus` names as its result (`None` for the literal 0), through refs and the
/// `+ 0` the compiler leaves around it.
fn bus_result(cs: &ConstraintSystem, e: &Expr) -> Result<Option<u32>> {
    let zero = |e: &Expr| matches!(e, Expr::Const(c) if *c == 0u32.into());
    match e {
        Expr::Ref(id) => bus_result(cs, cs.exprs.get(*id as usize).ok_or_else(|| anyhow!("expression {id}"))?),
        Expr::Add(a, b) if zero(b) => bus_result(cs, a),
        Expr::Add(a, b) if zero(a) => bus_result(cs, b),
        Expr::AirgroupValue { airgroup: None, id } => Ok(Some(*id)),
        c if zero(c) => Ok(None),
        other => bail!("@gkr_sum_bus result must be an airgroup value or the literal 0, got {other:?}"),
    }
}

/// Compile an air's constraint system, under the STARK tail's im choice and layout, into the `AirIr`.
pub fn build_air_ir(
    cs: &ConstraintSystem,
    im: &ImChoice,
    lay: &Layout,
    ids: (usize, usize),
    params: MlParams,
) -> Result<AirIr> {
    let mut cols_per_stage = Vec::with_capacity(cs.n_stages as usize);
    for stage in 1..=cs.n_stages {
        let key = format!("cm{stage}");
        let width = lay.map_sections_n.iter().find(|(k, _)| *k == key).map(|(_, w)| *w);
        cols_per_stage.push(width.ok_or_else(|| anyhow!("missing {key} section width"))?);
    }
    // GKR-mode airs declare stage-2 challenges but commit no stage-2 columns: no empty matrices
    while cols_per_stage.last() == Some(&0) {
        cols_per_stage.pop();
    }
    if cols_per_stage.is_empty() {
        bail!("AIR commits no witness columns");
    }

    let im_cols = im.exprs.iter().enumerate().map(|(k, &id)| (id, im_column_id(cs, k))).collect();
    let mut c = Compiler {
        cs,
        lay,
        im_cols,
        instrs: Vec::new(),
        numbers: Vec::new(),
        memo: HashMap::new(),
        offsets: BTreeSet::from([0]),
    };

    let mut constraints = Vec::with_capacity(cs.constraints.len() + im.exprs.len());
    let mut max_degree = 1u32;
    for (idx, con) in cs.constraints.iter().enumerate() {
        let boundary = match con.boundary {
            CsBoundary::EveryRow => Boundary::EveryRow,
            CsBoundary::FirstRow => Boundary::FirstRow,
            CsBoundary::LastRow => Boundary::LastRow,
            CsBoundary::EveryFrame { .. } => bail!("constraint {idx}: unsupported boundary 'everyFrame'"),
        };
        let (root, degree, offsets) = c.lower(&con.e)?;
        if boundary != Boundary::EveryRow && offsets.iter().any(|&s| s != 0) {
            bail!("constraint {idx}: boundary constraints must not reference shifted columns");
        }
        if boundary == Boundary::EveryRow {
            max_degree = max_degree.max(degree);
        }
        constraints.push(ConstraintIr { boundary, root, degree });
    }
    // `im_k - e_k` (the body, so only the OTHER promoted refs read as columns)
    for (k, &id) in im.exprs.iter().enumerate() {
        let (col, _, _) = c.witness(im_column_id(cs, k), 0)?;
        let (body, degree, _) = c.lower(&cs.exprs[id as usize])?;
        let root = c.emit(Op::Sub, col, body);
        let degree = degree.max(1);
        max_degree = max_degree.max(degree);
        constraints.push(ConstraintIr { boundary: Boundary::EveryRow, root, degree });
    }

    let mut custom_commits = Vec::with_capacity(cs.custom_commits.len());
    for cc in &cs.custom_commits {
        if cc.stage_widths.iter().skip(1).any(|&w| w > 0) {
            bail!("custom commit '{}' has columns beyond stage 0 (unsupported)", cc.name);
        }
        let publics = <[u32; 4]>::try_from(cc.public_values.as_slice())
            .map_err(|_| anyhow!("custom commit '{}' needs 4 root publics", cc.name))?;
        let n_cols = cc.stage_widths.first().copied().unwrap_or(0);
        custom_commits.push(MlCustomCommit { name: cc.name.clone(), n_cols, publics });
    }
    // No transcript absorbs a stage-2 proof value before the challenges (univariate's neither).
    if let Some(v) = cs.proof_values.iter().find(|v| v.stage > 1) {
        bail!("proof value '{}' is stage {}: only stage-1 proof values are bound", v.name, v.stage);
    }
    let stages = |v: &[pil_info::core::ir::NamedValue]| v.iter().map(|x| x.stage as u8).collect::<Vec<u8>>();

    let bus = lower_bus(&mut c)?;

    let shape = MlShape {
        airgroup_id: ids.0 as u32,
        air_id: ids.1 as u32,
        // the same circuitType the setup gives a univariate basic air
        circuit_type: proofman_common::circuit_type_of(ids.0 as u64, ids.1 as u64 + 1),
        n_bits: cs.n_rows_bits,
        cols_per_stage,
        n_const_cols: cs.fixed.len() as u32,
        custom_commits,
        n_publics: cs.publics.len() as u32,
        // the multilinear protocol derives only stages 2..=n_stages; the later ones stay zero
        challenge_stages: lay.challenges_map.iter().map(|ch| ch.stage as u8).collect(),
        airvalue_stages: stages(&cs.air_values),
        airgroupvalue_stages: stages(&cs.airgroup_values),
        proofvalue_stages: stages(&cs.proof_values),
        opening_offsets: c.offsets.into_iter().collect(),
        params,
    };
    Ok(AirIr {
        name: cs.name.clone(),
        shape,
        numbers: c.numbers,
        n_temps: c.instrs.len() as u32,
        instrs: c.instrs,
        constraints,
        max_constraint_degree: max_degree,
        bus,
    })
}

/// The verifiers' `<AIR>.mlverifier.json` (without `params`) and the key it and the starkinfo `si` give, under
/// default parameters.
pub fn ml_verifier(
    cs: &ConstraintSystem,
    im: &ImChoice,
    si: &serde_json::Value,
) -> Result<(serde_json::Value, MlVerifierKey)> {
    let json = ml_verifier_json(cs, im)?;
    let si = proofman_common::StarkInfo::try_from_value(si)?;
    let key = proofman_common::resolve_ml_key(&si, &json, MlParams::default())?;
    Ok((json, key))
}

/// The prover and the verifiers commit stage 1 only, so a key with later witness stages is refused.
fn ensure_one_stage(key: &MlVerifierKey) -> Result<()> {
    ensure!(key.n_stages() == 1, "{} witness stages; the multilinear protocol commits stage 1 only", key.n_stages());
    Ok(())
}

/// Pipeline step after the multilinear tail: `<AIR>.mlinfo.bin`, `<AIR>.mlverifier.json`, `<AIR>.mlconst.bin` and
/// the native verifier `<AIR>.verifier.rs`.
pub fn write_ml_artifacts(ctx: &mut PipelineCtx, hash: MlHashFamily) -> Result<()> {
    let (Some(sys), Some(ss)) = (&ctx.system, &ctx.stark_struct) else {
        bail!("{}: the mlinfo step runs after the multilinear tail", ctx.label);
    };
    let label = &ctx.label;
    let mut ir = build_air_ir(&sys.cs, &sys.im, &sys.layout, ctx.air, MlParams::default())
        .map_err(|e| anyhow!("{label}: the multilinear prover cannot take it: {e}"))?;
    let (mut verifier, mut key) =
        ml_verifier(&sys.cs, &sys.im, &ctx.pil_info()?.0).map_err(|e| anyhow!("{label}: {e}"))?;
    ensure_one_stage(&key).map_err(|e| anyhow!("{label}: {e}"))?;
    let gap;
    (key.params, gap) = ml_params(ss, &key, ml_skip_bits(&ir), hash)?;
    ir.params = key.params.clone();
    ensure!(ir.shape == key.shape, "{label}: the prover's IR and the starkinfo describe different AIRs");
    verifier["params"] = serde_json::to_value(&key.params)?;
    // What `stats` re-checks the key under, as a univariate starkinfo's `security`.
    verifier["security"] = serde_json::json!({ "regime": "JBR", "proximityGap": gap });
    let info_path = ctx.file("mlinfo.bin");
    ir.save(&info_path).map_err(|e| anyhow!("writing {}: {e}", info_path.display()))?;
    fs::write(ctx.file("mlverifier.json"), serde_json::to_string(&verifier)?)?;
    let (root, status) = write_mlconst(&ir, &ctx.file("const"), &ctx.file("mlconst.bin"))?;
    tracing::info!("{}: {status}", ctx.label);
    // rootC of the contribution, as a univariate air's const-tree root
    fs::write(ctx.file("verkey.json"), serde_json::to_string_pretty(&root)?)?;
    let si = proofman_common::StarkInfo::try_from_value(&ctx.pil_info()?.0)?;
    let rust = crate::output::ml_verifier::ml_verifier_rust(&key, &verifier, &si, &root)
        .map_err(|e| anyhow!("{label}: {e}"))?;
    fs::write(ctx.file("verifier.rs"), rust)?;
    crate::proving_key::pipeline::steps::write_exec(&ctx.file("verkey.bin"), &root)?;
    ctx.const_root = Some(root);
    Ok(())
}
/// Variables every WHIR block after the first folds, and the largest `k₁` the setup tries.
pub const ML_FOLD_BITS: usize = 4;
/// Folding stops once at most this many variables remain (final polynomial ≤ 2^6).
pub const ML_FINAL_VARS: usize = 6;
/// Univariate-skip bits of the zerocheck's first round (4: the NTT-lifted skip halves the ext rounds).
pub const ML_SKIP_BITS: usize = 4;
/// Largest skip the setup raises an AIR to when its zerocheck lift is too big.
pub const ML_MAX_SKIP_BITS: usize = 6;
/// Ext entries the zerocheck lift may hold (`leaves · 2^(n−l)`); 2^27 ≈ 3.2 GB at 24 B.
pub const ML_SKIP_LIFT_BUDGET: u64 = 1 << 27;

/// The AIR's skip bits: [`ML_SKIP_BITS`], raised (up to [`ML_MAX_SKIP_BITS`]) until the lift fits the budget.
pub fn ml_skip_bits(ir: &AirIr) -> usize {
    ml_skip_bits_for(proofman_multilinear::referenced_leaves(ir).len() as u64, ir.n_bits as usize)
}

/// [`ml_skip_bits`] of an AIR whose zerocheck reads `leaves` column leaves over `n` variables.
pub fn ml_skip_bits_for(leaves: u64, n: usize) -> usize {
    let mut l = ML_SKIP_BITS.min(n);
    while l < ML_MAX_SKIP_BITS.min(n) && leaves << (n - l) > ML_SKIP_LIFT_BUDGET {
        l += 1;
    }
    l
}

/// The WHIR fold schedule for an `n_bits`-variate opening: `k1` (Φ's fibre
/// packing), then `ML_FOLD_BITS` per block until at most `ML_FINAL_VARS` remain.
pub fn ml_fold_schedule(n_bits: usize, k1: usize) -> Vec<usize> {
    let mut ks = vec![k1.min(n_bits)];
    let mut rem = n_bits - ks[0];
    while rem > ML_FINAL_VARS {
        let k = ML_FOLD_BITS.min(rem - ML_FINAL_VARS);
        ks.push(k);
        rem -= k;
    }
    ks
}

/// The Schwartz–Zippel degrees of the multilinear PIOP around the PCS, summed (its error is this over |F|): the
/// zerocheck (α batching, the eq(r,·) zero test, its rounds, fused with the LogUp-GKR input layer), the GKR walk,
/// and the opening reduction (γ batching + its rounds). The column batching δ is WHIR's.
pub fn ml_piop_degree(key: &MlVerifierKey, skip_bits: usize) -> u64 {
    let (n, d) = (key.n_bits as u64, key.degree as u64);
    let l = skip_bits.min(key.n_bits as usize) as u64;
    let cons = &key.constraints;
    let every_row = (0..cons.layout().n_constraints).filter(|&t| cons.boundary(t) == Boundary::EveryRow).count() as u64;
    let mut deg = every_row + n;
    deg += if l > 0 { d * ((1 << l) - 1) + (n - l) * (d + 1) } else { n * (d + 1) };
    if let Some(bus) = &key.bus() {
        let terms = (bus.n_terms.max(1)).next_power_of_two().trailing_zeros() as u64;
        // Step (j, a): λ, j rounds of degree 2^a + 1 (eq included), a μ's; then the input layer's term weights and β.
        let steps = proofman_multilinear::gkr_steps((n + terms) as usize);
        deg += steps.iter().map(|&(j, a)| 1 + (j * ((1 << a) + 1) + a) as u64).sum::<u64>();
        deg += bus.n_terms as u64 + 1;
    }
    deg + key.claims.len() as u64 + 2 * n
}

/// The PIOP degree of `key` under `params`.
fn piop_of(key: &MlVerifierKey, params: &MlParams) -> u64 {
    ml_piop_degree(key, params.univariate_skip_bits)
}

/// The exact security report of a built multilinear air: its starkinfo and `<AIR>.mlverifier.json`.
pub fn report_built_ml(si: &proofman_common::StarkInfo, mlverifier: &str) -> Result<security::check::SecurityReport> {
    let key = proofman_common::load_ml_key(si, mlverifier)?;
    let v: serde_json::Value = serde_json::from_str(mlverifier)?;
    let gap = v["security"]["proximityGap"].as_f64().context("no security.proximityGap: regenerate the setup")?;
    let (n, batch) = (key.n_bits as usize, key.total_cols().max(1) as u64);
    Ok(security::check::ml::report_ml(&key.params, n, batch, gap, piop_of(&key, &key.params))?)
}

/// The AIR's multilinear parameters, with the `k₁` (1..=`ML_FOLD_BITS`) whose proof the
/// recursive verifier hashes least (ties go to the larger `k₁`), and the JBR gap they were checked under.
pub(crate) fn ml_params(
    stark_struct: &StarkStruct,
    key: &MlVerifierKey,
    skip_bits: usize,
    hash: MlHashFamily,
) -> Result<(MlParams, f64)> {
    let mut best: Option<(u64, MlParams, f64)> = None;
    let mut last_err = None;
    let mut probe = key.clone();
    for k1 in (1..=ML_FOLD_BITS.min(key.n_bits as usize).max(1)).rev() {
        match ml_params_with(stark_struct, key, skip_bits, hash, k1) {
            Ok((params, gap)) => {
                probe.params = params;
                let hashes = crate::verifier_hashes::ml_verifier_hashes(&probe).total();
                if best.as_ref().is_none_or(|(h, ..)| hashes < *h) {
                    best = Some((hashes, probe.params.clone(), gap));
                }
            }
            Err(e) => last_err = Some(e),
        }
    }
    match (best, last_err) {
        (Some((_, params, gap)), _) => Ok((params, gap)),
        (None, Some(e)) => Err(e),
        (None, None) => unreachable!("at least one k1 is tried"),
    }
}

/// [`ml_params`] for a fixed first fold `k1`.
fn ml_params_with(
    stark_struct: &StarkStruct,
    key: &MlVerifierKey,
    skip_bits: usize,
    hash: MlHashFamily,
    k1: usize,
) -> Result<(MlParams, f64)> {
    const TARGET_SECURITY_BITS: usize = 128;
    const N_OOD_SAMPLES: usize = 1;
    let n_bits = key.n_bits as usize;
    let total_cols = key.total_cols();
    // The AIR's configured blowup, as its univariate setup would use it.
    let log_blowup = stark_struct.n_bits_ext - stark_struct.n_bits;
    ensure!(log_blowup >= 1, "the multilinear PCS needs a blowup of at least 2");

    let fold_bits = ml_fold_schedule(n_bits, k1);
    let log_final_poly_len = n_bits - fold_bits.iter().sum::<usize>();
    let n_rounds = fold_bits.len();
    let max_grinding = match (stark_struct.low_degree_test.fri(), stark_struct.low_degree_test.stir()) {
        (Some(fri), _) => fri.grinding_bits_queries,
        (None, Some(stir)) => stir.grinding_bits_queries[0],
        (None, None) => unreachable!("a low-degree test is either FRI or STIR"),
    };
    let whir = security::pcs::Whir::new(security::pcs::WhirConfig {
        field_size: security::goldilocks_safe_extension_field_size(),
        trace_length: 1u32 << n_bits,
        rate: 1.0 / (1u64 << log_blowup) as f64,
        log_folding_factors: fold_bits.iter().map(|&b| b as u32).collect(),
        batch_size: total_cols.max(1) as u64, // columns batched by δ into Φ
        batching: security::pcs::Batching::Powers,
        constraint_degree: 3, // ŵ(Z,X) = Z·(deg-1 in X) ⇒ d* = 1+1+1 = 3
        max_grinding_bits_query: max_grinding as u64,
        use_max_grinding_bits_query: true,
        tree_arity: hash.arity(),
        hash_size_bits: 256,
        base_field_bits: 64,
        target_security_bits: TARGET_SECURITY_BITS as u64,
        regime: security::regimes::DecodingRegime::Jbr,
    });
    let solved = whir.security_params();
    ensure!(solved.num_queries.len() == n_rounds, "solver iteration count must match the fold schedule");
    ensure!(
        solved.num_ood_samples.iter().all(|&w| w == N_OOD_SAMPLES as u64),
        "solver requires {:?} OOD samples but the runtime draws exactly {N_OOD_SAMPLES} per block",
        solved.num_ood_samples,
    );
    let query_schedule: Vec<usize> = solved.num_queries.iter().map(|&t| t as usize).collect();
    let params = MlParams {
        log_blowup,
        n_queries: query_schedule[0],
        whir_query_schedule: query_schedule,
        whir_fold_schedule: fold_bits,
        log_final_poly_len,
        grinding: proofman_multilinear::MlGrinding {
            batching: solved.grinding_bits_batching,
            folding: solved.grinding_bits_folding.clone(),
            ood: solved.grinding_bits_ood.clone(),
            queries: solved.grinding_bits_queries.clone(),
        },
        last_level_verification: stark_struct.last_level_verification,
        univariate_skip_bits: skip_bits,
        target_security_bits: TARGET_SECURITY_BITS,
        n_ood_samples: N_OOD_SAMPLES,
        hash,
    };
    let gap = whir.proximity_gap();
    let report =
        security::check::ml::check_ml(&params, n_bits, total_cols.max(1) as u64, gap, piop_of(key, &params))
            .map_err(|e| anyhow::anyhow!("multilinear key fails the exact security check (n_bits {n_bits}): {e}"))?;
    tracing::debug!("{} at {}, {:?}", report.summary(), report.weakest_phase, params);
    Ok((params, gap))
}

/// Commit the fixed columns to `out_path`; returns the root, `[0; 4]` without fixed columns.
fn write_mlconst(
    air_ir: &proofman_multilinear::AirIr,
    const_path: &Path,
    out_path: &Path,
) -> Result<([u64; 4], String)> {
    use proofman_fields::Goldilocks;

    let n_const_cols = air_ir.n_const_cols as usize;
    let n_rows = 1usize << air_ir.n_bits;

    if n_const_cols == 0 || !const_path.exists() {
        if out_path.exists() {
            fs::remove_file(out_path)?;
        }
        return Ok(([0; 4], "no fixed columns — no mlconst artifact, verkey [0; 4]".to_string()));
    }

    // Raw `.const`: headerless little-endian u64s, row-major (n_rows × n_cols).
    let bytes = fs::read(const_path).map_err(|e| anyhow::anyhow!("reading {}: {e}", const_path.display()))?;
    let expected = n_const_cols * n_rows * 8;
    anyhow::ensure!(
        bytes.len() == expected,
        "{}: expected {expected} bytes ({n_const_cols} cols × {n_rows} rows), found {}",
        const_path.display(),
        bytes.len()
    );
    let mut cols = vec![vec![Goldilocks::new(0); n_rows]; n_const_cols];
    for row in 0..n_rows {
        for (c, col) in cols.iter_mut().enumerate() {
            let off = (row * n_const_cols + c) * 8;
            col[row] = Goldilocks::new(u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap()));
        }
    }

    let refs: Vec<&[Goldilocks]> = cols.iter().map(|c| c.as_slice()).collect();
    use proofman_multilinear::Whir;
    let matrix = Whir::commit(&refs, &air_ir.params);
    Whir::save_commitment(&matrix, out_path).map_err(|e| anyhow::anyhow!("writing {}: {e}", out_path.display()))?;
    let root = Whir::commitment_root(&matrix).map(|v| v.as_canonical_u64());

    Ok((root, format!("committed {n_const_cols} fixed columns ({n_rows} rows)")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::compile_pil::{run_compile_pil, CompilePilOptions};
    use crate::pil::stark_setup::{multilinear_setup, stark_setup, KeyIdentity};
    use crate::types::stark_struct::{generate_stark_struct, StarkSettings};
    use pil2_pilout::pilout as pb;
    use proofman_common::hash_family::HashFamily;
    use prost::Message;

    const SIMPLE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../pil2-components/test/simple");
    const STD: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../pil2-components/lib/std/pil");

    /// Compile `<SIMPLE>/<pil>` and run `air_name` through the STARK (or the multilinear) setup.
    fn setup_air(pil: &str, air_name: &str, multilinear: bool) -> (crate::pil::info::PilInfoResult, usize, usize) {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("out.pilout");
        run_compile_pil(&CompilePilOptions {
            pil_path: format!("{SIMPLE}/{pil}"),
            output_path: out.to_str().unwrap().to_string(),
            include_paths: vec![STD.to_string(), SIMPLE.to_string()],
            ..Default::default()
        })
        .expect("compile-pil");
        let pilout = pb::PilOut::decode(std::fs::read(&out).unwrap().as_slice()).unwrap();
        let (ag, ai, n_bits) = pilout
            .air_groups
            .iter()
            .enumerate()
            .find_map(|(g, grp)| {
                grp.airs.iter().enumerate().find_map(|(a, air)| {
                    (air.name.as_deref() == Some(air_name))
                        .then(|| (g, a, (air.num_rows.unwrap() as usize).trailing_zeros() as usize))
                })
            })
            .unwrap_or_else(|| panic!("{air_name} in pilout"));
        let ss = generate_stark_struct(&StarkSettings::default(), n_bits, HashFamily::Blake3);
        let setup = if multilinear { multilinear_setup } else { stark_setup };
        let key = KeyIdentity {
            circuit_type: Some(proofman_common::circuit_type_of(ag as u64, ai as u64 + 1)),
            ..Default::default()
        };
        let r = setup(&pilout, ag, ai, &ss, &Default::default(), &key).unwrap();
        if multilinear {
            assert!(r.starkinfo.multilinear && r.starkinfo.q_deg == 0, "a multilinear descriptor has no quotient");
        }
        (r, ag, ai)
    }

    /// [`setup_air`] lowered into its `AirIr`.
    fn compile_air(pil: &str, air_name: &str, multilinear: bool) -> AirIr {
        let (r, ag, ai) = setup_air(pil, air_name, multilinear);
        build_air_ir(&r.cs, &r.im, &r.layout, (ag, ai), MlParams::default()).expect("build AirIr")
    }

    /// The multilinear [`setup_air`] of `air_name`: its `AirIr` and its verifying key (default parameters).
    fn ir_and_key(pil: &str, air_name: &str) -> (AirIr, MlVerifierKey) {
        let (r, ag, ai) = setup_air(pil, air_name, true);
        let ir = build_air_ir(&r.cs, &r.im, &r.layout, (ag, ai), MlParams::default()).expect("build AirIr");
        let si = serde_json::from_str(&crate::output::json::to_json_string(&r.starkinfo).unwrap()).unwrap();
        let (_, key) = ml_verifier(&r.cs, &r.im, &si).expect("the verifying key");
        (ir, key)
    }

    /// Nothing binds a stage-2 proof value before the challenges, so the setup refuses one.
    #[test]
    fn stage2_proof_value_refused() {
        let (mut r, ag, ai) = setup_air("simple.pil", "SimpleLeft", true);
        let v = pil_info::core::ir::NamedValue { name: "late".into(), stage: 2, ..Default::default() };
        r.cs.proof_values.push(v);
        let err = build_air_ir(&r.cs, &r.im, &r.layout, (ag, ai), MlParams::default()).unwrap_err();
        assert!(err.to_string().contains("only stage-1 proof values"), "{err}");
    }

    /// A GKR air's key commits stage 1 only; the plain side's gsum at stage 2 is refused.
    #[test]
    fn later_witness_stages_refused() {
        ensure_one_stage(&ir_and_key("simple_gkr.pil", "SimpleLeft").1).unwrap();
        let (r, _, _) = setup_air("simple.pil", "SimpleLeft", false);
        let si = serde_json::from_str(&crate::output::json::to_json_string(&r.starkinfo).unwrap()).unwrap();
        let (_, key) = ml_verifier(&r.cs, &r.im, &si).expect("the verifying key");
        assert!(ensure_one_stage(&key).unwrap_err().to_string().contains("2 witness stages"));
    }

    /// The verifiers' DAG (`ml_verifier_json`, resolved as proofman resolves it) and the prover's `AirIr` give
    /// every constraint and bus term the same value on random openings.
    #[test]
    fn verifier_dag_agrees_with_the_ir() {
        use proofman_multilinear::{
            eval_operand_cone, global_col, global_const_col, global_custom_col, Ext, LeafSource, MlScalars, Val,
        };
        let rnd = |a: u64, b: i64| {
            let x = (a.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (b as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)) >> 2;
            Ext::from_array(&[Goldilocks::new(x), Goldilocks::new(x >> 7), Goldilocks::new(x >> 13)])
        };
        struct Src<'a> {
            ir: &'a AirIr,
            f: &'a dyn Fn(u64, i64) -> Ext,
        }
        impl LeafSource for Src<'_> {
            fn witness(&self, stage: u8, col: u32, off: i32) -> Val {
                Val::E((self.f)(global_col(self.ir, stage, col) as u64, off as i64))
            }
            fn constant(&self, col: u32, off: i32) -> Val {
                Val::E((self.f)(global_const_col(self.ir, col) as u64, off as i64))
            }
            fn custom(&self, commit: u8, col: u32, off: i32) -> Val {
                Val::E((self.f)(global_custom_col(self.ir, commit, col) as u64, off as i64))
            }
            fn public(&self, i: u32) -> Val {
                Val::E((self.f)(1 << 40 | i as u64, 0))
            }
            fn challenge(&self, i: u32) -> Val {
                Val::E((self.f)(2 << 40 | i as u64, 0))
            }
            fn air_value(&self, i: u32) -> Val {
                Val::E((self.f)(3 << 40 | i as u64, 0))
            }
            fn airgroup_value(&self, i: u32) -> Val {
                Val::E((self.f)(4 << 40 | i as u64, 0))
            }
            fn proof_value(&self, i: u32) -> Val {
                Val::E((self.f)(5 << 40 | i as u64, 0))
            }
        }
        for (pil, air) in
            [("simple_gkr.pil", "SimpleLeft"), ("simple_gkr.pil", "SimpleRight"), ("simple.pil", "SimpleLeft")]
        {
            let (ir, key) = ir_and_key(pil, air);
            assert_eq!(ir.shape, key.shape, "{pil} {air}: the IR's shape is the starkinfo's");
            let cons = &key.constraints;

            let f = |a: u64, b: i64| rnd(a, b);
            let src = Src { ir: &ir, f: &f };
            let mut roots: Vec<&Operand> = ir.constraints.iter().map(|c| &c.root).collect();
            if let Some(bus) = &ir.bus {
                roots.extend(bus.terms.iter().chain(&bus.scalar_terms).flat_map(|t| [&t.num, &t.den]));
            }
            let mut temps = Vec::new();
            let want: Vec<Ext> = roots.iter().map(|o| eval_operand_cone(&ir, &src, &mut temps, o).to_ext()).collect();
            let scalar = |tag: u64, n: usize| (0..n as u64).map(|i| rnd(tag << 40 | i, 0)).collect::<Vec<_>>();
            let (p, c, av, agv, pv) = (
                scalar(1, ir.n_publics as usize),
                scalar(2, ir.challenge_stages.len()),
                scalar(3, ir.airvalue_stages.len()),
                scalar(4, ir.airgroupvalue_stages.len()),
                scalar(5, ir.proofvalue_stages.len()),
            );
            let scalars =
                MlScalars { publics: &p, challenges: &c, air_values: &av, airgroup_values: &agv, proof_values: &pv };
            let all: Vec<usize> = (0..roots.len()).collect();
            let got = cons.eval(&all, &scalars, |col, off| Some(rnd(col as u64, off as i64))).unwrap();
            assert_eq!(got, want, "{pil} {air}");
        }
    }

    fn operands(ir: &AirIr) -> impl Iterator<Item = &Operand> {
        ir.instrs.iter().flat_map(|i| [&i.a, &i.b])
    }

    /// SimpleLeft with std lookups: stage-2 gsum + im columns, challenges, airgroup values.
    #[test]
    fn simple_left_compiles_to_multistage_ir() {
        let ir = compile_air("simple.pil", "SimpleLeft", false);
        assert_eq!(ir.cols_per_stage.len(), 2);
        assert!(ir.challenge_stages.contains(&2));
        assert_eq!(ir.airgroupvalue_stages, vec![2]);
        assert!(operands(&ir).any(|o| matches!(o.kind, SrcKind::Witness { stage: 2 }) && o.dim == 3));
        assert!(operands(&ir).any(|o| o.kind == SrcKind::Challenge));
        assert!(operands(&ir).any(|o| o.kind == SrcKind::AirGroupValue));
        // ext columns span dim base slots and never run past their section
        for o in operands(&ir) {
            if let SrcKind::Witness { stage } = o.kind {
                assert!(o.idx + o.dim as u32 <= ir.cols_per_stage[stage as usize - 1], "operand past section: {o:?}");
            }
        }
    }

    /// `use_gkr_sum_bus()` picks the bus mode per air: one lookup with a LogUp-GKR side and a
    /// plain side, both writing the same airgroup value under the same challenges.
    #[test]
    fn bus_mode_is_chosen_per_air() {
        // plain by default with MixedLeft opting in, and GKR by default with MixedRight opting out
        for pil in ["simple_mixed.pil", "simple_mixed_plain.pil"] {
            let gkr = compile_air(pil, "MixedLeft", true);
            let plain = compile_air(pil, "MixedRight", false);
            assert_eq!(gkr.cols_per_stage.len(), 1, "{pil}: the GKR side commits no stage-2 columns");
            assert!(gkr.bus.as_ref().is_some_and(|b| b.result_airgroupvalue == Some(0)), "{pil}");
            assert_eq!(plain.cols_per_stage.len(), 2, "{pil}: the plain side commits gsum at stage 2");
            assert!(plain.bus.is_none(), "{pil}");
            assert_eq!(gkr.challenge_stages, plain.challenge_stages, "{pil}");
            assert_eq!(
                (&gkr.airgroupvalue_stages[..], &plain.airgroupvalue_stages[..]),
                (&[2u8][..], &[2u8][..]),
                "{pil}"
            );
        }
    }

    /// The rendered `<AIR>.verifier.rs` embeds parts that rebuild the setup's key, and refuses a key they do not give.
    #[test]
    fn the_rendered_ml_verifier_rebuilds_the_key() {
        let (r, ..) = setup_air("simple_gkr.pil", "SimpleLeft", true);
        let si_json = serde_json::from_str(&crate::output::json::to_json_string(&r.starkinfo).unwrap()).unwrap();
        let (json, key) = ml_verifier(&r.cs, &r.im, &si_json).unwrap();
        let si = proofman_common::StarkInfo::try_from_value(&si_json).unwrap();
        let root = [1, 2, 3, 4];
        let rust = crate::output::ml_verifier::ml_verifier_rust(&key, &json, &si, &root).unwrap();
        assert!(
            rust.contains("    let key = MlVerifierKey::from_embedded(SHAPE, CONSTRAINTS, dag_tables(), EV_COLS)?;\n"),
            "{rust}"
        );
        assert!(rust.contains("pub const CONST_ROOT: [u64; 4] = [1, 2, 3, 4];"), "{rust}");
        let mut other = key.clone();
        other.degree += 1;
        let err = crate::output::ml_verifier::ml_verifier_rust(&other, &json, &si, &root).unwrap_err();
        assert!(err.to_string().contains("not the setup's"), "{err}");
    }

    /// The same system with the LogUp-GKR sum bus: one stage, the `@gkr_*` hints lowered into a `BusIr`.
    #[test]
    fn simple_left_gkr_compiles_to_single_stage_bus_ir() {
        let ir = compile_air("simple_gkr.pil", "SimpleLeft", true);
        assert_eq!(ir.cols_per_stage.len(), 1, "GKR mode must commit no stage-2 columns");
        assert!(ir.challenge_stages.contains(&2), "bus challenges must survive");
        assert_eq!(ir.airgroupvalue_stages, vec![2]);
        let bus = ir.bus.as_ref().expect("GKR mode must lower a BusIr");
        // 3 permutation terms, 1 lookup term and 7 range checks
        assert!(bus.terms.len() >= 11, "expected >= 11 bus terms, got {}", bus.terms.len());
        assert!(bus.result_airgroupvalue.is_some());
        assert!(operands(&ir).all(|o| !matches!(o.kind, SrcKind::Witness { stage: 2 })));

        let plain = compile_air("simple.pil", "SimpleLeft", false);
        assert_eq!(plain.cols_per_stage[0], ir.cols_per_stage[0]);
        assert!(plain.bus.is_none(), "plain mode must not carry a bus");
    }

    #[test]
    fn ml_params_query_schedule_follows_the_fold_schedule() {
        let settings = StarkSettings { initial_blowup_factor: Some(2), ..Default::default() };
        let (ir, key) = ir_and_key("simple.pil", "SimpleLeft");
        let (hash, family) = (MlHashFamily::Blake3, HashFamily::Blake3);
        for n_bits in [3u32, 8, 21, 22] {
            let ss = generate_stark_struct(&settings, n_bits as usize, family);
            let (mut ir, mut key) = (ir.clone(), key.clone());
            (ir.n_bits, key.n_bits) = (n_bits, n_bits);
            let p = ml_params(&ss, &key, ml_skip_bits(&ir), hash).unwrap().0;
            assert_eq!(p.log_blowup, ss.n_bits_ext - ss.n_bits, "the AIR's configured blowup");
            assert_eq!(p.whir_query_schedule.len(), p.whir_fold_schedule.len());
            assert_eq!(p.whir_fold_schedule.iter().sum::<usize>() + p.log_final_poly_len, n_bits as usize);
            assert!(p.log_final_poly_len <= ML_FINAL_VARS);
            assert!(p.whir_query_schedule.windows(2).all(|w| w[0] >= w[1]), "{:?}", p.whir_query_schedule);
            assert_eq!(p.grinding.queries.len(), p.whir_fold_schedule.len());
            assert_eq!(p.univariate_skip_bits, ml_skip_bits(&ir));
            assert!(ml_piop_degree(&key, p.univariate_skip_bits) < 1 << 40, "the PIOP keeps 150 bits");
        }
        assert_eq!(ml_fold_schedule(22, 4), vec![4, 4, 4, 4]);
        assert_eq!(ml_fold_schedule(21, 4), vec![4, 4, 4, 3]);
        assert_eq!(ml_fold_schedule(22, 1), vec![1, 4, 4, 4, 3]);
        assert_eq!(ml_fold_schedule(3, 4), vec![3]);
    }

    #[test]
    fn ml_params_picks_the_cheapest_first_fold() {
        let settings = StarkSettings { initial_blowup_factor: Some(2), ..Default::default() };
        let (ir, key) = ir_and_key("simple.pil", "SimpleLeft");
        for n_bits in [8u32, 21] {
            let ss = generate_stark_struct(&settings, n_bits as usize, HashFamily::Blake3);
            let (mut ir, mut key) = (ir.clone(), key.clone());
            (ir.n_bits, key.n_bits) = (n_bits, n_bits);
            let skip = ml_skip_bits(&ir);
            let cost = |p: MlParams| {
                let mut probe = key.clone();
                probe.params = p;
                crate::verifier_hashes::ml_verifier_hashes(&probe).total()
            };
            let picked = ml_params(&ss, &key, skip, MlHashFamily::Blake3).unwrap().0;
            let best = (1..=ML_FOLD_BITS)
                .map(|k1| cost(ml_params_with(&ss, &key, skip, MlHashFamily::Blake3, k1).unwrap().0))
                .min()
                .unwrap();
            assert_eq!(cost(picked), best);
        }
    }
}
